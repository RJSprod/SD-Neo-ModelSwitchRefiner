// Forge Assistant -- the floating panel, and everywhere it is allowed to sit.
//
// One launcher, six resting places, and a conversation inside it that is the
// same conversation LLM Studio has open. It runs no model, keeps no history of
// its own and starts no session; every word in it came from, and goes back to,
// the one guarded service.
//
// Why it is a DOM shell and not a Gradio component
// ------------------------------------------------
// There is no supported Forge callback that mounts a Gradio component outside
// the tab tree, and a panel that is only available on one tab is not a global
// assistant. So the shell is appended to `document.body` and talks to Python
// over HTTP; the handful of Gradio components it genuinely needs -- the
// capability field, the refresh bridge, the paste bridge -- live inside the LLM
// Studio tab, where components can live. That asymmetry is accepted rather than
// worked around.
//
// The geometry, and why it is arithmetic rather than CSS
// ------------------------------------------------------
// Six anchors, `position: fixed`, and a gap. What makes it fiddly is that the
// *visual* viewport is not the layout viewport once a phone's keyboard is up or
// the page is pinched: `visualViewport` reports the box the user can actually
// see, and a panel positioned against the layout viewport ends up under the
// keyboard. Safe-area insets are added once, then the gap -- adding the gap
// first and the inset afterwards puts a panel on an iPhone's home indicator.
// `devicePixelRatio` is never multiplied by anything here; CSS pixels are
// already the unit `position: fixed` speaks.
//
// What is stored is the anchor's *name*. Never pixels: a window resized between
// sessions would restore a panel to a coordinate that is now off-screen, and
// the one thing a launcher must never be is unreachable.
//
// Markdown, and why it is written out here
// ----------------------------------------
// The transcript is rendered by this extension rather than scraped from the
// tab's `gr.Chatbot` -- scraping would tie the flyout to Gradio's internal DOM
// and break on a theme. Rendering means sanitising, and sanitising means an
// allow-list. The renderer is its own file, forge_assistant_markdown.js: every
// element, attribute and URL scheme in what it returns is one written there,
// and a formula is KaTeX's own drawing with `trust` off. There is no path by
// which a reply can introduce anything else.

(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const ROOT_ID = "forge-assistant-root";
    // The send box's ceiling: this many lines of its own size, and never more
    // than this share of the window.
    const COMPOSER_LINES = 8;
    const COMPOSER_SHARE = 0.35;
    const ANCHORS = ["top-left", "top-center", "top-right",
                     "bottom-left", "bottom-center", "bottom-right"];
    const DEFAULT_ANCHOR = "bottom-right";

    const WIDE_GAP = 24;
    const NARROW_GAP = 16;
    const NARROW_VIEWPORT = 640;
    const DRAG_THRESHOLD = 6;

    // How often `recover` may run. A handler that fails on every pointermove
    // must not turn into a forced layout on every pointermove as well.
    const RECOVER_COOLDOWN = 1000;

    // Two presses on the launcher that land on something else, this close
    // together, are somebody trying to use it and being stopped. One is a
    // press near it.
    const COVERED_WINDOW = 4000;
    // Quick actions on the launcher: two presses go back to the workspace
    // before this one, three turn focus on or off. A press belongs to the
    // same gesture when it lands within this long of the one before it --
    // a double-click's pace, so two unhurried presses stay two presses and a
    // fast pair is never missed. A single press waits this long to be sure it
    // is single before the panel opens.
    const TAP_WINDOW = 300;
    // The workspace's own tab bar in focus mode, hidden by the ⋯ menu's switch:
    // a tap on the launcher or on the header's space shows it over the
    // workspace for this long, longer while it or what goes with it is
    // pointed at, pressed or focused. The classes are the focus module's.
    const PEEK_MS = 4000;
    // A tap outside the open panel puts it away (`tapOutside`): the click
    // that ends a press made outside it, with the pointer no further than this
    // from where it went down -- the theme's quick settings drawer's rule
    // (model_chain_theme.js, QUICK_TAP_PX). Further than a finger's tap
    // strays, nearer than a drag goes.
    const TAP_OUTSIDE_PX = 16;
    // How long after a press outside is let go what follows it -- a finger's
    // emulated mouse events, the click -- is still that press's own, and taken
    // from the page with it (`holdTrail`). A click follows its release at
    // once; a finger's, on a page that is not a phone's, up to 300 ms later.
    const TAP_TRAIL_MS = 1000;
    // What a tap outside is not outside of, beyond the assistant's own root:
    // a docked settings column, drawn over the panel's body but living in
    // Forge's page, and any dialog -- this extension's editors are modal
    // dialogs on the body, and a dialog anybody opened is where the hand is
    // meant to be (`noticeCover` spares the same).
    const NOT_OUTSIDE = ".forge-assistant-docked-column, dialog, [role=\"dialog\"], "
        + "[aria-modal=\"true\"], #lightboxModal, .mc-lv-scrim";
    const FOCUS_BAR_CLASS = "forge-assistant-focus-bar";
    const FOCUS_KEEP_CLASS = "forge-assistant-focus-keep";
    // The Conversation tab's open bridge: a box for a thread's id and a
    // button that opens it there (mc_llm_chat_panel.py). See `openInStudio`.
    const STUDIO_OPEN_AT = "mc-llm-chat-open-at";
    const STUDIO_OPEN_NOW = "mc-llm-chat-open-now";
    // The same tab's refresh bridge: a box for the thread that moved, a box for
    // the thread this page's conversation is on, and the button that draws the
    // tab's thread again (mc_llm_chat_panel.py). See `followInStudio`.
    const STUDIO_REFRESH_AT = "mc-llm-chat-refresh-at";
    const STUDIO_FOLLOW_AT = "mc-llm-chat-follow-at";
    const STUDIO_REFRESH_NOW = "mc-llm-chat-refresh-now";
    // How long the presses of one moment are gathered into one: a command
    // accepted and the reply that ends at once, a page shown and its window
    // focused.
    const FOLLOW_SETTLE_MS = 250;
    // The header's and the composer's buttons are glyphs, and their words are
    // their `aria-label` and their tooltip. Two rows of words -- Workspace,
    // Focus, Send -- was most of a collapsed panel, and on a phone twice over.
    const WORKSPACE_GLYPH = "\u{1F4D1}";      // bookmark tabs: the tab bar
    const CHAT_GLYPH = "\u{1F4AC}";           // a speech balloon: the conversation
    // Control knobs: Txt2Img's or Img2Img's settings column, docked in the
    // panel. Not the gear: the Lobe theme swaps a button holding "⚙️" for an
    // icon of its own (its svgIcon option), and this one is on none of its
    // lists.
    const SETTINGS_GLYPH = "\u{1F39B}\uFE0F";
    const SETTINGS_LABEL = "Generation settings";
    // Which state says each workspace's column is docked: Txt2Img's under the
    // name it has always been saved by, Img2Img's beside it. One each, so a
    // view chosen on one tab never changes the other's, as WanGP's prompt is
    // its own (`wangpPrompt`).
    const DOCK_STATE = {tab_txt2img: "settingsDocked", tab_img2img: "img2imgDocked"};
    // The same button on the WanGP tab, where the panel's third state is a box
    // for WanGP's prompt (`applyPrompt`): the settings column of a page in a
    // frame cannot be drawn under the panel, and the prompt is what was asked.
    const PROMPT_LABEL = "WanGP prompt";
    const SEND_GLYPH = "\u27A4";              // an arrowhead
    const STOP_GLYPH = "\u25A0";              // a square
    // How long a request for the browser's full screen is waited on before
    // the next press may ask again. Browsers answer within a frame or two;
    // this is for one that never answers at all.
    const SCREEN_WAIT = 5000;
    const MIN_WIDTH = 320;
    // As wide as the panel may be dragged. It was 640 while only the edge
    // resized it; with the corner -- "I would like for the conversation view
    // to be within a resizable flyout window so that I can resize it" -- and
    // a docked Img2Img column with its picture in it, a wider panel is what
    // the corner is for. The window's own width still caps it (`placePanel`).
    const MAX_WIDTH = 960;
    const NOMINAL_WIDTH = 360;
    // The conversation's height, as the corner sets it: no shorter than the
    // stylesheet's own floor for the transcript -- or than it was drawn when
    // the corner was taken, if that was less: a conversation with a message or
    // none is shorter, and jumping it to the floor at the first pixel would
    // take the corner from under the hand. Unset (null, or dragged back to
    // nothing), the transcript is as tall as its messages up to the
    // stylesheet's cap, as it always was.
    const MIN_CONVERSATION = 120;
    const CONVERSATION_VAR = "--forge-assistant-conversation";
    const SIZED_CLASS = "forge-assistant-sized";
    // The least the panel's height is ever capped to, however little of the
    // window shows: the header and a line of whatever is under it.
    const MIN_VISIBLE_HEIGHT = 120;
    const RESIZE_STEP = 16;
    //: Docked to the end of the transcript, and leaving it. The rule, as asked
    //: for: "The moment i scroll away from the bottom of the view, i should be
    //: undocked from the bottom ... If i scroll to the bottom again, and reach
    //: the end of scroll, then i become docked again"; and on 2026-12-06:
    //: "make it so it always shows the last reply unless I explicitly scroll
    //: ... a screen resize or window resize or some other actions cause it to
    //: lose the dock". Only a scroll the reader makes undocks: upward, leaving
    //: the end. A hand on the transcript -- a wheel turned up, a finger, a
    //: press, a key that reads back -- is not a scroll (a tap trembles, a
    //: pinch and a Ctrl+wheel zoom the page): it holds the transcript still
    //: for TRANSCRIPT_HOLD_MS after it was last heard, and a mouse's or a
    //: pen's press for as long as it is down, so a reply arriving meanwhile is
    //: not followed out from under a scroll that is starting, and the scroll
    //: it makes is what undocks. Every other scroll is the layout's, whatever
    //: it looks like -- the user's word: "it should not be any other event but
    //: me touching the screen, dpad, or scroll wheel. No other event should un
    //: dock it" -- and docked, the transcript goes back to its end for it as
    //: for every change of size. A scroll downward that reaches the end --
    //: within FOLLOW_END_PX of it, for the fractional pixels of a scaled page
    //: -- or a wheel or finger pushing down while already there, docks again,
    //: whoever made it. There is no slack: an earlier
    //: build counted the last 100 px as "the end" and wanted a whole wheel
    //: notch before it let go, and a reader inside that slack while a reply
    //: streamed was put back at the end by every chunk.
    const FOLLOW_END_PX = 2;
    //: A finger moved this far up the glass, at the end, is the reader pushing
    //: past the latest, not the tremble of a tap.
    const LEAVE_TOUCH_PX = 4;
    //: A wheel reported in lines (Firefox does) or pages, as pixels.
    const WHEEL_LINE_PX = 16;
    //: How long the reader's hand is taken to be on the transcript after it was
    //: last heard: a wheel, a finger, a press, a key, or a scroll it made.
    const TRANSCRIPT_HOLD_MS = 300;

    // How long the answer to a press holds the status line against "Ready.".
    // See `tell`.
    const TOLD_FOR = 6000;

    // What another extension on this page says when a dialog of its own takes
    // over, and gives way again. Mini Paint NEO publishes it for its Send to
    // WanGP popup; see `yieldTo`.
    const FOREIGN_OVERLAY = "minipaint:overlay";
    // Transpose View (docs/22 §3.47): the WebUI's tab bar as a rail down the
    // window's left or right side, and the panel's own row of buttons as a
    // rail down the panel's, each chosen apart from the ⋯ menu and kept in this
    // browser. The tab bar's side is said on the document's root, where the
    // Model Chain theme's stylesheet lays the bar out (and focus mode keeps it);
    // the panel's on the panel.
    const RAIL_SIDES = ["left", "right"];
    const RAIL_ATTRIBUTE = "data-forge-assistant-rail";
    const PANEL_RAIL_ATTRIBUTE = "data-rail";
    const RAIL_MIN_PROPERTY = "--forge-assistant-rail-min";
    // Voice Box and Voice Chat share the speaker and the microphone through this
    // event (docs/23-voice-box.md section 8); the flyout only listens.
    const AUDIO_FOCUS = "mc:audio-focus";

    // What is free, in the header's empty space: system RAM and each card's
    // VRAM, in gigabytes, read every MEMORY_EVERY while the panel is on screen
    // and the page is visible. A plain request each time, with a deadline --
    // nothing is held open for it, and a closed panel or a hidden page asks
    // for nothing. One request at a time: the next is timed from the answer.
    const MEMORY_ROUTE = "/memory";
    const MEMORY_EVERY = 5000;
    const MEMORY_DEADLINE = 4000;

    // WanGP's own Generate, from the header, on Mini Paint NEO's WanGP tab.
    // The tab's id is Forge's "tab_" and Mini Paint's TAB_ID; `generate()` on
    // its `window.minipaintWanGP` is the contract (its docs/wangp/CONTRACTS.md).
    // Presses line up and are sent one after another (`generateInWanGP`);
    // the last answer stays on the button for GENERATE_SHOWN, because the
    // status line is inside the conversation and may well be put away.
    const WANGP_WORKSPACE = "tab_wangp";
    const GENERATE_GLYPH = "\u25b6\ufe0e";  // a play triangle, text style
    const GENERATE_LABEL = "Generate in WanGP";
    const GENERATE_SHOWN = 3000;
    // A long hold on the put-away launcher is ▶ too, whatever holds it -- a
    // finger, a pen, a mouse's left button (`startHold`) -- once it has lasted
    // this long without moving; so is any context menu the launcher is given
    // (`launcherMenu`), which is how a right click, the menu key, and most
    // touchscreens' own long press arrive. Whichever comes first takes the
    // press, and the press generates once.
    const HOLD_MS = 500;
    // The ring that closes in on the launcher while a hold is being made
    // shows once the press has lasted this long, so a tap shows none.
    const HOLD_RING_MS = 120;
    // A context menu that comes after its press was let go -- Windows sends a
    // right button's and a touch's press-and-hold on the release -- is still
    // that press's for this long, and a press that already generated or
    // became a drag gives none.
    const HOLD_TAIL_MS = 1000;
    // The same ▶ on Txt2Img and Img2Img, asked for beside the docked settings:
    // "for the flyout menu in both the text to image and image to image, I
    // would like to have a play button, just like I do for WAN2GP, and its
    // function should be to initiate generate". It presses the tab's own
    // Generate (`generateHere`), as Send to Generate does, so everything that
    // button does with the page happens because it is the button.
    const FORGE_GENERATE = {
        tab_txt2img: {name: "txt2img", label: "Txt2img"},
        tab_img2img: {name: "img2img", label: "Img2img"},
    };
    // WanGP's prompt in the panel, on the WanGP tab: written to WanGP's page
    // this long after the last keystroke, and at once when the box loses the
    // keyboard or ▶ is pressed. Mini Paint NEO's `prompt()` and `setPrompt()`
    // are the contract (its docs/wangp/CONTRACTS.md, bridge 1.14.0).
    const PROMPT_QUIET = 400;
    // The box's height as the person last dragged it, kept in this browser:
    // it starts PROMPT_ROWS lines tall, and a drag of its corner is the size
    // it has from then on, on every page (`watchPromptSize`).
    const PROMPT_ROWS = 8;

    // -- geometry ---------------------------------------------------------- //

    function viewport() {
        const vv = window.visualViewport;
        if (vv && vv.width && vv.height) {
            return {left: vv.offsetLeft || 0, top: vv.offsetTop || 0,
                    width: vv.width, height: vv.height};
        }
        return {left: 0, top: 0,
                width: (document.documentElement && document.documentElement.clientWidth)
                    || window.innerWidth || 0,
                height: (document.documentElement && document.documentElement.clientHeight)
                    || window.innerHeight || 0};
    }

    // The tab bar down a side of the window (Transpose View, §3.47), which
    // the launcher and the panel stand beside and never go under. Asked for:
    // "The flyout menu is not properly handling the side tab bar either,
    // lets make sure it does not get overlapped or render underneath side tab
    // bar, only beside. I am able to resize it to beneath." So the rail's
    // width is room taken off its side of the window, as the safe-area
    // insets are: every placement, drag, cut and resize already keeps inside
    // those (`anchorPoint`, `floatPoint`, `dragRoom`, `visibleCap`,
    // `ownWidth`), and the phone's sheet is written beside it too.
    //
    // On the page, the theme's rail is Forge's own `#tabs > .tab-nav` laid
    // down a side, found by the side the root names and by its box -- taller
    // than it is wide and on that edge -- so a root that names a side over a
    // bar along the top (the theme off) takes nothing. In focus mode it is
    // what focus says it took off the workspace (`--forge-assistant-focus-side`
    // on the body), which is the rail's width while it shows and nothing
    // while it is hidden or peeking: the panel stands beside the workspace,
    // and a bar that peeks comes in over both as a bar along the top does.
    const RAIL_BAR = "#tabs > .tab-nav";
    const FOCUS_BODY_CLASS = "forge-assistant-focused";
    const FOCUS_RAIL_ATTRIBUTE = "data-forge-assistant-focus-rail";
    const FOCUS_SIDE_PROPERTY = "--forge-assistant-focus-side";

    /** The rail's room on each side of the visible window, in pixels: 0 on
     *  a side without one. */
    function besideRail(view) {
        const room = {left: 0, right: 0};
        try {
            const body = document.body;
            if (body && body.classList && body.classList.contains(FOCUS_BODY_CLASS)) {
                const side = body.getAttribute(FOCUS_RAIL_ATTRIBUTE);
                const width = parseFloat(body.style && body.style.getPropertyValue(FOCUS_SIDE_PROPERTY)) || 0;
                if ((side === "left" || side === "right") && width > 0) room[side] = Math.round(width);
                return room;
            }
            const html = document.documentElement;
            const side = html && html.getAttribute ? html.getAttribute(RAIL_ATTRIBUTE) : null;
            if (side !== "left" && side !== "right") return room;
            const bar = document.querySelector(RAIL_BAR);
            if (!bar || !bar.getBoundingClientRect) return room;
            const box = bar.getBoundingClientRect();
            if (!(box.width > 0) || !(box.height > box.width)) return room;
            const seen = view || viewport();
            if (side === "left" && box.left <= seen.left + 1) {
                room.left = Math.max(0, Math.round(box.right - seen.left));
            } else if (side === "right" && box.right >= seen.left + seen.width - 1) {
                room.right = Math.max(0, Math.round(seen.left + seen.width - box.left));
            }
        } catch (error) { /* a page without the bar: nothing to stand beside */ }
        return room;
    }

    function insets() {
        const rail = besideRail();
        const probe = document.getElementById(ROOT_ID);
        if (!probe || !window.getComputedStyle) return {top: 0, right: rail.right, bottom: 0, left: rail.left};
        const style = window.getComputedStyle(probe);
        const read = (name) => parseFloat(style.getPropertyValue(name)) || 0;
        return {top: read("--forge-assistant-inset-top"),
                right: read("--forge-assistant-inset-right") + rail.right,
                bottom: read("--forge-assistant-inset-bottom"),
                left: read("--forge-assistant-inset-left") + rail.left};
    }

    function gapFor(view) {
        return view.width >= NARROW_VIEWPORT ? WIDE_GAP : NARROW_GAP;
    }

    // The one piece of arithmetic everything else depends on. Pure, so it can
    // be asserted against numbers a test chooses rather than against a browser.
    function anchorPoint(anchor, box, view, inset) {
        const gap = gapFor(view);
        const pad = inset || {top: 0, right: 0, bottom: 0, left: 0};
        const width = Math.min(box.width, view.width - pad.left - pad.right - gap * 2);
        const height = Math.min(box.height, view.height - pad.top - pad.bottom - gap * 2);
        const name = ANCHORS.indexOf(anchor) >= 0 ? anchor : DEFAULT_ANCHOR;
        const [vertical, horizontal] = name.split("-");
        let x;
        if (horizontal === "left") x = view.left + pad.left + gap;
        else if (horizontal === "right") x = view.left + view.width - pad.right - gap - width;
        // Centred in the room the insets leave, which is the window's middle
        // when they are the same on both sides -- and beside a rail when one
        // takes a side.
        else x = view.left + pad.left + (view.width - pad.left - pad.right - width) / 2;
        const y = vertical === "top"
            ? view.top + pad.top + gap
            : view.top + view.height - pad.bottom - gap - height;
        return {left: Math.round(x), top: Math.round(y),
                width: Math.round(width), height: Math.round(height)};
    }

    function clamp01(value) {
        if (!isFinite(value)) return 0;
        return value < 0 ? 0 : (value > 1 ? 1 : value);
    }

    // Free float, and why it remembers a fraction rather than a pixel.
    //
    // The six anchors exist so that a window resized between sessions cannot
    // leave the panel off-screen: what is stored is which corner, and a corner
    // is a corner at any size. Free float has to store a position, so it
    // stores how far across the *available travel* the panel was -- 0 against
    // one edge, 1 against the other. That maps onto any later viewport and can
    // strand the panel no more than an anchor can, which is the property the
    // anchors were protecting and the one thing a remembered pixel would lose.
    //
    // Measured against exactly the travel `floatPoint` lays it out on --
    // inside the insets and the gap -- so a panel put down anywhere inside
    // that travel is placed again exactly there. Measured against the whole
    // window instead, as it first was, a drop moved by up to the gap on
    // release, and turning free float on moved the panel it promised to
    // leave alone. On an axis with no travel at all -- a phone, where the
    // panel is as wide as the screen allows -- any fraction places it the
    // same, so the one it had is kept for a wider window to use.
    //
    // Up and down, what is remembered is where the *header* is (`hold`, its
    // height), not the whole panel: the panel changes height under it --
    // the conversation opening, the tab bar, the settings column docked --
    // and a position kept as a share of the room around the whole panel
    // moved the header every time, the button just pressed with it. So the
    // header stays where it was put and the panel grows below it, moved up
    // only as far as it must to stay on screen. One put against the bottom
    // edge is remembered as against it (1), and stays against it whatever its
    // height. Without a `hold` -- the launcher -- the whole box is held.
    function floatTravel(box, view, inset, hold) {
        const gap = gapFor(view);
        const pad = inset || {top: 0, right: 0, bottom: 0, left: 0};
        const width = Math.min(box.width, view.width - pad.left - pad.right - gap * 2);
        const height = Math.min(box.height, view.height - pad.top - pad.bottom - gap * 2);
        const held = hold > 0 ? Math.min(hold, height) : height;
        return {width, height,
                minX: view.left + pad.left + gap,
                minY: view.top + pad.top + gap,
                travelX: view.width - pad.left - pad.right - gap * 2 - width,
                travelY: view.height - pad.top - pad.bottom - gap * 2 - held,
                // The lowest the whole box can sit.
                lowest: view.top + view.height - pad.bottom - gap - height};
    }

    function fractionOf(box, view, inset, previous, hold) {
        const room = floatTravel(box, view, inset, hold);
        const along = (from, start, travel, kept) => (travel >= 1
            ? clamp01((from - start) / travel)
            : (kept === undefined || kept === null ? 0.5 : clamp01(kept)));
        const x = along(box.left, room.minX, room.travelX, previous && previous.x);
        const y = box.top >= room.lowest - 0.5 && room.lowest > room.minY
            ? 1
            : along(box.top, room.minY, room.travelY, previous && previous.y);
        return {x, y};
    }

    // The same clamping as `anchorPoint`: inside the safe-area insets, inside
    // the gap, and never larger than the window.
    function floatPoint(at, box, view, inset, hold) {
        const room = floatTravel(box, view, inset, hold);
        const top = Math.max(room.minY, Math.min(room.lowest,
            room.minY + clamp01(at && at.y) * Math.max(0, room.travelY)));
        return {left: Math.round(room.minX + clamp01(at && at.x) * Math.max(0, room.travelX)),
                top: Math.round(top),
                width: Math.round(room.width), height: Math.round(room.height)};
    }

    // The intelligent drag. Asked for: "I want intelligent drag when the flyout
    // menu is open. Such case, if I drag to the edge of the screen and the
    // flyout menu is now off screen, then it should resize so the edge that
    // was going to be off screen is now in screen. essentially dynamically
    // size the window so that it always appears in the screen view. even when
    // I drag it and try to make it off screen, then that just means the
    // draggable area appears in screen as well as the rest of the window.
    // This should fix annoying bounce reset back to position I get when I
    // drag it to the edge."
    //
    // So a dragged box is drawn inside the room `anchorPoint` and `floatPoint`
    // place against -- the window inside the safe-area insets and the gap --
    // and a side the hand would take past an edge is held at that edge, the
    // box cut on that side instead: the panel narrower, its conversation
    // shorter. Down to `least`, and past that the box stops at the edge. Its
    // top is never cut: the header is there, and the header is what is held.
    // The launcher is never cut, only stopped.

    /** The room a dragged box is kept in. */
    function dragRoom(view, inset) {
        const gap = gapFor(view);
        const pad = inset || {top: 0, right: 0, bottom: 0, left: 0};
        return {minX: view.left + pad.left + gap, maxX: view.left + view.width - pad.right - gap,
                minY: view.top + pad.top + gap, maxY: view.top + view.height - pad.bottom - gap};
    }

    /** Where the hand puts `want` (its left, top, width, height), drawn
     *  inside `room`: cut on a side that would cross an edge, to no less than
     *  `least`; stopped at the edge past that. `cutX` and `cutY` say whether
     *  it was cut. Pure. */
    function fitBox(want, room, least) {
        let left = Math.max(room.minX, want.left);
        const right = Math.min(room.maxX, want.left + want.width);
        let width = right - left;
        const leastWidth = Math.min(least.width, want.width, room.maxX - room.minX);
        if (width < leastWidth) {
            width = leastWidth;
            left = want.left < room.minX ? room.minX : room.maxX - width;
        }
        let top = Math.max(room.minY, want.top);
        let height = Math.min(want.height, room.maxY - top);
        const leastHeight = Math.min(least.height, want.height, room.maxY - room.minY);
        if (height < leastHeight) {
            height = leastHeight;
            top = room.maxY - height;
        }
        return {left, top, width, height,
                cutX: width < want.width - 0.5, cutY: height < want.height - 0.5};
    }

    /** The most the open panel may be tall: what shows of the window, less
     *  the insets and the gap, never under MIN_VISIBLE_HEIGHT. */
    function visibleCap(view, inset) {
        const pad = inset || {top: 0, right: 0, bottom: 0, left: 0};
        return Math.max(MIN_VISIBLE_HEIGHT,
                        Math.floor(view.height - pad.top - pad.bottom - gapFor(view) * 2));
    }

    // Nearest by the distance between the dragged element's centre and each
    // snapped rectangle's centre. On an exact tie the previous candidate wins,
    // so a drag held exactly between two anchors does not flicker between them.
    function nearestAnchor(centre, box, view, inset, previous) {
        const held = previous && ANCHORS.indexOf(previous) >= 0 ? previous : "";
        let best = held || DEFAULT_ANCHOR;
        let shortest = Infinity;
        // Squared distances, so the comparison never takes a square root, and
        // a tolerance because two of these are equal by construction rather
        // than by luck -- the two centre anchors are equidistant from the
        // middle of the viewport, and floating point does not promise that two
        // ways of computing the same number agree to the last bit.
        const TIE = 0.5;
        ANCHORS.forEach((anchor) => {
            const at = anchorPoint(anchor, box, view, inset);
            const dx = (at.left + at.width / 2) - centre.x;
            const dy = (at.top + at.height / 2) - centre.y;
            const distance = dx * dx + dy * dy;
            if (distance < shortest - TIE) {
                shortest = distance;
                best = anchor;
            } else if (Math.abs(distance - shortest) <= TIE && anchor === held) {
                // An exact tie keeps the candidate the drag already had.
                // Without this the earlier anchor in the list always wins, so a
                // drag held exactly between two of them flickers under the
                // finger at 60 frames a second.
                best = anchor;
            }
        });
        return best;
    }

    // -- a message's words -------------------------------------------------- //

    // Drawn by forge_assistant_markdown.js (`NS.renderMarkdown`): Markdown,
    // math and quotes, by the same reading LLM Studio's transcript is given.
    // That file loads after this one, so it is reached when a message is
    // drawn, not before. Where it did not load, the words are text: escaped,
    // their line breaks kept, and nothing made of them.
    function drawWords(text) {
        if (typeof NS.renderMarkdown === "function") return NS.renderMarkdown(text);
        return "<p>" + String(text === undefined || text === null ? "" : text)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;").replace(/'/g, "&#39;").replace(/\n/g, "<br>") + "</p>";
    }

    // -- the shell --------------------------------------------------------- //

    /** A node, named well enough to find it in the inspector: its tag, its
     *  id and its first two classes, `div#txt2img_settings.column`. What lies
     *  over the launcher, and what the quiet-page watch saw change, are named
     *  this way. */
    function describe(node) {
        if (!node || node.nodeType !== 1) return String((node && node.nodeName) || "?");
        const names = node.classList && node.classList.length
            ? "." + Array.from(node.classList).slice(0, 2).join(".") : "";
        return String(node.nodeName).toLowerCase() + (node.id ? "#" + node.id : "") + names;
    }

    function element(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    /** A button that is a glyph. Its word is its `aria-label` and its
     *  tooltip and never its text, so a screen reader and a hover both get
     *  the word and the row gets the room. */
    function iconButton(className, glyph, label) {
        const node = element("button", className, glyph);
        node.type = "button";
        node.setAttribute("aria-label", label);
        node.title = label;
        return node;
    }

    function Shell(store, host, focus) {
        this.store = store;
        this.host = host;
        this.focus = focus;
        this.state = {
            // Where the launcher rests, and where the open panel does: two
            // places, each kept by itself -- one of the six with Free Float
            // off (`anchorOverride`, `panelAnchor`), a free place with it on
            // (`floatAt`, `panelAt`). Opening shows the panel at its own,
            // closing the launcher at its own, and a drag moves only the one
            // it holds (`placeNames`, docs/22 §3.44).
            anchorOverride: null,
            panelAnchor: null,
            // Free Float, the panel's (and, through setFreeFloat, both). The
            // launcher has a switch of its own since 2026-11-06 ("the flyout
            // button and fly out menu to have independent settings for free
            // float"): `launcherFloat`, read through `floats(node)`.
            freeFloat: false,
            launcherFloat: false,
            floatAt: null,
            panelAt: null,
            panelWidth: null,
            // The conversation's height, dragged by the corner; null is the
            // stylesheet's (`applyConversationHeight`).
            conversationHeight: null,
            // What a drag to an edge cut a floating panel to -- its width and
            // its height -- kept where it was let go, so it does not spring
            // back to its own size and off the window; null when nothing was
            // cut (`fitDrag`, `endDrag`).
            fitWidth: null,
            fitHeight: null,
            panelOpen: false,
            conversationExpanded: true,
            // The third state: Txt2Img's settings column in the panel. Kept
            // while another workspace is on screen, where the panel shows what
            // `conversationExpanded` says, and taken up again on return; the
            // column stays out of the page all the while (`syncDock`).
            settingsDocked: false,
            // The same for Img2Img's column, on its own (`DOCK_STATE`).
            img2imgDocked: false,
            // The same third state on the WanGP tab: WanGP's prompt in a box
            // (`applyPrompt`). Its own, so a view chosen on one tab never
            // changes another's.
            wangpPrompt: false,
            focusEnabled: false,
            focusWorkspaceId: null,
            showAnyway: false,
            autoAttach: false,
            sendToGenerate: false,
            // The workspace's own tab bar above the workspace in focus mode;
            // off, it is hidden until a tap brings it for a moment.
            focusBar: true,
            // A tap outside the open panel puts it away, the launcher at its
            // own place; the ⋯ menu's Tap Outside to Close turns it off.
            tapToClose: true,
            // What super focus put away to show the studio, to be put back
            // when it ends (`endStudio`): saved with the layout, so a reload
            // in super focus -- which starts outside focus, like every reload
            // -- starts from what was there before it.
            studioReturn: null,
        };
        this.settings = {
            enabled: true,
            appearance: "text",
            label: "Forge Assistant",
            icon: "chat",
            defaultAnchor: DEFAULT_ANCHOR,
            bubbleWidth: 75,
            textSize: 0,
            density: "comfortable",
            avatars: true,
        };
        this.nodes = {};
        this.drag = null;
        this.disposers = [];
        this.frame = 0;
        this.following = true;
        this.lastRendered = "";
        this.shownEpoch = "";
        this.settled = false;
        this.settling = false;
        this._restore();
        this._restoreFloat();
        this._restoreAutoAttach();
        this._restoreSendToGenerate();
        this._restoreFocusBar();
        this._restoreTapToClose();
        this._restoreTranspose();
        this.peekTimer = 0;
        // Super focus, while it is on: the workspace it is on; and whether it
        // is kept for the WanGP tab while focus lasts. See "Super Focused".
        this.studio = null;
        this.studioKept = false;
        // LLM Studio's tab, followed: the press gathered for this moment, and
        // whether this page has given the tab its conversation's thread yet
        // (`studioShown`).
        this._studioFollow = null;
        this._studioFollowed = false;
        this.applyFocusBar();
        // Which picture Auto Attach last sent, per conversation, and which one
        // its chip's ✕ left out. See `autoAttachable` and `renderAutoChip`.
        this.autoSent = new Map();
        this.autoSkipped = new Map();
        this.autoPicture = null;
    }

    /** The state's names for where `node` rests: the open panel's own or
     *  the launcher's own. Without a node, the one on screen. */
    Shell.prototype.placeNames = function (node) {
        const panel = node ? node === this.nodes.panel : !!this.state.panelOpen;
        return panel ? {anchor: "panelAnchor", at: "panelAt"}
            : {anchor: "anchorOverride", at: "floatAt"};
    };

    /** The resting place of `node` (above), of the six. */
    Shell.prototype.anchor = function (node) {
        return this.state[this.placeNames(node).anchor]
            || this.settings.defaultAnchor || DEFAULT_ANCHOR;
    };

    /** The free place of `node`, or null while it has none. */
    Shell.prototype.floatOf = function (node) {
        return this.state[this.placeNames(node).at] || null;
    };

    Shell.prototype._storageKey = function () {
        return "ui:v5";
    };

    Shell.prototype._restore = function () {
        let raw = null;
        try {
            raw = window.sessionStorage.getItem(
                "forge-assistant:" + (NS.basePath() || "/") + ":" + this._storageKey());
        } catch (error) {
            raw = null;
        }
        if (!raw) return;
        try {
            const found = JSON.parse(raw);
            if (!found || found.schemaVersion !== 5) return;
            if (ANCHORS.indexOf(found.anchorOverride) >= 0) {
                this.state.anchorOverride = found.anchorOverride;
            }
            // The panel's own; a layout saved while the two shared one place
            // gives the panel that place, so nothing moves on the update.
            const panelAnchor = ANCHORS.indexOf(found.panelAnchor) >= 0 ? found.panelAnchor
                : (found.panelAnchor === undefined ? found.anchorOverride : null);
            if (ANCHORS.indexOf(panelAnchor) >= 0) this.state.panelAnchor = panelAnchor;
            if (typeof found.panelWidth === "number") {
                this.state.panelWidth = Math.min(MAX_WIDTH,
                                                 Math.max(MIN_WIDTH, found.panelWidth));
            }
            if (typeof found.conversationHeight === "number" && isFinite(found.conversationHeight)
                && found.conversationHeight >= 1) {
                this.state.conversationHeight = Math.round(found.conversationHeight);
            }
            ["fitWidth", "fitHeight"].forEach((name) => {
                const value = found[name];
                if (typeof value === "number" && isFinite(value) && value >= 1) {
                    this.state[name] = Math.round(value);
                }
            });
            ["panelOpen", "conversationExpanded", "settingsDocked", "img2imgDocked",
             "wangpPrompt"].forEach((name) => {
                if (typeof found[name] === "boolean") this.state[name] = found[name];
            });
            // Saved in super focus: what it put away comes back, because the
            // reload has ended super focus as it ends focus.
            const back = found.studioReturn;
            if (back && typeof back === "object" && typeof back.panelOpen === "boolean") {
                this.state.panelOpen = back.panelOpen;
            }
            // Focus is deliberately not restored here. A reload starts outside
            // focus and the saved workspace is only honoured once an eligible
            // root has been verified -- see `resumeFocus`.
            this.state.focusWorkspaceId = typeof found.focusWorkspaceId === "string"
                ? found.focusWorkspaceId : null;
        } catch (error) {
            // Malformed session state is ignored, never repaired: a half-read
            // layout is worse than the default one.
        }
    };

    // Free float is remembered across sessions, and the rest of the layout is
    // not, on purpose.
    //
    // A panel left open, a width dragged wider and a corner chosen are this
    // tab's business, which is what `sessionStorage` is for. Whether the panel
    // snaps to corners *at all* is a preference about how the thing works: it
    // is answered once and it should stay answered, so it lives in
    // `localStorage` under a key of its own. Keeping it out of the session
    // payload also means it survives that payload being rejected by a schema
    // bump.
    Shell.prototype._floatKey = function () {
        return "forge-assistant-float:" + (NS.basePath() || "/");
    };

    Shell.prototype._restoreFloat = function () {
        let raw = null;
        try {
            raw = window.localStorage.getItem(this._floatKey());
        } catch (error) {
            raw = null;
        }
        if (!raw) return;
        try {
            const found = JSON.parse(raw);
            if (!found) return;
            if (typeof found.freeFloat === "boolean") {
                this.state.freeFloat = found.freeFloat;
            }
            // The launcher's own switch, or -- remembered while the one Free
            // Float moved both -- that one, so nothing moves on the update.
            if (typeof found.launcherFloat === "boolean") {
                this.state.launcherFloat = found.launcherFloat;
            } else if (typeof found.freeFloat === "boolean") {
                this.state.launcherFloat = found.freeFloat;
            }
            const fraction = (at) => (at && typeof at.x === "number" && typeof at.y === "number"
                ? {x: clamp01(at.x), y: clamp01(at.y)} : null);
            const at = fraction(found.floatAt);
            if (at) this.state.floatAt = at;
            // The panel's own, or -- remembered while the two shared one --
            // the launcher's, which was the panel's too.
            const panelAt = found.panelAt === undefined ? fraction(found.floatAt)
                : fraction(found.panelAt);
            if (panelAt) this.state.panelAt = panelAt;
        } catch (error) {
            // A half-read preference is the default one.
        }
    };

    Shell.prototype._saveFloat = function () {
        try {
            window.localStorage.setItem(this._floatKey(), JSON.stringify(
                {freeFloat: this.state.freeFloat, launcherFloat: this.launcherFloats(),
                 floatAt: this.state.floatAt, panelAt: this.state.panelAt}));
        } catch (error) { /* memory only; the panel still works */ }
    };

    // Auto Attach is a preference about how the composer works, answered once
    // -- remembered across sessions like Free Float, under a key of its own.
    Shell.prototype._autoAttachKey = function () {
        return "forge-assistant-auto-attach:" + (NS.basePath() || "/");
    };

    Shell.prototype._restoreAutoAttach = function () {
        try {
            this.state.autoAttach = window.localStorage.getItem(this._autoAttachKey()) === "on";
        } catch (error) {
            this.state.autoAttach = false;
        }
    };

    Shell.prototype._saveAutoAttach = function () {
        try {
            window.localStorage.setItem(this._autoAttachKey(),
                                        this.state.autoAttach ? "on" : "off");
        } catch (error) { /* memory only; the mode still works */ }
    };

    // Send to Generate, the same way: a preference about what one button does,
    // remembered in this browser under a key of its own.
    Shell.prototype._sendToGenerateKey = function () {
        return "forge-assistant-send-to-generate:" + (NS.basePath() || "/");
    };

    Shell.prototype._restoreSendToGenerate = function () {
        try {
            this.state.sendToGenerate =
                window.localStorage.getItem(this._sendToGenerateKey()) === "on";
        } catch (error) {
            this.state.sendToGenerate = false;
        }
    };

    Shell.prototype._saveSendToGenerate = function () {
        try {
            window.localStorage.setItem(this._sendToGenerateKey(),
                                        this.state.sendToGenerate ? "on" : "off");
        } catch (error) { /* memory only; the switch still works */ }
    };

    // The tab bar in focus mode, the same way: a preference about how focus
    // looks, remembered in this browser under a key of its own, on until
    // turned off.
    Shell.prototype._focusBarKey = function () {
        return "forge-assistant-focus-bar:" + (NS.basePath() || "/");
    };

    Shell.prototype._restoreFocusBar = function () {
        try {
            this.state.focusBar = window.localStorage.getItem(this._focusBarKey()) !== "off";
        } catch (error) {
            this.state.focusBar = true;
        }
    };

    Shell.prototype._saveFocusBar = function () {
        try {
            window.localStorage.setItem(this._focusBarKey(), this.state.focusBar ? "on" : "off");
        } catch (error) { /* memory only; the switch still works */ }
    };

    // Tap Outside to Close, the same way: on until turned off.
    Shell.prototype._tapToCloseKey = function () {
        return "forge-assistant-tap-close:" + (NS.basePath() || "/");
    };

    Shell.prototype._restoreTapToClose = function () {
        try {
            this.state.tapToClose = window.localStorage.getItem(this._tapToCloseKey()) !== "off";
        } catch (error) {
            this.state.tapToClose = true;
        }
    };

    Shell.prototype._saveTapToClose = function () {
        try {
            window.localStorage.setItem(this._tapToCloseKey(), this.state.tapToClose ? "on" : "off");
        } catch (error) { /* memory only; the switch still works */ }
    };

    // Transpose View, the same way: both sides in one record, along the top
    // until chosen otherwise.
    function railSide(value) {
        return RAIL_SIDES.indexOf(value) === -1 ? "" : value;
    }

    Shell.prototype._transposeKey = function () {
        return "forge-assistant-transpose:" + (NS.basePath() || "/");
    };

    Shell.prototype._restoreTranspose = function () {
        let found = null;
        try {
            found = JSON.parse(window.localStorage.getItem(this._transposeKey()) || "null");
        } catch (error) {
            found = null;
        }
        this.state.tabRail = railSide(found && found.tabs);
        this.state.panelRail = railSide(found && found.panel);
    };

    Shell.prototype._saveTranspose = function () {
        try {
            window.localStorage.setItem(this._transposeKey(), JSON.stringify({
                tabs: this.state.tabRail || "top", panel: this.state.panelRail || "top"}));
        } catch (error) { /* memory only; the choice still works */ }
    };

    Shell.prototype._save = function () {
        const payload = {
            schemaVersion: 5,
            anchorOverride: this.state.anchorOverride,
            panelAnchor: this.state.panelAnchor,
            panelWidth: this.state.panelWidth,
            conversationHeight: this.state.conversationHeight,
            fitWidth: this.state.fitWidth,
            fitHeight: this.state.fitHeight,
            panelOpen: this.state.panelOpen,
            conversationExpanded: this.state.conversationExpanded,
            settingsDocked: this.state.settingsDocked,
            img2imgDocked: this.state.img2imgDocked,
            wangpPrompt: this.state.wangpPrompt,
            focusEnabled: this.state.focusEnabled,
            focusWorkspaceId: this.state.focusWorkspaceId,
            studioReturn: this.state.studioReturn,
        };
        try {
            window.sessionStorage.setItem(
                "forge-assistant:" + (NS.basePath() || "/") + ":" + this._storageKey(),
                JSON.stringify(payload));
        } catch (error) { /* memory only; the panel still works */ }
    };

    Shell.prototype.mount = function () {
        if (document.getElementById(ROOT_ID)) return false;
        const root = element("div", "forge-assistant-root");
        root.id = ROOT_ID;
        root.setAttribute("data-anchor", this.anchor());
        document.body.appendChild(root);
        this.nodes.root = root;

        this.buildLauncher();
        this.buildPanel();
        this.wire();
        // One statement decides which of the two is on screen, here and in
        // open() and close(), so there is no third place for them to disagree
        // and end up both drawn at once.
        this.showOpen(this.state.panelOpen);
        this.render(this.store.snapshot());
        return true;
    };

    Shell.prototype.buildLauncher = function () {
        const launcher = element("button", "forge-assistant-launcher");
        launcher.type = "button";
        launcher.id = "forge-assistant-launcher";
        launcher.setAttribute("aria-expanded", "false");
        launcher.setAttribute("aria-controls", "forge-assistant-panel");
        this.nodes.launcher = launcher;
        this.nodes.launcherLabel = element("span", "forge-assistant-launcher-label",
                                           this.settings.label);
        this.nodes.launcherIcon = element("span", "forge-assistant-launcher-icon");
        this.nodes.launcherIcon.setAttribute("aria-hidden", "true");
        this.nodes.launcherIcon.textContent = "●";
        this.nodes.unread = element("span", "forge-assistant-unread");
        this.nodes.unread.hidden = true;
        launcher.appendChild(this.nodes.launcherIcon);
        launcher.appendChild(this.nodes.launcherLabel);
        launcher.appendChild(this.nodes.unread);
        this.nodes.root.appendChild(launcher);
        this.applyAppearance();
        this.applyLook();
    };

    /** The launcher's customized look, over what Settings says about it.
     *
     * `look` is a draft while the customize dialog is open, and the saved one
     * otherwise. Without the look module this does nothing and the launcher
     * is exactly what Settings makes it. A new look can change the launcher's
     * size, so it is placed again.
     */
    Shell.prototype.applyLook = function (look) {
        if (!NS.look || !this.nodes.launcher) return null;
        const found = NS.look.apply(this.nodes.launcher, look || NS.look.load(),
                                    {label: this.settings.label,
                                     appearance: this.settings.appearance},
                                    {label: this.nodes.launcherLabel,
                                     icon: this.nodes.launcherIcon});
        if (found) {
            // The accessible name follows the title that is actually drawn.
            this.nodes.launcher.setAttribute("aria-label", found.label);
            this.nodes.launcher.title = found.label;
        }
        this.place();
        return found;
    };

    Shell.prototype.applyAppearance = function () {
        const mode = this.settings.appearance;
        this.nodes.launcherIcon.hidden = mode === "text";
        this.nodes.launcherLabel.hidden = mode === "icon";
        // An accessible name even when the label is not drawn -- an icon-only
        // control with no name is a control a screen reader calls "button".
        this.nodes.launcher.setAttribute("aria-label", this.settings.label);
        this.nodes.launcher.title = this.settings.label;
        this.nodes.launcherLabel.textContent = this.settings.label;
    };

    Shell.prototype.buildPanel = function () {
        const panel = element("section", "forge-assistant-panel");
        panel.id = "forge-assistant-panel";
        panel.hidden = true;
        panel.setAttribute("aria-label", this.settings.label);
        this.nodes.panel = panel;

        // One row, and everything is in it: three glyphs, the space you drag
        // by, and the ✕.
        //
        // It was two: a title row carrying the panel's name and the ✕, and a
        // nav row under it carrying Workspace, Focus and ⋯. The name was the
        // one thing on the screen nobody needed telling -- it is the only
        // floating panel on the page -- and two rows of chrome above a
        // collapsed conversation was most of the panel. The panel keeps its
        // name where a name is actually used: `aria-label`, set above, which
        // is what a screen reader announces when focus enters it.
        //
        // Then the words went too, for the same reason at a smaller scale:
        // "Workspace" and "Focus" and a row tall enough for a finger left a
        // header wider than the conversation under it needed. Workspace is a
        // glyph; Chat is a glyph, and it does what the accordion heading
        // under the header did -- shows the conversation or puts it away;
        // Focus is gone from the row altogether, because three presses on
        // the row's own space do what it did (`tapHeader`), the way three on
        // the launcher always have.
        //
        // The space between the menus and the ✕ is the drag handle. It has to
        // be explicit: `startDrag` ignores a press that lands on a control,
        // so with the row full of controls there would otherwise be nothing
        // left to take hold of. It is also where the presses are counted.
        const header = element("header", "forge-assistant-header");
        const picker = iconButton("forge-assistant-nav-button forge-assistant-picker",
                                  WORKSPACE_GLYPH, "Workspace");
        picker.setAttribute("aria-haspopup", "menu");
        picker.setAttribute("aria-expanded", "false");
        // Chat owns the ENTIRE conversation body, as the accordion heading
        // did: collapsed, all of it leaves the layout and the accessibility
        // tree -- a body that is only visually hidden is a body a screen
        // reader still reads out. `aria-expanded` and `aria-controls` say so.
        const chat = iconButton("forge-assistant-nav-button forge-assistant-chat",
                                CHAT_GLYPH, "Chat");
        chat.setAttribute("aria-expanded", String(this.state.conversationExpanded));
        chat.setAttribute("aria-controls", "forge-assistant-conversation");
        // The third state, on Txt2Img and Img2Img (`applySettingsButton`):
        // the tab's settings column, prompts and all, scrolling in the panel
        // and gone from the page, so the gallery has the whole width. A
        // switch, so a screen reader says whether it is on.
        const settings = iconButton("forge-assistant-nav-button forge-assistant-settings",
                                    SETTINGS_GLYPH, SETTINGS_LABEL);
        settings.setAttribute("aria-pressed", "false");
        settings.hidden = true;
        const utilities = iconButton("forge-assistant-nav-button forge-assistant-utilities",
                                     "⋯", "More actions");
        utilities.setAttribute("aria-haspopup", "menu");
        utilities.setAttribute("aria-expanded", "false");
        // On the WanGP tab, with WanGP there to press it, and on Txt2Img and
        // Img2Img, where it is the tab's Generate (`applyGenerate`).
        const generate = iconButton("forge-assistant-nav-button forge-assistant-generate",
                                    GENERATE_GLYPH, GENERATE_LABEL);
        generate.hidden = true;
        const grip = element("div", "forge-assistant-grip");
        grip.setAttribute("aria-hidden", "true");
        // The grip's space carries what is free (`readMemory`). Text and not a
        // control: a press on it is still a press on the grip, so it drags,
        // and two or three presses still go back or toggle focus.
        const reading = element("span", "forge-assistant-memory");
        grip.appendChild(reading);
        const minimize = iconButton("forge-assistant-icon-button", "✕",
                                    "Minimize the assistant");
        minimize.title = "Minimize";
        header.appendChild(picker);
        header.appendChild(chat);
        header.appendChild(settings);
        header.appendChild(utilities);
        header.appendChild(generate);
        header.appendChild(grip);
        header.appendChild(minimize);
        panel.appendChild(header);
        Object.assign(this.nodes, {header, minimize, picker, chat, settings, utilities,
                                   generate, grip, reading});

        // The menus' box, in the panel's column between the header and the
        // conversation: a menu takes the conversation's place while it is
        // up, and the conversation comes back when it closes. See `applyMenu`.
        const menu = element("div", "forge-assistant-menu");
        menu.hidden = true;
        menu.setAttribute("role", "menu");
        panel.appendChild(menu);
        this.nodes.menu = menu;

        // The workspaces, as a row, for when the conversation is collapsed.
        //
        // Collapsed, this panel was a header and a closed accordion: four
        // controls, none of which did anything without opening something else
        // first. The one thing it is well placed to be in that state is a tab
        // bar -- so that is what it is. Every workspace side by side, one
        // press each, and the panel puts itself away afterwards because a
        // switch is the whole of what somebody opened it for.
        //
        // Hidden rather than absent when the conversation is open: the panel
        // has the workspace menu in its header there, and two ways to change
        // workspace on one screen is one too many.
        const workspaces = element("div", "forge-assistant-workspaces");
        workspaces.setAttribute("role", "group");
        workspaces.setAttribute("aria-label", "Workspaces");
        panel.appendChild(workspaces);
        this.nodes.workspaces = workspaces;

        // Where the docked settings column is drawn: an empty, see-through
        // box the column is laid over (`syncDock`). Empty on purpose -- the
        // column stays in Forge's page, where Forge's scripts find it.
        const dock = element("div", "forge-assistant-dock");
        dock.setAttribute("aria-hidden", "true");
        dock.hidden = true;
        panel.appendChild(dock);
        this.nodes.dock = dock;

        // The third state on the WanGP tab: WanGP's prompt, in a box of the
        // panel's own. WanGP's form is a page in a frame, so it cannot be drawn
        // under the panel as Txt2Img's column is; the box reads WanGP's prompt
        // and writes what is typed back into it (`applyPrompt`, `writePrompt`),
        // and ▶ then generates with it. A line under it says why the box is
        // shut when it is.
        const wangp = element("div", "forge-assistant-wangp");
        wangp.hidden = true;
        const prompt = element("textarea", "forge-assistant-wangp-prompt");
        prompt.rows = PROMPT_ROWS;
        this._restorePromptHeight(prompt);
        prompt.setAttribute("aria-label", PROMPT_LABEL);
        prompt.placeholder = "WanGP's prompt\u2026";
        const promptNote = element("p", "forge-assistant-wangp-note");
        promptNote.setAttribute("role", "status");
        promptNote.setAttribute("aria-live", "polite");
        promptNote.hidden = true;
        wangp.appendChild(prompt);
        wangp.appendChild(promptNote);
        panel.appendChild(wangp);
        Object.assign(this.nodes, {wangp, prompt, promptNote});

        // The conversation body, the whole of what Chat shows and hides.
        //
        // It used to open with a line saying which conversation this is --
        // "Prompt Bot · New chat" -- that was also the button for the thread
        // list. Asked to go: on a phone it was a row of the panel spent on
        // words already known. Which character the panel is talking to is
        // said in the ⋯ menu instead, at the head of its Chat group, and the
        // thread list is that group's Threads entry.
        const body = element("div", "forge-assistant-conversation");
        body.id = "forge-assistant-conversation";
        panel.appendChild(body);
        this.nodes.body = body;

        const suppressed = element("p", "forge-assistant-suppressed");
        suppressed.hidden = true;
        body.appendChild(suppressed);
        this.nodes.suppressed = suppressed;

        const transcript = element("div", "forge-assistant-transcript");
        transcript.setAttribute("role", "log");
        transcript.setAttribute("aria-live", "off");
        body.appendChild(transcript);
        this.nodes.transcript = transcript;

        const jump = element("button", "forge-assistant-jump", "New response");
        jump.type = "button";
        jump.hidden = true;
        body.appendChild(jump);
        this.nodes.jump = jump;

        // The status line, and at its right end how full the thread's context
        // is (the server's mc_llm_window): quiet numbers, "4,401 / 8,192"
        // (2026-11-09: "make it something subtle, like where the status
        // message is"). A press opens the ⋯ menu's Context submenu.
        const statusline = element("div", "forge-assistant-statusline");
        const status = element("p", "forge-assistant-status");
        status.setAttribute("role", "status");
        status.setAttribute("aria-live", "polite");
        statusline.appendChild(status);
        // Send again, beside the line that says a reply failed and why, or that
        // your last message has no reply (2026-12-08: "I submitted a prompt and
        // nothing happened"). Shown while the thread ends with a message of
        // yours that nothing is answering; it sends that message again.
        const retry = element("button", "forge-assistant-retry", "Send again");
        retry.type = "button";
        retry.hidden = true;
        retry.title = "Send your last message again";
        retry.addEventListener("click", () => this.sendAgain());
        statusline.appendChild(retry);
        const context = element("button", "forge-assistant-context");
        context.type = "button";
        context.hidden = true;
        context.addEventListener("click", () => this.openContext());
        statusline.appendChild(context);
        body.appendChild(statusline);
        this.nodes.status = status;
        this.nodes.retry = retry;
        this.nodes.context = context;

        const composer = element("div", "forge-assistant-composer");
        // The box is the draft's, and only ever the draft's. Editing a message
        // happens in a dialog of this extension's own, over the panel -- see
        // `startEdit` -- so nothing here changes shape around an edit.
        const chip = element("div", "forge-assistant-chip");
        chip.hidden = true;
        // What else the next message carries: the thread's earlier pictures,
        // in a few quiet words in the toolbar (`renderSeen`); and over the
        // draft, what Auto Attach takes on Send (`renderAutoChip`). The words
        // sit in a line that takes the toolbar's free room, so they can give
        // way to the count alone where the room is short (style.css).
        const seen = element("button", "forge-assistant-seen");
        seen.type = "button";
        seen.hidden = true;
        const seenLine = element("span", "forge-assistant-seen-line");
        seenLine.appendChild(seen);
        const autoChip = element("div", "forge-assistant-chip forge-assistant-auto-chip");
        autoChip.hidden = true;
        const input = element("textarea", "forge-assistant-input");
        input.rows = 1;
        input.setAttribute("aria-label", "Message");
        input.placeholder = "Message…";
        const toolbar = element("div", "forge-assistant-toolbar");
        const attach = element("button", "forge-assistant-icon-button forge-assistant-attach",
                               "\u{1F4CE}");
        attach.type = "button";
        attach.setAttribute("aria-label", "Attach an image");
        const dictate = element("button", "forge-assistant-icon-button", "\u{1F3A4}");
        dictate.type = "button";
        dictate.setAttribute("aria-label", "Dictate a message");
        // Drawn from the setting by `renderReadAloud`, never assumed: see
        // there for why the two states look nothing alike.
        const readAloud = element("button",
                                  "forge-assistant-icon-button forge-assistant-read-aloud");
        readAloud.type = "button";
        readAloud.setAttribute("role", "switch");
        readAloud.setAttribute("aria-label", "Read replies aloud");
        // The thread's emotion, while it has one: its word and a dot, a tap
        // from the Emotion submenu. Not drawn while it is Off, so it takes
        // nothing from the row then (`renderEmotion`).
        const emotion = element("button", "forge-assistant-emotion-pill");
        emotion.type = "button";
        emotion.hidden = true;
        const emotionWordNode = element("span", "forge-assistant-emotion-word");
        emotion.appendChild(element("span", "forge-assistant-emotion-dot"));
        emotion.appendChild(emotionWordNode);
        // Start with: the words the next reply begins with. Always on the row
        // and lit while a start is kept (`renderStart`); a tap opens its box.
        const start = element("button", "forge-assistant-icon-button forge-assistant-start");
        start.type = "button";
        start.innerHTML = START_GLYPH;
        start.setAttribute("aria-pressed", "false");
        start.setAttribute("aria-label", "Start the next reply with…");
        start.title = "Start the next reply with…";
        // Aa: the conversation's two text sizes, Messages and Typing, drawn in
        // the conversation between its messages and the send box, so both
        // follow the sliders as they move (`toggleTextSizes`) -- LLM Studio's
        // Aa, at the user's word of 2026-12-07: "ability to resize
        // conversation and input field". In this row and not the header,
        // which has no button's room to spare at the panel's narrowest. ⋯ →
        // Text size draws the same sliders in the menu, which has the
        // conversation's place while it is up.
        const textSize = iconButton("forge-assistant-icon-button forge-assistant-text-size",
                                    "Aa", "Text size");
        textSize.setAttribute("aria-expanded", "false");
        textSize.setAttribute("aria-controls", TEXT_SIZE_BOX);
        const send = iconButton("forge-assistant-send", SEND_GLYPH, "Send");
        const stop = iconButton("forge-assistant-stop", STOP_GLYPH, "Stop the reply");
        stop.hidden = true;
        const filePicker = element("input");
        filePicker.type = "file";
        // Pictures, and a video to cut a clip from (`stageVideo`); several
        // pictures at once go with one message (`pickFiles`).
        filePicker.accept = "image/png,image/jpeg,image/webp,video/*";
        filePicker.multiple = true;
        filePicker.hidden = true;
        toolbar.appendChild(attach);
        toolbar.appendChild(dictate);
        toolbar.appendChild(readAloud);
        toolbar.appendChild(emotion);
        toolbar.appendChild(start);
        toolbar.appendChild(textSize);
        toolbar.appendChild(seenLine);
        toolbar.appendChild(send);
        toolbar.appendChild(stop);
        composer.appendChild(autoChip);
        composer.appendChild(chip);
        composer.appendChild(input);
        composer.appendChild(toolbar);
        composer.appendChild(filePicker);
        body.appendChild(composer);
        emotion.addEventListener("click", () => this.openEmotion());
        start.addEventListener("click", () => this.openStart());
        seen.addEventListener("click", () => this.openPictures());
        Object.assign(this.nodes, {composer, chip, seen, autoChip, input, toolbar, attach,
                                   dictate,
                                   readAloud, emotion, emotionWord: emotionWordNode, start,
                                   textSize, send, stop, filePicker});

        const handle = element("div", "forge-assistant-resize");
        handle.setAttribute("role", "separator");
        handle.setAttribute("tabindex", "0");
        handle.setAttribute("aria-label", "Resize the assistant");
        handle.setAttribute("aria-orientation", "vertical");
        panel.appendChild(handle);
        this.nodes.resize = handle;

        // The window's corner. Asked for: "I would like for the conversation
        // view to be within a resizable flyout window so that I can resize
        // it." The edge only ever made the panel wider; the corner is drawn,
        // at whichever corner is away from where the panel is held
        // (`cornerSides`, `data-corner`), and a drag of it makes the panel as
        // wide and its conversation as tall as the hand says -- the docked
        // settings column's view with it, which is the conversation's height.
        // A double press puts the panel's own size back (`resetSize`).
        const corner = element("div", "forge-assistant-corner");
        corner.setAttribute("role", "separator");
        corner.setAttribute("tabindex", "0");
        corner.setAttribute("aria-label", "Resize the conversation");
        corner.title = "Resize (double-click for the panel's own size)";
        panel.appendChild(corner);
        this.nodes.corner = corner;

        this.nodes.root.appendChild(panel);
        this.menuHandle = {close: () => this.closeMenu()};
        this.disposers.push(this.host.registerMenu(this.menuHandle));
        this.applyConversationHeight();
        this.applyMinimize();
        this.applyTranspose();
        this.applyChat();
        this.applyTextSizes();
    };

    /** Everything that follows from whether the conversation is showing --
     *  or the settings column, which takes the conversation's place. */
    Shell.prototype.applyChat = function () {
        const docked = this.dockShown();
        this.dockedNow = docked;
        // WanGP's prompt takes the conversation's place the same way, on its
        // own tab; `third` is either.
        const prompted = this.promptShown();
        const shownBefore = !!this.promptedNow;
        this.promptedNow = prompted;
        const third = docked || prompted;
        const open = this.state.conversationExpanded && !third;
        this.nodes.chat.setAttribute("aria-expanded", String(open));
        this.applySettingsButton();
        // The header's Workspace menu and the row are the same list. Collapsed
        // the row is right there under it, so the menu is a press that buys
        // nothing; it goes, and like the body it leaves the tab order rather
        // than merely stopping being painted. If it is open at the moment it
        // is hidden, it closes -- a menu whose button is gone cannot be
        // dismissed by pressing that button again. Docked, there is no row,
        // so the menu stays.
        this.nodes.picker.hidden = !open && !third;
        if (!open && !third && this.nodes.menu.dataset.owner === "workspaces") {
            this.closeMenu();
        }
        // A menu that is up has the conversation's place (see `applyMenu`):
        // neither the body nor the row nor the docked column shows under it.
        const menuUp = !this.nodes.menu.hidden;
        // `hidden`, not a class: the body has to leave the accessibility tree,
        // not merely stop being painted.
        this.nodes.body.hidden = !open || menuUp;
        // The Aa sliders are the conversation's, and go with it.
        if (!open || menuUp) this.closeTextSizes(false);
        this.nodes.panel.classList.toggle("forge-assistant-collapsed", !open && !third);
        this.nodes.panel.classList.toggle("forge-assistant-docked", docked);
        this.nodes.panel.classList.toggle("forge-assistant-prompting", prompted);
        if (this.nodes.dock) this.nodes.dock.hidden = !docked || menuUp;
        if (this.nodes.wangp) this.nodes.wangp.hidden = !prompted || menuUp;
        this.nodes.workspaces.hidden = open || third || menuUp;
        if (!open && !third && !menuUp) this.renderWorkspaces();
        // Shown now, or again: what WanGP's page holds is read afresh. Put
        // away: whatever was typed goes to WanGP first.
        if (prompted && !shownBefore) this.applyPrompt(true);
        if (!prompted && shownBefore) this.writePrompt();
        // The panel is sized to its content while collapsed, so the row
        // appearing or going changes how wide it is and therefore where its
        // anchor puts it.
        this.place();
    };

    /** The workspace on screen, as the shell last heard it or as the host says. */
    Shell.prototype.currentWorkspace = function () {
        return this.activeWorkspace
            || (this.host && typeof this.host.getActiveWorkspace === "function"
                ? this.host.getActiveWorkspace() : "");
    };

    /** Is `workspace`'s settings column docked, as the panel's state says? */
    Shell.prototype.dockedOn = function (workspace) {
        const key = DOCK_STATE[workspace];
        return !!(key && this.state[key]);
    };

    /** Dock `workspace`'s settings column, or not. */
    Shell.prototype.setDocked = function (workspace, on) {
        const key = DOCK_STATE[workspace];
        if (key) this.state[key] = !!on;
    };

    /** Is the panel's view the docked settings column? The state of the
     *  workspace on screen, where it has the column. Whether the panel is
     *  open is not part of it: a closed panel keeps its view, and `syncDock`
     *  keeps the column out of sight while it is closed. */
    Shell.prototype.dockShown = function () {
        const dock = NS.dock;
        const workspace = this.currentWorkspace();
        return !!(this.dockedOn(workspace) && dock && dock.available(workspace));
    };

    /** Is the panel's view WanGP's prompt? Its state, on the WanGP tab, with
     *  Mini Paint NEO's bundle there to read and write the prompt. */
    Shell.prototype.promptShown = function () {
        return !!(this.state.wangpPrompt && this.currentWorkspace() === WANGP_WORKSPACE
                  && wangpPrompt());
    };

    /** The settings button: on Txt2Img and Img2Img, lit while that tab's
     *  column is docked; on the WanGP tab, lit while the panel shows WanGP's
     *  prompt. */
    Shell.prototype.applySettingsButton = function () {
        const button = this.nodes && this.nodes.settings;
        if (!button) return;
        const dock = NS.dock;
        const workspace = this.currentWorkspace();
        const prompt = workspace === WANGP_WORKSPACE && !!wangpPrompt();
        const available = prompt || !!(dock && dock.available(workspace));
        button.hidden = !available;
        const label = prompt ? PROMPT_LABEL : SETTINGS_LABEL;
        if (button.getAttribute("aria-label") !== label) {
            button.setAttribute("aria-label", label);
            button.title = label;
        }
        const on = prompt ? !!this.state.wangpPrompt : this.dockedOn(workspace);
        button.setAttribute("aria-pressed", String(available && on));
    };

    /** The workspace changed, or the page under it did: the view follows. */
    Shell.prototype.applyDock = function () {
        if (this.dockShown() !== !!this.dockedNow || this.promptShown() !== !!this.promptedNow) {
            this.applyChat();
            return;
        }
        this.applySettingsButton();
        if (this.dockedNow) this.syncDock();
    };

    /** The settings column drawn where the panel's placeholder is, kept out
     *  of sight, or put back in the page. Called after every placement and
     *  every move of the panel: the column is fixed to the window and follows
     *  nothing by itself.
     *
     *  Docked, the column stays out of the page until the panel is switched
     *  to the conversation or the tab bar -- not when the panel is closed,
     *  not when another workspace is showing, not when focus mode ends.
     *  Asked for: "if i exit focus mode with the column enabled inside the
     *  flyout menu, it should remain hidden when focus mode exit. the only
     *  way to get it back is open the fly out and switch to conversation or
     *  tab mode". The first build put it back whenever the panel closed, so a
     *  panel closed in focus mode, for the whole gallery, brought the column
     *  back and focus mode ended with it in the page. It is shown in the
     *  panel while the panel is open on its own workspace with no menu up,
     *  and hidden -- still out of the page, the gallery keeping the row --
     *  otherwise.
     *
     *  Txt2Img's and Img2Img's each, by its own state: a column docked on
     *  one tab stays out of its page while the other tab's is in the panel,
     *  or is in its page, or is docked too. The one on screen goes last, so
     *  it is the one the guard ends up on. */
    Shell.prototype.syncDock = function () {
        const dock = NS.dock;
        if (!dock) return;
        const slot = this.nodes.dock;
        const current = this.currentWorkspace();
        // The placeholder shows only in the docked view with no menu up
        // (`applyChat`, `applyMenu`), so it is the whole of the question.
        const showing = !!slot && this.state.panelOpen && !slot.hidden;
        const order = Object.keys(DOCK_STATE).filter((workspace) => workspace !== current);
        if (DOCK_STATE[current]) order.push(current);
        order.forEach((workspace) => {
            if (!dock.available(workspace)) return;
            if (!slot || !this.dockedOn(workspace)) {
                dock.release(workspace);
                return;
            }
            dock.place(showing && workspace === current ? slot.getBoundingClientRect() : null,
                       workspace);
        });
    };

    /** The docked column carried through a drag of the panel: moved by the
     *  panel's own transform (`Dock.shift`) and placed once more where the
     *  panel is let go (`placeNow` -> `syncDock`). Placed on every move, the
     *  column was laid out each time, and its guard -- which refits every
     *  text box when Gradio restyles one -- took the dock's own writes for
     *  Gradio's: 85 layouts a move on the user's Txt2Img. */
    Shell.prototype.shiftDock = function (dx, dy) {
        const dock = NS.dock;
        // The dock knows which column is in the panel; any docked one may be.
        if (!dock || !Object.keys(DOCK_STATE).some((workspace) => this.dockedOn(workspace))) return;
        if (typeof dock.shift === "function") dock.shift(dx, dy);
        else this.syncDock();
    };

    /** The docked view is as tall as the conversation is at its fullest.
     *
     *  Asked for after the first build, which made the docked panel the
     *  window's height: "maintain the same height restriction as the fly out
     *  menu in conversation mode. It should not go to the top and bottom of
     *  the page ... the entire column's worth of content should be available
     *  still. Just need to scroll it." So the placeholder the column is drawn
     *  over is given the conversation body's height with its transcript at
     *  the most the stylesheet lets it be: the transcript's own max-height,
     *  read from the stylesheet, plus everything else in the body -- the
     *  status line, the composer -- measured as it is. The body is hidden
     *  while docked, so it is shown for the measurement and hidden again in
     *  the same turn; nothing is painted in between. The column scrolls in
     *  what that leaves. */
    Shell.prototype.sizeDock = function () {
        const slot = this.nodes.dock;
        if (!slot || !slot.style) return;
        const body = this.nodes.body;
        const transcript = this.nodes.transcript;
        if (!this.dockedNow || slot.hidden || !body || !transcript) {
            if (slot.style.height) slot.style.height = "";
            return;
        }
        const bodyHidden = body.hidden;
        slot.hidden = true;
        body.hidden = false;
        const chrome = Math.max(0, (body.offsetHeight || 0) - (transcript.offsetHeight || 0));
        let most = NaN;
        try {
            most = parseFloat(window.getComputedStyle(transcript).maxHeight);
        } catch (error) { /* a host without computed styles */ }
        if (!(most > 0)) most = transcript.offsetHeight || 0;
        body.hidden = bodyHidden;
        slot.hidden = false;
        const height = Math.round(chrome + most) + "px";
        if (slot.style.height !== height) slot.style.height = height;
    };

    /** The settings button: docked, or back to the panel's other view. With a
     *  menu up it is the way back to the column, as Chat is to the
     *  conversation. */
    Shell.prototype.toggleDock = function () {
        const menuUp = !!(this.nodes.menu && !this.nodes.menu.hidden);
        if (menuUp) this.closeMenu();
        // On the WanGP tab the same button is WanGP's prompt.
        const workspace = this.currentWorkspace();
        if (workspace === WANGP_WORKSPACE && wangpPrompt()) {
            this.state.wangpPrompt = menuUp ? true : !this.promptedNow;
        } else {
            this.setDocked(workspace, menuUp ? true : !this.dockedNow);
        }
        this.applyChat();
        this._save();
    };

    /** The workspace row: every tab this installation has, one press each.
     *
     * Rebuilt when the set of tabs changes, and otherwise only re-marked.
     * While the navigation observer fired on every attribute change in the
     * application, this rebuilt a dozen buttons on every progress tick of a
     * generation -- DOM churn nobody could see, and a keyboard focus on one of
     * those buttons dropped back to the page each time. Re-marking keeps the
     * same buttons, so focus, hover and a drag in progress survive a switch.
     */
    Shell.prototype.renderWorkspaces = function () {
        const row = this.nodes.workspaces;
        if (!row || row.hidden) return;
        const active = this.host.getActiveWorkspace();
        const found = this.host.pairs ? this.host.pairs() : this.host.listWorkspaces();
        const shape = found.map((workspace) => workspace.id + "\u0000" + workspace.label
            + "\u0000" + (workspace.available ? 1 : 0)).join("\u0001");
        if (found.length && shape === row.dataset.shape
            && row.children.length === found.length) {
            found.forEach((workspace, index) => {
                row.children[index].setAttribute("aria-current",
                                                 String(workspace.id === active));
            });
            return;
        }
        row.dataset.shape = shape;
        row.innerHTML = "";
        if (!found.length) {
            row.appendChild(element("p", "forge-assistant-menu-empty",
                                    "No workspaces on this page."));
            return;
        }
        found.forEach((workspace) => {
            const button = element("button", "forge-assistant-workspace", workspace.label);
            button.type = "button";
            // The highlight follows the host's own selection, not this press,
            // so a switch made anywhere else moves it too.
            button.setAttribute("aria-current", String(workspace.id === active));
            button.disabled = !workspace.available;
            button.addEventListener("click", () => {
                // Away first, so the page is not switching underneath a panel
                // that is about to stop being there. A failed switch is
                // reported in the status line of the panel that comes back.
                this.close();
                this.switchWorkspace(workspace.id);
            });
            row.appendChild(button);
        });
        this.markOverflow();
    };

    /** Which edge of the strip has row behind it.
     *
     * The strip is one line, narrower than its contents, and the stylesheet
     * fades whichever side is cut off -- so a row that continues looks like it
     * continues rather than like it ends there. The scrollbar is hidden
     * because it would cost the panel eight pixels of height to say the same
     * thing less clearly.
     */
    Shell.prototype.markOverflow = function () {
        const row = this.nodes.workspaces;
        if (!row) return;
        const slack = (row.scrollWidth || 0) - (row.clientWidth || 0);
        const at = row.scrollLeft || 0;
        // A pixel of slack is rounding, not room.
        const side = slack <= 1 ? "none"
            : (at <= 1 ? "end"
               : (at >= slack - 1 ? "start" : "both"));
        row.setAttribute("data-overflow", side);
    };

    // -- dragging the workspace strip --------------------------------------- //
    //
    // The strip holds more tabs than the panel is wide, and the panel is kept
    // to its own width on purpose -- a row that grew to the screen was a row
    // that covered the screen. So it scrolls, and on a mouse it scrolls by
    // being dragged: a horizontal scrollbar under a tab row is eight pixels
    // spent on a control nobody aims at, and a trackpad gesture is not
    // something every pointer has.
    //
    // Touch and pen are not driven from here. `touch-action: pan-x` hands
    // those to the browser, which pans natively and then cancels this
    // pointer; running both would fight the native gesture with a frame of
    // lag and lose.

    Shell.prototype.startStrip = function (event) {
        const row = this.nodes.workspaces;
        // Cleared on every press: a gesture that moved and then ended over a
        // gap leaves no click to consume the flag, and a stale one would eat
        // somebody's next real press.
        this.stripMoved = false;
        if (this.strip || !row || row.hidden) return;
        if (event.button !== undefined && event.button !== 0) return;
        if (!event.isPrimary) return;
        if (event.pointerType && event.pointerType !== "mouse") return;
        this.strip = {pointerId: event.pointerId, startX: event.clientX,
                      from: row.scrollLeft || 0, moved: false};
    };

    Shell.prototype.moveStrip = function (event) {
        const strip = this.strip;
        if (!strip || event.pointerId !== strip.pointerId) return;
        const dx = event.clientX - strip.startX;
        if (!strip.moved && Math.abs(dx) < DRAG_THRESHOLD) return;
        const row = this.nodes.workspaces;
        if (!strip.moved) {
            strip.moved = true;
            row.classList.add("forge-assistant-strip-dragging");
            try {
                row.setPointerCapture(event.pointerId);
            } catch (error) { /* capture is an optimisation, not a requirement */ }
        }
        // Content follows the hand: drag left and the row behind the right
        // edge comes in.
        row.scrollLeft = strip.from - dx;
        this.markOverflow();
    };

    Shell.prototype.endStrip = function (event, cancelled) {
        const strip = this.strip;
        if (!strip || (event && event.pointerId !== strip.pointerId)) return;
        // Cleared first, for the same reason `endDrag` does it: a late
        // `lostpointercapture` must find nothing to undo.
        this.strip = null;
        const row = this.nodes.workspaces;
        row.classList.remove("forge-assistant-strip-dragging");
        // The click that follows a gesture which actually moved is the tail of
        // that gesture, not a choice of tab.
        this.stripMoved = !cancelled && strip.moved;
        try {
            row.releasePointerCapture(strip.pointerId);
        } catch (error) { /* never held, or already released */ }
    };

    // -- placing ----------------------------------------------------------- //

    Shell.prototype.place = function () {
        if (this.frame) return;
        this.frame = window.requestAnimationFrame(() => {
            this.frame = 0;
            this.placeNow();
        });
    };

    Shell.prototype.placeNow = function () {
        // Under a drag that has moved, the drag draws the box (`fitDrag`) and
        // places it once where it is let go. A placement in between -- the
        // panel's own size changing as the drag cuts it, which its
        // ResizeObserver hears -- would write its width, its cap and its
        // place back over the drag's.
        if (this.drag && this.drag.moved) return;
        this.fitRail();
        this.placePanel();
        this.syncDock();
    };

    /** The panel's own width in `view`: the one chosen by the corner or the
     *  edge, or the nominal one, inside the bounds and the window -- less
     *  what the insets take off its sides (`pad`), a tab bar down a side
     *  among them, so no width the corner or the edge asks for reaches
     *  under it -- and less the gap on both sides, which is the room every
     *  placement keeps it inside (`anchorPoint`, `floatPoint`): wider than
     *  that, a panel at its widest ran past its gap on the side the corner
     *  holds, and that edge moved under a hand that was not moving it. */
    Shell.prototype.ownWidth = function (view, pad) {
        const taken = pad ? (pad.left || 0) + (pad.right || 0) : 0;
        return Math.min(Math.max(this.state.panelWidth || NOMINAL_WIDTH, MIN_WIDTH),
                        Math.min(MAX_WIDTH, view.width - Math.max(32, gapFor(view) * 2) - taken));
    };

    /** The rail's room written on the root for the stylesheet -- the phone's
     *  sheet, which is laid out from the stylesheet and not placed, stands
     *  beside it -- and kept to tell a change of it. Written only when it
     *  changes. */
    Shell.prototype.writeBeside = function (rail) {
        const root = this.nodes && this.nodes.root;
        const key = rail.left + "," + rail.right;
        if (this.besideWritten === key) return;
        this.besideWritten = key;
        if (!root || !root.style || typeof root.style.setProperty !== "function") return;
        ["left", "right"].forEach((side) => {
            const name = "--forge-assistant-beside-" + side;
            if (rail[side] > 0) root.style.setProperty(name, rail[side] + "px");
            else root.style.removeProperty(name);
        });
    };

    /** Placed again when the rail comes, goes, changes side or is hidden in
     *  focus mode: heard as the attributes that say so, on the document's
     *  root and the body, and acted on only when the room it takes changed. */
    Shell.prototype.watchBeside = function () {
        if (typeof MutationObserver !== "function") return;
        const heard = () => {
            const rail = besideRail();
            if (rail.left + "," + rail.right !== this.besideWritten) this.place();
        };
        const watch = new MutationObserver(heard);
        if (document.documentElement) {
            watch.observe(document.documentElement, {attributes: true,
                attributeFilter: [RAIL_ATTRIBUTE, "data-mc-theme"]});
        }
        if (document.body) {
            watch.observe(document.body, {attributes: true,
                attributeFilter: ["class", "style", FOCUS_RAIL_ATTRIBUTE]});
        }
        this.disposers.push(() => watch.disconnect());
    };

    Shell.prototype.placePanel = function () {
        const root = this.nodes.root;
        if (!root) return;
        const open = this.state.panelOpen;
        const node = open ? this.nodes.panel : this.nodes.launcher;
        const view = viewport();
        const narrow = view.width < NARROW_VIEWPORT;
        // Everything below keeps inside the insets, a tab bar down a side
        // among them; the sheet reads the rail's room off the root.
        const pad = insets();
        this.writeBeside(besideRail(view));
        // The place of the one on screen: the sheet takes its half from it.
        root.setAttribute("data-anchor", this.anchor(node));
        root.classList.toggle("forge-assistant-narrow", narrow);
        if (open) this.sizeDock();
        const sheet = open && narrow && !this.state.freeFloat;
        if (open) {
            // Under a drag of the corner, the corner the drag began on, though
            // the panel's middle crosses the window's.
            const resizing = this.resizing;
            const corner = cornerName(resizing && resizing.handle === this.nodes.corner
                ? resizing.sides : this.cornerSides(sheet));
            if (this.placedCorner !== corner) {
                this.placedCorner = corner;
                this.nodes.panel.setAttribute("data-corner", corner);
            }
        }
        if (sheet) {
            // The mobile sheet: full width, anchored to the half the anchor
            // names, and modal -- dialog semantics, contained focus, inert
            // background. A non-modal sheet on a phone is a sheet the page
            // scrolls behind.
            //
            // Not with Free Float on. It was, and on a phone that was the
            // whole of the complaint: "the fly-out menu is docking instead of
            // being able to move anywhere in free float" -- a drag moved it
            // and the release put it back in the sheet. Free float is a
            // floating panel at any width, placed where it was put down.
            this.nodes.panel.classList.add("forge-assistant-sheet");
            this.nodes.panel.setAttribute("role", "dialog");
            this.nodes.panel.setAttribute("aria-modal", "true");
            node.style.left = "";
            node.style.top = "";
            node.style.width = "";
            node.style.maxHeight = "";
            return;
        }
        this.nodes.panel.classList.remove("forge-assistant-sheet");
        this.nodes.panel.removeAttribute("aria-modal");
        this.nodes.panel.setAttribute("role", "complementary");
        if (open) {
            // One width, collapsed or not. The workspace row is kept inside it
            // rather than allowed to set it: a row that grew to its contents
            // reached the far side of the screen on an installation with a
            // dozen tabs, which is a panel covering the page it is a control
            // for. It scrolls instead -- see `startStrip`.
            // A floating panel cut at an edge by a drag keeps the width it was
            // cut to (`fitWidth`), never more than its own.
            const own = this.ownWidth(view, pad);
            const fit = this.state.freeFloat && this.state.fitWidth > 0
                ? Math.min(own, this.state.fitWidth) : own;
            node.style.width = Math.round(fit) + "px";
        }
        if (open) {
            // Never taller than what can be seen. The stylesheet's cap is the
            // window's height, and on a phone that is the height with the
            // address bar away and no keyboard up: a panel that tall, placed
            // inside the part that shows, ran under the keyboard -- composer
            // and all -- the moment somebody went to type. Written from the
            // visible viewport on every placement, which the keyboard
            // opening, the bar showing and a rotation all ask for.
            // And floating, the height a drag to the bottom cut it to: the
            // header stays where it was put, and the panel is what fits
            // under it (`fitHeight`).
            let most = visibleCap(view, pad);
            if (this.state.freeFloat && this.state.fitHeight > 0) {
                most = Math.max(Math.min(MIN_VISIBLE_HEIGHT, most), Math.min(most, this.state.fitHeight));
            }
            node.style.maxHeight = most + "px";
        }
        const box = {width: node.offsetWidth || NOMINAL_WIDTH,
                     height: node.offsetHeight || 44};
        if (open) this.placedHeight = node.offsetHeight;
        // Each at its own place: the panel at the panel's, the launcher at
        // the launcher's (`placeNames`).
        const names = this.placeNames(node);
        let at;
        if (this.floats(node) && this.state[names.at]) {
            const hold = this.floatHold(node);
            at = floatPoint(this.state[names.at], box, view, pad, hold);
            // Resized while floating: the edges the hand is not moving stay
            // where they were, and the fraction is the one that puts them
            // there (`heldEdges`).
            const held = open && this.sizeHold;
            if (held) {
                const left = typeof held.right === "number" ? held.right - box.width
                    : (typeof held.left === "number" ? held.left : at.left);
                const top = typeof held.bottom === "number" ? held.bottom - box.height
                    : (typeof held.top === "number" ? held.top : at.top);
                this.state[names.at] = fractionOf({left, top, width: box.width, height: box.height},
                                                  view, pad, this.state[names.at], hold);
                at = floatPoint(this.state[names.at], box, view, pad, hold);
            }
        } else {
            at = anchorPoint(this.anchor(node), box, view, pad);
        }
        node.style.left = at.left + "px";
        node.style.top = at.top + "px";
    };

    /** Whether the launcher floats: its own switch, or -- for a state built
     *  before there were two -- the panel's, as the one Free Float moved both. */
    Shell.prototype.launcherFloats = function () {
        const own = this.state.launcherFloat;
        return typeof own === "boolean" ? own : !!this.state.freeFloat;
    };

    /** Whether `node` is placed by its free place rather than by one of the
     *  six: the launcher by its switch, the panel by Free Float. */
    Shell.prototype.floats = function (node) {
        if (node && this.nodes && node === this.nodes.launcher) return this.launcherFloats();
        return !!this.state.freeFloat;
    };

    /** What of a floated box keeps its place as the box changes height: the
     *  panel's header. The launcher is held whole (0). See `fractionOf`. */
    Shell.prototype.floatHold = function (node) {
        if (!node || node !== this.nodes.panel) return 0;
        const header = this.nodes.header;
        const box = header && header.getBoundingClientRect ? header.getBoundingClientRect() : null;
        if (!box || !(box.height > 0)) return 0;
        // Its thin side: the row's height, or, down one side of the panel
        // (Transpose View), the rail's width -- a rail is the panel's whole
        // height, and holding all of it would hold the whole panel.
        return box.width > 0 ? Math.min(box.width, box.height) : box.height;
    };

    // -- drag -------------------------------------------------------------- //
    //
    // Pointer Events, so mouse, touch and pen are one code path. The state
    // machine is idle -> pressed -> dragging -> committed | cancelled, and the
    // fiddly parts are all at the end of it: the commit is cleared *before* the
    // capture is released, so a late `lostpointercapture` cannot undo it, and
    // the click is suppressed only if the gesture actually exceeded the
    // threshold -- a press that moved two pixels is a click, not a drag.

    /** The panel changed size. Placed again if it changed height.
     *
     * Only height: `placeNow` writes the panel's width itself, and a callback
     * that answered its own write would be an observer loop. A width that
     * reflowed the text into another height is a height change, and placed
     * once; the second pass finds the height it placed and stops.
     */
    Shell.prototype.resized = function () {
        const panel = this.nodes.panel;
        if (!panel || !this.state.panelOpen) return false;
        if (panel.offsetHeight === this.placedHeight) return false;
        this.place();
        return true;
    };

    Shell.prototype.startDrag = function (event, node) {
        if (event.button !== undefined && event.button !== 0) return;
        if (!event.isPrimary) return;
        // `supersede` has already ended any drag whose release never came, so
        // one still here is this same press arriving twice (the launcher and
        // the header are both handles); the first one stands.
        if (this.drag) return;
        const target = event.target;
        const control = target && target !== node && target.closest
            ? target.closest("button, a, input, textarea, select") : null;
        // A press on one of the header's buttons may become a drag too:
        // asked for, "make the drag handle hit area larger. Its too small
        // now". The whole row is the handle; a tap on a button is still the
        // button's, because nothing is taken from the press until it has
        // moved past DRAG_THRESHOLD -- no pointer capture (a captured
        // pointer's click goes to the panel, not the button), no default
        // cancelled. Anything else that is a control is not a handle.
        const onButton = !!(control && control !== node && node === this.nodes.panel
            && control.tagName === "BUTTON" && this.nodes.header
            && this.nodes.header.contains(control));
        if (control && control !== node && !onButton) return;
        // The press is this shell's. Left to the browser, a mouse or pen
        // press on the header's text starts a selection that grows across
        // the page as the hand moves, and a press inside a selection that
        // already holds the handle starts a native drag of it -- a ghost of
        // the whole page under the cursor, the panel going nowhere.
        // Cancelling the pointerdown cancels both and leaves the click it
        // becomes alone. Not a finger's press: a finger selects nothing by
        // dragging (its pan is not a pointerdown default either -- that is
        // the handles' `touch-action: none`, and `blockPan` under a drag
        // that is live), and Chromium delivers the click after a cancelled
        // touch pointerdown with `detail` 0, which `headerClick` reads as a
        // keyboard activation: three taps on the header stopped toggling
        // focus the one time this cancelled every press.
        if (!onButton && event.pointerType !== "touch" && typeof event.preventDefault === "function") {
            event.preventDefault();
        }
        // A new press. Whatever the last drag left for the header's click to
        // swallow, that click is not coming now.
        this.suppressHeaderClick = false;
        // The press began on a handle's own space -- past the guard above,
        // never on a control -- and for the panel that is the header's space:
        // remembered here, because the click it becomes may land elsewhere.
        // (A press on the launcher notes it too, harmlessly: the launcher's
        // click is its own listener's and never reaches the panel, and the
        // next press anywhere clears the note before its click.)
        // A press on a button is the button's until it moves, and never a
        // press the header counts.
        this.headerPress = !onButton;
        const box = node.getBoundingClientRect();
        this.drag = {
            node,
            pointerId: event.pointerId,
            startX: event.clientX,
            startY: event.clientY,
            offsetX: event.clientX - box.left,
            offsetY: event.clientY - box.top,
            startLeft: box.left,
            startTop: box.top,
            width: box.width,
            height: box.height,
            moved: false,
            anchor: this.anchor(node),
            committed: false,
            onButton,
        };
        // A mouse never pans the page; anything else can, and in one browser
        // does whatever the handle says. See `watchPan`.
        if (event.pointerType && event.pointerType !== "mouse") this.watchPan(this.drag);
        if (onButton) return;
        try {
            node.setPointerCapture(event.pointerId);
        } catch (error) { /* capture is an optimisation, not a requirement */ }
    };

    /** The page's scroll, held the moment it moves under a finger's (or a
     * pen's) drag -- and not before.
     *
     * From the user's log (docs/22 §3.34): a finger on the launcher in a
     * Gecko browser, `touch-action: none` computed on the handle, every
     * touchmove cancelable and cancelled, the drag ended by its own pointerup
     * -- and the page panned by the finger's travel under every drag. Nothing
     * the page says about a gesture reaches that browser's pan in time: its
     * compositor gives the page a few hundred milliseconds to answer a touch
     * and then pans on its own, and a Gradio page can be busy for longer. So
     * for as long as such a drag lives the page is made unscrollable instead
     * (`lockScroll`): `overflow: hidden` on the scrolling element, with the
     * scrollbar's gutter kept so nothing shifts under the handle, and under
     * focus mode on the focused root as well, which scrolls in the page's
     * place. Inline, and put back as found.
     *
     * Held at the press, that cost the whole visible tab a layout when the
     * finger landed and another when it lifted -- 8 ms on a small Txt2Img,
     * 65 on a large one, under a millisecond on PNG Info -- on every drag,
     * in browsers that never pan at all. So the hold waits for the pan: a
     * scroll of the page, or of the focused root, while the drag is live is
     * the pan beginning, and only then is the page held and put back where
     * the press found it (`holdPage`). A browser that honours the handle's
     * word pays nothing. `endDrag` lets go, on every path a drag ends by.
     */
    Shell.prototype.watchPan = function (drag) {
        if (typeof document.addEventListener !== "function") return;
        const scroller = document.scrollingElement || document.documentElement || null;
        const focused = typeof document.querySelector === "function"
            ? document.querySelector(".forge-assistant-focus-root") : null;
        const pan = {
            scroller,
            focused,
            at: [window.scrollX || 0, window.scrollY || 0],
            focusedAt: focused ? [focused.scrollLeft || 0, focused.scrollTop || 0] : null,
            held: false,
            stop: null,
        };
        const heard = (event) => {
            if (this.drag !== drag) return;
            const target = event ? event.target : null;
            // The page's own scroll arrives at the document; the focused
            // root's at itself. A box scrolling inside the page -- the
            // transcript, the docked column -- is not the page moving.
            if (target !== document && target !== scroller
                && !(focused && target === focused)) return;
            this.holdPage(drag);
        };
        const options = {capture: true, passive: true};
        document.addEventListener("scroll", heard, options);
        pan.stop = () => {
            pan.stop = null;
            document.removeEventListener("scroll", heard, options);
        };
        drag.pan = pan;
    };

    /** The page held where the press found it. Once per drag: the pan that
     * got in before the hold is undone, and a pan the browser keeps making
     * against the hold is not fought frame by frame. */
    Shell.prototype.holdPage = function (drag) {
        const pan = drag && drag.pan;
        if (!pan || pan.held) return false;
        pan.held = true;
        this.lockScroll();
        const now = [window.scrollX || 0, window.scrollY || 0];
        if (typeof window.scrollTo === "function" && (now[0] !== pan.at[0] || now[1] !== pan.at[1])) {
            try {
                window.scrollTo(pan.at[0], pan.at[1]);
            } catch (error) { /* a stub */ }
        }
        if (pan.focused && pan.focusedAt) {
            if (pan.focused.scrollLeft !== pan.focusedAt[0]) pan.focused.scrollLeft = pan.focusedAt[0];
            if (pan.focused.scrollTop !== pan.focusedAt[1]) pan.focused.scrollTop = pan.focusedAt[1];
        }
        return true;
    };

    Shell.prototype.lockScroll = function () {
        if (this.scrollLock) return;
        const targets = [];
        const scroller = document.scrollingElement || document.documentElement;
        if (scroller && scroller.style) targets.push(scroller);
        const focused = typeof document.querySelector === "function"
            ? document.querySelector(".forge-assistant-focus-root") : null;
        if (focused && focused.style && focused !== scroller) targets.push(focused);
        this.scrollLock = targets.map((node) => {
            const was = {node, overflow: node.style.overflow, gutter: node.style.scrollbarGutter};
            node.style.scrollbarGutter = "stable";
            node.style.overflow = "hidden";
            return was;
        });
    };

    Shell.prototype.unlockScroll = function () {
        const held = this.scrollLock;
        if (!held) return;
        this.scrollLock = null;
        held.forEach((was) => {
            was.node.style.overflow = was.overflow;
            was.node.style.scrollbarGutter = was.gutter;
        });
    };

    Shell.prototype.moveDrag = function (event) {
        const drag = this.drag;
        if (!drag || event.pointerId !== drag.pointerId) return;
        // The button came up somewhere this page never heard about -- outside
        // the window, in another application, across a remote-desktop session
        // that changed hands. Without this the panel follows the cursor until
        // the next click, which then lands as the end of a drag.
        if (event.pointerType === "mouse" && event.buttons === 0) {
            this.endDrag(null, true);
            return;
        }
        const dx = event.clientX - drag.startX;
        const dy = event.clientY - drag.startY;
        if (!drag.moved && Math.abs(dx) < DRAG_THRESHOLD && Math.abs(dy) < DRAG_THRESHOLD) {
            return;
        }
        if (!drag.moved) {
            drag.moved = true;
            // A press that began on a button is a drag from here on, and the
            // button's: captured now, so its click goes to the panel, where
            // the drag's tail is swallowed (`headerClick`).
            if (drag.onButton) {
                try {
                    drag.node.setPointerCapture(drag.pointerId);
                } catch (error) { /* capture is an optimisation, not a requirement */ }
            }
            // Once: a class put on again, or an inset read again, is a cost
            // on every move for an answer that cannot change under a drag.
            this.nodes.root.classList.add("forge-assistant-dragging");
            // In focus mode with the tab bar hidden, a drag shows it for a
            // moment, as a tap does; held while the drag lasts (`peekHeld`).
            this.peekBar();
            // A layer of its own for the drag's duration. A transformed
            // layer is composited where it lands; a box moved by `left` and
            // `top` is laid out and painted again on every move, and in
            // Gecko that is the whole panel, every frame.
            drag.node.style.willChange = "transform";
        }
        if (!drag.inset) drag.inset = insets();
        const view = viewport();
        // Drawn inside the window: cut at an edge, stopped past what it may
        // be cut to (`fitDrag`). Where it is drawn is where it is.
        const fit = this.fitDrag(drag, event.clientX - drag.offsetX, event.clientY - drag.offsetY,
                                 view);
        const left = fit.left;
        const top = fit.top;
        // Moved by a transform. `endDrag` writes the position once, where
        // the handle is let go.
        drag.node.style.transform = "translate(" + Math.round(left - drag.startLeft) + "px, "
            + Math.round(top - drag.startTop) + "px)";
        // A docked settings column travels with the panel it is drawn in: by
        // the same transform while the panel keeps its size, and placed again
        // over its slot once the panel has been cut, the slot with it.
        if (drag.node === this.nodes.panel) {
            if (drag.cut) this.syncDock();
            else this.shiftDock(left - drag.startLeft, top - drag.startTop);
        }
        // Free float has nothing to snap to, so there is nothing to preview
        // and nothing to choose: where it is put is where it stays. The
        // dragged node's own switch: the launcher's and the panel's are two.
        if (this.floats(drag.node)) {
            if (drag.hold === undefined) drag.hold = this.floatHold(drag.node);
            drag.at = fractionOf({left, top, width: fit.width, height: fit.height},
                                 view, drag.inset, this.floatOf(drag.node), drag.hold);
            // Cut at the bottom, the place is the header's: "against the
            // bottom" would mean the panel's own height, grown back up.
            if (fit.cutY) drag.at.y = headerFraction(top, fit.height, view, drag.inset, drag.hold);
            return;
        }
        const centre = {x: left + drag.width / 2, y: top + drag.height / 2};
        drag.anchor = nearestAnchor(centre, {width: drag.width, height: drag.height},
                                    view, drag.inset, drag.anchor);
        this.preview(drag.anchor, view);
    };

    /** Where a floating box's header is, as the fraction `floatPoint` reads:
     *  its share of the header's travel, never "against the bottom". */
    function headerFraction(top, height, view, inset, hold) {
        const room = floatTravel({width: 0, height}, view, inset, hold);
        return room.travelY >= 1 ? clamp01((top - room.minY) / room.travelY) : 0;
    }

    /** The box a drag draws, at (`left`, `top`) where the hand puts it,
     *  kept inside the window (`fitBox`), its size written when it changes.
     *
     *  The open panel is cut: its width, at its own width or the edge, down
     *  to MIN_WIDTH; its height, by its max-height, to the room under its
     *  header, down to MIN_VISIBLE_HEIGHT. Its own size is read once, at the
     *  drag's first move -- the width it has without a cut, and the height it
     *  is at the window's cap -- so a panel cut by an earlier drag grows back
     *  as it is drawn away from the edge. The phone's sheet is the window's
     *  width: it moves up and down only. The launcher is only stopped. */
    Shell.prototype.fitDrag = function (drag, left, top, view) {
        const room = dragRoom(view, drag.inset);
        const panel = drag.node === this.nodes.panel && this.state.panelOpen;
        if (!panel) {
            return fitBox({left, top, width: drag.width, height: drag.height}, room,
                          {width: drag.width, height: drag.height});
        }
        const style = drag.node.style;
        if (drag.own === undefined) {
            drag.sheet = !!(drag.node.classList && drag.node.classList.contains("forge-assistant-sheet"));
            drag.cap = visibleCap(view, drag.inset);
            const width = drag.sheet ? drag.width : this.ownWidth(view, drag.inset);
            let height = drag.height;
            if (!drag.sheet && (this.state.fitWidth > 0 || this.state.fitHeight > 0)) {
                // Cut by the last drag: its own size, measured once.
                style.width = Math.round(width) + "px";
                style.maxHeight = drag.cap + "px";
                height = drag.node.offsetHeight || height;
            }
            drag.own = {width, height};
            // What is written on it now, read rather than assumed: a write is
            // skipped only for the value already there.
            const written = (value) => (/px$/.test(String(value || "")) ? Math.round(parseFloat(value)) : null);
            drag.drawnWidth = drag.sheet ? Math.round(drag.width) : written(style.width);
            drag.drawnCap = drag.sheet ? null : written(style.maxHeight);
        }
        // A panel as wide as the room has nowhere to go sideways -- a phone's,
        // floating -- and a finger drifting a few pixels on its way up or
        // down would otherwise cut it narrower, and keep it so: it stays put
        // across, as the sheet does.
        const across = !(drag.sheet || drag.own.width >= room.maxX - room.minX - 0.5);
        const fit = fitBox({left: across ? left : drag.startLeft, top,
                            width: drag.own.width, height: drag.own.height}, room,
                           {width: across ? MIN_WIDTH : drag.own.width,
                            height: MIN_VISIBLE_HEIGHT});
        if (fit.cutX || fit.cutY) drag.cut = true;
        if (!drag.sheet) {
            const width = Math.round(fit.width);
            if (width !== drag.drawnWidth) {
                style.width = width + "px";
                drag.drawnWidth = width;
            }
        }
        // The cap only where it binds, and put back once it no longer does:
        // a max-height written on every move is a layout on every move.
        const cap = fit.cutY ? Math.round(fit.height) : (drag.sheet ? null : drag.cap);
        if (cap !== drag.drawnCap) {
            style.maxHeight = cap === null ? "" : cap + "px";
            drag.drawnCap = cap;
        }
        drag.fit = fit;
        return fit;
    };

    /** The outline at the anchor a drag would snap to. Drawn again only when
     *  that anchor changes: it is the same box at the same corner for every
     *  move in between, and four style writes a move wake whatever watches
     *  the root. */
    Shell.prototype.preview = function (anchor, view) {
        const drag = this.drag;
        let ghost = this.nodes.ghost;
        if (ghost && !ghost.hidden && drag.previewed === anchor) return;
        if (!ghost) {
            ghost = this.nodes.ghost = element("div", "forge-assistant-ghost");
            ghost.setAttribute("aria-hidden", "true");
            this.nodes.root.appendChild(ghost);
        }
        drag.previewed = anchor;
        const at = anchorPoint(anchor, {width: drag.width, height: drag.height},
                               view || viewport(), drag.inset || insets());
        ghost.hidden = false;
        ghost.style.left = at.left + "px";
        ghost.style.top = at.top + "px";
        ghost.style.width = at.width + "px";
        ghost.style.height = at.height + "px";
    };

    Shell.prototype.endDrag = function (event, cancelled) {
        const drag = this.drag;
        if (!drag || (event && event.pointerId !== drag.pointerId)) return;
        // Cleared first. A `lostpointercapture` arriving after this must find
        // nothing to undo.
        this.drag = null;
        if (drag.pan && drag.pan.stop) drag.pan.stop();
        this.unlockScroll();
        this.nodes.root.classList.remove("forge-assistant-dragging");
        if (this.nodes.ghost) this.nodes.ghost.hidden = true;
        if (!cancelled && drag.moved) {
            const fit = drag.node === this.nodes.panel ? drag.fit : null;
            // Only the place of what was dragged: the launcher's and the
            // panel's are two, and moving one leaves the other where it is.
            const names = this.placeNames(drag.node);
            if (this.floats(drag.node)) {
                if (drag.at) {
                    this.state[names.at] = drag.at;
                    this._saveFloat();
                }
                // Where it was let go, at the size it was drawn: no spring
                // back to its own size, and so none back onto the window.
                if (fit && !drag.sheet) {
                    this.state.fitWidth = fit.cutX ? Math.round(fit.width) : null;
                    this.state.fitHeight = fit.cutY ? Math.round(fit.height) : null;
                }
            } else {
                this.state[names.anchor] = drag.anchor;
                // An anchor has the room: the panel goes there at its own size.
                if (fit) {
                    this.state.fitWidth = null;
                    this.state.fitHeight = null;
                }
            }
            // Only the launcher's own click is the tail of this gesture. A
            // panel dragged by its header leaves no click on the launcher, and
            // a flag set for one used to eat the next real press on it. The
            // header counts its own presses, so a panel dragged by it has a
            // tail of its own to swallow -- if the click comes at all: with
            // the pointer captured it may land on the panel instead, which is
            // why `startDrag` clears this at the next press rather than
            // trusting a click to.
            if (drag.node === this.nodes.launcher) this.suppressClick = true;
            if (drag.node === this.nodes.panel) this.suppressHeaderClick = true;
            this._save();
        }
        // The bar a drag brought has its moment from the release.
        if (drag.moved && this.peekTimer) this.armPeek();
        drag.node.style.left = "";
        drag.node.style.top = "";
        // The drag's transform and its layer go before the placement reads
        // anything: where the handle was let go is written as a position.
        drag.node.style.transform = "";
        drag.node.style.willChange = "";
        try {
            drag.node.releasePointerCapture(drag.pointerId);
        } catch (error) { /* never held, or already released */ }
        this.placeNow();
    };

    // -- the journal ---------------------------------------------------------- //

    /** An entry, to the server, for the extension's own log
     * (`mc_assistant_journal`: one line of model_chain.log). The quiet-page
     * watch below is what writes one now. A drag writes nothing anywhere:
     * every drag's account of itself went to the console, the status line
     * and this journal until the user asked for it to go ("i should not see
     * those drag events anymore"), the question it was built for answered
     * (docs/22 §3.34). Never in the way: a server that refuses an entry or
     * is not there is a line on the console, no more. */
    Shell.prototype.journal = function (entry) {
        const store = this.store;
        if (!store || typeof store.request !== "function") return null;
        let sent = null;
        try {
            sent = store.request("/journal", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify(entry),
                deadline: 8000,
            });
        } catch (error) {
            return null;
        }
        if (sent && typeof sent.catch === "function") {
            sent.catch((error) => {
                try {
                    console.debug("Forge Assistant: the journal was not written: "
                                  + ((error && error.message) || error));
                } catch (ignored) { /* no console */ }
            });
        }
        return sent;
    };

    // -- the page that never settles ----------------------------------------- //
    //
    // Forge runs every extension's after-update callbacks 250 ms after any
    // change to a child list inside its app element. A callback that makes
    // such a change on every run raises the next run itself, and the page
    // updates forever: on the user's machine about 50 ms out of every 300,
    // which their drag log showed as a stall under every drag. Two of this
    // extension's own did exactly that (the theme's header and the spatial
    // canvas, since fixed); another extension's cannot be seen from here. So
    // the shell counts the runs, and when they go on while nobody is doing
    // anything -- nothing pressed for a while, no generation, no reply in
    // flight -- it writes one line to the journal naming what kept changing,
    // once per page: where to look.

    const CHURN_RUNS = 20;           // this many after-update runs ...
    const CHURN_WINDOW_MS = 10000;   // ... within ten seconds ...
    const CHURN_QUIET_MS = 3000;     // ... with nothing pressed for this long
    const CHURN_NAMED = 6;           // the nodes named: the most changed
    const CHURN_RECORDS = 200;       // of one burst, counted at most

    Shell.prototype.watchChurn = function () {
        if (typeof onAfterUiUpdate !== "function" || typeof MutationObserver !== "function") return false;
        const app = typeof gradioApp === "function" ? gradioApp() : null;
        if (!app || app.nodeType !== 1) return false;
        const churn = this.churn = {runs: [], changed: new Map(), reported: false,
                                    lastInput: Date.now(), observer: null};
        const noted = () => { churn.lastInput = Date.now(); };
        const types = ["pointerdown", "keydown", "wheel", "touchstart"];
        const options = {capture: true, passive: true};
        types.forEach((type) => window.addEventListener(type, noted, options));
        // What Forge's own observer hears, by the node that changed. Bounded
        // per burst: a generation's preview is hundreds of records a second.
        churn.observer = new MutationObserver((records) => {
            if (churn.reported) return;
            const limit = Math.min(records.length, CHURN_RECORDS);
            for (let i = 0; i < limit; i += 1) {
                const key = describe(records[i].target);
                churn.changed.set(key, (churn.changed.get(key) || 0) + 1);
            }
        });
        churn.observer.observe(app, {childList: true, subtree: true});
        onAfterUiUpdate(() => this.noteUpdate());
        this.disposers.push(() => {
            types.forEach((type) => window.removeEventListener(type, noted, options));
            if (churn.observer) churn.observer.disconnect();
        });
        return true;
    };

    /** Is the page changing on its own account: a generation running, a
     * reply in flight here or in LLM Studio? Asked only once the runs have
     * reached the count, because asking reads computed styles. */
    Shell.prototype.pageBusy = function () {
        if (["txt2img", "img2img"].some((name) => generating(name))) return true;
        const view = this.store && typeof this.store.snapshot === "function"
            ? this.store.snapshot() : null;
        if (view && view.operation && !view.operation.terminal) return true;
        return typeof document.querySelector === "function" && !!document.querySelector(".mc-llm-busy");
    };

    /** One after-update run. The report, once, when they go on while the
     * page is idle; null otherwise. */
    Shell.prototype.noteUpdate = function () {
        const churn = this.churn;
        if (!churn || churn.reported) return null;
        const now = Date.now();
        churn.runs.push(now);
        while (churn.runs.length && now - churn.runs[0] > CHURN_WINDOW_MS) churn.runs.shift();
        if (churn.runs.length < CHURN_RUNS) return null;
        if (now - churn.lastInput < CHURN_QUIET_MS || this.pageBusy()) {
            churn.runs.length = 0;
            churn.changed.clear();
            return null;
        }
        churn.reported = true;
        if (churn.observer) churn.observer.disconnect();
        const targets = Array.from(churn.changed.entries())
            .sort((a, b) => b[1] - a[1]).slice(0, CHURN_NAMED)
            .map(([node, count]) => ({node, count}));
        const report = {
            kind: "churn",
            runs: churn.runs.length,
            seconds: Math.round((now - churn.runs[0]) / 100) / 10,
            quiet: Math.round((now - churn.lastInput) / 1000),
            targets,
        };
        try {
            console.info("Forge Assistant churn: " + JSON.stringify(report));
        } catch (error) { /* no console to write to */ }
        this.journal(report);
        return report;
    };

    /** The page does not pan under a finger that is dragging a handle.
     *
     * The handles' `touch-action: none` is what tells the browser, before the
     * gesture begins, that a finger on them is not a scroll; this says it
     * again on every move of a drag that is live, for a host whose stylesheet
     * gives a button a touch-action of its own (a reset's `button {
     * touch-action: manipulation }` is a common one) and for a browser that
     * read the handle's rule late. Wired on the handles, never the window: a
     * non-passive touchmove listener makes every scroll that starts under it
     * wait for the main thread, which a Gradio page can hold for a long
     * moment, and a touch that starts on a handle is the only one that must.
     * A press that `startDrag` refused -- on a control, a second finger --
     * is the browser's gesture, and so is a move it has already taken (one
     * that is not cancelable).
     */
    Shell.prototype.blockPan = function (event) {
        if (!this.drag || !event || event.cancelable === false) return;
        if (typeof event.preventDefault === "function") event.preventDefault();
    };

    // -- wiring ------------------------------------------------------------- //

    // Every listener this shell adds goes through here, and every one of them
    // is guarded. A handler that throws used to leave whatever it was half way
    // through exactly as it was -- a drag begun and never ended, a menu open
    // with nothing to close it -- and the page kept that state until it was
    // reloaded. Now the exception is logged and the shell is put back into a
    // state it knows: see `recover`.
    Shell.prototype.on = function (node, type, handler, options) {
        const guarded = (event) => {
            try {
                return handler(event);
            } catch (error) {
                this.fault(error);
                return undefined;
            }
        };
        node.addEventListener(type, guarded, options);
        this.disposers.push(() => node.removeEventListener(type, guarded, options));
    };

    Shell.prototype.fault = function (error) {
        // Once per distinct failure: a handler that fails on every pointermove
        // would otherwise bury the console as well as the page. Distinct means
        // the message and the line that threw -- not the whole stack, whose
        // callers differ from one dispatch to the next.
        const stack = String((error && error.stack) || "").split("\n");
        const text = String((error && error.message) || error) + "|" + (stack[1] || "");
        this.faults = this.faults || new Set();
        if (!this.faults.has(text)) {
            this.faults.add(text);
            console.error("Forge Assistant: a handler failed; the panel was reset", error);
        }
        this.recover();
    };

    /** Put the shell back into a state it knows, keeping everything that
     *  matters.
     *
     * Every gesture ends, every flag a gesture owns is cleared, the preview is
     * put away, and exactly one of the launcher and the panel is drawn again
     * where it belongs. The conversation, the draft, the open/closed state and
     * focus mode are left exactly as they were -- this undoes a *stuck*
     * interaction, never a chosen one. Rate-limited, and it cannot throw.
     */
    Shell.prototype.recover = function () {
        const now = Date.now();
        if (this.recoveredAt && now - this.recoveredAt < RECOVER_COOLDOWN) return false;
        this.recoveredAt = now;
        try {
            this.cancelGestures();
            const root = this.nodes.root;
            if (!root) return false;
            // A theme that rebuilds the body takes this root out with it. The
            // shell is still alive and still holds its nodes; they only need
            // putting back.
            if (!root.isConnected && document.body) document.body.appendChild(root);
            if (this.frame) {
                window.cancelAnimationFrame(this.frame);
                this.frame = 0;
            }
            this.showOpen(this.state.panelOpen);
            return true;
        } catch (error) {
            console.error("Forge Assistant: the panel could not be reset", error);
            return false;
        }
    };

    /** End every gesture in progress, as a cancellation.
     *
     * For the moments nobody can still be mid-gesture: the window lost focus,
     * the page was hidden, a new primary pointer went down. A drag returns to
     * where it came from; a resize keeps the width it had reached, because
     * that is what was on screen when the hand came off.
     */
    Shell.prototype.cancelGestures = function () {
        if (this.drag) this.endDrag(null, true);
        if (this.strip) this.endStrip(null, true);
        if (this.resizing) this.endResize(null, true);
        // A hold the page stopped watching generates nothing when it lapses.
        this.cancelHold(true);
        this.suppressClick = false;
        this.suppressHeaderClick = false;
        this.stripMoved = false;
        this.resetTaps();
        this.resetHeaderTaps();
        const root = this.nodes.root;
        if (root) root.classList.remove("forge-assistant-dragging");
        if (this.nodes.ghost) this.nodes.ghost.hidden = true;
    };

    /** A primary pointer went down, anywhere on the page.
     *
     * Which means every gesture before it is over, whether or not its end was
     * ever delivered: a mouse has one pointer and cannot press again while it
     * is still pressed, and a new primary touch only exists once every earlier
     * finger has lifted. The case this is for is a release that never arrives
     * -- a remote-desktop session dropping mid-drag is the classic one -- which
     * used to leave the drag running for the life of the page. For a touch it
     * could never end at all, because every later touch has a different id.
     *
     * Runs in the capture phase on the window, before anything else sees the
     * press, and costs two comparisons when nothing is stuck.
     */
    Shell.prototype.supersede = function (event) {
        if (!event || !event.isPrimary) return;
        if (this.drag || this.strip || this.resizing) this.cancelGestures();
        else if (this.hold && this.hold.down) this.cancelHold(true);
        this.suppressClick = false;
        this.stripMoved = false;
        // A new press is nobody's until `startDrag` says it began on the
        // header's space. See `headerClick`.
        this.headerPress = false;
        this.noticeCover(event);
    };

    /** Somebody pressed where the launcher is, and the press went elsewhere.
     *
     * The belt to `supersede`'s braces. Whatever is lying over the launcher --
     * something of ours left behind, or something of somebody else's -- the
     * person pressing it is stuck, and in focus mode the launcher is their
     * only way to another workspace. Two such presses close together reset the
     * shell; if the launcher is *still* covered after that and focus mode is
     * on, focus mode is left, so the host's own tab bar is back. Nothing is
     * done about a dialog: a dialog over the launcher is meant to be there.
     */
    Shell.prototype.noticeCover = function (event) {
        const launcher = this.nodes.launcher;
        const root = this.nodes.root;
        if (!launcher || launcher.hidden || !root || this.state.panelOpen) return;
        const target = event.target;
        if (target && root.contains(target)) {
            this.coveredAt = 0;
            return;
        }
        if (target && target.closest && target.closest(
            "dialog, [role=\"dialog\"], [aria-modal=\"true\"], #lightboxModal")) return;
        const box = launcher.getBoundingClientRect();
        const x = event.clientX;
        const y = event.clientY;
        if (!(x >= box.left && x <= box.right && y >= box.top && y <= box.bottom)) return;
        const now = Date.now();
        if (!this.coveredAt || now - this.coveredAt > COVERED_WINDOW) {
            this.coveredAt = now;
            return;
        }
        this.coveredAt = 0;
        console.warn("Forge Assistant: something is lying over the launcher",
                     describe(target));
        this.recoveredAt = 0;
        this.recover();
        if (this.focus.isActive() && !this.reachable()) {
            this.focus.exit();
            this.focusOff();
            this._save();
            this.say("Focus mode was turned off: something was covering the assistant.",
                     "warn");
        }
    };

    /** Is the visible control the thing a press at its centre would reach? */
    Shell.prototype.reachable = function () {
        const node = this.state.panelOpen ? this.nodes.header : this.nodes.launcher;
        if (!node || typeof document.elementFromPoint !== "function") return true;
        const box = node.getBoundingClientRect();
        if (!box.width || !box.height) return false;
        const hit = document.elementFromPoint(box.left + box.width / 2,
                                              box.top + box.height / 2);
        return !!(hit && this.nodes.root.contains(hit));
    };

    /** The page came back: visible again, restored, resumed, refocused.
     *
     * Gestures are not touched here -- they were cancelled on the way out
     * (`blur`, `visibilitychange`, `pagehide`), and a window that regains
     * focus because somebody pressed the launcher from inside an iframe is in
     * the middle of starting one. What is checked is the shell itself: still
     * on the page, and not waiting on a frame that a hidden page never drew.
     */
    Shell.prototype.heal = function () {
        const root = this.nodes.root;
        if (root && !root.isConnected && document.body) document.body.appendChild(root);
        if (this.frame) {
            window.cancelAnimationFrame(this.frame);
            this.frame = 0;
        }
        this.place();
    };

    Shell.prototype.wire = function () {
        const nodes = this.nodes;

        // Before anything else sees a press. See `supersede`.
        this.on(window, "pointerdown", (event) => this.supersede(event), true);
        // And before a press lands, a message's open actions go if the press
        // is not on that message. See `dismissActions`.
        this.on(window, "pointerdown", (event) => this.dismissActions(event), true);
        // A tap outside the open panel. See `tapOutside`.
        this.listenForTaps(window, null);

        [nodes.launcher, nodes.header].forEach((handle) => {
            this.on(handle, "pointerdown", (event) => {
                this.startDrag(event, this.state.panelOpen ? nodes.panel : nodes.launcher);
            });
            // Only the handle moves: not the page under a finger (see
            // `blockPan`; touch events follow the touch that began on the
            // handle wherever it goes, so the handle hears every move of the
            // gesture), and not a ghost of a picture, a link or a selection
            // the press landed in, which is what the browser drags instead
            // of the panel when it starts a drag of its own.
            this.on(handle, "touchmove", (event) => this.blockPan(event), {passive: false});
            this.on(handle, "dragstart", (event) => event.preventDefault());
        });
        this.on(window, "pointermove", (event) => this.moveDrag(event));
        this.on(window, "pointerup", (event) => this.endDrag(event, false));
        this.on(window, "pointercancel", (event) => this.endDrag(event, true));
        // Capture taken away without a release -- the element was hidden, or
        // the browser decided the gesture was its own. `endDrag` clears the
        // drag before it releases capture itself, so its own release lands
        // here and finds nothing to do.
        [nodes.launcher, nodes.panel].forEach((node) => {
            this.on(node, "lostpointercapture", (event) => this.endDrag(event, true));
        });

        // The workspace strip scrolls by being dragged. Its pointer stream is
        // separate from the panel's: the row is not in the header, so the two
        // gestures cannot both start, and neither needs to know about the
        // other.
        this.on(nodes.workspaces, "pointerdown", (event) => this.startStrip(event));
        this.on(window, "pointermove", (event) => this.moveStrip(event));
        this.on(window, "pointerup", (event) => this.endStrip(event, false));
        this.on(window, "pointercancel", (event) => this.endStrip(event, true));
        // Capture, so the press is stopped before it reaches the button it
        // landed on. `detail` is 0 for a keyboard activation, which is never
        // the tail of a drag and must not be swallowed by a stale flag.
        this.on(nodes.workspaces, "click", (event) => {
            if (!this.stripMoved) return;
            this.stripMoved = false;
            if (!event.detail) return;
            event.stopPropagation();
            event.preventDefault();
        }, true);
        // Native panning -- touch, pen, a trackpad, the keyboard inside the
        // row -- moves the strip without going through `moveStrip`, and the
        // fade has to follow it.
        this.on(nodes.workspaces, "scroll", () => this.markOverflow());

        this.on(nodes.launcher, "click", (event) => this.launcherClick(event));
        // A long hold on the launcher is ▶ (`startHold`), and so is its
        // context menu (`launcherMenu`); both read the press that began here.
        this.on(nodes.launcher, "pointerdown", (event) => this.startHold(event), true);
        this.on(window, "pointermove", (event) => this.moveHold(event));
        this.on(window, "pointerup", (event) => this.letGoHold(event));
        this.on(window, "pointercancel", (event) => this.letGoHold(event));
        this.on(nodes.launcher, "contextmenu", (event) => this.launcherMenu(event));
        this.on(nodes.minimize, "click", () => this.close());
        this.on(nodes.chat, "click", () => this.toggleChat());
        this.on(nodes.settings, "click", () => this.toggleDock());
        this.on(nodes.textSize, "click", () => this.toggleTextSizes());
        this.on(nodes.picker, "click", () => this.toggleMenu("workspaces"));
        this.on(nodes.utilities, "click", () => this.toggleMenu("utilities"));
        this.on(nodes.generate, "click", () => this.pressGenerate());
        // WanGP's prompt: written as it is typed, at once when the box loses
        // the keyboard, and Ctrl+Enter is ▶ as it is Generate on Forge's own
        // prompt boxes.
        this.on(nodes.prompt, "input", () => this.typedPrompt());
        this.watchPromptSize();
        this.on(nodes.prompt, "blur", () => this.writePrompt());
        this.on(nodes.prompt, "keydown", (event) => this.promptKey(event));
        // The row's own space, counted from the panel and not from the row:
        // the drag takes pointer capture, and a captured pointer's click lands
        // on the panel rather than on the header the press began in. See
        // `headerClick`.
        this.on(nodes.panel, "click", (event) => this.headerClick(event));

        // @media, @image and @video list the thread's pictures and videos
        // (mc_media.js), before the box's own keys: Enter chooses there -- in a
        // Conversation+ thread alone, where @ names are tools (2026-12-15: "That @
        // symbol to open up a tool is intended to only be used in the conversation+
        // mode"); in any other they are words.
        const panelView = () => (this.store && typeof this.store.snapshot === "function"
            ? this.store.snapshot() : null);
        withMedia(nodes.input, {
            whose: () => {
                const selection = (panelView() || {}).selection || {};
                return {character: selection.character || "", thread: selection.thread || ""};
            },
            holder: () => nodes.input.parentNode,
            quiet: () => !plusThread(panelView()),
        });
        this.on(nodes.input, "input", () => this.typed());
        this.on(nodes.input, "keydown", (event) => this.composerKey(event));
        this.on(nodes.input, "paste", (event) => this.paste(event));
        this.on(nodes.send, "click", () => this.send());
        this.on(nodes.stop, "click", () => this.stopReply());
        this.on(nodes.attach, "click", () => nodes.filePicker.click());
        this.on(nodes.filePicker, "change", () => {
            const files = Array.prototype.slice.call(nodes.filePicker.files || []);
            nodes.filePicker.value = "";
            this.pickFiles(files);
        });
        this.on(nodes.dictate, "click", () => this.dictate());
        this.on(nodes.readAloud, "click", () => this.toggleReadAloud());
        this.on(nodes.jump, "click", () => this.toLatest());
        this.on(nodes.transcript, "scroll", () => this.scrolledTranscript());
        // A change of size, of the transcript's box or of a message in it: the
        // transcript drawn again after a time with no box -- the panel put
        // away, the conversation folded, a menu or the docked settings in its
        // place -- when a reply that landed meanwhile could not be followed (a
        // box with no height has nowhere to scroll); the panel or the window
        // resized, turned or zoomed; a picture or a formula that grew. See
        // `transcriptShown`, and `observeRows` for the messages.
        if (typeof ResizeObserver === "function" && nodes.transcript) {
            const shown = new ResizeObserver(() => this.transcriptShown());
            shown.observe(nodes.transcript);
            this.transcriptSized = shown;
            this.observedRows = [];
            this.disposers.push(() => shown.disconnect());
        }
        // The reader's hand on the transcript, which holds it still and undocks
        // nothing by itself. See `holdTranscript`. Passive: nothing here
        // prevents a scroll.
        this.on(nodes.transcript, "wheel", (event) => this.wheelTranscript(event),
                {passive: true});
        this.on(nodes.transcript, "touchstart", (event) => this.touchTranscript(event, true),
                {passive: true});
        this.on(nodes.transcript, "touchmove", (event) => this.touchTranscript(event, false),
                {passive: true});
        // A press: on the scroll bar, before it is dragged; on a message,
        // before its actions open. Held until it is let go anywhere, and a
        // release the page was not told of -- a scroll bar that kept the
        // mouse to itself, a button let go outside the window -- is the next
        // move with no button down.
        this.on(nodes.transcript, "pointerdown", (event) => this.pressTranscript(event),
                {passive: true});
        this.on(window, "pointerup", () => this.releaseTranscript(), true);
        this.on(window, "pointercancel", () => this.releaseTranscript(), true);
        this.on(window, "pointermove", (event) => {
            if (this.transcriptPressed && event && event.pointerType !== "touch"
                && event.buttons === 0) {
                this.releaseTranscript();
            }
        }, true);
        this.on(window, "blur", () => this.releaseTranscript());
        // A key that reads back with nothing focused: the browser scrolls the
        // box last pressed, which can be the transcript, and the key goes to
        // the page rather than to it.
        this.on(window, "keydown", (event) => {
            if (event && unfocused(event.target) && readsBack(event)) this.holdTranscript();
        }, true);
        // A press on a reply's thinking box's header opens or shuts it, and is
        // no tap on the message: in the capture phase, ahead of `tapBubble`.
        this.on(nodes.transcript, "click", (event) => this.pressFold(event), true);
        // `scroll` does not bubble: a box's words scrolled, heard on the way down.
        this.on(nodes.transcript, "scroll", (event) => this.scrolledFold(event), true);
        // A tap on a message shows its actions. See `tapBubble`.
        this.on(nodes.transcript, "click", (event) => this.tapBubble(event));
        this.on(nodes.transcript, "keydown", (event) => this.bubbleKey(event));
        // A picture in a bubble arrives after the bubble does and grows it,
        // which moves the bottom out from under a reader who was at it. Caught
        // in the capture phase because `load` does not bubble.
        this.on(nodes.transcript, "load", () => this.followNow(), true);
        // The edge and the corner are one machine (`startResize`).
        [nodes.resize, nodes.corner].forEach((handle) => {
            if (!handle) return;
            this.on(handle, "keydown", (event) => this.resizeKey(event, handle));
            this.on(handle, "pointerdown", (event) => this.startResize(event, handle));
            this.on(handle, "lostpointercapture", (event) => this.endResize(event, true));
        });
        this.on(nodes.corner, "dblclick", () => this.resetSize());
        this.on(window, "pointermove", (event) => this.moveResize(event));
        this.on(window, "pointerup", (event) => this.endResize(event, false));
        this.on(window, "pointercancel", (event) => this.endResize(event, true));

        this.on(window, "resize", () => this.place());
        if (window.visualViewport) {
            this.on(window.visualViewport, "resize", () => this.place());
            this.on(window.visualViewport, "scroll", () => this.place());
        }
        this.on(window, "orientationchange", () => this.place());
        // The panel is placed from its own height, and its height changes with
        // nobody placing it: a message arrives, a picture in a bubble loads, a
        // tap opens a message's actions. Placed only on the events above, a
        // panel docked along the bottom grew downwards off the window, taking
        // the composer and Send with it. Observed rather than re-placed on
        // every render: a ResizeObserver reports after layout and only when
        // the box changed, so a reply streaming into a transcript that is
        // already at its full height and scrolling costs nothing.
        if (typeof ResizeObserver === "function") {
            const watched = new ResizeObserver(() => this.resized());
            watched.observe(nodes.panel);
            this.disposers.push(() => watched.disconnect());
        }
        // A panel with its buttons down one side (Transpose View) is as tall
        // as they are (`fitRail`, from `placeNow`), and they come and go with
        // nobody placing the panel: ▶ and 🎛 with the workspace, ✕ with Tap
        // Outside to Close, the workspace button with the conversation. Each
        // comes and goes by its `hidden`, which is what is heard; the panel's
        // own size does not change for it, so its observer above hears nothing.
        // Placing again where nothing moved changes nothing, so a header along
        // the top is placed again too rather than asked about.
        if (typeof MutationObserver === "function") {
            const buttons = new MutationObserver(() => this.place());
            buttons.observe(nodes.header, {attributes: true, attributeFilter: ["hidden"], subtree: true});
            this.disposers.push(() => buttons.disconnect());
        }
        // A tab bar down a side, which the launcher and the panel stand
        // beside (`besideRail`).
        this.watchBeside();
        // Nobody is mid-gesture across a hidden page or an unfocused window,
        // and a release that happened while we were not looking is never
        // coming. Coming back, the shell is checked over as well as the
        // conversation.
        this.on(document, "visibilitychange", () => {
            if (document.hidden) {
                this.cancelGestures();
                this.stopMemory();
                // Nothing held open while away: see `Store.sleep`.
                this.store.sleep();
                return;
            }
            this.heal();
            this.store.wake();
            if (this.state.panelOpen && !this._memoryBusy) this.readMemory();
            // LLM Studio's tab shown again with the page: one look at its
            // thread (`studioShown`).
            if (inLlmStudio(this.currentWorkspace())) this.studioShown();
        });
        this.on(window, "blur", () => this.cancelGestures());
        this.on(window, "focus", () => {
            this.heal();
            // Another of the moments the panel looks: coming back to this
            // window after doing something in another one -- LLM Studio in a
            // second tab, say. Rate-limited in the store.
            if (this.store && typeof this.store.look === "function") this.store.look();
            if (inLlmStudio(this.currentWorkspace())) this.studioShown();
        });
        this.on(window, "online", () => this.store.reconcile(true));
        this.on(window, "pageshow", (event) => {
            this.heal();
            // Restored from the back-forward cache: every connection the page
            // had was closed when it went in.
            this.store.reconcile(!!(event && event.persisted));
        });
        // Chrome freezes background tabs and thaws them later; a frozen page's
        // stream is as good as gone. `resume` is its word for "thawed".
        this.on(document, "resume", () => {
            this.heal();
            this.store.reconcile(true);
        });
        this.on(window, "pagehide", () => {
            this.cancelGestures();
            this.store.flushDrafts();
        });
        this.on(document, "keydown", (event) => this.documentKey(event), true);
        // The peeking tab bar's moment, renewed by what is done on it.
        ["pointerdown", "pointermove", "focusin", "keydown", "wheel"].forEach((type) => {
            this.on(document, type, (event) => this.notePeek(event), {capture: true, passive: true});
        });
        // The browser's full screen, which focus asks for and the browser can
        // end without asking anybody. Both names: Safari's are prefixed. See
        // `enterScreen`.
        ["fullscreenchange", "webkitfullscreenchange"].forEach((type) => {
            this.on(document, type, () => this.screenChanged());
        });
        ["fullscreenerror", "webkitfullscreenerror"].forEach((type) => {
            this.on(document, type, (event) => this.screenRefused(event));
        });
        // Another extension's dialog has taken the page. See `yieldTo`.
        this.on(document, FOREIGN_OVERLAY, (event) => this.yieldTo(event));
        // Voice Box took the microphone. See `audioFocusTaken`.
        this.on(document, AUDIO_FOCUS, (event) => this.audioFocusTaken(event));

        // Drawn once a frame, with the latest view. A streamed reply announces
        // every token, and each announcement used to redraw the panel on the
        // spot -- markdown, fingerprint, a layout read -- several times per
        // frame the screen could only show once. A hidden tab draws nothing
        // until it is looked at again.
        this.disposers.push(this.store.subscribeState((view) => {
            this.noteReady(view);
            this.pendingView = view;
            if (this.viewFrame) return;
            this.viewFrame = window.requestAnimationFrame(() => {
                this.viewFrame = 0;
                const latest = this.pendingView;
                this.pendingView = null;
                if (!latest) return;
                try {
                    this.render(latest);
                } catch (error) {
                    this.fault(error);
                }
            });
        }));
        this.disposers.push(this.host.subscribeNavigation((active) => this.navigated(active)));
        // LLM Studio's tab follows what this page writes to a thread: a
        // command accepted, a reply ended (`followInStudio`).
        if (typeof this.store.onThreadMoved === "function") {
            this.disposers.push(this.store.onThreadMoved((thread) => this.followInStudio(thread, "")));
        }
    };

    /** The host's selection moved, or was read again: what follows it. */
    Shell.prototype.navigated = function (active) {
        this.noteWorkspace(active);
        // LLM Studio's tab chosen: one look at its thread (`studioShown`).
        if (inLlmStudio(active) && !inLlmStudio(this.workspaceBefore)) this.studioShown();
        this.applyGenerate();
        this.watchFrames();
        this.applyDock();
        this.applyPrompt();
        this.applySuppression();
        this.renderWorkspaces();
        // Super focus is the WanGP tab's: a switch away puts the studio away
        // and what it put away back, keeping the wish, and focus follows the
        // switch as it always has; a switch back brings the studio again.
        if (this.studio && active && active !== this.studio.workspace) this.endStudio(true);
        if (this.state.focusEnabled && active && this.focus.isActive()
            && active !== this.focus.activeWorkspace()) {
            const moved = this.focus.moveTo(active, this.host);
            if (!moved.ok) {
                this.focusOff();
                this.say(moved.reason, "warn");
                this._save();
            } else if (moved.note) {
                this.say(moved.note, "warn");
            }
        }
        if (active) this.resumeStudio();
    };

    /** The box was typed into. It is the draft -- unless it holds an edit,
     *  and then it is the message: the draft is kept as it was and comes back
     *  when the edit ends. */
    Shell.prototype.typed = function () {
        this.store.setDraftText(this.nodes.input.value);
        this.grow();
    };

    /** The box grows as the words wrap, a line at a time, to COMPOSER_LINES
     *  lines of its own size -- the typing size, when one is chosen -- or
     *  COMPOSER_SHARE of the window, whichever is less (never under three
     *  lines), and scrolls past that. It was
     *  six lines of a fixed 20 pixels, which held a bigger typing size to
     *  four (2026-12-06: "If i type something that is long the input field
     *  should grow as it wraps text"). */
    Shell.prototype.grow = function () {
        const input = this.nodes.input;
        if (!input) return;
        input.style.height = "auto";
        const style = typeof window.getComputedStyle === "function"
            ? window.getComputedStyle(input) : null;
        const size = style ? parseFloat(style.fontSize) : NaN;
        const line = style ? parseFloat(style.lineHeight) : NaN;
        const lineHeight = line > 0 ? line : (size > 0 ? size * 1.4 : 20);
        // The box's own padding and border, as drawn: the rounded field LLM
        // Studio's look gave it (2026-12-07) has more of both than the 12
        // pixels once counted for them, which a browser that says nothing of
        // them still gets. The height is the border box's, so the words'
        // height has the border added to it.
        const edge = (name) => (style ? parseFloat(style[name]) || 0 : 0);
        const borders = edge("borderTopWidth") + edge("borderBottomWidth");
        const frame = edge("paddingTop") + edge("paddingBottom") + borders;
        // A window that says nothing of its height caps nothing.
        const tall = window.innerHeight || 0;
        const room = tall ? Math.max(lineHeight * 3, tall * COMPOSER_SHARE) : Infinity;
        const max = Math.round(Math.min(lineHeight * COMPOSER_LINES + (frame || 12), room));
        const wanted = input.scrollHeight + borders;
        input.style.height = Math.min(wanted, max) + "px";
        input.style.overflowY = wanted > max ? "auto" : "hidden";
    };

    // -- open, close, focus -------------------------------------------------- //

    // Exactly one of the launcher and the panel is on screen, and this is the
    // only function that says which. It is also the only one that has to know
    // that `hidden` alone is not enough here: the panel's own `display: flex`
    // is an author rule and beats the browser's `[hidden] { display: none }`,
    // which is why the stylesheet carries an explicit `[hidden]` rule scoped to
    // this root. Without it ✕ set an attribute and changed nothing visible.
    Shell.prototype.showOpen = function (open) {
        this.state.panelOpen = !!open;
        this.nodes.panel.hidden = !open;
        this.nodes.launcher.hidden = !!open;
        this.nodes.launcher.setAttribute("aria-expanded", String(!!open));
        if (!open) this.closeMenu();
        if (!open) this.closeTextSizes(false);
        this._save();
        this.placeNow();
        // The store looks now and then only while the panel is on screen.
        if (this.store && typeof this.store.setShown === "function") {
            this.store.setShown(!!open);
        }
        // Conversation+'s cards ask after a running job only while they show.
        if (this.cards) {
            if (open) this.cards.wake();
            else this.cards.sleep();
        }
        // Called again by every repair (`heal`), so it starts the reading only
        // when nothing is already asking or waiting to.
        if (open) this.applyGenerate();
        if (open) this.applyPrompt(true);
        if (open) this.watchFrames();
        else this.outsidePress = null;
        if (!open) this.stopMemory();
        else if (!this._memoryTimer && !this._memoryBusy) this.readMemory();
    };

    // -- WanGP's Generate --------------------------------------------------------- //

    /** Mini Paint NEO's WanGP bundle, when it offers `generate()`. */
    function wangp() {
        const bridge = window.minipaintWanGP;
        return bridge && typeof bridge.generate === "function" ? bridge : null;
    }

    /** Shown on the WanGP tab when Mini Paint NEO can press WanGP's Generate,
     * pressable once WanGP's page has answered; and on Txt2Img and Img2Img
     * while the tab has its Generate button. One button for all three: what
     * it last said belongs to the workspace it said it on, and goes when
     * another workspace shows -- WanGP's presses still in line are painted
     * again on return. */
    Shell.prototype.applyGenerate = function () {
        const button = this.nodes && this.nodes.generate;
        if (!button) return;
        const active = this.currentWorkspace();
        if (button.dataset.for !== active) {
            const before = button.dataset.for;
            button.dataset.for = active;
            if (before !== undefined) {
                window.clearTimeout(this._generateShown);
                delete button.dataset.state;
                delete button.dataset.count;
                button.removeAttribute("aria-busy");
                if (active === WANGP_WORKSPACE) this.paintGenerateLine();
            }
        }
        const forge = FORGE_GENERATE[active];
        if (forge) {
            button.hidden = !hostElement(forge.name + "_generate");
            if (button.hidden) return;
            const label = "Generate in " + forge.label;
            if (button.getAttribute("aria-label") !== label) button.setAttribute("aria-label", label);
            // Never locked: a press while a run is on is refused with the
            // reason, as Forge covers its own Generate then.
            button.disabled = false;
            if (!button.dataset.state) button.title = label;
            return;
        }
        const bridge = wangp();
        button.hidden = !bridge || active !== WANGP_WORKSPACE;
        if (button.hidden) return;
        if (button.getAttribute("aria-label") !== GENERATE_LABEL) {
            button.setAttribute("aria-label", GENERATE_LABEL);
        }
        let ready = false;
        try {
            const found = bridge.state();
            ready = !!(found && found.ready && found.queue);
        } catch (error) { /* not ready */ }
        // Never locked by presses in line: only WanGP not being there yet.
        button.disabled = !ready;
        if (!button.dataset.state) {
            button.title = ready ? GENERATE_LABEL : "WanGP is not loaded yet";
        }
    };

    /** The header's ▶: the tab's Generate on Txt2Img and Img2Img, WanGP's
     *  on the WanGP tab. */
    Shell.prototype.pressGenerate = function () {
        if (FORGE_GENERATE[this.currentWorkspace()]) return this.generateHere();
        return this.generateInWanGP();
    };

    /** Press the tab's own Generate, on Txt2Img or Img2Img: the page as it
     *  is, the settings docked in the panel or not. Not while the tab is
     *  generating: Forge covers its Generate with Interrupt and Skip then, so
     *  a person cannot press it, and neither does this -- the press is
     *  refused and says so, on the status line and for a moment on the
     *  button. Resolves with what was said. */
    Shell.prototype.generateHere = function () {
        const workspace = this.currentWorkspace();
        const forge = FORGE_GENERATE[workspace];
        if (!forge) return Promise.resolve(null);
        const generate = hostElement(forge.name + "_generate");
        let found;
        if (!generate) {
            found = {ok: false, message: "There is no " + forge.label + " Generate button on this page."};
        } else if (generating(forge.name) || generate.disabled) {
            found = {ok: false, message: forge.label + " is already generating."};
        } else {
            generate.click();
            found = {ok: true, message: "Generating in " + forge.label + "."};
        }
        this.tell(found.message, found.ok ? "info" : "warn");
        this.showGenerated(found.message, found.ok, workspace);
        return Promise.resolve(found);
    };

    /** Press WanGP's own Generate: the page as it is, started now when WanGP
     * is idle, added to its queue when it is busy.
     *
     * Every press counts and the button never locks. The bridge holds WanGP's
     * live form for one request at a time and answers a second with
     * QUEUE_BUSY until the first is confirmed, so presses line up here and
     * go to WanGP one after another; the button carries how many are still
     * to go. Resolves when this press has been answered. */
    Shell.prototype.generateInWanGP = function () {
        const bridge = wangp();
        if (!bridge) return Promise.resolve(null);
        const press = new Promise((resolve) => {
            (this._generateLine = this._generateLine || []).push(resolve);
        });
        this.paintGenerateLine();
        if (!this._generatePumping) {
            this._generatePumping = true;
            this.pumpGenerate();
        }
        return press;
    };

    /** Send the presses waiting in line, one at a time, until none is left. */
    Shell.prototype.pumpGenerate = function () {
        const next = () => {
            const line = this._generateLine || [];
            // Cleared in the same turn the line is found empty: a press that
            // lands after this starts the next pump, and one before it is
            // already in the line this one is reading.
            if (!line.length) {
                this._generatePumping = false;
                return Promise.resolve();
            }
            const resolve = line[0];
            // What was typed in the panel's prompt box reaches WanGP's page
            // before WanGP's Generate reads it. A prompt that could not be
            // written stops the press: generating with the one it replaced is
            // not what the press was for.
            const asked = this.settlePrompt().then((written) => {
                if (written && written.ok === false) return written;
                const bridge = wangp();
                return bridge ? bridge.generate() : null;
            });
            return asked.then((found) => found, () => null).then((found) => {
                line.shift();
                this.answerGenerate(found);
                resolve(found);
                return next();
            });
        };
        return next();
    };

    /** How many presses are still to go, on the button. */
    Shell.prototype.paintGenerateLine = function () {
        const button = this.nodes && this.nodes.generate;
        if (!button) return;
        // The line is WanGP's: on Txt2Img or Img2Img the button is theirs, and
        // the line is painted again when the WanGP tab is back.
        if (button.dataset.for !== undefined && button.dataset.for !== WANGP_WORKSPACE) return;
        const waiting = (this._generateLine || []).length;
        window.clearTimeout(this._generateShown);
        if (waiting) {
            button.dataset.state = "busy";
            button.setAttribute("aria-busy", "true");
            button.title = waiting > 1 ? "Sending " + waiting + " to WanGP\u2026"
                : "Asking WanGP\u2026";
        } else {
            button.removeAttribute("aria-busy");
        }
        if (waiting > 1) button.dataset.count = String(waiting);
        else delete button.dataset.count;
    };

    /** One press answered: said on the line and, once the line is empty, on
     * the button for GENERATE_SHOWN. */
    Shell.prototype.answerGenerate = function (found) {
        const ok = !!(found && found.ok);
        const said = ok
            ? (found.status === "started" ? "Generating in WanGP."
                : "Added to WanGP's queue.")
            : (found && found.message) || "WanGP did not take it.";
        this.tell(said, ok ? "info" : "warn");
        const button = this.nodes && this.nodes.generate;
        if (!button) return;
        if (!ok) this._generateFailed = said;
        this.paintGenerateLine();
        if ((this._generateLine || []).length) return;
        const failed = this._generateFailed;
        this._generateFailed = "";
        this.showGenerated(failed || said, !failed, WANGP_WORKSPACE);
    };

    // A right click on the launcher is ▶. Asked for: "the play /generate
    // button for text to image, image to image, and wan2gp works well, I want
    // to make a shortcut to this function, so when fly out menu is in button
    // state minimized, then a right click should invoke generate." And then,
    // from a phone and a remote session: "On remote, that right click is a
    // long press. So I need it to be correctly interpreted. Also add, if I
    // long hold on desktop, then it's the same function as generate. All in
    // all, I want to collect as many as possible "long holds" so I can
    // generate. No menu needed either when I long hold or right click, just
    // generate."
    //
    // So with the panel put away, every way of holding the launcher presses
    // what ▶ would press on this workspace (`pressGenerate`): its context menu
    // -- a mouse's right button, the keyboard's menu key, Ctrl and a press on
    // a Mac, a remote session's long press sent as a right click, a
    // touchscreen's own long press (`launcherMenu`) -- and a press that is held
    // HOLD_MS without moving, with a finger, a pen or a mouse's left button
    // (`startHold`), for the browsers and the remote sessions that send no
    // context menu for a hold. Whichever comes first takes the press: it
    // generates once, the drag it began ends, and the click after it opens
    // nothing; a press that moves first is a drag and generates nothing. The
    // launcher's context menu is never the browser's, here or on a workspace
    // with nothing to generate, where a hold does nothing. While a hold is
    // being made an accent ring closes in on the launcher (`data-holding`),
    // and a finger feels the moment it is taken; the answer shows on the
    // launcher for GENERATE_SHOWN -- the accent while WanGP is asked, green
    // for taken, red for refused, the words as its tooltip -- since the
    // status line is in the panel.

    /** A press went down on the launcher: the hold it may become. */
    Shell.prototype.startHold = function (event) {
        this.cancelHold();
        if (!event || this.state.panelOpen) return;
        const hold = this.hold = {
            pointerId: event.pointerId,
            type: event.pointerType || "",
            x: event.clientX,
            y: event.clientY,
            down: true,
            upAt: 0,
            timer: 0,
            ring: 0,
            state: "none",
        };
        // One finger, a pen's tip or a mouse's left button: a right button's
        // press is its context menu's, and a second finger is no hold.
        if (event.isPrimary === false) return;
        if (event.button !== undefined && event.button !== 0) return;
        if (!this.offersGenerate()) return;
        hold.state = "armed";
        hold.ring = window.setTimeout(() => {
            hold.ring = 0;
            this.showHolding(true);
        }, HOLD_RING_MS);
        hold.timer = window.setTimeout(() => {
            try {
                this.fireHold(hold);
            } catch (error) {
                this.fault(error);
            }
        }, HOLD_MS);
    };

    /** The held press moved: a drag, which no hold or context menu takes. */
    Shell.prototype.moveHold = function (event) {
        const hold = this.hold;
        if (!hold || !hold.down || !event || event.pointerId !== hold.pointerId) return;
        // A mouse's button let go where this page never heard it.
        if (event.pointerType === "mouse" && event.buttons === 0) {
            this.letGoHold(event);
            return;
        }
        if (hold.state === "fired" || hold.state === "moved") return;
        if (Math.abs(event.clientX - hold.x) < DRAG_THRESHOLD
            && Math.abs(event.clientY - hold.y) < DRAG_THRESHOLD) return;
        this.cancelHold();
        hold.state = "moved";
    };

    /** The held press came up, or the browser took it. */
    Shell.prototype.letGoHold = function (event) {
        const hold = this.hold;
        if (!hold || !hold.down || (event && event.pointerId !== hold.pointerId)) return;
        hold.down = false;
        hold.upAt = Date.now();
        if (hold.state === "armed") this.cancelHold();
    };

    /** The hold, if one is being made, made no longer: its time and its ring
     *  stopped. What it already did stands. `letGo` for the moments the press
     *  is over whether or not its release was heard -- a new press, the
     *  window lost, the page hidden; a release over WanGP's frame is the
     *  frame's, and never reaches this page. */
    Shell.prototype.cancelHold = function (letGo) {
        const hold = this.hold;
        if (!hold) return;
        if (hold.timer) window.clearTimeout(hold.timer);
        if (hold.ring) window.clearTimeout(hold.ring);
        hold.timer = 0;
        hold.ring = 0;
        if (hold.state === "armed") hold.state = "let go";
        if (letGo && hold.down) {
            hold.down = false;
            hold.upAt = Date.now();
        }
        this.showHolding(false);
    };

    /** The hold is taken: ▶ is pressed, once, and the press is spent -- no
     *  drag from it and no click after it. */
    Shell.prototype.fireHold = function (hold) {
        if (!hold || hold.state !== "armed") return false;
        if (hold.timer) window.clearTimeout(hold.timer);
        if (hold.ring) window.clearTimeout(hold.ring);
        hold.timer = 0;
        hold.ring = 0;
        hold.state = "fired";
        this.showHolding(false);
        if (hold.down) {
            if (this.drag && this.drag.pointerId === hold.pointerId) this.endDrag(null, true);
            this.suppressClick = true;
        }
        this.resetTaps();
        // The finger is over the ring: it feels the hold taken instead.
        if ((hold.type === "touch" || hold.type === "pen")
            && typeof navigator !== "undefined" && navigator && typeof navigator.vibrate === "function") {
            try {
                navigator.vibrate(12);
            } catch (error) { /* not allowed here */ }
        }
        return this.generateFromLauncher();
    };

    /** The launcher's context menu: never the browser's, and ▶ unless the
     *  press it belongs to has already generated or become a drag. */
    Shell.prototype.launcherMenu = function (event) {
        if (!event || this.state.panelOpen) return false;
        if (typeof event.preventDefault === "function") event.preventDefault();
        const hold = this.hold;
        const ours = !!(hold && (hold.down || Date.now() - hold.upAt < HOLD_TAIL_MS));
        if (ours && (hold.state === "fired" || hold.state === "moved")) return false;
        if (ours && hold.state === "armed") return this.fireHold(hold);
        if (ours) hold.state = "fired";
        return this.generateFromLauncher();
    };

    /** Is there a ▶ on this workspace for the launcher to press? */
    Shell.prototype.offersGenerate = function () {
        this.applyGenerate();
        const button = this.nodes && this.nodes.generate;
        return !!(button && !button.hidden);
    };

    /** Press what ▶ would press, from the launcher, and say the answer on it.
     *  False where there is nothing to press. */
    Shell.prototype.generateFromLauncher = function () {
        if (!this.offersGenerate()) return false;
        const button = this.nodes.generate;
        if (button.disabled) {
            const why = button.title || "Nothing to generate yet.";
            this.tell(why, "warn");
            this.showOnLauncher("failed", why);
            return true;
        }
        const workspace = this.currentWorkspace();
        this.showOnLauncher("busy", "Generating\u2026", true);
        Promise.resolve(this.pressGenerate()).then((found) => {
            const ok = !!(found && found.ok);
            let said = (found && found.message) || "";
            if (workspace === WANGP_WORKSPACE) {
                said = ok ? (found.status === "started" ? "Generating in WanGP."
                    : "Added to WanGP's queue.") : (said || "WanGP did not take it.");
            }
            this.showOnLauncher(ok ? "done" : "failed", said || (ok ? "Generating." : "Not generated."));
        });
        return true;
    };

    /** The ring that closes in on the launcher while a hold is being made. */
    Shell.prototype.showHolding = function (on) {
        const launcher = this.nodes && this.nodes.launcher;
        if (!launcher || !launcher.dataset) return;
        if (on) launcher.dataset.holding = "";
        else if (launcher.dataset.holding !== undefined) delete launcher.dataset.holding;
    };

    /** The launcher says what its right click did, for GENERATE_SHOWN (or
     *  until the answer, while `waiting`), the words as its tooltip, its own
     *  title put back after. */
    Shell.prototype.showOnLauncher = function (state, said, waiting) {
        const launcher = this.nodes && this.nodes.launcher;
        if (!launcher || !launcher.dataset) return;
        window.clearTimeout(this._launcherShown);
        if (launcher.dataset.generated === undefined) this._launcherTitle = launcher.title;
        launcher.dataset.generated = state;
        launcher.title = said;
        if (waiting) return;
        this._launcherShown = window.setTimeout(() => {
            delete launcher.dataset.generated;
            launcher.title = this._launcherTitle || "";
        }, GENERATE_SHOWN);
    };

    /** The last answer on the button for GENERATE_SHOWN -- green taken, red
     *  refused, the words as its tooltip -- when the button is still the one
     *  of the workspace that was answered. */
    Shell.prototype.showGenerated = function (said, ok, workspace) {
        const button = this.nodes && this.nodes.generate;
        if (!button) return;
        if (button.dataset.for !== undefined && button.dataset.for !== workspace) return;
        window.clearTimeout(this._generateShown);
        button.dataset.state = ok ? "done" : "failed";
        button.title = said;
        this._generateShown = window.setTimeout(() => {
            delete button.dataset.state;
            this.applyGenerate();
        }, GENERATE_SHOWN);
        this.applyGenerate();
    };

    // -- WanGP's prompt ----------------------------------------------------------- //
    //
    // Asked for from use: "text to image has an option in the flyout menu that
    // pulls in the entire configuration into the flyout. I want a very simple
    // version of this, but for wan2gp ... the ability to directly modify the
    // prompt from the flyout menu just like image generation in text to image,
    // but just the prompt." On the WanGP tab the settings button shows a box
    // holding WanGP's prompt -- the box WanGP generates from, the prompt
    // wizard's while that is on -- and what is typed in it is written into
    // WanGP's page as WanGP's own value, as if typed there. ▶ then generates
    // with it. WanGP's page is read afresh whenever the box is shown, and
    // again on the panel's beat when somebody has touched WanGP's form by
    // hand since; never while the box holds something WanGP has not got.

    /** Mini Paint NEO's WanGP bundle, when it reads and writes the prompt. */
    function wangpPrompt() {
        const bridge = window.minipaintWanGP;
        return bridge && typeof bridge.prompt === "function"
            && typeof bridge.setPrompt === "function" ? bridge : null;
    }

    /** Why WanGP's prompt cannot be had now, in words, or "" when it can. */
    function promptBlocked(bridge) {
        let found = null;
        try {
            found = bridge.state();
        } catch (error) { /* not loaded */ }
        if (!found || !found.ready) return "WanGP is not loaded yet.";
        if (found.prompt && found.prompt.offered === false) {
            return "Reinstall WanGP's bridge from the WanGP tab to edit its prompt here.";
        }
        return "";
    }

    /** The box, kept true to WanGP's page: shut with a reason while WanGP
     *  cannot be asked, read when it is shown (`fresh`) or when WanGP's form
     *  was touched by hand since the last answer. Nothing is asked while the
     *  panel is closed or showing something else, and nothing is asked again
     *  on the beat for an answer that has not changed -- a refusal included:
     *  one question per touch of WanGP's form, never one per beat. */
    Shell.prototype.applyPrompt = function (fresh) {
        const box = this.nodes && this.nodes.prompt;
        if (!box || !this.promptedNow || !this.state.panelOpen) return;
        const bridge = wangpPrompt();
        if (!bridge) return;
        const blocked = promptBlocked(bridge);
        if (blocked) {
            box.disabled = true;
            this.notePrompt(blocked);
            this._promptRead = null;
            return;
        }
        // Text typed here that WanGP has not got yet is the newer of the two:
        // the box stays open for it and nothing is read over it.
        if (this._promptDirty || this._promptSending) {
            box.disabled = false;
            return;
        }
        let touched = null;
        try {
            const found = bridge.state().prompt;
            touched = found && typeof found.touched === "number" ? found.touched : null;
        } catch (error) { /* read anyway */ }
        if (!fresh && this._promptRead !== null && this._promptRead === touched) return;
        this.readPrompt(touched);
    };

    /** Ask WanGP's page what its prompt is, and show it -- unless something
     *  typed here is still on its way there, which is newer. */
    Shell.prototype.readPrompt = function (touched) {
        const bridge = wangpPrompt();
        const box = this.nodes.prompt;
        if (!bridge || this._promptDirty || this._promptSending || this._promptReading) return;
        this._promptReading = true;
        let asked;
        try {
            asked = Promise.resolve(bridge.prompt());
        } catch (error) {
            asked = Promise.resolve(null);
        }
        asked.then((found) => found, () => null).then((found) => {
            this._promptReading = false;
            if (this._promptDirty || this._promptSending) return;
            if (found && found.ok) {
                this._promptRead = touched === undefined ? null : touched;
                box.disabled = false;
                if (box.value !== found.prompt) box.value = found.prompt;
                this.notePrompt(found.wizard ? "WanGP's prompt wizard is on: this is its box." : "");
                return;
            }
            const code = found && found.code;
            // Asked again when WanGP's form is touched, not on every beat. A
            // WanGP that answered "no" keeps the box shut; one that did not
            // answer in time keeps what the box shows and says so.
            this._promptRead = touched === undefined ? null : touched;
            if (code !== "RECEIVER_QUERY_TIMEOUT") box.disabled = true;
            this.notePrompt(code === "IFRAME_NOT_READY" ? "WanGP is not loaded yet."
                : code === "PROMPT_TOO_LONG" ? "WanGP's prompt is too long to edit here; edit it on the WanGP page."
                : (found && found.message) || "WanGP did not say what its prompt is.");
        });
    };

    // The box's height, the person's: what its corner was last dragged to,
    // remembered in this browser under a key of its own, like Free Float.
    Shell.prototype._promptHeightKey = function () {
        return "forge-assistant-wangp-prompt-height:" + (NS.basePath() || "/");
    };

    Shell.prototype._restorePromptHeight = function (box) {
        let found = "";
        try {
            found = window.localStorage.getItem(this._promptHeightKey()) || "";
        } catch (error) {
            found = "";
        }
        // A height in pixels and nothing else; the stylesheet's bounds hold it.
        if (/^\d{2,4}px$/.test(found) && box && box.style) box.style.height = found;
    };

    /** A drag of the box's corner is the browser writing the box's inline
     *  height; it is heard here and kept. Only read and remembered, never
     *  written back, so the observer cannot answer its own change. */
    Shell.prototype.watchPromptSize = function () {
        const box = this.nodes && this.nodes.prompt;
        if (!box || typeof ResizeObserver !== "function") return;
        let kept = box.style ? box.style.height : "";
        const observer = new ResizeObserver(() => {
            const height = box.style ? box.style.height : "";
            if (!height || height === kept) return;
            const px = Math.round(parseFloat(height));
            if (!(px >= 10 && px < 10000) || !/px$/.test(height)) return;
            kept = height;
            try {
                window.localStorage.setItem(this._promptHeightKey(), px + "px");
            } catch (error) { /* memory only; the box keeps its size until a reload */ }
        });
        observer.observe(box);
        this.disposers.push(() => observer.disconnect());
    };

    /** Typed in: written to WanGP's page once the keys go quiet. */
    Shell.prototype.typedPrompt = function () {
        this._promptDirty = true;
        window.clearTimeout(this._promptTimer);
        this._promptTimer = window.setTimeout(() => {
            this._promptTimer = 0;
            this.writePrompt();
        }, PROMPT_QUIET);
    };

    /** Write what the box holds into WanGP's page, if it holds anything
     *  WanGP has not got. One write at a time; text typed while one is on its
     *  way is written after it. Resolves with the last write's answer, or
     *  null when there was nothing to write. */
    Shell.prototype.writePrompt = function () {
        window.clearTimeout(this._promptTimer);
        this._promptTimer = 0;
        if (this._promptSending) return this._promptSending;
        const bridge = wangpPrompt();
        if (!this._promptDirty || !bridge) return Promise.resolve(null);
        const box = this.nodes.prompt;
        const text = box.value;
        this._promptDirty = false;
        let asked;
        try {
            asked = Promise.resolve(bridge.setPrompt(text));
        } catch (error) {
            asked = Promise.resolve(null);
        }
        this._promptSending = asked.then((found) => found, () => null).then((found) => {
            this._promptSending = null;
            if (!found || !found.ok) {
                // Kept as unsent, so no read puts WanGP's old prompt over it,
                // and said; the next keystroke, blur or ▶ tries again.
                this._promptDirty = true;
                const said = (found && found.message) || "WanGP did not take the prompt.";
                this.notePrompt(said);
                return {ok: false, message: "WanGP's prompt was not updated: " + said};
            }
            this.notePrompt(found.wizard ? "WanGP's prompt wizard is on: this is its box." : "");
            // Typed while that write was on its way: its own write now.
            if (this._promptDirty) return this.writePrompt();
            return found;
        });
        return this._promptSending;
    };

    /** Before WanGP's Generate reads the page: anything typed here written
     *  first. Resolves with the write's answer, or null when nothing was
     *  waiting; never rejects. */
    Shell.prototype.settlePrompt = function () {
        if (!this._promptDirty && !this._promptSending) return Promise.resolve(null);
        return this.writePrompt();
    };

    /** Ctrl+Enter (or Cmd+Enter) in the box: ▶. */
    Shell.prototype.promptKey = function (event) {
        if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey)) return;
        if (event.isComposing) return;
        event.preventDefault();
        event.stopPropagation();
        const button = this.nodes.generate;
        if (button && !button.hidden && !button.disabled) this.generateInWanGP();
    };

    /** The line under the box: why it is shut, or what went wrong. */
    Shell.prototype.notePrompt = function (text) {
        const note = this.nodes && this.nodes.promptNote;
        if (!note) return;
        if (note.textContent !== text) note.textContent = text;
        note.hidden = !text;
    };

    // -- what is free ----------------------------------------------------------- //

    /** Ask what is free now, paint it, and ask again MEMORY_EVERY after the
     * answer -- for as long as the panel is open and the page visible. */
    Shell.prototype.readMemory = function () {
        this.stopMemory();
        if (!this.state.panelOpen || document.hidden || !this.store
            || typeof this.store.request !== "function") return;
        // WanGP coming up or going away is said by nothing; the reading's
        // beat is when the button looks again, and the prompt box too, and
        // for a frame a tap outside may land in.
        this.applyGenerate();
        this.applyPrompt();
        this.watchFrames();
        const asked = this._memoryAsk = (this._memoryAsk || 0) + 1;
        this._memoryBusy = true;
        this.store.request(MEMORY_ROUTE, {deadline: MEMORY_DEADLINE})
            .then((found) => {
                if (asked === this._memoryAsk) this.paintMemory(found, true);
            }, () => {
                if (asked === this._memoryAsk) this.paintMemory(null, false);
            })
            .then(() => {
                if (asked !== this._memoryAsk) return;
                this._memoryBusy = false;
                if (!this.state.panelOpen || document.hidden) return;
                this._memoryTimer = window.setTimeout(() => this.readMemory(), MEMORY_EVERY);
            });
    };

    /** Stop asking. An answer already on its way is not painted. */
    Shell.prototype.stopMemory = function () {
        if (this._memoryTimer) window.clearTimeout(this._memoryTimer);
        this._memoryTimer = 0;
        this._memoryBusy = false;
        this._memoryAsk = (this._memoryAsk || 0) + 1;
    };

    /** The reading, or -- when the last ask failed -- the one before it, dimmer,
     * so a stale figure never passes for a live one. */
    Shell.prototype.paintMemory = function (found, fresh) {
        const node = this.nodes && this.nodes.reading;
        if (!node) return;
        if (fresh) {
            const said = memoryText(found);
            node.textContent = said.text;
            node.title = said.title;
            if (this.nodes.grip) this.nodes.grip.title = said.title;
            // The LoRA mode rides the same reading, for the ⋯ menu.
            if (found && found.lora && typeof found.lora === "object") this.loraRam = found.lora;
        }
        node.classList.toggle("forge-assistant-memory-stale", !fresh);
    };

    Shell.prototype.open = function () {
        this.showOpen(true);
        // The conversation opens at its latest message: asked for, "sometimes
        // when i open conversation mode it is not at the most recent message
        // by default. Lets fix this." A reader who had scrolled up before it
        // was put away comes back to the end; Jump to latest is for the rest.
        this.toLatest();
        // One of the moments the panel looks, because nothing is pushed to it
        // while no reply is on its way. See `Store.check`.
        this.store.check();
        this.store.clearUnread();
        // And asks after the RAM disk (docs/07 §88).
        if (window.mcRamDisk) window.mcRamDisk.opened();
        const input = this.nodes.input;
        if (input && !input.hidden) input.focus();
    };

    Shell.prototype.close = function () {
        this.showOpen(false);
        // Focus goes back to the control that opened it. A panel that closes
        // and leaves focus on the document is a panel a keyboard user has to
        // tab back to from the top of the page.
        this.nodes.launcher.focus();
    };

    Shell.prototype.launcherClick = function (event) {
        if (this.suppressClick) {
            // Only this gesture's click, and only once. A later keyboard
            // activation must not be swallowed by a drag or a hold that has
            // finished: a keyboard's click has `detail` 0, and a finger's hold
            // leaves no click behind in most browsers to take the flag away.
            // A drag also ends any press count it interrupted.
            this.suppressClick = false;
            if (event && event.detail) {
                this.resetTaps();
                event.preventDefault();
                return;
            }
        }
        this.tapLauncher(event);
    };

    /** The host's selection moved: remember the workspace it replaced, for
     * the launcher's double press. Only a move from one real workspace to
     * another counts -- a blank between two reads is not somewhere anybody
     * was.
     */
    Shell.prototype.noteWorkspace = function (active) {
        // Changing workspace is another of the moments the panel looks.
        if (active && this.activeWorkspace && active !== this.activeWorkspace
            && this.store && typeof this.store.check === "function") {
            this.store.check();
        }
        if (active) {
            if (this.lastWorkspace && active !== this.lastWorkspace) {
                this.previousWorkspace = this.lastWorkspace;
            }
            this.lastWorkspace = active;
        }
        // What it was, for what follows a move rather than a stay (`navigated`).
        this.workspaceBefore = this.activeWorkspace;
        this.activeWorkspace = active;
    };

    /** A press on the launcher, counted.
     *
     * One press opens the panel, two go back to the workspace before this
     * one, three turn focus on or off, four turn Super Focused on or off on
     * the WanGP tab (`pressFour`). The count is ours rather than the click's
     * `detail`, because `detail` follows the system's double-click setting
     * and does not count taps the same way on every touchscreen.
     *
     * Turning focus on acts at once, inside the third press, because it asks
     * for the browser's full screen and a browser grants that only to a press
     * that is still being handled; so does the fourth, which may turn focus
     * on too. Everything else waits for the window to pass with no further
     * press, since it may still become more: one, two, and a third that
     * would turn focus off (`pressThree`). A press after four starts a new
     * count.
     */
    Shell.prototype.tapLauncher = function (event) {
        // In focus mode with the tab bar hidden, any press on the launcher
        // shows it for a moment, whatever else the press goes on to do.
        this.peekBar();
        // A keyboard activation is one press, and nobody pressing Enter
        // expects to wait to find out whether they pressed it again.
        if (!event || !event.detail) {
            this.resetTaps();
            this.open();
            return;
        }
        const taps = (this.taps || 0) + 1;
        this.resetTaps();
        if (taps >= 4) {
            this.pressFour();
            return;
        }
        this.taps = taps;
        if (taps === 3) this.tapLeaving = this.pressThree() === "leaving";
        this.tapTimer = window.setTimeout(() => {
            const counted = this.taps;
            const off = this.tapLeaving;
            this.resetTaps();
            try {
                this.afterPresses(counted, off, () => this.open());
            } catch (error) {
                this.fault(error);
            }
        }, TAP_WINDOW);
    };

    /** Forget a half-counted launcher gesture. */
    Shell.prototype.resetTaps = function () {
        if (this.tapTimer) window.clearTimeout(this.tapTimer);
        this.tapTimer = 0;
        this.taps = 0;
        this.tapLeaving = false;
    };

    // -- the press counts ---------------------------------------------------- //
    //
    // The launcher and the header's space count presses the same way: two go
    // back to the workspace before this one, three turn focus on or off, four
    // turn Super Focused on or off on the WanGP tab. Asked for first as two and
    // three ("double tap to last tab, and triple tap to toggle focus"), then as
    // a cycle of two presses (docs/22 §3.39), and then, once the cycle had
    // taken going back away, as all three: "Let's make double tap switch to
    // last tab, triple tap open focus and 4 taps open super super focus"
    // (§3.40).

    /** The third press, inside it. Focus off: focus on, now, for the full
     *  screen's sake -- a fourth press only adds the studio to it. Focus on:
     *  nothing yet, because a fourth press means super focus, not out; the
     *  window's end turns focus off (`afterPresses`). Answers "focused" or
     *  "leaving". */
    Shell.prototype.pressThree = function () {
        if (this.focus.isActive()) return "leaving";
        this.toggleFocus();
        return "focused";
    };

    /** The fourth press, inside it: focus, and on the WanGP tab Super Focused
     *  on or off. Super focus goes back to focus; focus -- on before the
     *  gesture, or turned on by its third press -- goes to super focus where
     *  there is one, and stays focus where there is not, with the reason
     *  said where there is one to say. Answers the mode it is in. */
    Shell.prototype.pressFour = function () {
        if (!this.focus.isActive()) this.toggleFocus();
        if (!this.focus.isActive()) return "normal";
        if (this.studio) {
            this.endStudio();
            return "focused";
        }
        const refusal = this.studioRefusal();
        if (!refusal && this.enterStudio()) return "super";
        if (refusal && refusal !== "elsewhere") this.tell(refusal, "warn");
        return "focused";
    };

    /** The window passed after `counted` presses: one is `one` (the
     *  launcher's panel; on the header, the panel put away), two go back,
     *  and three that found focus on turn it off. */
    Shell.prototype.afterPresses = function (counted, leaving, one) {
        if (counted === 1) {
            if (typeof one === "function") one();
        } else if (counted === 2) {
            this.backToPrevious();
        } else if (counted === 3 && leaving && this.focus.isActive()) {
            this.toggleFocus();
        }
    };

    /** The Chat button: the conversation shown, or put away -- the whole of
     *  it, body and composer. What the accordion heading did. */
    Shell.prototype.toggleChat = function () {
        // With a menu up, Chat is the way back to the conversation: the menu
        // goes and the conversation shows, whether or not it was showing
        // before the menu took its place.
        const menuUp = !!(this.nodes.menu && !this.nodes.menu.hidden);
        if (menuUp) this.closeMenu();
        // Docked, Chat is the way to the conversation: the column goes back to
        // the page and the conversation shows. So it is from WanGP's prompt.
        if (this.dockedNow || this.promptedNow) {
            if (this.dockedNow) this.setDocked(this.currentWorkspace(), false);
            if (this.promptedNow) this.state.wangpPrompt = false;
            this.state.conversationExpanded = true;
            this.applyChat();
            this._save();
            this.toLatest();
            return;
        }
        this.state.conversationExpanded = menuUp ? true : !this.state.conversationExpanded;
        this.applyChat();          // which places the panel for its new size
        this._save();
        // Chat showing the conversation shows it at its latest message, as
        // opening the panel does.
        if (this.state.conversationExpanded) this.toLatest();
    };

    /** A click on the panel that began as a press on the header's own space
     * -- the grip, the padding, anything in the row that is not a control.
     *
     * Read from the press and not from the click's target, and listened for
     * on the panel and not on the header. The first version listened on the
     * header and never heard a thing: `startDrag` takes pointer capture on
     * the panel for the drag, and a captured pointer's click is dispatched
     * to the common ancestor of where the pointer went down and where it
     * came up -- the panel, once capture has moved the pointerup there. So
     * `startDrag` notes at pointerdown that the press began on the header's
     * space (`headerPress`; every new press clears it in `supersede`), and
     * the click, wherever it lands in the panel, is read against that. A
     * press on one of the row's buttons never starts a drag, so it never
     * counts; the tail of a drag is nobody's; and `detail` is 0 for a
     * keyboard activation, which no header has.
     */
    Shell.prototype.headerClick = function (event) {
        const pressed = !!this.headerPress;
        this.headerPress = false;
        if (this.suppressHeaderClick) {
            this.suppressHeaderClick = false;
            this.resetHeaderTaps();
            return;
        }
        if (!pressed || !event || !event.detail) return;
        this.tapHeader();
    };

    /** The launcher's quick actions, on the header's space: two presses go
     * back, three turn focus on or off, four turn Super Focused on or off.
     * "Just like the button." The launcher's pace and the launcher's counts
     * (`pressThree`, `pressFour`, `afterPresses`): a press belongs to the
     * gesture when it lands within TAP_WINDOW of the one before it, and what
     * turns focus on acts inside its own press. One press puts the panel
     * away, as the launcher's one press opens it.
     */
    Shell.prototype.tapHeader = function () {
        // Like the launcher: in focus mode with the tab bar hidden, a tap
        // here shows it for a moment, at once, whether or not more follow.
        this.peekBar();
        const taps = (this.headerTaps || 0) + 1;
        this.resetHeaderTaps();
        if (taps >= 4) {
            this.pressFour();
            return;
        }
        this.headerTaps = taps;
        if (taps === 3) this.headerLeaving = this.pressThree() === "leaving";
        this.headerTapTimer = window.setTimeout(() => {
            const counted = this.headerTaps;
            const off = this.headerLeaving;
            this.resetHeaderTaps();
            try {
                // One tap on the header's space puts the panel away: asked
                // for, "when fly out is open, let's make single tap of the
                // drag handle perform the minimize as well. So another way
                // back to the flyout button state." After the window, since
                // a second tap would mean going back.
                this.afterPresses(counted, off, () => {
                    if (this.state.panelOpen) this.putAway(true);
                });
            } catch (error) {
                this.fault(error);
            }
        }, TAP_WINDOW);
    };

    /** Forget a half-counted header gesture. */
    Shell.prototype.resetHeaderTaps = function () {
        if (this.headerTapTimer) window.clearTimeout(this.headerTapTimer);
        this.headerTapTimer = 0;
        this.headerTaps = 0;
        this.headerLeaving = false;
    };

    /** Back to the workspace before this one -- and, pressed again, forward to
     * the one just left, because that is now the one before. Through
     * `switchWorkspace`, so focus mode follows the switch rather than hiding
     * it, and Super Focused with it (`resumeStudio`). With nowhere to go back
     * to yet, nothing happens. Two presses, and the first entry of the
     * workspace menu (`workspaceItems`).
     */
    Shell.prototype.backToPrevious = function () {
        const back = this.previousWorkspace;
        if (!back) return Promise.resolve("");
        return this.switchWorkspace(back);
    };

    Shell.prototype.toggle = function () {
        if (this.state.panelOpen) this.close();
        else this.open();
    };

    // One press, both ways: focus and the browser's full screen go on
    // together and come off together. See `enterScreen`.
    // -- Super Focused ----------------------------------------------------------- //
    //
    // Four presses on the launcher or on the header's space, on Mini Paint
    // NEO's WanGP tab: focus with WanGP's page laid out as a studio -- since
    // Mini Paint's bridge 1.20.0 its prompt, the conversation (drawn into the
    // studio by forge_assistant_studio.js), its frames, sizes and LoRAs beside
    // its gallery, its queues and Generate (docs/22 §3.68) -- the panel put
    // away and the tab bar as focus keeps it (§3.68: it used to go too). Asked for
    // as "a wan2gp focused mode ... when i return out of it, everything and
    // all settings return (except updated prompt and gallery)" (docs/22
    // §3.39). The studio itself is WanGP's page, drawn by Mini Paint's bridge
    // (1.15.0); here it is one class on the focused panel (`focus.setStudio`),
    // which Mini Paint's tab hears. What super focus puts away -- the panel,
    // if it was open -- is noted when it starts and put back when it ends.
    //
    // It is focus, on the WanGP tab (§3.40: "treat super focus the same as
    // focus mode ... if I switch to another tab, then I'm still in focus
    // mode, but when I return back to wan2gp It should be in either focus or
    // super focus, whichever I left it off on"). A switch away puts the studio
    // away and the panel and the bar back, as for ordinary focus, and keeps
    // the wish (`studioKept`); a switch back to WanGP while focus lasts brings
    // the studio again (`resumeStudio`). It ends for good, the wish with it,
    // when focus ends -- three presses, Escape, the browser leaving full
    // screen -- or when four presses go back to ordinary focus.

    /** Whether super focus can be had here: "" when it can, "elsewhere" off
     *  the WanGP tab (nothing to say), or why not in words. A WanGP that is
     *  not loaded yet can have it: the page is laid out when it is ready. */
    Shell.prototype.studioRefusal = function () {
        const active = this.focus && this.focus.isActive() ? this.focus.activeWorkspace() : this.currentWorkspace();
        if (active !== WANGP_WORKSPACE) return "elsewhere";
        const bridge = window.minipaintWanGP;
        if (!bridge || typeof bridge.state !== "function") return "elsewhere";
        let found = null;
        try {
            found = bridge.state();
        } catch (error) { /* not loaded */ }
        if (found && found.ready && found.layout && found.layout.studio === false) {
            return "Reinstall WanGP's bridge from the WanGP tab for Super Focused mode.";
        }
        return "";
    };

    /** Super focus on: the studio's class on the focused panel, the panel put
     *  away and the tab bar with it, what was put away noted, and the wish
     *  kept for as long as focus lasts. */
    Shell.prototype.enterStudio = function () {
        if (!this.focus.setStudio(true)) return false;
        this.studio = {workspace: this.focus.activeWorkspace()};
        this.studioKept = true;
        this.state.studioReturn = {panelOpen: !!this.state.panelOpen};
        this.closeMenu();
        if (this.state.panelOpen) this.showOpen(false);
        this.endPeek();
        this.applyFocusBar();
        this.markStudio(true);
        this._save();
        this.place();
        return true;
    };

    /** Super focus off: the class off the panel and what it put away back.
     *  `keep` for a switch to another tab, which only puts the studio away
     *  until focus is back on the WanGP tab; without it the wish goes too.
     *  Focus itself is the caller's. */
    Shell.prototype.endStudio = function (keep) {
        if (!keep) this.studioKept = false;
        if (!this.studio) return false;
        const back = this.state.studioReturn || {};
        this.studio = null;
        this.state.studioReturn = null;
        if (this.focus) this.focus.setStudio(false);
        this.markStudio(false);
        this.applyFocusBar();
        // As it was before: a panel opened over the studio and left open goes
        // away again, one that was open comes back.
        if (typeof back.panelOpen === "boolean" && back.panelOpen !== !!this.state.panelOpen) {
            this.showOpen(back.panelOpen);
        }
        this._save();
        return true;
    };

    /** Focus back on the WanGP tab with super focus kept from earlier in
     *  this focus: the studio again. True when it came back. */
    Shell.prototype.resumeStudio = function () {
        if (!this.studioKept || this.studio || !this.focus || !this.focus.isActive()
            || this.focus.activeWorkspace() !== WANGP_WORKSPACE || this.studioRefusal()) return false;
        return this.enterStudio();
    };

    /** Whether super focus is on, written on the panel beside `focus`. */
    Shell.prototype.markStudio = function (on) {
        const panel = this.nodes.panel;
        if (panel && panel.dataset) panel.dataset.studio = on ? "on" : "off";
    };

    Shell.prototype.toggleFocus = function () {
        if (this.focus.isActive()) {
            this.focus.exit();
            this.focusOff();
            this._save();
            this.place();
            return;
        }
        if (this.refocus(this.host.getActiveWorkspace())) this.enterScreen();
    };

    /** Focus mode is off, whichever way it came to be.
     *
     * The toggle, Escape, a switch that could land nowhere, a covered
     * launcher, the browser leaving full screen: each used to write these
     * three lines itself. They are one place now because there is a fourth
     * -- the full screen that came with focus goes with it -- and a path that
     * forgot it would leave the browser full screen with the tab bar back.
     */
    Shell.prototype.focusOff = function () {
        // Super focus is focus too, and what it put away comes back with it.
        this.endStudio();
        this.state.focusEnabled = false;
        this.state.focusWorkspaceId = null;
        this.markFocus(false);
        this.endPeek();
        this.leaveScreen();
    };

    // -- a tap outside -------------------------------------------------------- //
    //
    // Asked for: "if the flyout menu is open, tapping anywhere outside of it
    // will close it. It should close back to the button state. Additionally,
    // the location of the flyout button when I tap out to close should be the
    // closest docked location. The docked locations are those when free float
    // is off, there are six of them. Dragging or scrolling outside of the open
    // fly out should have no impact, only tapping / clicking outside of it
    // should make it minimize to the flyout button. Make the new tap to close
    // function enabled / disabled via a new "..." menu entry".
    //
    // A tap is a press made outside the panel and let go about where it went
    // down (TAP_OUTSIDE_PX), the rule the theme's quick settings drawer goes
    // by: a scroll or a pinch is no tap -- a touch the browser takes for a
    // scroll is cancelled, a second finger is not primary -- a drag across
    // the page strays past the distance, a press on a scroll bar is a scroll,
    // a press that began in the panel is the panel's, and only what a person
    // did counts: the page's own events are synthetic, and a key between the
    // press and the release (a key that clicks a button) spends the press.
    //
    // And the tap is the panel's alone. Asked for once a tap outside closed
    // the panel and went on to land: "I want the first tap outside of an open
    // flyout menu to do nothing except close the flyout menu. Essentially,
    // catch all the taps and make flyout menu minimize action the priority.
    // This means I have to tap twice to do something outside of an open
    // flyout menu. Drag scroll should still work though." So a press outside
    // is taken from the page as it goes down (`holdBack`: cancelled, which
    // starts no focus, no selection, no native drag and no emulated mouse
    // events, and stopped, so nothing on the page hears it), and so are its
    // release, its emulated mouse events, its click and a long press's menu
    // (`holdTrail`). Nothing of a scroll is: the browser pans a finger's
    // press whatever its pointerdown says, its touchstart and touchmove are
    // left to the page, a cancelled press (the browser's scroll) leaves no
    // trail, the wheel is never touched, and a scroll bar's press is not
    // taken at all. A drag that is no scroll -- a slider, a selection, a
    // stroke on a canvas -- is the press's too, and does nothing while the
    // panel is open; but a picture or a link the browser drags of its own is
    // not cancelled, only stopped, so a gallery's picture can still be
    // dragged onto the settings column docked in the panel (§3.41) -- its
    // click is still taken, and its press focuses nothing that acts.
    //
    // Heard in the capture phase, before anything on the way can stop it, on
    // the window and in every frame on the page this document may reach:
    // Mini Paint NEO's WanGP tab is a frame on Forge's own origin, and a tap
    // in a frame never reaches this document (`watchFrames`).

    /** Did `event` happen outside the assistant? Its root (the panel, the
     *  launcher), a docked settings column and any dialog are not outside. */
    Shell.prototype.outsideOf = function (event) {
        const root = this.nodes && this.nodes.root;
        const target = event && event.target;
        const path = event && typeof event.composedPath === "function" ? event.composedPath() : null;
        if (root && (path && path.length ? path.indexOf(root) !== -1
            : !!(target && typeof root.contains === "function" && root.contains(target)))) {
            return false;
        }
        const node = target && target.nodeType === 1 ? target : (target && target.parentElement);
        return !(node && typeof node.closest === "function" && node.closest(NOT_OUTSIDE));
    };

    /** Was `event` a press on a scroll bar -- the page's or a box's? A press
     *  there scrolls, and a scroll is no tap. */
    function onScrollbar(event) {
        const target = event && event.target;
        if (!target || target.nodeType !== 1 || typeof target.getBoundingClientRect !== "function") {
            return false;
        }
        const doc = target.ownerDocument;
        const page = doc && doc.documentElement;
        if (page && (target === page || target === doc.body)) {
            return (page.clientWidth > 0 && event.clientX >= page.clientWidth)
                || (page.clientHeight > 0 && event.clientY >= page.clientHeight);
        }
        const box = target.getBoundingClientRect();
        const x = event.clientX - box.left - (target.clientLeft || 0);
        const y = event.clientY - box.top - (target.clientTop || 0);
        const across = target.scrollHeight > target.clientHeight && target.clientWidth > 0
            && x >= target.clientWidth && x < box.width - (target.clientLeft || 0);
        const along = target.scrollWidth > target.clientWidth && target.clientHeight > 0
            && y >= target.clientHeight && y < box.height - (target.clientTop || 0);
        return across || along;
    }

    /** An event taken from the page: its default cancelled, where it can
     *  be and `keep` does not say otherwise, and no listener after this one
     *  hearing it. */
    function holdBack(event, keep) {
        if (!keep && typeof event.preventDefault === "function" && event.cancelable !== false) {
            event.preventDefault();
        }
        if (typeof event.stopImmediatePropagation === "function") event.stopImmediatePropagation();
        else if (typeof event.stopPropagation === "function") event.stopPropagation();
    }

    /** Does a press on `event`'s target start the browser's own drag -- a
     *  picture, a link, anything `draggable`? Cancelling its press would
     *  stop the drag. */
    function dragsNatively(event) {
        const target = event && event.target;
        const node = target && target.nodeType === 1 ? target : (target && target.parentElement);
        const found = node && typeof node.closest === "function"
            ? node.closest("[draggable], img, a[href]") : null;
        return !!(found && found.draggable === true);
    }

    /** The press a tap outside would end, or none -- taken from the page
     *  (`holdBack`). `frame` says which document it was made in: a release
     *  ends only a press of its own document. */
    Shell.prototype.notePressOutside = function (event, frame) {
        this.outsidePress = null;
        this.outsideTrail = null;
        if (!this.state.tapToClose || !this.state.panelOpen || !event) return false;
        if (event.isTrusted === false || event.isPrimary === false) return false;
        if (event.button !== undefined && event.button !== 0) return false;
        if (!this.outsideOf(event) || onScrollbar(event)) return false;
        const drags = dragsNatively(event);
        this.outsidePress = {x: Number(event.clientX) || 0, y: Number(event.clientY) || 0,
                             frame: frame || null, pointerId: event.pointerId, spent: false,
                             drags};
        holdBack(event, drags);
        return true;
    };

    /** The release that ends a press made outside, taken from the page with
     *  it, and what follows it for a moment (`outsideTrail`); a tap puts the
     *  panel away, the launcher at its own place. True if it did. */
    Shell.prototype.tapOutside = function (event, frame) {
        const press = this.outsidePress;
        if (!press || !event || event.isTrusted === false) return false;
        if (press.frame !== (frame || null)) return false;
        if (press.pointerId !== undefined && event.pointerId !== undefined
            && event.pointerId !== press.pointerId) return false;
        this.outsidePress = null;
        holdBack(event);
        this.outsideTrail = {frame: press.frame, until: Date.now() + TAP_TRAIL_MS};
        // The switch is read at the press; turning it off spends the press.
        if (press.spent || !this.state.panelOpen) return false;
        const x = Number(event.clientX) || 0;
        const y = Number(event.clientY) || 0;
        if (Math.max(Math.abs(x - press.x), Math.abs(y - press.y)) > TAP_OUTSIDE_PX) return false;
        // A press just outside let go over the panel is no tap: a finger's
        // release is reported to where it went down.
        const panel = this.nodes.panel;
        if (!frame && panel && typeof panel.getBoundingClientRect === "function") {
            const box = panel.getBoundingClientRect();
            if (x >= box.left && x <= box.right && y >= box.top && y <= box.bottom) return false;
        }
        // Where and when the last tap outside put the panel away, for what
        // reads a double click after it: the browser counts this tap as the
        // pair's first click, and a pair whose first press only closed the
        // panel is a closing tap and a plain one (javascript/
        // model_chain_columns.js, on Forge's divider).
        this.lastTapOutside = {x, y, at: Date.now(), frame: frame || null};
        this.closeFromOutside();
        return true;
    };

    /** What a press outside is still followed by, taken from the page as
     *  the press was: while it is down, its emulated mouse events, a long
     *  press's menu and the selection or drag it would start; once let go,
     *  for TAP_TRAIL_MS, the rest -- a finger's touchend (cancelled, which
     *  sends no emulated mouse events and no click), its mouse events and
     *  the click, which ends the trail. True if `event` was taken. */
    Shell.prototype.holdTrail = function (event, frame) {
        if (!event || event.isTrusted === false) return false;
        const press = this.outsidePress;
        const trail = this.outsideTrail;
        const own = frame || null;
        if (press && press.frame === own) {
            // The browser's own drag starts from the press's mousedown.
            holdBack(event, press.drags && event.type === "mousedown");
            return true;
        }
        if (!(trail && trail.frame === own && Date.now() <= trail.until)) return false;
        if (event.type === "click") this.outsideTrail = null;
        holdBack(event);
        return true;
    };

    /** Put away by a tap outside: back to the launcher, at the launcher's
     *  own place (`putAway`). The tap put the keyboard's focus nowhere, so
     *  focus in the panel goes to the launcher, as the ✕ gives it. */
    Shell.prototype.closeFromOutside = function () {
        const panel = this.nodes.panel;
        const active = typeof document !== "undefined" ? document.activeElement : null;
        this.putAway(!!(panel && active && typeof panel.contains === "function"
                        && panel.contains(active)));
    };

    /** The panel back to the launcher, by a tap outside and by one tap on the
     *  header's space (`afterPresses`), which gives the launcher the
     *  keyboard's focus as the ✕ does -- the tap was the panel's own.
     *
     *  Nothing moves: the launcher shows at its own place and the panel keeps
     *  its own -- and the size a drag to an edge cut it to -- for the next
     *  time it opens. Asked for: "I want the flyout menu open state to stay
     *  put when opened and closed, as well as the button to stay in its
     *  position. They should keep their positions independently." Until
     *  then a put-away panel took the launcher to the resting place nearest
     *  itself and opened there next time (docs/22 §3.44). */
    Shell.prototype.putAway = function (focusLauncher) {
        this.showOpen(false);
        if (focusLauncher && this.nodes.launcher && typeof this.nodes.launcher.focus === "function") {
            this.nodes.launcher.focus();
        }
    };

    /** The ✕, shown only while a tap outside does not put the panel away:
     *  asked for, "when tap out to close is enabled, the x button in the
     *  flyout menu should be removed. The close action at that point is the
     *  tap out gesture." One tap on the header's space puts it away too, and
     *  from the keyboard Escape in the panel does (`documentKey`). */
    Shell.prototype.applyMinimize = function () {
        const button = this.nodes && this.nodes.minimize;
        if (button) button.hidden = !!this.state.tapToClose;
    };

    /** Where an anchor is as a free place: against the edges it names, or
     *  halfway across -- exactly the anchor's own pixels, the launcher's and
     *  the panel's alike, since a free place of 1 down is against the bottom
     *  (`floatPoint`, `anchorPoint`). */
    function anchorFraction(anchor) {
        const parts = String(anchor || DEFAULT_ANCHOR).split("-");
        return {x: parts[1] === "left" ? 0 : (parts[1] === "right" ? 1 : 0.5),
                y: parts[0] === "top" ? 0 : 1};
    }

    /** A tap outside, heard on `view` -- the window, or a frame's -- in the
     *  capture phase. */
    Shell.prototype.listenForTaps = function (view, frame) {
        this.on(view, "pointerdown", (event) => this.notePressOutside(event, frame), true);
        this.on(view, "pointerup", (event) => this.tapOutside(event, frame), true);
        // The browser took it for a scroll: no tap, and nothing follows.
        this.on(view, "pointercancel", () => { this.outsidePress = null; }, true);
        this.on(view, "keydown", () => {
            if (this.outsidePress) this.outsidePress.spent = true;
        }, true);
        ["mousedown", "mouseup", "click", "contextmenu", "selectstart"]
            .forEach((type) => this.on(view, type, (event) => this.holdTrail(event, frame), true));
        // Not passive: cancelled, a finger's touchend sends no click.
        this.on(view, "touchend", (event) => this.holdTrail(event, frame),
                {capture: true, passive: false});
    };

    /** Every frame on the page whose document this one may reach -- Mini
     *  Paint NEO's WanGP tab, on Forge's own origin -- heard for taps too,
     *  once each document, again when a frame loads another. A frame from
     *  another origin cannot be reached, and is left alone. Looked for when
     *  the panel opens, on a change of workspace and on the panel's beat. */
    Shell.prototype.watchFrames = function () {
        if (!this.state.tapToClose || !this.state.panelOpen) return 0;
        if (!document.querySelectorAll || typeof WeakSet !== "function") return 0;
        this.watchedFrames = this.watchedFrames || new WeakSet();
        this.watchedDocs = this.watchedDocs || new WeakSet();
        let heard = 0;
        Array.prototype.forEach.call(document.querySelectorAll("iframe"), (frame) => {
            if (!this.watchedFrames.has(frame)) {
                this.watchedFrames.add(frame);
                this.on(frame, "load", () => this.watchFrame(frame));
            }
            if (this.watchFrame(frame)) heard += 1;
        });
        return heard;
    };

    Shell.prototype.watchFrame = function (frame) {
        let view = null;
        try {
            view = frame.contentWindow;
            // Another origin's window answers nothing about its document.
            if (!view || !view.document) return false;
        } catch (error) {
            return false;
        }
        if (this.watchedDocs.has(view.document)) return true;
        try {
            this.listenForTaps(view, frame);
        } catch (error) {
            return false;
        }
        this.watchedDocs.add(view.document);
        return true;
    };

    // -- the tab bar in focus mode ------------------------------------------ //
    //
    // Focus keeps the workspace's own tab bar along the top of the window
    // (forge_assistant_focus.js): asked for once every tab was a button on it.
    // Shown above the workspace by default; the ⋯ menu's Tab Bar in Focus
    // hides it, and then a tap on the launcher or on the header's space
    // brings it over the workspace's top for a moment -- PEEK_MS, renewed by
    // anything done on it or on what goes with it (the theme's quick
    // settings), and held while it is pointed at or holds the keyboard's
    // focus. A tab pressed on it is the host's own, and focus follows it.
    // So does a drag of either, asked for: "Let's make that temporary show
    // also map to moving / dragging the flyout menu or button. So simply
    // jiggling the position of it will cause the tab bar to temporarily show
    // up, and then it will dismiss itself." The bar comes at the drag's first
    // move, is held while the drag lasts, and has its moment again from the
    // release (`moveDrag`, `peekHeld`, `endDrag`).

    Shell.prototype.applyFocusBar = function () {
        if (!this.focus || typeof this.focus.setBar !== "function") return;
        // Super focus keeps the bar as focus does -- shown while Tab Bar in
        // Focus is on, peeked at while it is off -- at the user's word: "super
        // focus today take over the whole screen, but i want it to now just
        // work like the current focus mode, so i can see the forge neo tab bar
        // (if enabled)" (docs/22 §3.68).
        this.focus.setBar(this.state.focusBar ? "shown" : (this.peekTimer ? "peek" : "hidden"));
    };

    Shell.prototype.setFocusBar = function (on) {
        this.state.focusBar = !!on;
        this._saveFocusBar();
        this.endPeek();
        this.applyFocusBar();
        this.tell(on ? "The tab bar shows above the workspace in focus mode."
            : "The tab bar is hidden in focus mode: a tap or a drag of the button or of the "
              + "panel's header shows it for a moment.", "info");
        return this.state.focusBar;
    };

    /** The bar over the workspace for a moment, when focus is on with the bar
     *  hidden and kept for this workspace; true if it peeks. */
    Shell.prototype.peekBar = function () {
        if (this.state.focusBar || !this.focus || typeof this.focus.setBar !== "function"
            || !this.focus.isActive() || !this.focus.keptBar()) return false;
        this.focus.setBar("peek");
        this.armPeek();
        return true;
    };

    Shell.prototype.armPeek = function () {
        if (this.peekTimer) window.clearTimeout(this.peekTimer);
        this.peekTimer = window.setTimeout(() => {
            this.peekTimer = 0;
            if (this.peekHeld()) this.armPeek();
            else this.endPeek();
        }, PEEK_MS);
    };

    /** Pointed at by a mouse, or holding a focus that shows -- the bar, or
     *  anything the page marked to go with it. A finger's tap leaves `:hover`
     *  on what it tapped and focus on the button it pressed, and either would
     *  hold the bar for good: so hover counts for a mouse alone, and focus
     *  only where the browser draws it (`:focus-visible`: the keyboard's, or a
     *  text box being typed in). And a drawer that goes with the bar, open --
     *  the theme's quick settings, its extra networks -- holds it for as long
     *  as it is drawn: the drawer is shown only while the bar is, and one
     *  opened from a peek went with the moment, under a hand searching or
     *  scrolling in it. Asked for: "I should be able to open extra networks
     *  in focus mode and be able to type / search, scroll, and investigate". */
    Shell.prototype.peekHeld = function () {
        // The launcher or the panel being dragged: the moment starts again
        // from the release.
        if (this.drag && this.drag.moved) return true;
        const kept = Array.prototype.slice.call(document.querySelectorAll("." + FOCUS_KEEP_CLASS));
        if (kept.some((node) => typeof node.getClientRects === "function"
                      && node.getClientRects().length > 0)) return true;
        const nodes = [this.focus.keptBar()].concat(kept);
        const active = document.activeElement;
        const matches = (node, selector) => {
            try {
                return !!node && typeof node.matches === "function" && node.matches(selector);
            } catch (error) {
                return false;
            }
        };
        const typing = matches(active, ":focus-visible");
        return nodes.some((node) => !!node
            && ((this.peekPointer === "mouse" && matches(node, ":hover"))
                || (typing && node.contains(active))));
    };

    Shell.prototype.endPeek = function () {
        if (this.peekTimer) window.clearTimeout(this.peekTimer);
        this.peekTimer = 0;
        if (this.focus && this.focus.barMode === "peek") this.applyFocusBar();
    };

    /** Something done on the peeking bar, or on what goes with it, renews the
     *  moment: a tab hunted for, a quick setting changed. Heard in the capture
     *  phase and passively, and asked nothing unless the bar is peeking. */
    Shell.prototype.notePeek = function (event) {
        if (event && event.pointerType) this.peekPointer = event.pointerType;
        if (!this.peekTimer) return;
        const target = event && event.target;
        if (!target || typeof target.closest !== "function") return;
        if (target.closest("." + FOCUS_BAR_CLASS + ", ." + FOCUS_KEEP_CLASS)) this.armPeek();
    };

    /** Whether focus is on, written on the panel for anything that draws
     *  from it. There is no Focus button to carry a pressed state any more;
     *  the header's space is the toggle, and a space has no state to show. */
    Shell.prototype.markFocus = function (on) {
        const panel = this.nodes.panel;
        if (panel && panel.dataset) panel.dataset.focus = on ? "on" : "off";
    };

    // Focus a workspace and do the bookkeeping: the panel's mark, what the
    // next session starts with, and the panel's own position, which is
    // measured against the focused box.
    //
    // Shared with the workspace picker, because entering focus and moving it
    // to another workspace are one operation with the same three outcomes --
    // refused, entered with a caveat, entered cleanly -- and only one of the
    // two used to report all three.
    Shell.prototype.refocus = function (id) {
        const found = this.focus.enter(id, this.host);
        if (!found.ok) {
            this.focusOff();
            this.say(found.reason, "warn");
            this._save();
            this.place();
            return false;
        }
        if (found.note) this.say(found.note, "warn");
        this.state.focusEnabled = true;
        this.state.focusWorkspaceId = id;
        this.markFocus(true);
        // Back on the WanGP tab with super focus kept: the studio again.
        this.resumeStudio();
        this._save();
        this.place();
        return true;
    };

    // -- the browser's full screen, with focus ------------------------------ //
    //
    // Focus takes the page's own chrome away -- the tab bar, a theme's header
    // and footer. Asked for alongside it: the browser's chrome as well, from
    // the same press. So the focus toggle -- three presses on the launcher or
    // on the header's space -- asks the browser for full screen when it turns
    // focus on, and ends it when it turns focus off.
    //
    // What goes full screen is the whole document, never the workspace. An
    // element in full screen is the only thing the browser draws -- the
    // assistant, a dialog, a toast, anything outside it would be gone, and
    // with the assistant gone so is the way out of focus. The document in
    // full screen is just the page with the browser's bars taken away, and
    // focus inside it works exactly as it does without.
    //
    // Only a full screen this shell asked for is ever ended by it. F11, a
    // video somebody made full screen, another extension's own: none of them
    // are its to end. And when the browser ends ours by its own means --
    // Escape, Android's back gesture, a switch of browser tab -- focus comes
    // off with it, so the toggle never says one thing while the screen shows
    // another.
    //
    // Where the page cannot have it -- iPhone Safari gives full screen to
    // videos and nothing else; a frame without `allowfullscreen` gives it to
    // nobody -- nothing is said and focus is what it always was.

    /** What is full screen now, under either of the API's names. */
    function screenElement() {
        return document.fullscreenElement || document.webkitFullscreenElement || null;
    }

    function screenExit() {
        const leave = document.exitFullscreen || document.webkitExitFullscreen;
        if (typeof leave !== "function") return;
        try {
            const left = leave.call(document);
            if (left && typeof left.catch === "function") left.catch(() => undefined);
        } catch (error) { /* the browser had already left it */ }
    }

    /** Ask for full screen, from inside the press that turned focus on.
     *
     * It has to be inside the press: a browser grants full screen only to a
     * page somebody has just interacted with, which is also why a reload
     * cannot bring it back. A reload has never brought focus back either, so
     * the two still start together.
     */
    Shell.prototype.enterScreen = function () {
        // Already ours, or already asked for and not yet answered. An answer
        // that never came -- a browser that neither granted nor refused -- is
        // not waited on for ever.
        if (this.screenOwned) return false;
        if (this.screenPending && Date.now() - this.screenPending < SCREEN_WAIT) return false;
        const page = document.documentElement;
        if (!page || !(document.fullscreenEnabled || document.webkitFullscreenEnabled)) {
            return false;
        }
        // Something else is full screen already -- F11 is not counted by the
        // API, so this is a video, or another extension's. Left alone, and
        // not claimed: turning focus off must not end it.
        if (screenElement()) return false;
        const request = page.requestFullscreen || page.webkitRequestFullscreen;
        if (typeof request !== "function") return false;
        let asked;
        try {
            // The unprefixed call takes options; Safari's prefixed one takes a
            // number, so it is given nothing. "hide" asks Android to put its
            // navigation bar away too -- the most of the screen it will give.
            asked = request === page.requestFullscreen
                ? request.call(page, {navigationUI: "hide"})
                : request.call(page);
        } catch (error) {
            return false;
        }
        this.screenPending = Date.now();
        if (asked && typeof asked.then === "function") {
            // The answer is read off the page rather than taken from the
            // promise, the same way the change event's is, so the two cannot
            // disagree about which of them came first. Settled either way,
            // it is no longer pending: a grant that was over before it was
            // read must not leave the next press waiting on it.
            asked.then(() => {
                this.screenChanged();
                this.screenPending = 0;
            }, () => this.screenRefused());
        }
        return true;
    };

    /** The browser said no: a frame without `allowfullscreen`, a press it did
     *  not count, a setting. Focus stands on its own.
     *
     * The error event is fired at whichever element asked, and bubbles: a
     * video's refusal is the video's, and must not cancel a request of ours
     * that is still waiting for its answer.
     */
    Shell.prototype.screenRefused = function (event) {
        const target = event && event.target;
        if (target && target !== document && target !== document.documentElement) return;
        this.screenPending = 0;
    };

    /** End the full screen that came with focus -- if it is still ours. */
    Shell.prototype.leaveScreen = function () {
        // A request still in flight is dealt with when it is answered: see
        // `screenChanged`, which finds focus off and gives the screen back.
        if (!this.screenOwned) return;
        // Cleared first, so the change this causes is not taken for the
        // browser ending it.
        this.screenOwned = false;
        // Something is full screen on top of the page -- a video -- and ending
        // it would end the thing being watched. The page's full screen goes
        // when that one does, by the browser's own means.
        if (screenElement() !== document.documentElement) return;
        screenExit();
    };

    /** The browser's full screen changed: granted, ended, or stacked on. */
    Shell.prototype.screenChanged = function () {
        const now = screenElement();
        const page = document.documentElement;
        if (this.screenPending && now === page) {
            this.screenPending = 0;
            if (this.state.focusEnabled) {
                this.screenOwned = true;
                return;
            }
            // Focus came off while the browser was deciding. The answer is to
            // a question nobody is asking any more.
            screenExit();
            return;
        }
        if (now || !this.screenOwned) return;
        // Ended by the browser -- Escape, a back gesture, a switch of tab.
        // Focus follows it off, so the toggle and the screen agree.
        this.screenOwned = false;
        if (!this.state.focusEnabled) return;
        this.focus.exit();
        this.focusOff();
        this._save();
        this.place();
    };

    // -- menus --------------------------------------------------------------- //

    /** The menu under one of the header's buttons: open it, or if it is
     *  this button's menu that is open, close it. `owner` is the button;
     *  `which` (in `showMenu`) is the list showing, which for the ⋯ menu may
     *  be one of its submenus. */
    Shell.prototype.toggleMenu = function (which) {
        const menu = this.nodes.menu;
        if (!menu.hidden && menu.dataset.owner === which) {
            this.closeMenu();
            return;
        }
        menu.dataset.owner = which;
        this.showMenu(which);
        this.nodes.picker.setAttribute("aria-expanded",
                                       String(which === "workspaces"));
        this.nodes.utilities.setAttribute("aria-expanded",
                                          String(which === "utilities"));
        // The assistant's own menus are one-at-a-time with each other and with
        // nothing else: LLM Studio's seven sheets are exempt in both directions
        // (specification 15.2). What is registered is a closer for the *menu* --
        // registering the shell itself would make "close the menus" close the
        // panel.
        this.host.openOnly(this.menuHandle);
    };

    /** Draw one list in the menu's box: the workspaces, the ⋯ menu, or one
     *  of the ⋯ menu's submenus. A submenu replaces the list rather than
     *  opening beside it -- there is no room beside a panel on a phone, and
     *  a list that is a level down says so with a Back entry at its head. */
    Shell.prototype.showMenu = function (which) {
        const menu = this.nodes.menu;
        menu.innerHTML = "";
        menu.dataset.which = which;
        const items = which === "workspaces" ? this.workspaceItems()
            : (which === "threads" ? this.threadItems()
                : (which === "emotion" ? this.emotionItems()
                    : (which === "start" ? this.startItems()
                        : (which === "context" ? this.contextItems()
                            : (which === "injection" ? this.injectionItems()
                                : (which === "transpose" ? this.transposeItems()
                                    : (which === "more" ? this.moreItems()
                                        : (which === "pictures" ? this.pictureItems()
                                            : (which === "text-size" ? this.textSizeItems()
                                                : this.utilityItems())))))))));
        items.forEach((item) => menu.appendChild(item));
        menu.appendChild(this.cancelItem());
        menu.hidden = false;
        this.applyMenu(true);
    };

    /** A menu takes the conversation's place -- or the workspace row's, when
     * the conversation is collapsed -- and gives it back when it closes.
     *
     * It used to be fixed to the window beside the panel, so that a panel
     * that clips its contents could not cut a long list off. Asked for
     * instead: "make it so that the ⋯ menu and any future menu land within
     * our view, simply replacing what would have been the window for the
     * conversation and user prompt". So the body, or the row, is hidden while
     * a menu is up and the menu is an ordinary child of the panel's column
     * that scrolls inside the panel's height, and the panel is placed again
     * for its new size, so one docked along the bottom grows upwards.
     * `hidden` on the body, as `applyChat` does it: it leaves the
     * accessibility tree, so a screen reader in the menu is in the menu. A
     * node that is not there is not hidden -- the menus are built before
     * the conversation is. */
    Shell.prototype.applyMenu = function (open) {
        const nodes = this.nodes;
        if (nodes.panel && nodes.panel.classList) {
            nodes.panel.classList.toggle("forge-assistant-menu-open", !!open);
        }
        if (open) {
            this.closeTextSizes(false);
            if (nodes.body) nodes.body.hidden = true;
            if (nodes.workspaces) nodes.workspaces.hidden = true;
            if (nodes.dock) nodes.dock.hidden = true;
            if (nodes.wangp) nodes.wangp.hidden = true;
            this.place();
            return;
        }
        const docked = !!this.dockedNow;
        const prompted = !!this.promptedNow;
        const expanded = !!this.state.conversationExpanded && !docked && !prompted;
        if (nodes.body) nodes.body.hidden = !expanded;
        if (nodes.workspaces) nodes.workspaces.hidden = expanded || docked || prompted;
        if (nodes.dock) nodes.dock.hidden = !docked;
        if (nodes.wangp) nodes.wangp.hidden = !prompted;
        if (!expanded && !docked && !prompted) this.renderWorkspaces();
        this.place();
    };

    // Every menu ends with a way out that chooses nothing.
    //
    // Escape closes them, and so does opening the other one, and so would a
    // press on the button that opened it. None of that is any use to a thumb:
    // a phone has no Escape key, and the two header buttons are a small target
    // beside a menu that is covering them. So once a menu was open the only
    // obvious way past it was to pick something from it, and a menu you cannot
    // leave without committing is a menu people learn not to open.
    //
    // Added here rather than in each builder, so a menu added later cannot
    // forget it.
    Shell.prototype.cancelItem = function () {
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-cancel",
                             "Cancel");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.addEventListener("click", () => this.closeMenu());
        return item;
    };

    Shell.prototype.closeMenu = function () {
        const menu = this.nodes.menu;
        if (!menu) return false;
        const had = !menu.hidden;
        menu.hidden = true;
        menu.dataset.which = "";
        menu.dataset.owner = "";
        this.nodes.picker.setAttribute("aria-expanded", "false");
        this.nodes.utilities.setAttribute("aria-expanded", "false");
        // The conversation, or the row, back in the menu's place.
        if (had) this.applyMenu(false);
        return had;
    };

    Shell.prototype.workspaceItems = function () {
        const active = this.host.getActiveWorkspace();
        const workspaces = this.host.listWorkspaces();
        return this.backItems(workspaces, active).concat(workspaces.map((workspace) => {
            const item = element("button", "forge-assistant-menu-item", workspace.label);
            item.type = "button";
            item.setAttribute("role", "menuitem");
            // The highlight follows the host's selection, not this click. A
            // switch made anywhere else -- a header button, another extension's
            // Send-to -- has to move it too.
            item.setAttribute("aria-current", String(workspace.id === active));
            item.disabled = !workspace.available;
            item.addEventListener("click", () => {
                item.classList.add("forge-assistant-pending");
                // The menu closes on the press, not on the confirmation. A
                // menu held open until the host confirms is a menu that stays
                // open for ever the moment the confirmation does not arrive --
                // and it did not, because the watchdog rejects after four
                // seconds on any page whose tab bar this adapter reads
                // differently from the way it expected to.
                //
                // Nothing is lost by closing early: the highlight follows the
                // host's own selection rather than this press, so a switch
                // that fails is visible in the picker next time it is opened,
                // and it is reported in the status line here and now.
                this.closeMenu();
                this.switchWorkspace(workspace.id);
            });
            return item;
        }));
    };

    /** Back to the workspace before this one, first in the list: what two
     *  presses on the launcher did before they became the mode cycle. Only
     *  while there is one to go back to, and it can be opened. */
    Shell.prototype.backItems = function (workspaces, active) {
        const back = this.previousWorkspace;
        const found = back && back !== active ? workspaces.find((workspace) => workspace.id === back) : null;
        if (!found || !found.available) return [];
        const item = element("button", "forge-assistant-menu-item forge-assistant-back-workspace",
                             "Back to " + found.label);
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.title = "The workspace before this one";
        item.addEventListener("click", () => {
            this.closeMenu();
            this.backToPrevious();
        });
        return [item];
    };

    // Switching workspace, with focus mode taken into account.
    //
    // Focus hides every panel but the one it is filling, and it hides them
    // with `display: none !important` -- which beats the inline
    // `display: block` Gradio writes on the panel it has just switched to. So
    // with focus on, pressing a tab button changed the host's selection and
    // changed nothing on the screen: the destination stayed hidden, the old
    // workspace stayed fixed to the viewport, and `getActiveWorkspace()` --
    // which answers with the panel that is *showing* -- went on naming the
    // focused one. The switch could not even be observed, so the confirmation
    // watchdog ran its four seconds out and reported that the workspace had
    // not opened. What that looked like is a picker that refuses to move until
    // focus mode is turned off.
    //
    // So focus comes off for the switch and goes back on at the destination.
    // Off first, because the host cannot show a panel this code is hiding;
    // back on afterwards, because somebody in focus mode who asks for another
    // workspace is asking for that workspace, not for the end of focus mode.
    // And back on at the *old* one if the switch fails, because a switch that
    // did not happen should not cost focus mode either.
    Shell.prototype.switchWorkspace = function (id) {
        const focused = this.focus.isActive() ? this.focus.activeWorkspace() : "";
        // Super focus kept, put away for the switch: `refocus` brings it back
        // if the switch lands on WanGP again.
        if (this.studio && id !== this.studio.workspace) this.endStudio(true);
        if (focused) this.focus.exit();
        return this.host.activateWorkspace(id).then(() => {
            if (focused) this.refocus(id);
            return id;
        }).catch((error) => {
            if (focused) this.refocus(focused);
            this.say(error.message || "That workspace did not open.", "warn");
            return "";
        });
    };

    /** The Threads submenu: the character's threads, the one the panel is on
     *  marked, under a Back entry to the ⋯ menu. */
    Shell.prototype.threadItems = function () {
        const view = this.store.snapshot();
        const conversation = view.conversation || {};
        // Conversation+'s threads are a bank of their own, listed in its room
        // (2026-12-10); the one the panel is on stays, whatever it is.
        const threads = (conversation.threads || []).filter((thread) =>
            !thread.plus || thread.thread_id === view.selection.thread);
        const character = view.selection.character;
        const items = [this.backItem(),
                       this.groupLabel(character ? "Threads \u00b7 " + character : "Threads")];
        if (!threads.length) {
            items.push(element("p", "forge-assistant-menu-empty",
                               "No threads yet. Start one with New thread."));
            return items;
        }
        return items.concat(threads.map((thread) => {
            const item = element("button", "forge-assistant-menu-item", thread.title);
            item.type = "button";
            item.setAttribute("role", "menuitem");
            // Pinned in LLM Studio's Threads (a favourite, listed first): the
            // mark is the stylesheet's, never a character in the button --
            // the host's theme swaps a button's emoji for an icon, words and all.
            if (thread.pinned) {
                item.classList.add("forge-assistant-thread-pinned");
                item.setAttribute("aria-label", "Pinned: " + thread.title);
            }
            item.setAttribute("aria-current",
                              String(thread.thread_id === view.selection.thread));
            item.addEventListener("click", () => {
                this.closeMenu();
                this.store.select(view.selection.character, thread.thread_id);
                // And the tab with it: the two are one conversation.
                this.openInStudio(thread.thread_id);
            });
            return item;
        }));
    };

    /** The ⋯ menu, in four groups.
     *
     * It was one flat list, and it grew one entry at a time until a phone
     * showed nine things with nothing to say which were about the
     * conversation and which about the panel. Grouped now, by what an entry
     * acts on, and the groups are in the order they are reached for:
     *
     *   Chat -- the conversation: a new one, the thread list (one level down,
     *   because it is a list of its own), the system prompt. Headed by the
     *   character's name, because the line under the header that used to
     *   say who the panel is talking to is gone, and this is where it went.
     *
     *   Composer -- what goes with a message and what a reply's button does:
     *   Auto Attach and Send to Generate, the two switches.
     *
     *   Panel -- the panel itself: Free Float, the tab bar in focus, a tap
     *   outside putting it away, and the launcher's look.
     *
     *   Models -- the host's utilities, which give a graphics card back and
     *   are last because they are not what anybody wants to hit on the way to
     *   something else.
     *
     * The switches are the shell's own preferences, so they are added here
     * rather than in the host's list of utilities, which is about things the
     * *host* can be asked to do.
     */
    Shell.prototype.utilityItems = function () {
        const character = this.store.snapshot().selection.character;
        // The Chat group in the order of LLM Studio's Conversation pop-up
        // (2026-12-05): a new thread, every thread, the system prompt, and
        // More -- Emotion, Context and Injection a level down. Generation
        // stays in LLM Studio: the panel's replies use the thread's settings,
        // its thinking included ("no Generation submenu").
        const items = [this.groupLabel(character ? "Chat \u00b7 " + character : "Chat"),
                       this.newChatItem(), this.threadsItem()];
        if (NS.systemEditor) items.push(this.systemPromptItem());
        // Conversation+ on or off for the thread (javascript/forge_assistant_plus.js).
        if (NS.plus && typeof NS.plus.threadItem === "function") {
            try {
                const plus = NS.plus.threadItem(this);
                if (plus) items.push(plus);
            } catch (error) {
                console.warn("Forge Assistant: Conversation+'s switch could not be drawn", error);
            }
        }
        items.push(this.moreItem());
        items.push(this.groupLabel("Composer"), this.autoAttachItem(), this.picturesItem(),
                   this.sendToGenerateItem());
        // Conversation+'s Snapshot as macro, on Txt2Img, Img2Img and WanGP
        // (javascript/forge_assistant_plus.js; docs/28).
        if (NS.plus && typeof NS.plus.menuItems === "function") {
            try {
                items.push(...NS.plus.menuItems(this, this.currentWorkspace()));
            } catch (error) {
                console.warn("Forge Assistant: Conversation+'s menu entry could not be drawn", error);
            }
        }
        items.push(this.groupLabel("Panel"), this.textSizeItem(), this.floatItem("launcher"),
                   this.floatItem("panel"), this.focusBarItem(),
                   this.tapToCloseItem(), this.transposeItem());
        if (NS.look) items.push(this.customizeItem());
        const utilities = this.host.listUtilities();
        // Models: where the loaded LoRA's originals live, then whatever the
        // host offers to unload. The group is always there now that the
        // LoRA switch is in it.
        items.push(this.groupLabel("Models"));
        items.push(...this.loraRamItems());
        return items.concat(utilities.map((utility) => {
            const item = element("button", "forge-assistant-menu-item", utility.label);
            item.type = "button";
            item.setAttribute("role", "menuitem");
            if (utility.title) item.title = utility.title;
            item.disabled = !utility.enabled;
            item.addEventListener("click", () => {
                this.closeMenu();
                if (utility.kind === "unload") this.unload(utility.scope, utility.label);
                else if (typeof utility.invoke === "function") utility.invoke();
            });
            return item;
        }));
    };

    /** A group's heading. Not an entry: nothing to press, nothing a screen
     *  reader offers as a choice -- `role="presentation"` keeps it out of the
     *  menu's list of items while it stays on the screen for the eye. */
    Shell.prototype.groupLabel = function (text) {
        const label = element("div", "forge-assistant-menu-group", text);
        label.setAttribute("role", "presentation");
        return label;
    };

    /** The way up from a submenu: back to the ⋯ menu's own list, or to the
     *  list it was opened from (`to`: More's three go back to More). */
    Shell.prototype.backItem = function (to) {
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-menu-back",
                             "\u2039 Back");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.addEventListener("click", () => this.showMenu(to || "utilities"));
        return item;
    };

    /** A line under an entry's name saying what it holds or does: the
     *  stylesheet sets it on a line of its own, quieter than the name. */
    function menuSubtitle(item, text) {
        item.appendChild(element("span", "forge-assistant-menu-sub", text));
        return item;
    }

    /** Into More: Emotion, Context and Injection, a level down as in LLM
     *  Studio's pop-up. */
    Shell.prototype.moreItem = function () {
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu "
                             + "forge-assistant-more-item", "More");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        item.title = "This thread's emotion, its context window and its injected words";
        menuSubtitle(item, "Emotion, Context, Injection");
        item.addEventListener("click", () => this.showMenu("more"));
        return item;
    };

    /** The More submenu: Back, then Emotion, Context and Injection, each
     *  saying what it has in force, each opening its own submenu, whose Back
     *  comes here. */
    Shell.prototype.moreItems = function () {
        return [this.backItem(), this.emotionItem(), this.contextItem(), this.injectionItem()];
    };

    /** Into the Threads submenu. The chevron after the word is the
     *  stylesheet's, so the label stays the label. */
    Shell.prototype.threadsItem = function () {
        const view = this.store.snapshot();
        const character = view.selection.character;
        const threads = ((view.conversation && view.conversation.threads) || []).filter((thread) =>
            !thread.plus || thread.thread_id === view.selection.thread);
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu",
                             "Threads");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        item.disabled = !character;
        item.title = character
            ? (threads.length ? "Choose one of " + character + "\u2019s threads"
                : "No threads yet")
            : "Choose a conversation first";
        item.addEventListener("click", () => this.showMenu("threads"));
        return item;
    };

    // -- the thread's emotion ---------------------------------------------- //
    //
    // A line from a shared list -- Oobabooga's character bias -- that starts
    // the character's next reply in this thread and is never in it (the
    // server's mc_llm_emotions). Chosen per thread, Off in a new one; the list
    // is added to and deleted from here or in LLM Studio.

    const EMOTION_TRASH = '<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true" '
        + 'focusable="false" fill="none" stroke="currentColor" stroke-width="2" '
        + 'stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/>'
        + '<path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/></svg>';

    /** The word of a line, for the pill: "*I am so happy*" is "happy". */
    function emotionWord(line) {
        const plain = String(line || "").replace(/\*/g, "").trim();
        const found = /^I am (?:so )?(.+)$/i.exec(plain);
        return found ? found[1] : plain;
    }
    NS.emotionWord = emotionWord;

    function shownEmotion(view) {
        const shown = (view && view.conversation && view.conversation.conversation) || {};
        return String(shown.emotion || "");
    }

    /** Into the Emotion submenu, saying which line is on. */
    Shell.prototype.emotionItem = function () {
        const view = this.store.snapshot();
        const on = shownEmotion(view);
        // The word is the entry's own text; the dot (placed in the check
        // column) and the line that is on come after it.
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu "
                             + "forge-assistant-emotion-item", "Emotion");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        const dot = element("span", "forge-assistant-emotion-dot");
        dot.dataset.on = String(!!on);
        item.appendChild(dot);
        item.appendChild(element("span", "forge-assistant-emotion-value", on || "Off"));
        item.disabled = !view.selection.thread;
        item.title = view.selection.thread ? "This thread's emotion: " + (on || "Off")
            : "Choose a conversation first";
        item.addEventListener("click", () => this.showMenu("emotion"));
        return item;
    };

    /** The Emotion submenu: Off and every line, this thread's checked, each
     *  line with Delete, and a box to add one -- which is then chosen. */
    Shell.prototype.emotionItems = function () {
        const view = this.store.snapshot();
        const snapshot = view.conversation || {};
        const shown = snapshot.conversation || {};
        const chosen = shownEmotion(view);
        const lines = Array.isArray(snapshot.emotions) ? snapshot.emotions : [];
        const items = [this.backItem("more"),
                       this.groupLabel(shown.title ? "Emotion · " + shown.title : "Emotion")];
        [""].concat(lines).forEach((line) => items.push(this.emotionRow(line, line === chosen)));
        items.push(this.emotionAdder());
        // How every thread's emotion steers: one choice for all of them.
        const steering = String(snapshot.emotion_mode || "system");
        items.push(this.groupLabel("How it steers"));
        EMOTION_MODES.forEach(([mode, label]) => {
            items.push(this.emotionModeRow(mode, label, mode === steering));
        });
        return items;
    };

    const EMOTION_MODES = [["system", "System prompt"], ["prefill", "Starts the reply"]];

    Shell.prototype.emotionModeRow = function (mode, label, on) {
        const row = element("button", "forge-assistant-menu-item forge-assistant-emotion-mode",
                            label);
        row.type = "button";
        row.setAttribute("role", "menuitemradio");
        row.setAttribute("aria-checked", String(!!on));
        row.dataset.emotionMode = mode;
        row.addEventListener("click", () => this.chooseEmotionMode(mode));
        return row;
    };

    Shell.prototype.chooseEmotionMode = function (mode) {
        // Checked at once; the snapshot the answer brings says it for good.
        const menu = this.nodes.menu;
        if (menu && menu.querySelectorAll) {
            menu.querySelectorAll(".forge-assistant-emotion-mode").forEach((row) => {
                row.setAttribute("aria-checked", String(row.dataset.emotionMode === mode));
            });
        }
        return this.store.setEmotionMode(mode).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That could not be changed.", "warn");
            }
            return this.store.refresh();
        }).then(() => this.redrawEmotion());
    };

    Shell.prototype.emotionRow = function (line, on) {
        const row = element("div", "forge-assistant-emotion-row");
        row.setAttribute("role", "presentation");
        const choice = element("button", "forge-assistant-menu-item forge-assistant-emotion-choice",
                               line || "Off");
        choice.type = "button";
        choice.setAttribute("role", "menuitemradio");
        choice.setAttribute("aria-checked", String(!!on));
        choice.dataset.emotion = line;
        choice.addEventListener("click", () => this.chooseEmotion(line));
        row.appendChild(choice);
        if (line) {
            const remove = element("button", "forge-assistant-emotion-delete");
            remove.type = "button";
            remove.setAttribute("role", "menuitem");
            remove.innerHTML = EMOTION_TRASH;
            remove.setAttribute("aria-label", "Delete " + line);
            remove.title = "Delete " + line;
            remove.dataset.emotion = line;
            remove.addEventListener("click", () => this.deleteEmotion(line));
            row.appendChild(remove);
        }
        return row;
    };

    Shell.prototype.emotionAdder = function () {
        const row = element("div", "forge-assistant-emotion-add");
        const input = element("input", "forge-assistant-emotion-input");
        input.type = "text";
        input.maxLength = 200;
        input.placeholder = "*I am so nervous*";
        input.setAttribute("aria-label", "New emotion");
        const add = element("button", "forge-assistant-emotion-adder", "Add");
        add.type = "button";
        const submit = () => this.addEmotion(input.value);
        add.addEventListener("click", submit);
        input.addEventListener("keydown", (event) => {
            if (event.key !== "Enter") return;
            event.preventDefault();
            submit();
        });
        row.appendChild(input);
        row.appendChild(add);
        return row;
    };

    /** The Emotion submenu, from the pill: the ⋯ menu opened a level down. */
    Shell.prototype.openEmotion = function () {
        const menu = this.nodes.menu;
        menu.dataset.owner = "utilities";
        this.showMenu("emotion");
        this.nodes.utilities.setAttribute("aria-expanded", "true");
        this.host.openOnly(this.menuHandle);
    };

    /** Draw the submenu again, if it is still the one up. */
    Shell.prototype.redrawEmotion = function () {
        const menu = this.nodes.menu;
        if (menu && !menu.hidden && menu.dataset.which === "emotion") this.showMenu("emotion");
    };

    Shell.prototype.chooseEmotion = function (line) {
        // Checked at once; the snapshot the answer brings says it for good.
        const menu = this.nodes.menu;
        if (menu && menu.querySelectorAll) {
            menu.querySelectorAll(".forge-assistant-emotion-choice").forEach((choice) => {
                choice.setAttribute("aria-checked", String(choice.dataset.emotion === line));
            });
        }
        return this.store.setEmotion(line).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That emotion could not be chosen.", "warn");
            }
            return this.store.refresh();
        }).then(() => this.redrawEmotion());
    };

    Shell.prototype.deleteEmotion = function (line) {
        return this.store.changeEmotions({remove: line})
            .catch((error) => this.tell(error.message || "That emotion could not be deleted.",
                                        "warn"))
            .then(() => this.store.refresh())
            .then(() => this.redrawEmotion());
    };

    Shell.prototype.addEmotion = function (text) {
        const line = String(text || "").split(/\s+/).filter(Boolean).join(" ");
        if (!line) {
            this.tell("Write the emotion first.", "warn");
            return Promise.resolve(null);
        }
        return this.store.changeEmotions({add: line})
            .then(() => this.store.setEmotion(line))
            .catch((error) => this.tell(error.message || "That emotion could not be added.",
                                        "warn"))
            .then(() => this.store.refresh())
            .then(() => this.redrawEmotion());
    };

    /** The pill: shown while the thread has an emotion, with its word. */
    Shell.prototype.renderEmotion = function (view) {
        const pill = this.nodes.emotion;
        if (!pill) return;
        const on = view.selection.thread ? shownEmotion(view) : "";
        // Every render calls this, a streamed reply once a frame: written only
        // when it changed.
        if (pill.dataset.line === on) return;
        pill.dataset.line = on;
        pill.hidden = !on;
        if (this.nodes.emotionWord) this.nodes.emotionWord.textContent = emotionWord(on);
        const label = on ? "Emotion: " + on : "Emotion: Off";
        pill.setAttribute("aria-label", label);
        pill.title = label;
    };

    // -- the thread's context window ----------------------------------------- //
    //
    // How full the thread's context is, and what to do about it before the next
    // message (the server's mc_llm_window and mc_llm_compact; 2026-11-09: "the
    // ability to see how full my context window is ... adjust the context
    // window before my next reply ... keep the 5,000 latest ... a compacting
    // option as an alternative"). Trim keeps the latest messages and leaves the
    // older ones out; Compact has the model summarize them into a summary sent
    // in their place; Clear puts the window back. Between whole messages, never
    // into the last exchange -- the server's rule, so both views keep it.

    const CONTEXT_RUNNING = ["waiting", "preparing", "writing"];
    const CONTEXT_SUMMARY = {min: 100, max: 1500, step: 50, value: 300};

    function shownContext(view) {
        const snapshot = (view && view.conversation) || {};
        return snapshot.context || null;
    }
    NS.shownContext = shownContext;

    function contextCompacting(context) {
        const progress = context && context.compacting;
        return !!(progress && CONTEXT_RUNNING.indexOf(progress.phase) >= 0);
    }

    /** "4,401 / 8,192", "≈" in front when it is an estimate. */
    function contextNumbers(context) {
        const mark = context.exact ? "" : "≈";
        return mark + Number(context.used || 0).toLocaleString("en-US") + " / "
            + Number(context.limit || 0).toLocaleString("en-US");
    }
    NS.contextNumbers = contextNumbers;

    /** ok, near (within a tenth of where the oldest messages leave by
     *  themselves), full (past it) or compacting: the meter's colour. */
    function contextState(context) {
        if (contextCompacting(context)) return "compacting";
        const used = Number(context.used || 0);
        const room = Number(context.room || 0);
        if (room && used > room) return "full";
        if (room && used > room * 0.9) return "near";
        return "ok";
    }
    NS.contextState = contextState;

    function contextSentence(context) {
        const count = (value) => Number(value || 0).toLocaleString("en-US");
        const parts = [count(context.used) + " of " + count(context.limit) + " tokens in context"
                       + (context.exact ? "" : " (estimated)"),
                       context.sent + " of " + context.messages + " messages sent"];
        if (context.summary) {
            parts.push("a summary of the " + context.summary.covers + " before them ("
                       + count(context.summary.tokens) + " tokens)");
        }
        parts.push(count(context.reserve) + " kept for a reply");
        parts.push("older messages leave past " + count(context.room));
        return parts.join(" · ");
    }
    NS.contextSentence = contextSentence;

    /** The meter at the right end of the status line. */
    Shell.prototype.renderContext = function (view) {
        const meter = this.nodes.context;
        if (!meter) return;
        const context = view.selection.thread ? shownContext(view) : null;
        const text = context ? contextNumbers(context) : "";
        const state = context ? contextState(context) : "";
        // Every render calls this, a streamed reply once a frame: written only
        // when it changed.
        if (meter.dataset.text !== text || meter.dataset.state !== state) {
            meter.dataset.text = text;
            meter.dataset.state = state;
            meter.textContent = text;
            meter.hidden = !text;
            const said = context ? contextSentence(context) : "";
            meter.title = said;
            meter.setAttribute("aria-label", said ? "Context: " + said : "Context");
        }
        // How a compaction ended, said once, when it ends.
        const progress = context && context.compacting;
        const phase = progress ? progress.phase : "";
        const was = this._compactPhase || "";
        this._compactPhase = phase;
        if (was && CONTEXT_RUNNING.indexOf(was) >= 0 && phase
                && CONTEXT_RUNNING.indexOf(phase) < 0 && progress.status) {
            this.tell(progress.status, phase === "done" ? "info" : "warn");
        }
    };

    /** Into the Context submenu, saying how full it is. */
    Shell.prototype.contextItem = function () {
        const view = this.store.snapshot();
        const context = view.selection.thread ? shownContext(view) : null;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu "
                             + "forge-assistant-context-item", "Context");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        item.appendChild(element("span", "forge-assistant-context-value",
                                 context ? contextNumbers(context) : ""));
        item.disabled = !view.selection.thread;
        item.title = context ? contextSentence(context) : "Choose a conversation first";
        item.addEventListener("click", () => this.showMenu("context"));
        return item;
    };

    function contextRange(label, value, min, max, step) {
        const row = element("label", "forge-assistant-context-range");
        const head = element("span", "forge-assistant-context-range-head");
        head.appendChild(element("span", "", label));
        const readout = element("span", "forge-assistant-context-readout",
                                Number(value).toLocaleString("en-US"));
        head.appendChild(readout);
        const input = element("input", "forge-assistant-context-slider");
        input.type = "range";
        input.min = String(min);
        input.max = String(max);
        input.step = String(step);
        input.value = String(value);
        input.setAttribute("aria-label", label);
        input.addEventListener("input", () => {
            readout.textContent = Number(input.value).toLocaleString("en-US");
        });
        row.appendChild(head);
        row.appendChild(input);
        return {row, input};
    }

    /** The Context submenu: how full it is, Keep the latest, Summary length,
     *  Trim / Compact / Clear, the summary if there is one -- and while a
     *  compaction runs, how it is getting on and Cancel. */
    Shell.prototype.contextItems = function () {
        const view = this.store.snapshot();
        const snapshot = view.conversation || {};
        const shown = snapshot.conversation || {};
        const context = shownContext(view);
        const items = [this.backItem("more"),
                       this.groupLabel(shown.title ? "Context · " + shown.title : "Context")];
        if (!context) {
            items.push(element("p", "forge-assistant-context-note",
                               "Choose a conversation to see its context."));
            return items;
        }
        items.push(element("p", "forge-assistant-context-note", contextSentence(context) + "."));
        if (contextCompacting(context)) {
            const progress = context.compacting || {};
            const written = Number(progress.written || 0);
            items.push(element("p", "forge-assistant-context-note forge-assistant-context-busy",
                               progress.phase === "writing" && written
                                   ? "Summarizing… " + written.toLocaleString("en-US")
                                     + " characters"
                                   : (progress.status || "Compacting…")));
            const cancel = element("button", "forge-assistant-menu-item forge-assistant-context-cancel",
                                   "Cancel compacting");
            cancel.type = "button";
            cancel.setAttribute("role", "menuitem");
            cancel.addEventListener("click", () => this.contextAction("cancel_compact"));
            items.push(cancel);
            return items;
        }
        const limit = Number(context.limit || 8192);
        const top = Math.max(Math.floor(limit / 100) * 100, 500);
        const keepValue = Math.min(Math.max(Math.floor(limit * 0.6 / 100) * 100, 500), top);
        const keep = contextRange("Keep the latest (tokens)", this._contextKeep || keepValue,
                                  0, top, 100);
        keep.input.addEventListener("change", () => { this._contextKeep = Number(keep.input.value); });
        const length = contextRange("Summary length (tokens)",
                                    this._contextLength || CONTEXT_SUMMARY.value,
                                    CONTEXT_SUMMARY.min, CONTEXT_SUMMARY.max, CONTEXT_SUMMARY.step);
        length.input.addEventListener("change", () => {
            this._contextLength = Number(length.input.value);
        });
        items.push(keep.row, length.row);
        const actions = element("div", "forge-assistant-context-actions");
        [["Trim", "set_window", "Keep the latest messages that fit, and leave the older ones out"],
         ["Compact", "compact", "Summarize the older messages, and send the summary in their place"],
         ["Clear", "clear_window", "No summary, and the newest messages that fit again"]]
            .forEach(([label, action, title]) => {
                const button = element("button", "forge-assistant-context-action", label);
                button.type = "button";
                button.title = title;
                button.dataset.action = action;
                button.addEventListener("click", () => this.contextAction(action, {
                    keep: Number(keep.input.value), length: Number(length.input.value)}));
                actions.appendChild(button);
            });
        items.push(actions);
        if (context.summary && context.summary.text) {
            items.push(this.groupLabel("Summary sent in place of the older messages"));
            items.push(element("p", "forge-assistant-context-summary", context.summary.text));
        }
        return items;
    };

    /** One of the submenu's actions, through the store; the snapshot the answer
     *  brings is drawn, and a refusal is said. */
    Shell.prototype.contextAction = function (action, values) {
        const chosen = values || {};
        const asked = action === "set_window" ? this.store.setWindow(chosen.keep)
            : (action === "compact" ? this.store.compact(chosen.keep, chosen.length)
                : (action === "clear_window" ? this.store.clearWindow()
                    : this.store.cancelCompact()));
        return asked.then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That could not be done.", "warn");
            } else if (action === "set_window" && outcome && outcome.kept) {
                this.tell("Sending the latest " + outcome.kept.messages + " messages ("
                          + Number(outcome.kept.tokens || 0).toLocaleString("en-US")
                          + " tokens).", "info");
            } else if (action === "compact" && outcome && outcome.compacting) {
                this.tell("Compacting " + outcome.compacting.messages + " messages…", "info");
            } else if (action === "clear_window") {
                this.tell("The context sends the newest messages that fit again.", "info");
            }
            return this.store.refresh();
        }).then(() => this.redrawContext());
    };

    /** The Context submenu, from the meter: the ⋯ menu opened a level down. */
    Shell.prototype.openContext = function () {
        const menu = this.nodes.menu;
        menu.dataset.owner = "utilities";
        this.showMenu("context");
        this.nodes.utilities.setAttribute("aria-expanded", "true");
        this.host.openOnly(this.menuHandle);
    };

    /** Draw the submenu again, if it is still the one up. */
    Shell.prototype.redrawContext = function () {
        const menu = this.nodes.menu;
        if (menu && !menu.hidden && menu.dataset.which === "context") this.showMenu("context");
    };

    // -- injection ------------------------------------------------------------ //
    //
    // Words the open thread's replies lean towards, two ways -- the odds of
    // their tokens, which the model never reads, and a note at the end of its
    // system prompt (the server's mc_llm_injection) -- and the language model's
    // control vector, a push inside its layers kept for the model rather than
    // the thread (mc_llm_control_vector). 2026-11-09: "a word injection into the
    // mind of the LLM ... I like all three options, give it a menu for
    // 'Injection'". The vector's layers are LLM Studio's to choose; Apply here
    // keeps them as they are.

    function shownInjection(view) {
        return ((view && view.conversation) || {}).injection || null;
    }

    function shownVector(view) {
        return ((view && view.conversation) || {}).control_vector || null;
    }

    /** What the Injection entry says beside its name: how many words, and
     *  "off" when neither way uses them. */
    function injectionValue(injection) {
        const count = injection ? (injection.entries || []).length : 0;
        if (!count) return "";
        const used = injection.odds || injection.prompt;
        return count + (count === 1 ? " word" : " words") + (used ? "" : ", off");
    }
    NS.injectionValue = injectionValue;

    /** Into the Injection submenu. */
    Shell.prototype.injectionItem = function () {
        const view = this.store.snapshot();
        const injection = view.selection.thread ? shownInjection(view) : null;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu "
                             + "forge-assistant-injection-item", "Injection");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        item.appendChild(element("span", "forge-assistant-injection-value",
                                 injectionValue(injection)));
        item.disabled = !view.selection.thread;
        item.title = view.selection.thread
            ? "Words its replies lean towards, and the model's control vector"
            : "Choose a conversation first";
        item.addEventListener("click", () => this.showMenu("injection"));
        return item;
    };

    /** One of the submenu's two ways, as a switch that keeps the box with it. */
    Shell.prototype.injectionSwitch = function (label, on, title, press) {
        const item = element("button", "forge-assistant-menu-item forge-assistant-injection-way",
                             label);
        item.type = "button";
        item.setAttribute("role", "menuitemcheckbox");
        item.setAttribute("aria-checked", String(!!on));
        item.title = title;
        item.addEventListener("click", press);
        return item;
    };

    /** How each word is read: its strength, and a sentence when the model's
     *  tokenizer splits it. Text nodes only: the words are the user's. */
    function injectionRead(injection) {
        const entries = injection.entries || [];
        const left = injection.left_out || [];
        if (!entries.length && !left.length) return null;
        const list = element("ul", "forge-assistant-injection-read");
        entries.forEach((entry) => {
            const row = element("li", "");
            row.appendChild(element("span", "forge-assistant-injection-word", entry.word));
            row.appendChild(element("span", "forge-assistant-injection-strength", entry.strength));
            if (entry.note) {
                row.appendChild(element("span", "forge-assistant-injection-split", entry.note));
            }
            list.appendChild(row);
        });
        left.forEach((said) => {
            list.appendChild(element("li", "forge-assistant-injection-left", "Left out: " + said));
        });
        if (entries.length && !injection.read) {
            list.appendChild(element("li", "forge-assistant-injection-later",
                                     "Each word is read against the model's tokenizer once "
                                     + "the model is running."));
        }
        return list;
    }

    /** The submenu: the thread's words with Save and the two ways, how each
     *  word reads, then the model's control vector with its strength. */
    Shell.prototype.injectionItems = function () {
        const view = this.store.snapshot();
        const shown = (view.conversation || {}).conversation || {};
        const injection = shownInjection(view);
        const items = [this.backItem("more"),
                       this.groupLabel(shown.title ? "Injection · " + shown.title : "Injection")];
        if (!injection) {
            items.push(element("p", "forge-assistant-injection-note",
                               "Choose a conversation to give it words."));
            return items;
        }
        items.push(this.groupLabel("Words"));
        const input = element("textarea", "forge-assistant-injection-words");
        input.rows = 4;
        input.maxLength = 16000;
        input.placeholder = "rain +2\nlantern\ntapestry -4\ndelve ban";
        input.setAttribute("aria-label", "Words, one a line, each with a strength if it "
                           + "wants one");
        input.value = String(injection.words || "");
        items.push(input);
        items.push(element("p", "forge-assistant-injection-note",
                           "A strength after a word: +2 if none, \u22124 to make it rarer, "
                           + "ban to never use it."));
        items.push(this.injectionSwitch(
            "Weigh the odds", injection.odds,
            "The model never sees the list: its words just come up more often",
            () => this.injectionAction({words: input.value, odds: !injection.odds})));
        items.push(this.injectionSwitch(
            "Tell the model", injection.prompt,
            "A note at the end of its system prompt, read again at once",
            () => this.injectionAction({words: input.value, prompt: !injection.prompt})));
        const actions = element("div", "forge-assistant-injection-actions");
        const save = element("button", "forge-assistant-injection-save", "Save words");
        save.type = "button";
        save.addEventListener("click", () => this.injectionAction({words: input.value}));
        actions.appendChild(save);
        items.push(actions);
        const read = injectionRead(injection);
        if (read) items.push(read);
        items.push(this.groupLabel("Control vector · every conversation on this model"));
        this.vectorItems(shownVector(view)).forEach((item) => items.push(item));
        return items;
    };

    /** The control vector's part of the submenu: which one, how strong, Apply. */
    Shell.prototype.vectorItems = function (vector) {
        if (!vector) {
            return [element("p", "forge-assistant-injection-note",
                            "The control vector could not be read.")];
        }
        const items = [];
        const select = element("select", "forge-assistant-vector-select");
        select.setAttribute("aria-label", "Control vector");
        const none = element("option", "", "None");
        none.value = "";
        select.appendChild(none);
        (vector.vectors || []).forEach((found) => {
            const option = element("option", "", found.fits ? found.name
                                   : found.name + " (does not fit)");
            option.value = found.name;
            option.disabled = !found.fits;
            if (found.why) option.title = found.why;
            select.appendChild(option);
        });
        select.value = vector.vector || "";
        items.push(select);
        const strength = contextRange("Strength", Number(vector.strength || 1), -8, 8, 0.05);
        items.push(strength.row);
        const actions = element("div", "forge-assistant-injection-actions");
        const apply = element("button", "forge-assistant-vector-apply", "Apply");
        apply.type = "button";
        apply.disabled = vector.state === "unavailable";
        apply.addEventListener("click", () => this.vectorAction(select.value,
                                                                Number(strength.input.value)));
        actions.appendChild(apply);
        items.push(actions);
        const said = element("p", "forge-assistant-injection-note forge-assistant-vector-state",
                             vector.said || "");
        said.dataset.state = vector.state || "";
        items.push(said);
        items.push(element("p", "forge-assistant-injection-note",
                           "A vector is made for one model by llama.cpp's "
                           + "llama-cvector-generator, which its Windows builds do not "
                           + "include: make one elsewhere and put it in "
                           + (vector.folder || "the control_vectors folder") + "."));
        return items;
    };

    /** Keep the box and a way, through the store; the answer is said and the
     *  submenu drawn again from the snapshot. */
    Shell.prototype.injectionAction = function (values) {
        return this.store.setInjection(values).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That could not be kept.", "warn");
            } else {
                const kept = (outcome && outcome.injection) || {};
                const count = (kept.entries || []).length;
                const ways = [kept.odds ? "weighing the odds" : "",
                              kept.prompt ? "telling the model" : ""].filter(Boolean);
                this.tell(count ? count + (count === 1 ? " word" : " words") + " kept, "
                          + (ways.length ? ways.join(" and ") : "used neither way") + "."
                    : "No injected words in this thread.", "info");
            }
            return this.store.refresh();
        }).then(() => this.redrawInjection());
    };

    /** Keep the model's control vector and its strength. */
    Shell.prototype.vectorAction = function (name, strength) {
        return this.store.setControlVector(name, strength).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That could not be kept.", "warn");
            } else {
                this.tell(((outcome && outcome.control_vector) || {}).said || "Kept.", "info");
            }
            return this.store.refresh();
        }).then(() => this.redrawInjection());
    };

    /** Draw the submenu again, if it is still the one up. */
    Shell.prototype.redrawInjection = function () {
        const menu = this.nodes.menu;
        if (menu && !menu.hidden && menu.dataset.which === "injection") {
            this.showMenu("injection");
        }
    };

    // -- the start of the next reply ---------------------------------------- //
    //
    // Oobabooga's Start reply with, for one reply: the words the thread's next
    // reply begins with, shown, spoken and saved as its own, the model carrying
    // on from them (the server's mc_llm_start_with). The reply that starts from
    // them spends them, so the button goes dark again on its own.

    const START_GLYPH = '<svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true" '
        + 'focusable="false" fill="none" stroke="currentColor" stroke-width="2" '
        + 'stroke-linecap="round" stroke-linejoin="round"><path d="M4 7V4h16v3"/>'
        + '<path d="M9 20h6"/><path d="M12 4v16"/></svg>';

    function shownStart(view) {
        const shown = (view && view.conversation && view.conversation.conversation) || {};
        return String(shown.start_with || "");
    }

    /** The box: the words, then Clear and Set. In the conversation's place, as
     *  every menu is, so typing in it takes nothing from the panel's size. */
    Shell.prototype.startItems = function () {
        const view = this.store.snapshot();
        const shown = (view.conversation || {}).conversation || {};
        const items = [this.groupLabel(shown.title ? "Start the next reply with · " + shown.title
            : "Start the next reply with")];
        const box = element("div", "forge-assistant-start-box");
        const input = element("textarea", "forge-assistant-start-input");
        input.rows = 2;
        input.maxLength = 2000;
        input.placeholder = "The color is blue";
        input.setAttribute("aria-label", "Start the next reply with");
        input.value = shownStart(view);
        const actions = element("div", "forge-assistant-start-actions");
        const clear = element("button", "forge-assistant-start-clear", "Clear");
        clear.type = "button";
        const set = element("button", "forge-assistant-start-set", "Set");
        set.type = "button";
        clear.addEventListener("click", () => this.writeStart(""));
        set.addEventListener("click", () => this.writeStart(input.value));
        input.addEventListener("keydown", (event) => {
            if (event.key !== "Enter" || event.shiftKey) return;
            event.preventDefault();
            this.writeStart(input.value);
        });
        actions.appendChild(clear);
        actions.appendChild(set);
        box.appendChild(input);
        box.appendChild(actions);
        items.push(box);
        return items;
    };

    /** The box, from the toolbar's button, with the words focused. */
    Shell.prototype.openStart = function () {
        if (!this.store.snapshot().selection.thread) {
            this.tell("Choose a conversation first.", "warn");
            return;
        }
        const menu = this.nodes.menu;
        menu.dataset.owner = "utilities";
        this.showMenu("start");
        this.nodes.utilities.setAttribute("aria-expanded", "true");
        this.host.openOnly(this.menuHandle);
        const input = menu.querySelector && menu.querySelector(".forge-assistant-start-input");
        if (input && typeof input.focus === "function") input.focus();
    };

    /** Keep ``text`` as the start of the next reply, or clear it with "". The
     *  box closes and the message box has the keyboard again. */
    Shell.prototype.writeStart = function (text) {
        const words = String(text || "").trim();
        return this.store.setStartWith(words).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That start could not be kept.", "warn");
                return outcome;
            }
            this.closeMenu();
            if (this.nodes.input && typeof this.nodes.input.focus === "function") {
                this.nodes.input.focus();
            }
            return this.store.refresh();
        }).catch((error) => this.tell(error.message || "That start could not be kept.",
                                      "warn"));
    };

    /** The button: lit while the thread's next reply has a start, its words
     *  in the title. */
    Shell.prototype.renderStart = function (view) {
        const button = this.nodes.start;
        if (!button) return;
        const words = view.selection.thread ? shownStart(view) : "";
        // Every render calls this, a streamed reply once a frame: written only
        // when it changed.
        if (button.dataset.words === words) return;
        button.dataset.words = words;
        button.setAttribute("aria-pressed", String(!!words));
        const label = words ? "The next reply starts with: " + words
            : "Start the next reply with…";
        button.setAttribute("aria-label", label);
        button.title = label;
    };

    /** Warm LoRA / Cold LoRA: two radio entries, the current one checked.
     *
     * Warm is Forge's way: after a LoRA is merged into the weights, the
     * un-merged originals stay in system RAM so a LoRA change is a round trip
     * through RAM. Cold frees them -- at once, when nothing is generating --
     * and the model keeps its LoRA baked in; a LoRA change then reloads the
     * checkpoint from disk, and nothing is ever merged on top. Flipping back
     * to Warm restores nothing: the next merge is the one that stays warm.
     *
     * The state is the server's, read with the header's free-memory reading
     * (`paintMemory`) so the menu shows what is true without a request of its
     * own; a press answers through `setLoraRam`. */
    Shell.prototype.loraRamItems = function () {
        const found = this.loraRam || {};
        const cold = found.mode === "cold";
        const gb = (bytes) => (Math.max(0, Number(bytes) || 0) / 1073741824).toFixed(1);
        const held = found.merged && found.originals_bytes > 0
            ? gb(found.originals_bytes) + " GB of un-merged weights in system RAM now"
            : (found.blob ? "the loaded model carries its LoRA baked in"
                : "no LoRA is merged into the loaded model");
        const make = (label, modeWord, on, title) => {
            const item = element("button",
                                 "forge-assistant-menu-item forge-assistant-lora-" + modeWord,
                                 label);
            item.type = "button";
            // One of two, like a radio: it reports which is on.
            item.setAttribute("role", "menuitemradio");
            item.setAttribute("aria-checked", String(on));
            item.title = title;
            item.addEventListener("click", () => {
                this.closeMenu();
                if (!on) this.setLoraRam(modeWord);
            });
            return item;
        };
        return [
            make("Warm LoRA", "warm", !cold,
                 "Forge's way: the un-merged weights stay in system RAM after a LoRA is "
                 + "merged, so a LoRA change is a round trip through RAM (" + held + ")"),
            make("Cold LoRA", "cold", cold,
                 "Free the un-merged weights from system RAM now and after every merge; a "
                 + "LoRA change then reloads the checkpoint from disk (" + held + ")"),
        ];
    };

    Shell.prototype.setLoraRam = function (modeWord) {
        const label = modeWord === "cold" ? "Cold LoRA" : "Warm LoRA";
        this.say(label + "\u2026", "info");
        return this.store.request("/lora-ram?mode=" + encodeURIComponent(modeWord), {
            method: "POST",
        }).then((found) => {
            if (found && found.lora) this.loraRam = found.lora;
            this.tell((found && found.message) || (label + " is on."), "info");
            return this.loraRam;
        }).catch((error) => {
            this.tell((error && error.message) || ("The LoRA mode could not be changed."),
                      "warn");
            return this.loraRam;
        });
    };

    /** Free Float, one switch each for the button and the panel since
     *  2026-11-06: "I would like for the flyout button and fly out menu to
     *  have independent settings for free float". `which` is "launcher" or
     *  "panel". */
    Shell.prototype.floatItem = function (which) {
        const launcher = which === "launcher";
        const on = launcher ? this.launcherFloats() : !!this.state.freeFloat;
        const thing = launcher ? "button" : "panel";
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-float forge-assistant-float-"
                             + (launcher ? "launcher" : "panel"),
                             launcher ? "Free Float Button" : "Free Float Panel");
        item.type = "button";
        // A checkbox, not a command: it reports its state rather than only
        // acting, so a screen reader says whether the mode is on.
        item.setAttribute("role", "menuitemcheckbox");
        item.setAttribute("aria-checked", String(on));
        item.title = on
            ? "Snap the " + thing + " back to one of the six resting places"
            : "Put the " + thing + " anywhere in the window";
        item.addEventListener("click", () => {
            this.closeMenu();
            if (launcher) this.setLauncherFloat(!on);
            else this.setPanelFloat(!on);
        });
        return item;
    };

    Shell.prototype.focusBarItem = function () {
        const on = !!this.state.focusBar;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-focus-bar-switch",
                             "Tab Bar in Focus");
        item.type = "button";
        // A mode, like Free Float above it: it reports its state.
        item.setAttribute("role", "menuitemcheckbox");
        item.setAttribute("aria-checked", String(on));
        item.title = on
            ? "Hide the tab bar in focus mode: a tap on the button or on the panel's header "
              + "shows it for a moment"
            : "Show the tab bar above the workspace in focus mode";
        item.addEventListener("click", () => {
            this.closeMenu();
            this.setFocusBar(!on);
        });
        return item;
    };

    Shell.prototype.tapToCloseItem = function () {
        const on = !!this.state.tapToClose;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-tap-close",
                             "Tap Outside to Close");
        item.type = "button";
        // A mode, like Free Float above it: it reports its state.
        item.setAttribute("role", "menuitemcheckbox");
        item.setAttribute("aria-checked", String(on));
        item.title = on
            ? "Keep the panel open when you tap outside it"
            : "Put the panel away when you tap outside it, the button at the nearest "
              + "of the six resting places";
        item.addEventListener("click", () => {
            this.closeMenu();
            this.setTapToClose(!on);
        });
        return item;
    };

    // -- Transpose View ------------------------------------------------------ //
    //
    // Asked for: "a new mode in flyout menu "..." menu that is called
    // "transpose view". it should me the tab bar of webui render on a slim
    // strip on the left of screen, all of its [icon] buttons, separated
    // between tabs and other stuff. Same on flyout menu buttons ... transpose
    // those to a slim strip on the left of the flyout, including the drag
    // handle ... in both cases the top of the view should be minimally padded
    // content. also need an option to choose right side for either of these
    // independently", and "i DO want this functionality in focus mode as
    // well". Two choices, each Top, Left or Right. The tab bar is drawn by the
    // Model Chain theme, so its choice waits for the theme to be on.

    /** Into the Transpose View submenu. */
    Shell.prototype.transposeItem = function () {
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu forge-assistant-transpose",
                             "Transpose View");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        item.title = "Put the tab bar, or the panel's buttons, down the left or the right side";
        item.addEventListener("click", () => this.showMenu("transpose"));
        return item;
    };

    /** The submenu: the tab bar's side and the panel buttons' side, each one
     *  of three, the current one checked. */
    Shell.prototype.transposeItems = function () {
        const themed = !!(document.documentElement
                          && document.documentElement.getAttribute("data-mc-theme") === "on");
        const sides = [["", "Top"], ["left", "Left"], ["right", "Right"]];
        const items = [this.backItem(), this.groupLabel("Tab Bar")];
        sides.forEach(([side, label]) => items.push(
            this.railChoice("tabs", side, label, !themed && side !== "")));
        items.push(this.groupLabel("Panel Buttons"));
        sides.forEach(([side, label]) => items.push(this.railChoice("panel", side, label, false)));
        return items;
    };

    Shell.prototype.railChoice = function (which, side, label, disabled) {
        const current = which === "tabs" ? this.state.tabRail : this.state.panelRail;
        const item = element("button", "forge-assistant-menu-item forge-assistant-rail-choice", label);
        item.type = "button";
        // One of three, like a radio: it reports which is on.
        item.setAttribute("role", "menuitemradio");
        item.setAttribute("aria-checked", String((current || "") === side));
        item.dataset.rail = which;
        item.dataset.side = side || "top";
        item.disabled = !!disabled;
        item.title = disabled
            ? "Needs the Model Chain theme (Settings \u2192 Model Chain: Theme), which draws the tab bar"
            : (which === "tabs"
                ? (side ? "The tab bar down the window's " + side + " side" : "The tab bar along the top")
                : (side ? "The panel's buttons down its " + side + " side" : "The panel's buttons along its top"));
        item.addEventListener("click", () => {
            this.closeMenu();
            if (which === "tabs") this.setTabRail(side);
            else this.setPanelRail(side);
        });
        return item;
    };

    Shell.prototype.setTabRail = function (side) {
        this.state.tabRail = railSide(side);
        this._saveTranspose();
        this.applyTranspose();
        this.tell(this.state.tabRail
            ? "The tab bar runs down the window's " + this.state.tabRail + " side."
            : "The tab bar runs along the top.", "info");
        return this.state.tabRail;
    };

    Shell.prototype.setPanelRail = function (side) {
        this.state.panelRail = railSide(side);
        this._saveTranspose();
        this.applyTranspose();
        this.tell(this.state.panelRail
            ? "The panel's buttons run down its " + this.state.panelRail + " side."
            : "The panel's buttons run along its top.", "info");
        return this.state.panelRail;
    };

    /** Both choices, said where the stylesheet reads them: the tab bar's side
     *  on the document's root, the panel's on the panel. The theme draws its
     *  bar again at once (the tabs become icons on a rail), focus mode places
     *  the bar it keeps again, and the panel is placed again for its new
     *  shape. Written only when they change. */
    Shell.prototype.applyTranspose = function () {
        const html = document.documentElement;
        const tabs = this.state.tabRail || "";
        let changed = false;
        if (html && html.getAttribute) {
            if ((html.getAttribute(RAIL_ATTRIBUTE) || "") !== tabs) {
                if (tabs) html.setAttribute(RAIL_ATTRIBUTE, tabs);
                else html.removeAttribute(RAIL_ATTRIBUTE);
                changed = true;
            }
        }
        const panel = this.nodes && this.nodes.panel;
        const side = this.state.panelRail || "";
        let reshaped = false;
        if (panel && panel.getAttribute && (panel.getAttribute(PANEL_RAIL_ATTRIBUTE) || "") !== side) {
            if (side) panel.setAttribute(PANEL_RAIL_ATTRIBUTE, side);
            else panel.removeAttribute(PANEL_RAIL_ATTRIBUTE);
            reshaped = true;
        }
        if (changed) {
            try {
                if (window.mcTheme && typeof window.mcTheme.apply === "function") window.mcTheme.apply();
            } catch (error) { /* the theme draws itself at the page's next update */ }
            try {
                if (this.focus && typeof this.focus.isActive === "function" && this.focus.isActive()
                    && typeof this.focus.setBar === "function") {
                    this.focus.setBar(this.focus.barMode);
                }
            } catch (error) { /* focus measures its bar again on the next resize */ }
        }
        // Placed again for its new shape, which measures the rail too.
        if (reshaped) this.place();
    };

    /** A panel with its buttons down one side is at least as tall as they
     *  are. The rail is laid beside the panel's column, not in it -- every
     *  other part of the panel is a row of that column, and stays one -- so
     *  the panel cannot size itself to the rail; its least height is written
     *  instead, measured from the buttons the rail shows, the grip's least
     *  height and the rail's own padding. Measured only while there is a
     *  rail, and written only when it changes, so a panel that never had one
     *  is never written on. */
    Shell.prototype.fitRail = function () {
        const panel = this.nodes && this.nodes.panel;
        const header = this.nodes && this.nodes.header;
        if (!panel || !header || !panel.style || typeof panel.style.setProperty !== "function") return;
        let value = "";
        if (this.state.panelRail && typeof window.getComputedStyle === "function") {
            const style = window.getComputedStyle(header);
            let need = (parseFloat(style.paddingTop) || 0) + (parseFloat(style.paddingBottom) || 0);
            let shown = 0;
            Array.prototype.forEach.call(header.children || [], (child) => {
                if (child.hidden) return;
                const own = window.getComputedStyle(child);
                if (own.display === "none") return;
                shown += 1;
                need += child === this.nodes.grip
                    ? (parseFloat(own.minHeight) || 0)
                    : child.getBoundingClientRect().height;
            });
            need += Math.max(0, shown - 1) * (parseFloat(style.rowGap) || 0);
            const frame = window.getComputedStyle(panel);
            need += (parseFloat(frame.borderTopWidth) || 0) + (parseFloat(frame.borderBottomWidth) || 0);
            value = Math.ceil(need) + "px";
        }
        if (value === (this._railMin || "")) return;
        this._railMin = value;
        if (value) panel.style.setProperty(RAIL_MIN_PROPERTY, value);
        else panel.style.removeProperty(RAIL_MIN_PROPERTY);
    };

    Shell.prototype.setTapToClose = function (on) {
        this.state.tapToClose = !!on;
        this.outsidePress = null;
        this._saveTapToClose();
        this.applyMinimize();
        if (this.state.tapToClose) this.watchFrames();
        this.tell(on ? "A tap outside the panel puts it away."
            : "A tap outside the panel leaves it open.", "info");
        return this.state.tapToClose;
    };

    Shell.prototype.autoAttachItem = function () {
        const on = !!this.state.autoAttach;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-auto-attach",
                             "Auto Attach");
        item.type = "button";
        // A mode, like Free Float above it: it reports its state.
        item.setAttribute("role", "menuitemcheckbox");
        item.setAttribute("aria-checked", String(on));
        item.title = on
            ? "Stop attaching the picture showing in txt2img or img2img"
            : "Attach the picture showing in txt2img or img2img to each message";
        item.addEventListener("click", () => {
            this.closeMenu();
            this.setAutoAttach(!on);
        });
        return item;
    };

    Shell.prototype.sendToGenerateItem = function () {
        const on = !!this.state.sendToGenerate;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-send-generate",
                             "Send to Generate");
        item.type = "button";
        // A mode, like the two above it: it reports its state.
        item.setAttribute("role", "menuitemcheckbox");
        item.setAttribute("aria-checked", String(on));
        item.title = on
            ? "Make the send button under a reply only write the prompt"
            : "Make the send button under a reply write the prompt and press Generate";
        item.addEventListener("click", () => {
            this.closeMenu();
            this.setSendToGenerate(!on);
        });
        return item;
    };

    Shell.prototype.setSendToGenerate = function (on) {
        this.state.sendToGenerate = !!on;
        this._saveSendToGenerate();
        this.renderSendMode();
        this.tell(on ? "Send to Generate is on: the button under a reply writes the prompt "
            + "and presses Generate." : "Send to Generate is off: the button under a reply "
            + "only writes the prompt.", "info");
        return this.state.sendToGenerate;
    };

    /** "Add the ability to start a new thread directly from the fly out menu.
     *  It should start a fresh thread with the character." At the head of the
     *  menu's Chat group: "start a new chat with the currently set up
     *  character". It is the tab's New thread, and says so since 2026-12-05,
     *  in the order of LLM Studio's Conversation pop-up. */
    Shell.prototype.newChatItem = function () {
        const character = this.store.snapshot().selection.character;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-new-thread",
                             "New thread");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.disabled = !character;
        item.title = character ? "Start a new thread with " + character
            : "Choose a conversation first";
        item.addEventListener("click", () => {
            this.closeMenu();
            this.startThread(character);
        });
        return item;
    };

    /** "For flyout, put this option to open this view in the '...' menu": the
     *  full-page editor for the character's system prompt, the one LLM
     *  Studio's character screen opens too. The panel stays where it is --
     *  the editor is over everything, and closing it is back to the
     *  conversation. */
    Shell.prototype.systemPromptItem = function () {
        const character = this.store.snapshot().selection.character;
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-system-prompt",
                             "System prompt\u2026");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "dialog");
        item.disabled = !character;
        item.title = character ? "Edit what " + character + " is told before every conversation"
            : "Choose a conversation first";
        menuSubtitle(item, "Opens the full-window editor");
        item.addEventListener("click", () => {
            this.closeMenu();
            NS.systemEditor.open(character);
        });
        return item;
    };

    Shell.prototype.startThread = function (character) {
        this.tell("Starting a new thread with " + character + "\u2026", "info");
        return this.store.createThread(character).then((outcome) => {
            if (!outcome || !outcome.ok) {
                this.tell((outcome && outcome.error && outcome.error.message)
                    || "A new thread could not be started.", "warn");
                return false;
            }
            // The tab starts from scratch with it: the two are one conversation.
            const made = outcome.resulting_conversation || {};
            this.openInStudio(made.thread_id || "");
            // Somebody who asked for a new thread is about to write in it.
            if (!this.state.conversationExpanded) {
                this.state.conversationExpanded = true;
                this.applyChat();
                this._save();
            }
            this.tell("New thread with " + character + ".", "info");
            return true;
        });
    };

    /** Move LLM Studio's Conversation tab onto a thread this panel chose.
     *
     * "A new thread should make the flyout and conversation mode start from
     * scratch because they are in sync." The panel used to move alone and the
     * tab stayed where it was; then the next look found the tab on the old
     * thread and brought the panel back to it, which read as New chat doing
     * nothing. The tab is Gradio and hears nothing on its own, so it carries a
     * hidden box and button for exactly this (`open-at`, `open-now` in
     * mc_llm_chat_panel.py); the handler behind them opens the thread the box
     * names, read-only, and remembers it, so the panel's own looks agree.
     * A page without those controls -- the tab not built -- moves nothing,
     * and the panel is where it is. */
    Shell.prototype.openInStudio = function (thread) {
        const wanted = String(thread || "");
        if (!wanted) return false;
        const box = promptBox(STUDIO_OPEN_AT);
        const holder = hostElement(STUDIO_OPEN_NOW);
        const button = holder && (holder.tagName === "BUTTON" ? holder
            : (typeof holder.querySelector === "function" ? holder.querySelector("button")
                : null));
        if (!box || !button || typeof button.click !== "function") return false;
        publish(box, wanted);
        button.click();
        return true;
    };

    /** Draw LLM Studio's Conversation tab again: once a moment, and with
     *  nothing held open between them.
     *
     * "I expect to see content reflected in both LLM studio, flyout, and the
     * super focus mode to be in sync. I don't want live connection though"
     * (2026-12-08). The panel and the studio draw from this page's store, so
     * they agree with each other; the tab is Gradio and heard nothing of what
     * they wrote, so a message sent from the studio was not in the tab -- nor,
     * after a reload, was anything since Forge built it. The tab carries a
     * refresh bridge (`refresh-at`, `follow-at`, `refresh-now` in
     * mc_llm_chat_panel.py), and this presses it: when the store says a thread
     * this page wrote to has moved (a command accepted, a reply ended:
     * `onThreadMoved`), and when the tab is shown again (`studioShown`).
     *
     * `thread` is the thread that moved, which the tab draws only if it shows
     * it, or "" for whatever it shows; `follow` is the thread this page's
     * conversation is on, given at the tab's first showing. The presses of one
     * moment are gathered into one: two threads become any thread, and a
     * thread to follow is kept. */
    Shell.prototype.followInStudio = function (thread, follow) {
        const moved = String(thread || "");
        const pending = this._studioFollow;
        if (pending) {
            if (pending.thread !== moved) pending.thread = "";
            if (follow) pending.follow = String(follow);
            return true;
        }
        const next = {thread: moved, follow: String(follow || ""), timer: 0};
        this._studioFollow = next;
        next.timer = window.setTimeout(() => {
            if (this._studioFollow === next) this._studioFollow = null;
            this.pressStudioRefresh(next.thread, next.follow);
        }, FOLLOW_SETTLE_MS);
        return true;
    };

    /** The press itself: both boxes written as Gradio hears typing, then the
     *  button. A page without the tab's controls -- LLM Studio not built --
     *  presses nothing. */
    Shell.prototype.pressStudioRefresh = function (thread, follow) {
        const box = promptBox(STUDIO_REFRESH_AT);
        const holder = hostElement(STUDIO_REFRESH_NOW);
        const button = holder && (holder.tagName === "BUTTON" ? holder
            : (typeof holder.querySelector === "function" ? holder.querySelector("button")
                : null));
        if (!box || !button || typeof button.click !== "function") return false;
        publish(box, String(thread || ""));
        // Written every time, empty or not: a thread left in it from the first
        // showing would move the tab at every press after it.
        const followBox = promptBox(STUDIO_FOLLOW_AT);
        if (followBox) publish(followBox, String(follow || ""));
        button.click();
        return true;
    };

    /** LLM Studio's tab is on screen again -- chosen, or the page or the window
     *  come back with it showing: one look at its thread. Its first showing in
     *  a page gives it the thread this page's conversation is on too: the tab's
     *  own is the one Forge built it with, which a reload brings back while the
     *  conversation starts on the thread last chosen. Until the conversation
     *  is ready there is no thread to give, and it is given once it is
     *  (`noteReady`). */
    Shell.prototype.studioShown = function () {
        let follow = "";
        if (!this._studioFollowed && this.store && this.store.ready) {
            this._studioFollowed = true;
            follow = String((this.store.selection && this.store.selection.thread) || "");
        }
        return this.followInStudio("", follow);
    };

    /** The conversation is ready, or said something new: LLM Studio's tab on
     *  screen and not yet given the conversation's thread is given it now --
     *  a page loaded onto that tab, or one chosen before the conversation was
     *  ready. Once a page, so every other announcement costs two reads. */
    Shell.prototype.noteReady = function (view) {
        if (this._studioFollowed || !view || !view.ready) return;
        if (inLlmStudio(this.currentWorkspace())) this.studioShown();
    };

    Shell.prototype.setAutoAttach = function (on) {
        this.state.autoAttach = !!on;
        this._saveAutoAttach();
        this.renderAutoAttach();
        this.tell(on ? "Auto Attach is on: the picture showing in txt2img or img2img "
            + "goes with your next message." : "Auto Attach is off.", "info");
        return this.state.autoAttach;
    };

    /** The paperclip says when Auto Attach is on, so nobody is surprised by a
     *  picture on a message they did not attach one to. */
    Shell.prototype.renderAutoAttach = function () {
        const attach = this.nodes.attach;
        if (!attach) return;
        const on = !!this.state.autoAttach;
        // Every render calls this, a streamed reply once a frame: written only
        // when it changed.
        if (attach.dataset.auto === (on ? "on" : "off")) return;
        attach.dataset.auto = on ? "on" : "off";
        const title = on
            ? "Attach an image (Auto Attach is on: the picture showing in txt2img or "
              + "img2img goes with each message)"
            : "Attach an image";
        attach.title = title;
        attach.setAttribute("aria-label", title);
    };

    // -- the pictures the model sees ------------------------------------------ //
    //
    // "for vision capable models, i need an option that lets the model see all
    // images in a thread, or just the last one ive shared. By default, it
    // should be just the last ... as well in the flyout menu "..." somewhere
    // near the auto attach image option" -- and "make sure the image
    // attachment is always there visible so it does not get mistakenly
    // attached" (2026-12-06). The thread's choice (the server's
    // mc_llm_window) is ⋯ → Pictures, beside Auto Attach; over the draft, a
    // chip says which of the thread's pictures the model still sees with
    // every message, and another what Auto Attach takes on Send.

    /** Under the choice in a Conversation+ thread, where it cannot be changed: as
     *  LLM Studio's pop-up says it (mc_llm_chat_panel.PLUS_PICTURES). */
    const PLUS_PICTURES = "Conversation+ shows the model a picture only with its message, "
        + "whatever this says. After that each picture and video is its number: the model "
        + "is given the notes of the ones in play and looks up any other.";
    const PICTURE_CHOICES = [["message", "Only with its message"], ["last", "The last one"],
        ["every", "Every one"]];

    // The toolbar's line about them, drawn: a theme that swaps glyphs for
    // icons rewrites the text it finds one in.
    const PICTURE_GLYPH = '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" '
        + 'focusable="false"><rect x="2" y="3" width="12" height="10" rx="1.5" fill="none" '
        + 'stroke="currentColor" stroke-width="1.4"/><circle cx="6" cy="6.5" r="1.2" '
        + 'fill="currentColor"/><path d="M3 12l3.5-3.5 2.5 2.5 2-2 2.5 2.5" fill="none" '
        + 'stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>';

    /** The open thread's pictures as the server reads them, or null. */
    function shownPictures(view) {
        if (!view || !view.selection || !view.selection.thread) return null;
        const context = shownContext(view);
        return (context && context.pictures) || null;
    }
    NS.shownPictures = shownPictures;

    /** "The last one", "Every one · 2 out of view". */
    function picturesSaid(pictures) {
        if (!pictures) return "";
        const found = PICTURE_CHOICES.find(([choice]) => choice === pictures.choice);
        const hidden = Number(pictures.out_of_view || 0);
        return (found ? found[1] : "Only with its message") + (hidden ? " \u00b7 " + hidden
            + " out of view" : "");
    }

    // -- the conversation's text sizes ------------------------------------- //
    //
    // The panel's half of 2026-12-06's "I should be able to not only resize
    // the text in the conversation, but resize the text in the input field i
    // use to send": ⋯ → Text size, two sliders drawn by
    // javascript/mc_text_size.js -- Messages and Typing -- kept in this
    // browser for the panel apart from LLM Studio's, which is a page of its
    // own at another width. Each is a custom property on the panel's root the
    // stylesheet reads, over the Settings page's Conversation text size and
    // the theme's; a size not chosen writes nothing. The typing size is the
    // send box's and the edit pop-up's (mc_message_editor.js `textSize`).
    const TEXT_SIZE_VIEW = "panel";
    const TEXT_SIZE_KINDS = ["messages", "typing"];
    const TEXT_SIZE_VARIABLE = {messages: "--forge-assistant-message-size",
                                typing: "--forge-assistant-typing-size"};

    function textSizer() {
        const sizes = window.mcTextSize;
        return sizes && typeof sizes.kept === "function" && typeof sizes.rows === "function"
            ? sizes : null;
    }

    Shell.prototype.applyTextSize = function (kind, size) {
        const root = this.nodes.root;
        const name = TEXT_SIZE_VARIABLE[kind];
        if (!root || !root.style || !name) return;
        if (size) root.style.setProperty(name, size + "px");
        else root.style.removeProperty(name);
        // A bigger or smaller typing size is a taller or shorter box.
        if (kind === "typing") this.grow();
    };

    Shell.prototype.applyTextSizes = function () {
        const sizes = textSizer();
        if (!sizes) return;
        TEXT_SIZE_KINDS.forEach((kind) => this.applyTextSize(kind, sizes.kept(TEXT_SIZE_VIEW, kind)));
    };

    /** The typing size this browser keeps for the panel, or 0. */
    Shell.prototype.typingSize = function () {
        const sizes = textSizer();
        return sizes ? sizes.kept(TEXT_SIZE_VIEW, "typing") : 0;
    };

    /** What the panel shows now, for a slider with nothing kept. */
    Shell.prototype.drawnTextSize = function (kind) {
        const node = kind === "typing" ? this.nodes.input
            : (this.nodes.transcript && this.nodes.transcript.querySelector(".forge-assistant-bubble"))
                || this.nodes.root;
        if (!node || typeof window.getComputedStyle !== "function") return 0;
        return Math.round(parseFloat(window.getComputedStyle(node).fontSize)) || 0;
    };

    function textSizesSaid(sizes) {
        const said = (kind) => {
            const size = sizes.kept(TEXT_SIZE_VIEW, kind);
            return size ? size + " px" : "default";
        };
        return "Messages " + said("messages") + " \u00b7 Typing " + said("typing");
    }

    /** Into Text size. */
    Shell.prototype.textSizeItem = function () {
        const sizes = textSizer();
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu "
                             + "forge-assistant-text-size-item", "Text size");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        item.disabled = !sizes;
        item.title = "The size of the conversation's words, and of what you type";
        if (sizes) menuSubtitle(item, textSizesSaid(sizes));
        item.addEventListener("click", () => this.showMenu("text-size"));
        return item;
    };

    /** The Text size submenu: a slider for the messages and one for typing,
     *  each applied as it moves, and Reset. */
    Shell.prototype.textSizeItems = function () {
        const items = [this.backItem(), this.groupLabel("Text size")];
        const sizes = textSizer();
        if (!sizes) return items;
        const rows = sizes.rows({
            view: TEXT_SIZE_VIEW, kinds: TEXT_SIZE_KINDS,
            apply: (kind, size) => this.applyTextSize(kind, size),
            drawn: (kind) => this.drawnTextSize(kind),
        });
        if (rows.classList) rows.classList.add("forge-assistant-text-sizes");
        items.push(rows);
        return items;
    };

    // The same two sliders under the toolbar's Aa (2026-12-07: "ability to
    // resize conversation and input field"), in the conversation between its
    // messages and the send box and in its flow, so they cover neither: both
    // are on screen while a slider moves, and follow it, which the menu's
    // Text size cannot give -- a menu has the conversation's place while it is
    // up. Put away by Aa again, a press anywhere else, Escape, or the
    // conversation going (`applyChat`, `applyMenu`, `showOpen`), as LLM
    // Studio's are.
    const TEXT_SIZE_BOX = "forge-assistant-text-sizes";

    /** Aa: the sliders shown, or put away. */
    Shell.prototype.toggleTextSizes = function () {
        if (this.textSizes) {
            this.closeTextSizes(true);
            return false;
        }
        // A menu up has the conversation's place: it goes first.
        if (this.nodes.menu && !this.nodes.menu.hidden) this.closeMenu();
        return this.openTextSizes();
    };

    Shell.prototype.openTextSizes = function () {
        const sizes = textSizer();
        const body = this.nodes.body;
        const button = this.nodes.textSize;
        if (!sizes || !body || !button || this.textSizes) return false;
        const box = element("div", "forge-assistant-text-size-box");
        box.id = TEXT_SIZE_BOX;
        box.setAttribute("role", "dialog");
        box.setAttribute("aria-label", "Text size");
        box.appendChild(sizes.rows({
            view: TEXT_SIZE_VIEW, kinds: TEXT_SIZE_KINDS,
            apply: (kind, size) => this.applyTextSize(kind, size),
            drawn: (kind) => this.drawnTextSize(kind),
        }));
        const composer = this.nodes.composer;
        if (composer && composer.parentNode === body) body.insertBefore(box, composer);
        else body.appendChild(box);
        // A press anywhere else puts them away; one on Aa is Aa's own. A press
        // outside the panel that Tap Outside to Close takes from the page never
        // reaches the document: its release closes the panel, and that puts
        // the sliders away (`showOpen`).
        const outside = (event) => {
            const target = event && event.target;
            if (target && (box.contains(target) || button.contains(target))) return;
            this.closeTextSizes(false);
        };
        document.addEventListener("pointerdown", outside, true);
        this.textSizes = {box, outside};
        button.setAttribute("aria-expanded", "true");
        const first = box.querySelector("input");
        if (first && typeof first.focus === "function") first.focus();
        return true;
    };

    /** Put the sliders away; `refocus` when the keyboard was on them, so it
     *  goes back to Aa. */
    Shell.prototype.closeTextSizes = function (refocus) {
        const shown = this.textSizes;
        if (!shown) return false;
        this.textSizes = null;
        document.removeEventListener("pointerdown", shown.outside, true);
        if (shown.box.parentNode) shown.box.parentNode.removeChild(shown.box);
        const button = this.nodes.textSize;
        if (button) {
            button.setAttribute("aria-expanded", "false");
            if (refocus && typeof button.focus === "function") button.focus();
        }
        return true;
    };

    /** Into Pictures: which of the thread's pictures the model sees. */
    Shell.prototype.picturesItem = function () {
        const view = this.store.snapshot();
        const pictures = shownPictures(view);
        const item = element("button",
                             "forge-assistant-menu-item forge-assistant-submenu "
                             + "forge-assistant-pictures-item", "Pictures");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "menu");
        item.disabled = !view.selection.thread;
        item.title = view.selection.thread
            ? "Which of this conversation's pictures the model sees"
            : "Choose a conversation first";
        if (pictures) menuSubtitle(item, picturesSaid(pictures));
        item.addEventListener("click", () => this.showMenu("pictures"));
        return item;
    };

    /** The Pictures submenu: the last one or every one, and the pictures in
     *  view put out of it, or those out of view brought back. */
    Shell.prototype.pictureItems = function () {
        const view = this.store.snapshot();
        const pictures = shownPictures(view);
        const items = [this.backItem(), this.groupLabel("Pictures the model sees")];
        if (!pictures) {
            items.push(element("p", "forge-assistant-context-note",
                               "Choose a conversation to choose its pictures."));
            return items;
        }
        PICTURE_CHOICES.forEach(([choice, label]) => {
            const row = element("button",
                                "forge-assistant-menu-item forge-assistant-picture-choice", label);
            row.type = "button";
            row.setAttribute("role", "menuitemradio");
            row.setAttribute("aria-checked", String(pictures.choice === choice));
            row.dataset.pictures = choice;
            if (pictures.plus) {
                // Conversation+ shows a picture only with its message, whatever a
                // thread chose (2026-12-19; ops._picture_mode): the choice is shown,
                // and fixed.
                row.disabled = true;
                row.setAttribute("aria-disabled", "true");
            } else {
                row.addEventListener("click", () => this.choosePictures({pictures: choice}));
            }
            items.push(row);
        });
        if (pictures.plus) {
            items.push(element("p", "forge-assistant-context-note", PLUS_PICTURES));
            return items;
        }
        if (!pictures.chosen) {
            items.push(element("p", "forge-assistant-context-note",
                               "Setup\u2019s default, until this conversation chooses."));
        }
        const shown = (pictures.in_view || []).length;
        if (shown) {
            const away = element("button", "forge-assistant-menu-item forge-assistant-pictures-away",
                                 shown === 1 ? "Stop showing the picture in view"
                                     : "Stop showing the " + shown + " pictures in view");
            away.type = "button";
            away.setAttribute("role", "menuitem");
            away.addEventListener("click", () => this.choosePictures({sight: "now"}));
            items.push(away);
        }
        const hidden = Number(pictures.out_of_view || 0);
        if (hidden) {
            const back = element("button", "forge-assistant-menu-item forge-assistant-pictures-back",
                                 "Show again (" + hidden + " out of view)");
            back.type = "button";
            back.setAttribute("role", "menuitem");
            back.addEventListener("click", () => this.choosePictures({sight: "all"}));
            items.push(back);
        }
        return items;
    };

    /** One change of the thread's pictures, through the store; the snapshot
     *  the answer brings is drawn, and the open submenu with it. */
    Shell.prototype.choosePictures = function (values) {
        const asked = values || {};
        const menu = this.nodes.menu;
        if (asked.pictures && menu && menu.querySelectorAll) {
            // Checked at once; the snapshot the answer brings says it for good.
            menu.querySelectorAll(".forge-assistant-picture-choice").forEach((row) => {
                row.setAttribute("aria-checked", String(row.dataset.pictures === asked.pictures));
            });
        }
        return this.store.setPictures(asked).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That could not be changed.", "warn");
            } else if (asked.pictures) {
                this.tell(asked.pictures === "every"
                    ? "The model sees every picture in this conversation."
                    : asked.pictures === "last"
                        ? "The model sees the last picture in this conversation."
                        : "The model sees a picture with its message, and its note after.",
                    "info");
            } else if (asked.sight === "now") {
                this.tell("Out of view: the model no longer sees those pictures.", "info");
            } else if (asked.sight === "all") {
                this.tell("Every picture in this conversation is back in view.", "info");
            }
            return this.store.refresh();
        }).then(() => {
            const open = this.nodes.menu;
            if (open && !open.hidden && open.dataset.which === "pictures") {
                this.showMenu("pictures");
            }
        });
    };

    /** The thread's earlier pictures that go with the next message, said in
     *  the toolbar in a few quiet words -- "All 17 previous pictures
     *  included" -- where a chip of their thumbnails stood over the draft
     *  (2026-12-07: "Images that are previous in the conversation dont need
     *  that wide strip line. Maybe a very subtle hint somewhere"). A press
     *  opens ⋯ → Pictures, where the choice is and Stop showing puts them out
     *  of view. Not while a picture of the draft's -- its own or Auto
     *  Attach's -- takes the last one's place. Written only when what it says
     *  changed: every render calls this, a streamed reply once a frame. */
    Shell.prototype.renderSeen = function (view) {
        const node = this.nodes.seen;
        if (!node) return;
        const pictures = shownPictures(view);
        const shown = pictures && Array.isArray(pictures.in_view) ? pictures.in_view.length : 0;
        const replaced = !!(view.draft && view.draft.attachment) || !!this.autoPicture;
        const every = !!pictures && pictures.choice === "every";
        const key = shown && (every || !replaced) ? (every ? "every" : "last") + "|" + shown : "";
        if (node.dataset.key === key) return;
        node.dataset.key = key;
        node.hidden = !key;
        node.innerHTML = "";
        if (!key) return;
        node.dataset.choice = every ? "every" : "last";
        const words = every
            ? (shown === 1 ? "Previous picture included"
                : "All " + shown + " previous pictures included")
            : "Last picture included";
        const said = (every
            ? (shown === 1
                ? "The model sees this conversation's earlier picture with your next message too"
                : "The model sees all " + shown
                    + " of this conversation's earlier pictures with your next message too")
            : "The model sees this conversation's last picture with your next message too")
            + ". ⋯ → Pictures changes it.";
        node.title = said;
        node.setAttribute("aria-label", said);
        node.innerHTML = PICTURE_GLYPH;
        node.appendChild(element("span", "forge-assistant-seen-words", words));
        node.appendChild(element("span", "forge-assistant-seen-count", String(shown)));
    };

    /** ⋯ → Pictures, from the toolbar's line about them. */
    Shell.prototype.openPictures = function () {
        const menu = this.nodes.menu;
        menu.dataset.owner = "utilities";
        this.showMenu("pictures");
        this.nodes.utilities.setAttribute("aria-expanded", "true");
        this.host.openOnly(this.menuHandle);
    };

    /** What Auto Attach takes on Send, before Send: the picture showing in
     *  txt2img or img2img, shown and said, with a ✕ that leaves that picture
     *  out until the gallery shows another (`autoSkipped`). Asked again on
     *  every render and whenever the gallery changes (`watchGallery`). */
    Shell.prototype.renderAutoChip = function (view) {
        const node = this.nodes.autoChip;
        if (!node) return;
        const current = view || this.store.snapshot();
        const picture = this.autoAttachable(current).picture || null;
        this.autoPicture = picture;
        this.watchGallery();
        const key = picture ? picture.src : "";
        if (node.dataset.key === key) return;
        node.dataset.key = key;
        node.innerHTML = "";
        node.hidden = !key;
        if (!key) return;
        const image = element("img", "forge-assistant-thumb");
        image.src = picture.src;
        image.alt = "";
        node.appendChild(image);
        node.appendChild(element("span", "forge-assistant-chip-state",
                                 "Auto Attach \u00b7 from " + picture.label
                                 + " \u00b7 goes with Send"));
        const skip = element("button", "forge-assistant-icon-button", "\u2715");
        skip.type = "button";
        skip.title = "Do not attach this picture";
        skip.setAttribute("aria-label", "Do not attach this picture");
        skip.addEventListener("click", () => {
            const now = this.store.snapshot();
            this.autoSkipped.set(NS.conversationKey(now.selection.character,
                                                    now.selection.thread), picture.src);
            this.renderAutoChip(now);
            this.renderSeen(now);
        });
        node.appendChild(skip);
    };

    /** Auto Attach's chip follows the gallery -- a picture clicked, a
     *  generation finished -- through one observer per gallery, made when the
     *  chip first asks. It only draws the two chips again, which write only
     *  what changed, and never into the gallery it watches. */
    Shell.prototype.watchGallery = function () {
        if (!this.state.autoAttach || typeof MutationObserver !== "function") return;
        const where = GALLERIES[this.host.getActiveWorkspace()];
        const gallery = where ? hostElement(where.id) : null;
        if (!gallery || typeof gallery.querySelector !== "function") return;
        if (!this.watchedGalleries) this.watchedGalleries = [];
        if (this.watchedGalleries.indexOf(gallery) >= 0) return;
        this.watchedGalleries.push(gallery);
        let queued = false;
        const observer = new MutationObserver(() => {
            if (queued) return;
            queued = true;
            const run = () => {
                queued = false;
                const now = this.store.snapshot();
                this.renderAutoChip(now);
                this.renderSeen(now);
            };
            if (typeof window.requestAnimationFrame === "function") {
                window.requestAnimationFrame(run);
            } else {
                setTimeout(run, 16);
            }
        });
        observer.observe(gallery, {childList: true, subtree: true, attributes: true,
                                   attributeFilter: ["class", "src"]});
        this.disposers.push(() => observer.disconnect());
    };

    Shell.prototype.customizeItem = function () {
        const item = element("button", "forge-assistant-menu-item", "Customize\u2026");
        item.type = "button";
        item.setAttribute("role", "menuitem");
        item.setAttribute("aria-haspopup", "dialog");
        item.title = "Colours, title, corners and animation for the button";
        item.addEventListener("click", () => {
            this.closeMenu();
            // Back to the launcher first: it is the thing being customized,
            // and it takes each change live behind the dialog.
            if (this.state.panelOpen) this.close();
            NS.look.editor(this).open();
        });
        return item;
    };

    /** Free Float for both, the one switch it was until 2026-11-06: the
     *  panel's and the launcher's set together. The menu has one of each now
     *  (`setPanelFloat`, `setLauncherFloat`). */
    Shell.prototype.setFreeFloat = function (on) {
        const launcherWas = this.launcherFloats();
        const was = this.state.freeFloat;
        this.state.freeFloat = !!on;
        this.state.launcherFloat = !!on;
        // Anchored, every resting place has the room: no cut size.
        if (!this.state.freeFloat) {
            this.state.fitWidth = null;
            this.state.fitHeight = null;
        }
        // The launcher and the panel each where they are, rather than
        // somewhere of the mode's own choosing: a mode that moves the thing
        // you were looking at is a mode people turn off again to find it.
        if (launcherWas !== this.state.launcherFloat) this.keepPlace(this.nodes.launcher);
        if (was !== this.state.freeFloat) this.keepPlace(this.nodes.panel);
        this._saveFloat();
        this._save();
        this.placeNow();
        return this.state.freeFloat;
    };

    /** Free Float for the panel alone: the launcher keeps its own switch. */
    Shell.prototype.setPanelFloat = function (on) {
        // A launcher still following the panel's switch is given its own
        // first, so it does not move with this one.
        if (typeof this.state.launcherFloat !== "boolean") {
            this.state.launcherFloat = this.launcherFloats();
        }
        const was = this.state.freeFloat;
        this.state.freeFloat = !!on;
        if (!this.state.freeFloat) {
            this.state.fitWidth = null;
            this.state.fitHeight = null;
        }
        if (was !== this.state.freeFloat) this.keepPlace(this.nodes.panel);
        this._saveFloat();
        this._save();
        this.placeNow();
        return this.state.freeFloat;
    };

    /** Free Float for the launcher alone: the panel keeps its own switch. */
    Shell.prototype.setLauncherFloat = function (on) {
        const was = this.launcherFloats();
        this.state.launcherFloat = !!on;
        if (was !== this.state.launcherFloat) this.keepPlace(this.nodes.launcher);
        this._saveFloat();
        this._save();
        this.placeNow();
        return this.state.launcherFloat;
    };

    /** `node`'s own place carried into the mode just turned: turned on, a
     *  free place where it is; turned off, the resting place nearest it.
     *  The one on screen is measured; the one put away is where its own
     *  place says (`placeNames`). */
    Shell.prototype.keepPlace = function (node) {
        const names = this.placeNames(node);
        const shown = !!node && node === (this.state.panelOpen ? this.nodes.panel : this.nodes.launcher);
        const box = shown && typeof node.getBoundingClientRect === "function"
            ? node.getBoundingClientRect() : null;
        const measured = box && box.width > 0 && box.height > 0 ? box : null;
        if (this.floats(node)) {
            this.state[names.at] = measured
                ? fractionOf(measured, viewport(), insets(), null, this.floatHold(node))
                : anchorFraction(this.anchor(node));
            return;
        }
        const at = this.state[names.at];
        if (measured) {
            this.state[names.anchor] = nearestAnchor(
                {x: measured.left + measured.width / 2, y: measured.top + measured.height / 2},
                {width: measured.width, height: measured.height}, viewport(), insets(),
                this.anchor(node));
        } else if (at) {
            this.state[names.anchor] = anchorNear(at);
        }
    };

    /** The resting place nearest a free place: the six are the free places
     *  at either end and the middle across, and at either end up and down
     *  (`anchorFraction`), so the nearest is the nearest of those on each. */
    function anchorNear(at) {
        const x = at.x <= 0.25 ? "left" : (at.x >= 0.75 ? "right" : "center");
        return (at.y < 0.5 ? "top" : "bottom") + "-" + x;
    }

    // Giving a card back is slow enough to be worth saying so about, and it is
    // one of the few things here that half-succeed: the language model stops
    // and the checkpoint refuses because a generation is running. So the answer
    // is what was actually released, in the words the server used, rather than
    // a tick.
    Shell.prototype.unload = function (scope, label) {
        this.say(label + "\u2026", "info");
        this.store.request("/unload", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({scope}),
        }).then((found) => {
            this.say(found.message || "Released.", found.failed && found.failed.length
                ? "warn" : "info");
        }).catch((error) => {
            this.say((error && error.message) || "Nothing could be unloaded.", "warn");
        });
    };

    // -- keyboard ------------------------------------------------------------ //

    Shell.prototype.composerKey = function (event) {
        if (event.isComposing || event.keyCode === 229) return;   // IME
        if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
            event.preventDefault();
            this.send();
            return;
        }
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            this.send();
        }
    };

    // Get out of the way of somebody else's dialog.
    //
    // Reported against Mini Paint NEO's Send to WanGP popup: the assistant's
    // launcher sat on top of it, and in focus mode the focused workspace
    // covered it outright. Both were stacking order -- that popup drew at
    // `z-index: 60` against this extension's 1100 and 1200 -- and it is fixed
    // on that side, where the number belongs. What is left is the part only
    // this side can do: a panel covering a dialog is still covering it,
    // whatever the numbers say, so the panel puts itself away.
    //
    // Back to the launcher, not gone: the launcher is small, it is what the
    // panel is minimised to by its own ✕, and it leaves the way back exactly
    // where it always is. Nothing is reopened when the dialog closes -- a
    // panel that springs back over the page somebody has returned to is the
    // same complaint from the other end.
    //
    // Focus mode is deliberately untouched. The dialog draws above it now, so
    // there is nothing to leave, and a workspace that emptied itself every
    // time a popup opened would be worse than the bug.
    //
    // A sheet is not yielded to (mc_sheet.js, `sheet: true` on the event): it
    // covers the whole window and dims it, panel and all, so there is nothing
    // the panel is in the way of -- and the gear's editor is opened from the
    // docked settings column, inside the panel, which has to be where it was
    // when the editor closes.
    Shell.prototype.yieldTo = function (event) {
        const detail = (event && event.detail) || {};
        if (!detail.open) return false;
        if (detail.sheet === true) return false;
        if (!this.state.panelOpen) return false;
        this.closeMenu();
        this.close();
        return true;
    };

    Shell.prototype.documentKey = function (event) {
        if (event.key !== "Escape") return;
        // The customize dialog's Escape is its own: it cancels the edit. Taken
        // here it would have left focus mode instead, behind the dialog. The
        // system prompt editor's is its own for the same reason: it asks
        // before an unapplied edit is thrown away.
        if (this.lookEditor && this.lookEditor.isOpen()) return;
        if (NS.systemEditor && NS.systemEditor.isOpen()) return;
        // The message editor's Escape is its own too: it cancels the edit.
        if (window.mcMessageEditor && window.mcMessageEditor.isOpen()) return;
        // And the LoRA viewer's, which cancels it (model_chain_lora_viewer.js
        // takes Escape on the window first; this is the same answer if not).
        if (window.mcLoraViewer && window.mcLoraViewer.isOpen()) return;
        // And a sheet's (mc_sheet.js), which takes Escape on the window first.
        if (window.mcSheet && window.mcSheet.isOpen()) return;
        // The Aa sliders, while they are up, before anything of the panel's:
        // put away, and the keyboard back on Aa when it was on them. Tab
        // carries it on from the last slider into the send box, and an
        // Escape there leaves it where the words are.
        if (this.textSizes && !(event.isComposing || event.keyCode === 229)) {
            event.preventDefault();
            event.stopPropagation();
            const active = document.activeElement;
            this.closeTextSizes(!!active && (this.textSizes.box.contains(active)
                                             || active === this.nodes.textSize));
            return;
        }
        const context = {
            composing: event.isComposing || event.keyCode === 229,
            nativeDialog: false,
            hostDialogOpen: NS.hostInDialog(document.activeElement),
            insideAssistant: this.nodes.root
                && this.nodes.root.contains(document.activeElement),
            assistantMenuOpen: this.nodes.menu && !this.nodes.menu.hidden,
            focusActive: this.focus.isActive(),
            // With no ✕ (Tap Outside to Close on), Escape in the open panel is
            // the keyboard's way to put it away.
            closesPanel: !!(this.state.panelOpen && this.state.tapToClose),
        };
        const action = NS.escapeOrder(event, context);
        if (!action) return;                  // the host's Escape still stands
        event.preventDefault();
        event.stopPropagation();
        if (action === "close-menu") this.closeMenu();
        else if (action === "exit-focus") this.toggleFocus();
        else if (action === "close-panel") this.close();
    };

    /** Which edges the corner moves: the ones away from where the panel is
     *  held. Anchored, the anchor's corner is held, so the corner is the one
     *  opposite (left of a panel on the right, top of a panel along the
     *  bottom), and a panel centred across the window grows both ways, twice
     *  what the hand moves; floating, the corner away from the window's
     *  nearest; the phone's sheet is the screen's width, and only its free
     *  edge moves -- the top of a sheet along the bottom. `x` is "left",
     *  "right" or null, `y` "top" or "bottom". */
    Shell.prototype.cornerSides = function (sheet) {
        const panel = this.nodes.panel;
        const parts = this.anchor(panel).split("-");
        const vertical = parts[0];
        const horizontal = parts[1];
        if (sheet === undefined) {
            sheet = !!(panel && panel.classList && panel.classList.contains("forge-assistant-sheet"));
        }
        if (sheet) {
            return {x: null, y: vertical === "top" ? "bottom" : "top", factor: 1};
        }
        if (this.state.freeFloat && panel && panel.getBoundingClientRect) {
            const box = panel.getBoundingClientRect();
            const view = viewport();
            return {x: box.left + box.width / 2 >= view.left + view.width / 2 ? "left" : "right",
                    y: box.top + box.height / 2 >= view.top + view.height / 2 ? "top" : "bottom",
                    factor: 1};
        }
        return {x: horizontal === "left" ? "right" : "left",
                y: vertical === "top" ? "bottom" : "top",
                factor: horizontal === "center" ? 2 : 1};
    };

    /** The corner's place, for the stylesheet: "top-left" and so on, or the
     *  edge alone ("top", "bottom") on the sheet. */
    function cornerName(sides) {
        return sides.x ? sides.y + "-" + sides.x : sides.y;
    }

    /** The conversation's height now, and the least and most it may be:
     *  what the transcript is drawn at -- or, docked, the height the docked
     *  view is given for it (`sizeDock`, the transcript's max-height) -- the
     *  floor, or less if it is drawn shorter, and the panel's cap less
     *  everything else in the panel. */
    Shell.prototype.conversationRange = function () {
        const panel = this.nodes.panel;
        const transcript = this.nodes.transcript;
        const body = this.nodes.body;
        const hidden = !!(this.dockedNow || (body && body.hidden));
        let current = hidden ? NaN : ((transcript && transcript.offsetHeight) || 0);
        let cap = NaN;
        // Pixels only: the phone's sheet caps itself as a percentage of the
        // window, which a computed style reports as it was written ("100%"),
        // and read as a number that was a cap of a hundred pixels.
        const pixels = (value) => (/px$/.test(String(value || "")) ? parseFloat(value) : NaN);
        try {
            if (hidden) current = pixels(window.getComputedStyle(transcript).maxHeight);
            cap = pixels(window.getComputedStyle(panel).maxHeight);
        } catch (error) { /* a host without computed styles */ }
        if (!(current >= 0)) current = MIN_CONVERSATION;
        if (!(cap > 0)) cap = viewport().height - 2 * WIDE_GAP;
        const extra = Math.max(0, ((panel && panel.offsetHeight) || 0) - current);
        const least = Math.min(MIN_CONVERSATION, Math.round(current));
        const most = Math.max(least, Math.floor(cap - extra));
        return {fromHeight: Math.min(most, Math.max(least, Math.round(current))), least, most};
    };

    /** What of a floating panel stays where it is while the corner or the
     *  edge resizes it: the edges opposite the ones that move, so the edge
     *  under the hand follows the hand. Anchored, the anchor holds already. */
    Shell.prototype.heldEdges = function (sides) {
        const panel = this.nodes.panel;
        if (!this.state.freeFloat || !panel || !panel.getBoundingClientRect) return null;
        const box = panel.getBoundingClientRect();
        const held = {};
        if (sides.x === "left") held.right = box.right;
        else if (sides.x === "right") held.left = box.left;
        if (sides.y === "top") held.bottom = box.bottom;
        else if (sides.y === "bottom") held.top = box.top;
        return held;
    };

    /** The conversation's height on the panel, as one variable the
     *  stylesheet sizes the transcript from -- and so the docked view, which
     *  is the conversation's height (`sizeDock`). Unset, the stylesheet's. */
    Shell.prototype.applyConversationHeight = function () {
        const panel = this.nodes.panel;
        if (!panel || !panel.style) return;
        const height = this.state.conversationHeight;
        if (height > 0) {
            const value = Math.round(height) + "px";
            if (panel.style.getPropertyValue(CONVERSATION_VAR) !== value) {
                panel.style.setProperty(CONVERSATION_VAR, value);
            }
        } else if (panel.style.getPropertyValue(CONVERSATION_VAR)) {
            panel.style.removeProperty(CONVERSATION_VAR);
        }
        if (panel.classList) {
            if (height > 0) panel.classList.add(SIZED_CLASS);
            else panel.classList.remove(SIZED_CLASS);
        }
    };

    function clampWidth(width) {
        return Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, width));
    }

    /** Resized from the keyboard, or put back: placed once, a floating panel
     *  holding the edges the hand would have. */
    Shell.prototype.resizedOnce = function (sides) {
        this.sizeHold = sides ? this.heldEdges(sides) : null;
        this.applyConversationHeight();
        this.placeNow();
        this.sizeHold = null;
        this._save();
        if (this.state.freeFloat) this._saveFloat();
    };

    Shell.prototype.resizeKey = function (event, handle) {
        if (handle && handle === this.nodes.corner) {
            this.cornerKey(event);
            return;
        }
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        this.adoptFit();
        const step = event.key === "ArrowLeft" ? RESIZE_STEP : -RESIZE_STEP;
        const width = (this.state.panelWidth || NOMINAL_WIDTH) + step;
        this.state.panelWidth = clampWidth(width);
        this._save();
        this.placeNow();
    };

    /** The corner's arrows move it: left and right the side it is on, up and
     *  down its edge. */
    Shell.prototype.cornerKey = function (event) {
        const keys = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
        const move = keys[event.key];
        if (!move) return;
        this.adoptFit();
        const sides = this.cornerSides();
        const grow = move[0] ? (sides.x ? move[0] * (sides.x === "left" ? -1 : 1) : 0)
            : move[1] * (sides.y === "top" ? -1 : 1);
        if (!grow) return;
        event.preventDefault();
        if (move[0]) {
            const width = (this.state.panelWidth || this.nodes.panel.offsetWidth || NOMINAL_WIDTH)
                + grow * RESIZE_STEP * sides.factor;
            this.state.panelWidth = clampWidth(width);
        } else {
            const range = this.conversationRange();
            this.state.conversationHeight = Math.min(range.most, Math.max(range.least,
                range.fromHeight + grow * RESIZE_STEP)) || null;
        }
        this.resizedOnce(sides);
    };

    /** The panel's own size again: its width, and the conversation as tall
     *  as its messages up to the stylesheet's cap. */
    Shell.prototype.resetSize = function () {
        if (this.resizing) this.endResize(null, true);
        this.state.panelWidth = null;
        this.state.conversationHeight = null;
        this.state.fitWidth = null;
        this.state.fitHeight = null;
        this.resizedOnce(this.cornerSides());
    };

    // The edge handle and the corner. It used to add a pointermove and a
    // pointerup listener to the window per gesture and take them off only on
    // pointerup -- so a gesture that ended any other way (a touch the browser
    // cancelled, a release outside the window) left them there, and from then
    // on every pointer movement anywhere on the page resized the panel and
    // forced a layout doing it. Now it is the same machine as the other two:
    // one set of listeners for the life of the shell, a pointer id, capture,
    // and an end that every way out reaches. The edge moves the panel's left
    // side; the corner the sides `cornerSides` names, the conversation's
    // height with the vertical one.
    /** A floating panel cut by a drag, taken at the size it is drawn: the
     *  corner and the edge resize what is on the screen. Its width becomes
     *  its own; its conversation, as tall as it is drawn. Nothing moves. */
    Shell.prototype.adoptFit = function () {
        if (!(this.state.fitWidth > 0) && !(this.state.fitHeight > 0)) return false;
        if (this.state.fitWidth > 0) this.state.panelWidth = clampWidth(this.state.fitWidth);
        if (this.state.fitHeight > 0) {
            const transcript = this.nodes.transcript;
            let drawn = transcript && !this.dockedNow ? transcript.offsetHeight : 0;
            const slot = this.nodes.dock;
            if (this.dockedNow && slot && transcript) {
                // Docked, the conversation's height is what the slot is given
                // for it (`sizeDock`), less what the cut took off the slot.
                let most = NaN;
                try {
                    most = parseFloat(window.getComputedStyle(transcript).maxHeight);
                } catch (error) { /* a host without computed styles */ }
                const given = parseFloat(slot.style && slot.style.height);
                if (most > 0 && given > 0) drawn = most - Math.max(0, given - (slot.offsetHeight || 0));
            }
            if (drawn > 0) this.state.conversationHeight = Math.round(drawn);
        }
        this.state.fitWidth = null;
        this.state.fitHeight = null;
        this.applyConversationHeight();
        return true;
    };

    Shell.prototype.startResize = function (event, handle) {
        if (event.button !== undefined && event.button !== 0) return;
        if (!event.isPrimary) return;
        this.adoptFit();
        const node = handle || this.nodes.resize;
        const sides = node && node === this.nodes.corner ? this.cornerSides()
            : {x: "left", y: null, factor: 1};
        const resizing = {
            pointerId: event.pointerId,
            handle: node,
            start: event.clientX,
            startY: event.clientY,
            from: this.state.panelWidth || this.nodes.panel.offsetWidth || NOMINAL_WIDTH,
            sides,
        };
        if (sides.y) Object.assign(resizing, this.conversationRange());
        this.resizing = resizing;
        this.sizeHold = this.heldEdges(sides);
        try {
            node.setPointerCapture(event.pointerId);
        } catch (error) { /* capture is an optimisation, not a requirement */ }
        event.preventDefault();
    };

    Shell.prototype.moveResize = function (event) {
        const resizing = this.resizing;
        if (!resizing || event.pointerId !== resizing.pointerId) return;
        const sides = resizing.sides || {x: "left", y: null, factor: 1};
        if (sides.x) {
            const dx = (event.clientX - resizing.start) * (sides.x === "left" ? -1 : 1);
            this.state.panelWidth = clampWidth(resizing.from + dx * (sides.factor || 1));
        }
        if (sides.y && typeof event.clientY === "number") {
            const dy = (event.clientY - resizing.startY) * (sides.y === "top" ? -1 : 1);
            // Dragged back to nothing, it is the stylesheet's again.
            this.state.conversationHeight = Math.round(Math.min(resizing.most,
                Math.max(resizing.least, resizing.fromHeight + dy))) || null;
            this.applyConversationHeight();
        }
        // Once a frame, not once an event: a pointer reports far more often
        // than the screen draws, and every placement reads the panel's size.
        this.place();
    };

    Shell.prototype.endResize = function (event, cancelled) {
        const resizing = this.resizing;
        if (!resizing || (event && event.pointerId !== resizing.pointerId)) return;
        // Cleared before capture is released, so the `lostpointercapture` that
        // releasing causes finds nothing to end.
        this.resizing = null;
        const node = resizing.handle || this.nodes.resize;
        try {
            node.releasePointerCapture(resizing.pointerId);
        } catch (error) { /* never held, or already released */ }
        // A cancelled resize keeps the size it reached: it was on screen the
        // whole time, and snapping back would be the surprise.
        void cancelled;
        this._save();
        this.placeNow();
        // Placed for the last time holding what the hand held; a floating
        // panel's place is its fraction, kept between sessions.
        this.sizeHold = null;
        if (this.state.freeFloat) this._saveFloat();
    };

    // -- attachments ---------------------------------------------------------- //
    //
    // Several pictures go with one message (2026-12-10: the user asked for
    // several pictures in one message -- picked together from the paperclip,
    // pasted together, or held one after another in Conversation+): the draft
    // keeps the first as its `attachment` and the rest after it in `more`
    // (forge_assistant_store.js), the server takes them all on one Send, and a
    // video goes alone in its message.

    /** What is said when a message would carry more pictures than the server
     *  takes in one (mc_llm_conversation_ops): the store refuses the ninth. */
    const TOO_MANY_PICTURES = "A message carries at most 8 pictures.";

    /** Every picture, or the video, a draft carries, the first first -- the
     *  store's own reading, here too because this file loads before the store's. */
    function draftAttachments(draft) {
        return [draft.attachment].concat(draft.more || []).filter(Boolean);
    }

    /** Whether `file` is a video: by the trimmer's own rule, else by its type,
     *  so one picked while the trimmer has not loaded is said so rather than
     *  sent the picture's way to be refused as no picture. */
    function isVideoFile(file) {
        const trimmer = window.mcVideoTrimmer;
        return trimmer && typeof trimmer.isVideo === "function" ? trimmer.isVideo(file)
            : /^video\//i.test(String(file.type));
    }

    /** The staged uploads among `gone` given up on the server: nothing will
     *  send them, and the server keeps only so many for a conversation. */
    function giveUp(store, gone) {
        gone.forEach((one) => {
            if (!one || !one.token) return;
            fetch(NS.route("/attachments/" + encodeURIComponent(one.token)),
                  {method: "DELETE", credentials: "same-origin",
                   headers: store.headers()}).catch(() => undefined);
        });
    }

    /** Uploads that will not be sent, given up on the server (Conversation+'s Edit). */
    Shell.prototype.giveUp = function (store, gone) {
        giveUp(store, gone);
    };

    Shell.prototype.paste = function (event) {
        const files = this.pastedFiles(event, this.nodes && this.nodes.input);
        if (files.length) this.pickFiles(files);
    };

    // What a paste may carry into a message: the pictures the server takes
    // (mc_llm_attachment_staging: PNG, JPEG, WebP) and the videos the trimmer
    // cuts (2026-12-11: "i need the ability to copy and paste files into the
    // reply box if they have accepted file types").
    const PASTED_PICTURE = /^image\/(png|jpeg|webp)$/i;
    // The name a browser gives a picture pasted from the clipboard, which every
    // such picture shares: a pasted one is named by the time it came instead, so
    // @object.info.attach can tell one from the next.
    const PASTED_NAME = /^image\.(png|jpe?g|webp)$/i;

    /** The files `event` pastes that a message takes, in order -- a picture with
     *  the name every pasted picture shares (`pastedGeneric`) named by the time it
     *  came instead -- or none. When there are some, the paste is taken
     *  from the box, and the words pasted with them put back in it at the caret
     *  (`input`): taking somebody's words to keep their picture is not a trade
     *  anybody asked for. A file's own name or path pasted as words with it --
     *  what a file manager puts beside a copied file -- is not put back.
     *  `options.videos` false takes pictures alone (LLM Studio's edit row). The
     *  panel's, the studio's, the room's and LLM Studio's send boxes read a
     *  paste here (`NS.pastedFiles`). */
    function pastedFiles(event, input, options) {
        const data = event && event.clipboardData;
        if (!data) return [];
        const videos = !options || options.videos !== false;
        const items = Array.prototype.slice.call(data.items || []);
        let files = items.filter((item) => item.kind === "file").map((item) => item.getAsFile()).filter(Boolean);
        if (!files.length) files = Array.prototype.slice.call(data.files || []);
        const taken = files.filter((file) => PASTED_PICTURE.test(String(file.type))
            || (videos && isVideoFile(file)));
        if (!taken.length) return [];          // ordinary text paste, untouched
        event.preventDefault();
        const words = typeof data.getData === "function" ? String(data.getData("text/plain") || "") : "";
        const names = files.map((file) => String(file.name || "")).filter(Boolean);
        const lines = words.split(/\r\n|\r|\n/).map(plainLine).filter(Boolean);
        const own = lines.length > 0 && lines.every((line) => names.some((name) =>
            line === name || line.slice(-name.length - 1) === "/" + name
            || line.slice(-name.length - 1) === "\\" + name));
        if (words && !own && input && typeof input.setRangeText === "function") {
            const start = input.selectionStart === null || input.selectionStart === undefined
                ? input.value.length : input.selectionStart;
            const end = input.selectionEnd === null || input.selectionEnd === undefined ? start : input.selectionEnd;
            input.setRangeText(words, start, end, "end");
            input.dispatchEvent(new Event("input", {bubbles: true}));
        }
        const at = new Date();
        const stamp = [at.getHours(), at.getMinutes(), at.getSeconds()]
            .map((part) => String(part).padStart(2, "0")).join("");
        let count = 0;
        return taken.map((file) => {
            if (!pastedGeneric(file)) return file;
            count += 1;
            const ext = (/\/(png|jpeg|webp)$/i.exec(String(file.type)) || [])[1] || "png";
            const name = "pasted-" + stamp + (count > 1 ? "-" + count : "") + "."
                + (ext.toLowerCase() === "jpeg" ? "jpg" : ext.toLowerCase());
            try {
                return new File([file], name, {type: file.type, lastModified: file.lastModified});
            } catch (error) {
                return file;          // a browser with no File constructor: its own name
            }
        });
    }
    NS.pastedFiles = pastedFiles;

    Shell.prototype.pastedFiles = function (event, input, options) {
        return pastedFiles(event, input, options);
    };

    /** A line pasted beside a file, as a file's name or path is compared with it:
     *  trimmed, a file address read as its path. */
    function plainLine(line) {
        let text = String(line || "").trim();
        if (/^file:/i.test(text)) {
            try {
                text = decodeURIComponent(text);
            } catch (error) { /* left as it came */ }
        }
        return text;
    }

    /** Whether `file` is a picture that came with the name every pasted picture
     *  has, or with none. A video keeps whatever name it came with. */
    function pastedGeneric(file) {
        const name = String((file && file.name) || "");
        return PASTED_PICTURE.test(String((file && file.type) || "")) && (!name || PASTED_NAME.test(name));
    }

    /** Files for the next message, from the paperclip or pasted, into `into`'s
     *  draft -- Conversation+'s room hands its own store, the bank its threads
     *  are in -- else the panel's: every picture added after those already
     *  there, or a video to the trimmer (`stageVideo`), alone, as a video goes
     *  in its message. `tell` says what happened where the files were picked:
     *  the panel's own line when none is given. */
    Shell.prototype.pickFiles = function (files, into, tell) {
        const say = typeof tell === "function" ? tell : (text, kind) => this.tell(text, kind);
        const list = files.filter(Boolean);
        const video = list.find(isVideoFile);
        if (video) {
            if (list.length > 1) {
                say("A video goes alone in its message, so only the video was taken.", "info");
            }
            this.stageVideo({file: video, name: video.name}, say, into);
            return;
        }
        for (const file of list) {
            const done = this.stageFile(file, into);
            if (done === "full") say(TOO_MANY_PICTURES, "info");
            // Nothing more once the message is full, or a video it carries was kept.
            if (done !== "attached") return;
        }
    };

    /** A picture for the next message, into `into`'s draft, else the panel's:
     *  after the others, or in place of a video, which goes alone, once you say
     *  so. "attached"; "full" when the message carries as many as it can; ""
     *  when you kept the video. */
    Shell.prototype.stageFile = function (file, into) {
        const store = into || this.store;
        const view = store.snapshot();
        // The conversation it was picked for, whichever is on screen when its
        // upload ends.
        const key = NS.conversationKey(view.selection.character, view.selection.thread);
        const video = draftAttachments(store.draft(key)).find((one) =>
            one.kind === "video" && one.state !== "failed");
        if (video) {
            if (!window.confirm("Replace the video already attached to this message?")) return "";
            giveUp(store, [video]);
        }
        // A local identity per attempt, so a late completion of an upload the
        // reader has since taken off cannot put it back.
        const localId = NS.uuid();
        const name = file.name || "Image";
        const preview = URL.createObjectURL(file);
        if (!store.addAttachment({localId, state: "uploading", name, preview}, key)) {
            URL.revokeObjectURL(preview);
            return "full";
        }
        store.upload(file).then((found) => {
            // `info`: the settings it carried as it arrived -- Forge's or WanGP's -- which
            // @object.info.attach names it by (mc_plus_attached).
            const ready = {localId, state: "ready", token: found.token, name: found.name || name, preview,
                           info: String(found.info || "")};
            // Taken off while it uploaded: nothing will send what was staged.
            if (!store.updateAttachment(localId, ready, key)) giveUp(store, [ready]);
        }).catch((error) => {
            store.updateAttachment(localId, {localId, state: "failed", name, preview,
                                             reason: (error && error.message)
                                                 || "That picture could not be used."}, key);
        });
        return "attached";
    };

    /** A file from the paperclip: a video to the trimmer, a picture added to
     *  the next message (`pickFiles`). */
    Shell.prototype.picked = function (file, into, tell) {
        this.pickFiles([file], into, tell);
    };

    /**
     * A video for the next message: the part of it the model is shown chosen
     * and cut in the trimmer (mc_video_trimmer.js), and the clip attached as a
     * picture is, by its token -- the chip shows its contact sheet. `what` is
     * the trimmer's: `{file}` from the paperclip, `{wangp: {src}}` from the
     * studio. A video goes alone in its message: what is attached already is
     * replaced once you say so. Resolves with the attachment, or null.
     */
    Shell.prototype.stageVideo = function (what, tell, into) {
        const say = typeof tell === "function" ? tell : (text, kind) => this.tell(text, kind);
        const store = into || this.store;
        const trimmer = window.mcVideoTrimmer;
        if (!trimmer || typeof trimmer.open !== "function") {
            say("The video trimmer did not load. Reload the page.", "warn");
            return Promise.resolve(null);
        }
        const view = store.snapshot();
        const key = NS.conversationKey(view.selection.character, view.selection.thread);
        if (draftAttachments(store.draft(key)).some((one) => one.state !== "failed")) {
            if (!window.confirm("Replace what is already attached to this message?")) {
                return Promise.resolve(null);
            }
        }
        // Whose conversation the clip goes to: a part its character watched
        // before is sent as what it wrote down, and the trimmer says so.
        const asked = Object.assign({character: view.selection.character || ""}, what || {});
        return trimmer.open(asked).then((staged) => {
            if (!staged) return null;
            if (staged.refused) {
                say(staged.refused, "warn");
                return null;
            }
            const attachment = videoAttachment(staged);
            // Everything it replaces is given up: the video goes alone.
            giveUp(store, draftAttachments(store.draft(key)));
            store.setAttachment(attachment, key);
            return attachment;
        }, () => {
            say("The video trimmer could not be opened. Reload the page.", "warn");
            return null;
        });
    };

    /** One of what the draft of `key` carries taken off it and given up on the
     *  server: the one called `localId` -- a chip's ✕ -- else the first. The
     *  panel's ✕es, and the studio's and the room's. */
    Shell.prototype.dropAttachment = function (key, into, localId) {
        const store = into || this.store;
        const held = draftAttachments(store.draft(key));
        const current = localId ? held.find((one) => one.localId === localId) : held[0];
        giveUp(store, [current]);
        if (localId) store.removeAttachment(localId, key);
        else store.setAttachment(null, key);
    };

    /** A cut clip as the draft's attachment. */
    function videoAttachment(staged) {
        const video = staged.video || {};
        return {localId: NS.uuid(), state: "ready", token: staged.token, kind: "video",
                name: staged.name || "Video", preview: video.preview || "", info: String(staged.info || ""),
                video: {seconds: Number(video.seconds) || 0, frames: Number(video.frames) || 0,
                        tokens: Number(video.tokens) || 0}};
    }

    /** "20 s video · about 4,522 tokens". */
    function videoWords(attachment) {
        const video = (attachment && attachment.video) || {};
        const seconds = Number(video.seconds) || 0;
        const length = seconds >= 10 ? Math.round(seconds) + " s"
            : (Math.round(seconds * 10) / 10) + " s";
        const tokens = Number(video.tokens) || 0;
        return length + " video" + (tokens ? " \u00b7 about " + tokens.toLocaleString()
            + " tokens" : "");
    }
    NS.videoWords = videoWords;

    // -- sending --------------------------------------------------------------- //

    // The RAM disk notice (javascript/mc_ram_disk.js, docs/07 §88): Send, Send again,
    // Regenerate and Continue hold, with the notice open, while the RAM disk is off and
    // that is not acknowledged. The server refuses them then too (RAM_DISK_OFF).
    const RAM_DISK_ACTIONS = ["regenerate", "continue", "resend_from_user"];

    function ramDiskHolds() {
        const notice = window.mcRamDisk;
        return !!(notice && typeof notice.holds === "function" && notice.holds());
    }

    Shell.prototype.send = function () {
        const view = this.store.snapshot();
        if (!this.canSend(view) || this.savingUpdates) return;
        if (ramDiskHolds()) return;
        // `@krea.photo.update` alone saves the macro and sends nothing, its answer
        // on the status line (the store's submitUpdates; 2026-12-11: "The
        // confirmation message should just show up as a quick status where other
        // LLM status are in our chat at the bottom status area"); and so does a
        // `.new`, with the LoRAs it is to have (NS.onlySaves, mc_plus_new).
        const updates = typeof NS.onlySaves === "function" ? NS.onlySaves(this.nodes.input.value)
            : (typeof NS.onlyUpdates === "function" ? NS.onlyUpdates(this.nodes.input.value) : null);
        if (updates && typeof this.store.submitUpdates === "function") {
            this.store.setDraftText(this.nodes.input.value);
            const key = NS.conversationKey(view.selection.character, view.selection.thread);
            this.savingUpdates = true;
            this.store.submitUpdates(key).then((outcome) => {
                this.savingUpdates = false;
                if (!outcome) {
                    this.sendWords();
                    return;
                }
                this.emptyComposer(key);
                this.tell(outcome.said, outcome.kind);
            }, (error) => {
                this.savingUpdates = false;
                this.tell((error && error.message) || "That macro could not be saved.", "warn");
            });
            return;
        }
        this.sendWords();
    };

    /** A message of words, and what goes with it, sent. */
    Shell.prototype.sendWords = function () {
        const view = this.store.snapshot();
        if (!this.canSend(view)) return;
        this.store.setDraftText(this.nodes.input.value);
        const picked = this.autoAttachable(this.store.snapshot());
        if (picked.note) this.tell(picked.note, picked.kind);
        if (!picked.picture) {
            this.submitDraft(null);
            return;
        }
        // The picture first, then the message -- through the same upload the
        // paperclip uses, so it arrives exactly as one attached by hand does.
        // Send is disabled while it uploads (an attachment that is not ready
        // cannot be sent), so a second press cannot send the words without it.
        const key = NS.conversationKey(view.selection.character, view.selection.thread);
        const epoch = view.selection.epoch;
        this.attachShowing(picked.picture, key).then((attached) => {
            if (this.store.snapshot().selection.epoch !== epoch) {
                this.tell("The conversation changed while the picture was attaching. "
                          + "It is in that conversation's draft; press Send there.", "warn");
                return;
            }
            if (!attached) {
                this.tell("Auto Attach could not attach the picture from "
                          + picked.picture.label + (this.attachFailure
                          ? " (" + this.attachFailure + ")" : "")
                          + ". Sent without it.", "warn");
            }
            this.submitDraft(attached ? picked.picture : null);
        });
    };

    Shell.prototype.submitDraft = function (picture) {
        const view = this.store.snapshot();
        const key = NS.conversationKey(view.selection.character, view.selection.thread);
        this.store.submit().then((outcome) => {
            if (outcome && outcome.ok && picture) this.autoSent.set(key, picture.src);
            if (outcome && outcome.ok) this.emptyComposer(key);
            if (outcome && outcome.lost) {
                this.say("Checking whether your message was sent…", "warn");
                this.store.checkPending().then((found) => {
                    if (found && found.ok) this.store.refresh();
                    else this.say("Your message was not sent. Press Send to try again.",
                                  "warn");
                });
                return;
            }
            if (outcome && !outcome.ok) {
                this.say((outcome.error && outcome.error.message)
                    || "That could not be sent.", "warn");
            }
        });
    };

    /** The box, emptied once what was in it has been sent.
     *
     * `render` never rewrites the box while it has focus -- a redraw arriving
     * while somebody types must not take their words away -- and a message
     * sent with Enter is a message sent from a box that still has focus. So
     * the store emptied the draft and the box went on showing it: "if i hit
     * enter ... the prompt stays in the input field". Send by the button moved
     * focus to the button first, which is why that way worked.
     *
     * Emptied only when the store emptied the draft, which it does only if
     * nothing was typed while the send was in flight: anything typed then is
     * newer than the send, and stays.
     */
    Shell.prototype.emptyComposer = function (key) {
        const input = this.nodes.input;
        if (!input || this.store.draft(key).text) return false;
        input.value = "";
        this.grow();
        return true;
    };

    // -- Auto Attach ---------------------------------------------------------- //
    //
    // "When conversation mode is open, I want an option to enable the current
    // visible image in the text to image or image to image tab (which ever is
    // open at the time) to be an automatic input to the next LLM prompt ... If
    // i am not on either of those tabs, or gallery is empty, then nothing
    // should be attached."
    //
    // "Visible" is Forge's own answer to "which picture", the one its Send to
    // img2img buttons use: the picture you clicked in the gallery, and the
    // first one when you have not clicked any. Read off the gallery rather than
    // asked of Python, because which thumbnail is selected is a fact only the
    // page knows.
    //
    // Three reasons a picture is left out even with the mode on, each said:
    //
    // * a picture of your own is already attached -- that one is sent;
    // * the model running cannot see pictures -- the server refuses any
    //   message carrying one, so every message would bounce;
    // * it is the same picture Auto Attach sent last time in this conversation
    //   and the conversation still has a picture in it. The model keeps the
    //   newest picture of a thread in view -- or every one, the thread's
    //   choice (the server's mc_llm_window) -- so a second copy of the same
    //   one is context spent on nothing. A new picture in the gallery is
    //   attached as usual.
    //
    // And what it will attach is never a surprise: its chip over the draft
    // shows the picture before Send (`renderAutoChip`), and its ✕ leaves
    // that picture out.

    const GALLERIES = {
        tab_txt2img: {id: "txt2img_gallery", label: "txt2img"},
        tab_img2img: {id: "img2img_gallery", label: "img2img"},
    };

    // In order: Gradio's preview of the selected picture, the selected
    // thumbnail, the first thumbnail, and -- for a theme that renames all of
    // those -- the first picture in the gallery that is not Forge's live
    // preview of a generation still running.
    const SHOWING = [".preview img[data-testid=\"detailed-image\"]",
                     ".preview .media-button img",
                     ".thumbnail-item.selected img",
                     ".thumbnail-item img"];

    function showingIn(gallery) {
        for (let at = 0; at < SHOWING.length; at += 1) {
            const found = gallery.querySelector(SHOWING[at]);
            if (found) return found;
        }
        const all = typeof gallery.querySelectorAll === "function"
            ? gallery.querySelectorAll("img") : [];
        return Array.prototype.find.call(all, (image) =>
            !(typeof image.closest === "function" && image.closest(".livePreview"))) || null;
    }

    function fileNameOf(src) {
        const path = String(src || "").split(/[?#]/)[0];
        const last = path.slice(path.lastIndexOf("/") + 1);
        let name = last;
        try {
            name = decodeURIComponent(last);
        } catch (error) { /* a name that is not valid percent-encoding stays as it is */ }
        name = name.replace(/^file=/, "");
        name = name.slice(name.lastIndexOf("/") + 1);
        return name || "image.png";
    }

    /** The picture showing in this workspace's gallery, or null. */
    function showingPicture(workspace) {
        const where = GALLERIES[workspace];
        if (!where) return null;
        const gallery = hostElement(where.id);
        if (!gallery || typeof gallery.querySelector !== "function") return null;
        const image = showingIn(gallery);
        const src = image && (image.currentSrc || image.src
            || (typeof image.getAttribute === "function" ? image.getAttribute("src") : ""));
        if (!src) return null;
        return {src: String(src), label: where.label, name: fileNameOf(src)};
    }

    /** What Auto Attach would do with this send: `{picture}` to attach one,
     *  and a `note` whenever it leaves one out for a reason worth saying. */
    Shell.prototype.autoAttachable = function (view) {
        if (!this.state.autoAttach) return {};
        if (view.draft && view.draft.attachment) return {};
        const picture = showingPicture(this.host.getActiveWorkspace());
        if (!picture) return {};
        if (view.capabilities && view.capabilities.vision === false) {
            return {note: "Auto Attach left the picture out: the model running cannot "
                          + "see pictures.", kind: "warn"};
        }
        const key = NS.conversationKey(view.selection.character, view.selection.thread);
        // Left out by the chip's ✕ (`renderAutoChip`): until the gallery
        // shows another picture, and said there rather than here.
        if (this.autoSkipped && this.autoSkipped.get(key) === picture.src) return {};
        const messages = (view.conversation && view.conversation.messages) || [];
        if (this.autoSent.get(key) === picture.src
            && messages.some((message) => message.attachment)) {
            return {note: "Same picture as last time, so it was not attached again.",
                    kind: "info"};
        }
        return {picture};
    };

    // What the server takes as it is, and how large. Anything else -- a format
    // Forge was told to save in that staging does not read, or an upscale past
    // the limit -- is drawn onto a canvas and sent as a JPEG instead: the model
    // sees a few hundred pixels of it whatever it is sent.
    const STAGEABLE = /^image\/(png|jpeg|webp)$/;
    const STAGE_LIMIT = 19 * 1024 * 1024;
    const REENCODE_EDGE = 2048;

    function stageable(blob) {
        if (STAGEABLE.test(blob.type || "") && blob.size <= STAGE_LIMIT) {
            return Promise.resolve(blob);
        }
        if (typeof createImageBitmap !== "function") return Promise.resolve(blob);
        return createImageBitmap(blob).then((bitmap) => {
            const scale = Math.min(1, REENCODE_EDGE / Math.max(bitmap.width, bitmap.height, 1));
            const canvas = document.createElement("canvas");
            canvas.width = Math.max(1, Math.round(bitmap.width * scale));
            canvas.height = Math.max(1, Math.round(bitmap.height * scale));
            canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
            return new Promise((resolve) => {
                canvas.toBlob((made) => resolve(made || blob), "image/jpeg", 0.92);
            });
        }).catch(() => blob);
    }

    /** Fetch the showing picture and stage it as this draft's attachment.
     *
     * Resolves true when it is ready to send. The chip shows it the whole
     * way, marked with where it came from. A picture removed from the chip
     * while it was uploading stays removed.
     */
    Shell.prototype.attachShowing = function (picture, key) {
        const localId = NS.uuid();
        const mark = {localId, name: picture.name, preview: picture.src, from: picture.label};
        this.attachFailure = "";
        this.store.setAttachment(Object.assign({state: "uploading"}, mark), key);
        const still = () => {
            const current = this.store.draft(key).attachment;
            return !!current && current.localId === localId;
        };
        return fetch(picture.src, {credentials: "same-origin"}).then((response) => {
            if (!response.ok) throw new Error("the gallery answered " + response.status);
            return response.blob();
        }).then(stageable).then((blob) => {
            const name = /jpeg/.test(blob.type || "") && !/\.jpe?g$/i.test(picture.name)
                ? picture.name.replace(/\.[^.]*$/, "") + ".jpg" : picture.name;
            return this.store.upload(new File([blob], name, {type: blob.type || "image/png"}));
        }).then((found) => {
            if (!still()) return false;
            this.store.setAttachment(Object.assign({state: "ready", token: found.token},
                                                   mark, {name: found.name || picture.name}),
                                     key);
            return true;
        }).catch((error) => {
            this.attachFailure = (error && error.message) || "";
            if (still()) this.store.setAttachment(null, key);
            return false;
        });
    };

    Shell.prototype.canSend = function (view) {
        // Deliberately not "only while the event stream is open". A command is
        // an ordinary request and the server validates it whatever the stream
        // is doing; refusing to send because live updates have not started is
        // refusing to do the thing that works because the thing that watches it
        // does not.
        if (!view.ready || view.error) return false;
        if (!view.conversation) return false;
        if (view.operation && !view.operation.terminal) return false;
        const draft = view.draft;
        // Every picture ready: one still uploading, or one that failed, holds
        // the message until it is there, or taken off.
        const held = draftAttachments(draft);
        if (held.some((one) => one.state !== "ready")) return false;
        return !!(draft.text && draft.text.trim()) || held.length > 0;
    };

    Shell.prototype.stopReply = function () {
        const view = this.store.snapshot();
        if (view.operation) this.store.stop(view.operation.id);
        if (NS.speech && typeof NS.speech.stopPlayback === "function") {
            NS.speech.stopPlayback({origin: "any"});
        }
    };

    // -- voice ------------------------------------------------------------------ //

    Shell.prototype.dictate = function () {
        if (!NS.speech || typeof NS.speech.startDictation !== "function") {
            this.say("Dictation is not available on this page.", "warn");
            return;
        }
        const view = this.store.snapshot();
        const key = NS.conversationKey(view.selection.character, view.selection.thread);
        if (this.dictating) {
            NS.speech.stopDictation({commit: true});
            this.dictating = false;
            this.nodes.dictate.setAttribute("aria-pressed", "false");
            return;
        }
        this.dictating = true;
        this.nodes.dictate.setAttribute("aria-pressed", "true");
        // Review mode, always, whatever the host's auto-send preference says.
        // A flyout that sent what it heard would be a flyout that sent a
        // half-heard sentence, and the preference is not this control's to
        // change.
        NS.speech.startDictation({conversationKey: key,
                                  draftVersion: view.draft.draftVersion,
                                  mode: "review"});
    };

    /** Voice Box is about to play or record.
     *
     * Voice Chat's own listener on the same event has already closed this
     * dictation (and kept what was heard, as a press of the button would); the
     * switch has to follow, or it would show a microphone that is not open.
     */
    Shell.prototype.audioFocusTaken = function (event) {
        const detail = event && event.detail;
        if (!detail || detail.owner !== "voice-box" || !this.dictating) return;
        this.dictating = false;
        if (this.nodes.dictate) this.nodes.dictate.setAttribute("aria-pressed", "false");
    };

    /** The read-aloud switch, pressed.
     *
     * It used to flip its own attribute and press Voice Chat's checkbox in the
     * LLM Studio tab -- and start out reading "off" whatever that checkbox
     * said. Pressed while speech was on, it turned on something already on;
     * pressed where the checkbox was not on the page, it changed nothing at
     * all. Either way the replies went on being spoken and synthesised.
     *
     * Now the server is told (`Store.setReadAloud`) and the switch shows what
     * the server says. Off also silences this page at once, before the round
     * trip, and tells the server to stop the reply being spoken. The tab's
     * checkbox is brought into line afterwards, so the two views agree.
     */
    Shell.prototype.toggleReadAloud = function () {
        const view = this.store.snapshot();
        const on = view.readAloud !== true;
        if (!on && NS.speech && typeof NS.speech.stopPlayback === "function") {
            NS.speech.stopPlayback({origin: "any"});
        }
        return this.store.setReadAloud(on).then((stored) => {
            if (NS.speech && typeof NS.speech.setAutomaticReadAloud === "function") {
                NS.speech.setAutomaticReadAloud(stored);
            }
            this.tell(stored ? "Replies will be read aloud." : "Replies will not be read aloud.",
                      "info");
            return stored;
        }).catch((error) => {
            this.tell((error && error.message) || "Read aloud could not be changed.", "warn");
            return null;
        });
    };

    /** On and off, so that nobody has to guess which.
     *
     * A different glyph for each -- a speaker, and a speaker struck through --
     * and the stylesheet lights the on state with the accent and takes the
     * colour out of the off one, because the report was a switch that "does
     * not change state when i click it": an attribute nothing drew is not a
     * state anybody can see.
     * The words are in the tooltip and the accessible name as well, for
     * whoever the glyphs say nothing to. Unknown -- the server has not said
     * yet -- is drawn as unknown rather than as off.
     */
    Shell.prototype.renderReadAloud = function (view) {
        const button = this.nodes.readAloud;
        if (!button) return;
        const known = view.readAloud === true || view.readAloud === false;
        const on = view.readAloud === true;
        const state = known ? (on ? "on" : "off") : "unknown";
        if (button.dataset.state === state) return;
        button.dataset.state = state;
        button.setAttribute("aria-checked", String(on));
        button.textContent = on ? "\u{1F50A}" : (known ? "\u{1F507}" : "\u{1F508}");
        button.title = known ? "Read replies aloud: " + (on ? "On" : "Off")
            : "Read replies aloud";
    };

    // -- rendering ---------------------------------------------------------------- //

    /** A red or amber line, to the extension's log as well (`mc_shown.js`:
     *  once, and only its words). The user's word: "it flashes some red text
     *  but you don't see it in logs?" */
    function logShown(text, kind, where) {
        try {
            const shown = window.mcShown;
            if (shown && typeof shown.say === "function") shown.say(text, kind, where);
        } catch (error) { /* the log is never why the panel did not draw */ }
    }

    /** The status line: `text`, its `kind`, and -- while a prompt is being
     *  read that llama-server says how far it has got with (mc_llm_reading)
     *  -- `share`, from 0 to 1, which a thin bar along the line's foot fills
     *  to (2026-12-08: "I would like to have seen some sort of progress
     *  dialogue for that waiting"). */
    Shell.prototype.say = function (text, kind, share) {
        const status = this.nodes.status;
        if (!status) return;
        status.textContent = text;
        status.dataset.kind = kind || "info";
        const measured = typeof share === "number" && isFinite(share);
        if (measured) {
            status.dataset.reading = "1";
            status.style.setProperty("--forge-assistant-reading",
                                     (Math.min(Math.max(share, 0), 1) * 100).toFixed(1) + "%");
        } else if (status.dataset.reading) {
            delete status.dataset.reading;
            status.style.removeProperty("--forge-assistant-reading");
        }
        if (kind === "warn" || kind === "error") logShown(text, kind, "the Forge Assistant");
    };

    /** Say something about a press, and keep it on screen long enough to read.
     *
     * `say` alone is overwritten by the next render, and a press that changes
     * the store *causes* the next render -- a frame later the line is back to
     * "Ready." and the answer to the press was never seen. This holds the
     * line over the idle sentences for TOLD_FOR, and a warning over the
     * progress of a reply as well -- the press that left a picture out is
     * usually the press that started the reply. An error from the server and
     * a lost connection still take the line at once.
     */
    Shell.prototype.tell = function (text, kind) {
        this.told = {text, kind: kind || "info", at: Date.now()};
        this.say(text, kind);
    };

    /** Send again, shown or not: written only when it changes, since every
     *  render asks. */
    Shell.prototype.showRetry = function (shown) {
        const retry = this.nodes && this.nodes.retry;
        if (retry && retry.hidden === !!shown) retry.hidden = !shown;
    };

    /** Send the thread's unanswered message again (the store's `sendAgain`),
     *  and say so when it could not be. */
    /** What the RAM disk check last said (the view's capabilities), and its chip in the
     *  header before the grip, made once the notice's script is there (docs/07 §88). */
    Shell.prototype.paintRamDisk = function (view) {
        const notice = window.mcRamDisk;
        if (!notice) return;
        notice.take(view && view.capabilities && view.capabilities.ram_disk, !!this.state.panelOpen);
        const nodes = this.nodes;
        if (!nodes.ramDisk && nodes.header && nodes.grip && typeof notice.chip === "function") {
            nodes.ramDisk = notice.chip(document);
            nodes.header.insertBefore(nodes.ramDisk, nodes.grip);
        }
    };

    Shell.prototype.sendAgain = function () {
        if (ramDiskHolds()) return Promise.resolve();
        this.showRetry(false);
        return Promise.resolve(this.store.sendAgain()).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That could not be sent again.", "warn");
            }
            return outcome;
        });
    };

    Shell.prototype.applySuppression = function () {
        const view = this.store.snapshot();
        const studio = inLlmStudio(this.activeWorkspace);
        // Conversation and Conversation+ both draw the panel's conversation.
        const suppress = studio && (view.mode === "chat" || view.mode === "plus")
            && !this.state.showAnyway;
        this.nodes.suppressed.hidden = !suppress;
        if (suppress && !this.nodes.suppressed.firstChild) {
            this.nodes.suppressed.appendChild(
                document.createTextNode("You're viewing this conversation in LLM Studio. "));
            const anyway = element("button", "forge-assistant-link", "Show anyway");
            anyway.type = "button";
            anyway.addEventListener("click", () => {
                // Visit-scoped: leaving the mode and coming back suppresses it
                // again, because the reason it was suppressed has not changed.
                this.state.showAnyway = true;
                this.applySuppression();
            });
            this.nodes.suppressed.appendChild(anyway);
        }
        [this.nodes.selector, this.nodes.transcript, this.nodes.composer,
         this.nodes.status].forEach((node) => {
            if (node) node.hidden = suppress;
        });
        if (this.nodes.context && suppress) this.nodes.context.hidden = true;
        if (this.nodes.retry && suppress) this.nodes.retry.hidden = true;
        // Suppression hides; it never unsubscribes, never cancels a reply and
        // never stops playback. What is behind it is still happening.
    };

    Shell.prototype.render = function (view) {
        if (!this.nodes.root) return;
        const nodes = this.nodes;
        this.paintRamDisk(view);
        nodes.unread.hidden = !view.unreadTotal;
        nodes.unread.textContent = String(view.unreadTotal || "");

        if (nodes.input.value !== view.draft.text
            && document.activeElement !== nodes.input) {
            nodes.input.value = view.draft.text || "";
            this.grow();
        }
        this.renderChip(view.draft.attachment, view.draft.more);
        this.renderAutoChip(view);
        this.renderSeen(view);
        this.renderAutoAttach();
        this.renderReadAloud(view);
        this.renderEmotion(view);
        this.renderContext(view);
        this.renderStart(view);
        this.renderTranscript(view);
        this.renderStatus(view);
        nodes.send.disabled = !this.canSend(view);
        const busy = !!(view.operation && !view.operation.terminal);
        nodes.stop.hidden = !(busy || view.speech.playing || view.speaking);
        this.applySuppression();
    };

    /** What the next message carries: its first picture, or its video, as it
     *  always was -- the thumbnail, what it is doing and its ✕ -- and after it,
     *  on a line of their own, the others (`more`), each a small thumbnail with
     *  a ✕ of its own. Drawn again only when one of them changed. */
    Shell.prototype.renderChip = function (attachment, more) {
        const chip = this.nodes.chip;
        chip.hidden = !attachment;
        if (!attachment) {
            chip.innerHTML = "";
            return;
        }
        const others = more || [];
        const drawn = others.map((one) => one.localId + ":" + one.state).join(" ");
        if (chip.dataset.localId === attachment.localId
            && chip.dataset.state === attachment.state
            && chip.dataset.more === drawn) return;
        chip.dataset.localId = attachment.localId;
        chip.dataset.state = attachment.state;
        chip.dataset.more = drawn;
        chip.innerHTML = "";
        const video = attachment.kind === "video";
        chip.dataset.kind = video ? "video" : "picture";
        if (attachment.preview) {
            const image = element("img", "forge-assistant-thumb");
            image.src = attachment.preview;
            image.alt = attachment.name || (video ? "Attached video" : "Attached image");
            chip.appendChild(image);
        }
        // One of the thread's own, attached by a hold on it, goes by its name.
        const states = {uploading: "Uploading…", processing: "Preparing…",
                        ready: attachment.ref ? attachment.name
                            : (video ? videoWords(attachment) : "Ready"),
                        failed: attachment.reason || "Failed"};
        const said = states[attachment.state] || attachment.state;
        chip.appendChild(element("span", "forge-assistant-chip-state",
                                 attachment.from ? "From " + attachment.from + " \u00b7 " + said
                                     : said));
        const remove = element("button", "forge-assistant-icon-button", "✕");
        remove.type = "button";
        remove.setAttribute("aria-label", video ? "Remove the attached video"
            : "Remove the attached image");
        remove.addEventListener("click", () => this.dropAttachment());
        chip.appendChild(remove);
        if (others.length) chip.appendChild(this.chipOthers(others));
        const made = madeFold(attachment);
        if (made) chip.appendChild(made);
    };

    /** The pictures after the first, each a small thumbnail -- dimmed while it
     *  uploads, ringed when it failed, with what happened in its title -- and a
     *  ✕ that takes off that one alone. */
    Shell.prototype.chipOthers = function (others) {
        const row = element("div", "forge-assistant-chip-more");
        others.forEach((one, at) => {
            const item = element("span", "forge-assistant-chip-extra");
            item.dataset.state = one.state;
            const said = {uploading: "Uploading\u2026", failed: one.reason}[one.state] || "";
            item.title = said ? one.name + " \u00b7 " + said : one.name;
            if (one.preview) {
                const image = element("img", "forge-assistant-chip-extra-thumb");
                image.src = one.preview;
                image.alt = one.name;
                item.appendChild(image);
            } else {
                item.appendChild(element("span", "forge-assistant-chip-extra-name", one.name));
            }
            const remove = element("button", "forge-assistant-chip-extra-remove", "\u2715");
            remove.type = "button";
            remove.setAttribute("aria-label", "Remove attached image " + (at + 2)
                + (said ? " (" + said + ")" : ""));
            remove.addEventListener("click", () => this.dropAttachment(undefined, undefined, one.localId));
            item.appendChild(remove);
            row.appendChild(item);
        });
        return row;
    };

    /** Under what a macro made, attached by a hold: the prompt it was made from,
     *  which goes with it to the model -- folded. Null for anything else. */
    function madeFold(attachment) {
        const made = attachment && attachment.made;
        const prompt = made && typeof made.prompt === "string" ? made.prompt.trim() : "";
        if (!prompt) return null;
        const fold = element("details", "forge-assistant-chip-made");
        fold.appendChild(element("summary", "", "Made by "
            + (made.macro ? "@" + made.macro : "a macro") + " from"));
        fold.appendChild(element("div", "forge-assistant-chip-made-prompt", prompt));
        return fold;
    }

    Shell.prototype.renderTranscript = function (view) {
        const transcript = this.nodes.transcript;
        const conversation = view.conversation;
        // A conversation opens at its latest message, which means the arrival
        // of a *different* conversation resets the reader's place rather than
        // inheriting it. Without this, a thread left scrolled halfway up put
        // the next thread halfway up too -- at an offset measured against a
        // message that is no longer on the page.
        const epoch = view.selection.epoch || "";
        if (epoch !== this.shownEpoch) {
            this.shownEpoch = epoch;
            this.following = true;
            // Whatever the reader's hand was doing in the conversation before.
            this.heldUntil = 0;
            this.transcriptPressed = false;
            this.lastRendered = "";
            this.settled = false;
        }
        // What the words of a message are shown as (`wordsOf`) and the cards drawn
        // after it (`renderPlus`) are read from.
        this.transcriptView = view;
        if (!conversation || !conversation.messages) {
            transcript.innerHTML = "";
            this.lastRendered = "";
            this.nodes.jump.hidden = true;
            this.renderPlus(view);
            return;
        }
        // The reader's place, captured before anything moves. Restoring a pixel
        // offset against the message that was on top is the only way a reply
        // arriving above the fold does not shove what somebody is reading.
        const wasFollowing = this.following;
        const first = transcript.querySelector("[data-index]");
        const offset = first ? first.getBoundingClientRect().top : 0;

        const rows = conversation.messages.slice();
        const operation = view.operation;
        // Which thread the replies' thinking boxes belong to (`keepFolds`).
        const selection = view.selection || {};
        this.foldThread = typeof NS.conversationKey === "function"
            ? NS.conversationKey(selection.character, selection.thread) : "";
        // A reply being written -- its thinking first, for a model that thinks.
        if (operation && !operation.terminal && (operation.text || operation.thinking)) {
            const at = operation.targetIndex;
            const text = operation.text || "";
            const thinking = operation.thinking || "";
            // Which reply it is: its gallery's frames are filled by that reply's own
            // pictures alone (the cards' `provisional`).
            const writing = String(operation.id || "");
            if (at !== undefined && at !== null && at < rows.length) {
                rows[at] = Object.assign({}, rows[at], {text, thinking, provisional: true, operation: writing});
            } else {
                rows.push({index: rows.length, role: "assistant", text, thinking,
                           versions: [text], active: 0, provisional: true, operation: writing});
            }
        }
        // The rows as drawn, the reply being written among them, for its gallery's
        // frames (`cardBubbles`).
        this.drawnRows = rows;

        // What a skipped redraw has to agree on. The revision is in here
        // because a thread that moved is not the thread that was drawn: the
        // text can be identical and the actions under it still stale, which is
        // a redraw skipped for a transcript that needed one.
        //
        // The thread itself is not, because it cannot be: arriving at another
        // conversation clears `lastRendered` above, so there is nothing for a
        // second thread's fingerprint to collide with.
        const revision = conversation.conversation && conversation.conversation.revision;
        // Whether a reply's calls show by name (Conversation+) is part of what was drawn.
        const macros = !!(NS.plus && typeof NS.plus.plusOn === "function" && NS.plus.plusOn(view));
        // And what a character wrote down about a video, which comes after the
        // reply it follows is saved -- the same revision, the same words -- and
        // changes when it is edited or deleted (mc_llm_media).
        const fingerprint = JSON.stringify([revision, macros,
            rows.map((row) => [row.index, row.role, row.text, row.active,
                               (row.versions || []).length, !!row.provisional,
                               row.thinking || "", (row.plus_jobs || []).join(","),
                               sawMark(row.saw)])]);
        if (fingerprint === this.lastRendered) {
            this.renderPlus(view);
            this.pin(wasFollowing);
            return;
        }
        // Keyed so that only the message that changed is rewritten. A full
        // redraw per token would restart every animation and drop the
        // selection in the bubble somebody is reading.
        //
        // The thread and its revision are part of the key, and that is not
        // caution. `updateBubble` refreshes the text of a reused node and
        // nothing else -- the action buttons under it closed over the row and
        // the revision they were *built* with, and they send those. Reuse a
        // bubble across a thread change and every action under it is aimed at
        // the conversation that is no longer on screen; reuse one across a
        // revision change and every action is refused as stale. A reply
        // arriving token by token does not move the revision, so the redraw
        // this exists to avoid is still avoided.
        const stamp = epoch + ":" + revision + ":";
        const existing = new Map();
        Array.prototype.forEach.call(transcript.children, (node) => {
            existing.set(node.dataset.key, node);
        });
        const wanted = [];
        rows.forEach((row) => {
            const key = stamp + row.index + ":" + (row.active || 0)
                + ":" + (row.provisional ? "p" : "s");
            let node = existing.get(key);
            if (!node) node = this.bubble(row, view);
            else this.updateBubble(node, row);
            node.dataset.key = key;
            wanted.push(node);
        });
        transcript.innerHTML = "";
        wanted.forEach((node) => transcript.appendChild(node));
        // Every thinking box open or shut as the reader left it, before the
        // browser draws it: a bubble is made again when its reply is saved
        // and when the thread moves on.
        this.keepFolds(transcript);
        this.lastRendered = fingerprint;
        this.renderPlus(view);
        this.observeRows();
        if (this.revealed) this.reveal(this.revealed);
        this.markEditTarget();

        if (wasFollowing) {
            this.followNow();
        } else {
            const now = transcript.querySelector("[data-index]");
            if (now) transcript.scrollTop += now.getBoundingClientRect().top - offset;
            // Our own move, not the reader's: the scroll event it fires must
            // not read as them coming back down.
            this.noteScroll();
        }
        this.showJump(view);
    };

    // -- Following the end, and leaving it ------------------------------------- //
    //
    // Docked: following the latest while the reader is at the end. Undocked the
    // moment they scroll away from it, by however little, and left exactly
    // where they are while a reply streams on below. Docked again only when
    // they come back down to the very end.
    //
    // Only a scroll the reader makes undocks (2026-12-06: "always shows the
    // last reply unless I explicitly scroll"). Their hand on the transcript --
    // a wheel turned up, a finger, a press, a key that reads back -- is not a
    // scroll: a tap trembles, a pinch and a Ctrl+wheel zoom the page. It holds
    // the transcript still for TRANSCRIPT_HOLD_MS after it was last heard
    // (`holdTranscript`), and a mouse's or a pen's press for as long as it is
    // down (`pressTranscript`), because a chunk can arrive between the gesture
    // and its first scroll event and would otherwise put the reader back, and
    // the scroll it makes is what undocks. A scroll made while nothing of the
    // reader's was heard is the layout's, however much or little changed with
    // it -- the panel or the window resized, turned or zoomed, a picture that
    // grew, the browser keeping the scroll in range, a box that fits itself to
    // what is typed by shrinking for an instant and growing back, which leaves
    // the transcript its size and a few pixels short of the end -- and moves
    // nothing about the dock. The first build of this rule took a scroll with
    // the box and the content as they were for the reader's (a scroll bar in a
    // browser that reports no press on it), and a box fitting itself made
    // exactly that: in LLM Studio, Gradio's composer did it on every key, and
    // the reader was undocked by typing (2026-12-06).
    // A move this code made itself is never read as the reader's: the scroll
    // and the sizes it was made in are written down with every such move
    // (`noteScroll`).

    function distanceToEnd(transcript) {
        return transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight;
    }

    function clock() {
        const timing = typeof performance === "object" && performance;
        return timing && typeof timing.now === "function" ? timing.now() : Date.now();
    }

    // A key whose own work is scrolling back, pressed on the transcript and not
    // in a box being typed in.
    function readsBack(event) {
        if (!event || event.ctrlKey || event.metaKey || event.altKey) return false;
        const field = event.target;
        if (field && (field.isContentEditable
                      || /^(INPUT|TEXTAREA|SELECT)$/.test(String(field.tagName || "")))) {
            return false;
        }
        const key = event.key;
        return key === "ArrowUp" || key === "PageUp" || key === "Home"
            || (key === " " && !!event.shiftKey);
    }

    // Nothing focused: the key goes to the page.
    function unfocused(node) {
        return !node || node === document || node === document.body
            || node === document.documentElement;
    }

    Shell.prototype.scrolledTranscript = function () {
        const transcript = this.nodes.transcript;
        if (!transcript) return;
        const distance = distanceToEnd(transcript);
        const last = typeof this.lastScrollTop === "number" ? this.lastScrollTop : transcript.scrollTop;
        const moved = transcript.scrollTop - last;
        if (!this.transcriptHeld()) {
            // The layout's. Coming down to the end docks whoever made it: there
            // is nothing to lose by following from the end.
            if (moved > 0 && distance <= FOLLOW_END_PX) this.following = true;
            this.followNow();
            this.noteScroll();
            this.showJumpNow();
            return;
        }
        this.noteScroll();
        if (moved < 0 && distance > FOLLOW_END_PX) this.following = false;
        else if (moved > 0 && distance <= FOLLOW_END_PX) this.following = true;
        // A scroll the hand is making keeps it on the transcript.
        this.holdTranscript();
        this.showJumpNow();
    };

    /** The scroll, and the box and content it was in, as last known. */
    Shell.prototype.noteScroll = function () {
        const transcript = this.nodes && this.nodes.transcript;
        if (!transcript) return;
        this.lastScrollTop = transcript.scrollTop;
        this.lastScrollHeight = transcript.scrollHeight;
        this.lastClientHeight = transcript.clientHeight;
    };

    Shell.prototype.showJumpNow = function () {
        this.paintDock();
        const jump = this.nodes.jump;
        if (!jump) return;
        if (this.following) jump.hidden = true;
        else if (this.settled) jump.hidden = false;
    };

    /** No scroll anchoring while docked. The browser's anchoring keeps what is
     *  on screen still when content above it changes size -- a reflowed
     *  message, a formula typeset, a window turned -- by moving the scroll,
     *  and a move upward away from the end is what undocking reads. Docked,
     *  the end is what is kept, by this file; reading, the browser's is the
     *  right help, and it is given back. */
    Shell.prototype.paintDock = function () {
        const transcript = this.nodes && this.nodes.transcript;
        const style = transcript && transcript.style;
        if (!style) return;
        const wanted = this.following ? "none" : "";
        if ((style.overflowAnchor || "") !== wanted) style.overflowAnchor = wanted;
    };

    /** The reader's hand on the transcript, heard now: nothing follows the
     *  latest out from under it for TRANSCRIPT_HOLD_MS, and then the
     *  transcript is put where it belongs (`settleTranscript`). */
    Shell.prototype.holdTranscript = function () {
        this.heldUntil = clock() + TRANSCRIPT_HOLD_MS;
        this.settleTranscriptLater(TRANSCRIPT_HOLD_MS);
    };

    Shell.prototype.transcriptHeld = function () {
        return !!this.transcriptPressed
            || (typeof this.heldUntil === "number" && clock() < this.heldUntil);
    };

    /** A press on the transcript is the reader's hand for as long as it is
     *  down, not TRANSCRIPT_HOLD_MS: on a scroll bar's thumb it can rest a
     *  while before it drags, and the drag is the reader's. A finger is the
     *  touch listeners': its scroll comes as a stream of moves, each heard
     *  again. */
    Shell.prototype.pressTranscript = function (event) {
        this.holdTranscript();
        if (event && event.pointerType === "touch") return;
        this.transcriptPressed = true;
    };

    /** Let go, anywhere on the page: what the press set going -- the scroll
     *  bar's last move, a smooth scroll -- is still the hand's for
     *  TRANSCRIPT_HOLD_MS, and then the transcript is put where it belongs. */
    Shell.prototype.releaseTranscript = function () {
        if (!this.transcriptPressed) return;
        this.transcriptPressed = false;
        this.holdTranscript();
    };

    // One timer at a time. A stand-in clock that runs a timer the moment it is
    // set is not the hand having let go: the next thing that would move the
    // transcript does the settling instead.
    Shell.prototype.settleTranscriptLater = function (delay) {
        if (this.letGoTimer || typeof window.setTimeout !== "function") return;
        this.letGoTimer = true;
        let returned = false;
        window.setTimeout(() => {
            this.letGoTimer = false;
            if (returned) this.settleTranscript();
        }, Math.max(1, Math.ceil(delay)));
        returned = true;
    };

    /** The hand let go: docked, the latest goes on screen -- a reply perhaps
     *  having arrived meanwhile. A press still down is let go of by its
     *  release (`releaseTranscript`). */
    Shell.prototype.settleTranscript = function () {
        if (this.transcriptPressed) return;
        const left = (this.heldUntil || 0) - clock();
        if (left > 0) {
            this.settleTranscriptLater(left);
            return;
        }
        this.followNow();
    };

    /** Docked, to the end -- unless the reader's hand is on the transcript,
     *  when it waits for the hand to let go. */
    Shell.prototype.followNow = function () {
        if (!this.following || !this.nodes || !this.nodes.transcript) return;
        if (this.transcriptHeld()) {
            this.settleTranscriptLater(TRANSCRIPT_HOLD_MS);
            return;
        }
        this.toBottom();
    };

    // Follow the latest again, because the reader is at the end and pushing
    // further: no scroll event comes from a transcript that cannot move.
    Shell.prototype.reachBottom = function () {
        const transcript = this.nodes.transcript;
        if (this.following || !transcript || distanceToEnd(transcript) > FOLLOW_END_PX) return false;
        this.following = true;
        this.showJumpNow();
        return true;
    };

    function wheelPixels(event, transcript) {
        const dy = Number(event && event.deltaY) || 0;
        if (event && event.deltaMode === 1) return dy * WHEEL_LINE_PX;
        if (event && event.deltaMode === 2) return dy * ((transcript && transcript.clientHeight) || 400);
        return dy;
    }

    // A wheel turned up is the reader's hand, not yet a scroll: the scroll it
    // makes is what undocks, and it makes none in a transcript with nowhere to
    // go. Turned down at the very end, where nothing can scroll, it docks. With
    // Ctrl or Cmd held it zooms the page -- a touchpad's pinch arrives as
    // exactly that -- and scrolls nothing here.
    Shell.prototype.wheelTranscript = function (event) {
        if (!event || event.ctrlKey || event.metaKey) return false;
        const delta = wheelPixels(event, this.nodes.transcript);
        if (delta < 0) {
            this.holdTranscript();
            return false;
        }
        if (delta > 0) return this.reachBottom();
        return false;
    };

    // A finger on the transcript is the reader's hand, trembling or not; two
    // are a pinch. One moved up the glass at the end, where nothing can
    // scroll, is the reader pushing past the latest.
    Shell.prototype.touchTranscript = function (event, starting) {
        const touches = event && event.touches;
        if (!touches || !touches.length) return false;
        this.holdTranscript();
        if (starting) {
            this.touchY = touches.length === 1 ? touches[0].clientY : null;
            return false;
        }
        if (touches.length !== 1 || typeof this.touchY !== "number") return false;
        if (touches[0].clientY - this.touchY <= -LEAVE_TOUCH_PX) return this.reachBottom();
        return false;
    };

    // Put the latest message on screen, now and again once the browser has
    // finished with it.
    //
    // Once is not enough, and both of the reasons are ordinary. A panel that
    // has just opened -- or whose conversation section was collapsed -- has a
    // transcript of no height at the moment the messages go into it, so
    // `scrollHeight` is the height of nothing and the assignment does nothing.
    // And a bubble carrying a picture grows when the picture arrives, which is
    // after this returns, taking the bottom with it.
    Shell.prototype.toBottom = function () {
        const transcript = this.nodes.transcript;
        if (!transcript) return;
        transcript.scrollTop = transcript.scrollHeight;
        this.noteScroll();
        this.paintDock();
        if (this.settling) return;
        this.settling = true;
        window.requestAnimationFrame(() => {
            this.settling = false;
            if (!this.following || !this.nodes.transcript) return;
            // A hand that arrived meanwhile is not pulled from; its letting go
            // puts the latest on screen.
            if (!this.transcriptHeld()) {
                this.nodes.transcript.scrollTop = this.nodes.transcript.scrollHeight;
                this.noteScroll();
            }
            this.settled = true;
        });
    };

    // Called on a redraw that changed nothing: the content is the same, but the
    // box it is in may not be -- the panel was resized, the conversation
    // section was expanded, a picture finished loading. Following means the
    // latest message, whatever the box did.
    Shell.prototype.pin = function (following) {
        if (following) this.followNow();
    };

    /** Follow the latest message again, and go to it -- the reader asked for
     *  it, so nothing their hand was doing a moment ago holds it back. */
    Shell.prototype.toLatest = function () {
        this.following = true;
        this.heldUntil = 0;
        this.transcriptPressed = false;
        this.toBottom();
        if (this.nodes && this.nodes.jump) this.nodes.jump.hidden = true;
    };

    /** The transcript's box, or a message in it, changed size. Following, the
     *  latest goes on screen, whatever the change was -- a box drawn again
     *  after a time with none, the panel or the window resized, a picture or a
     *  formula that grew. Reading, the transcript drawn again is where the
     *  reader was. */
    Shell.prototype.transcriptShown = function () {
        const transcript = this.nodes && this.nodes.transcript;
        if (!transcript) return;
        const shown = transcript.clientHeight > 0;
        const was = this.transcriptDrawn;
        this.transcriptDrawn = shown;
        if (!shown) return;
        if (this.following) {
            this.followNow();
        } else if (!was && typeof this.lastScrollTop === "number"
                   && transcript.scrollTop !== this.lastScrollTop) {
            transcript.scrollTop = this.lastScrollTop;
        }
        this.showJumpNow();
    };

    /** The messages a change of size is heard on, as drawn now: one grows
     *  without a redraw when its picture arrives or its formula is typeset.
     *  Observed again only when what is drawn changed. */
    Shell.prototype.observeRows = function () {
        const sized = this.transcriptSized;
        const transcript = this.nodes && this.nodes.transcript;
        if (!sized || !transcript) return;
        const rows = Array.prototype.slice.call(transcript.children || []);
        const had = this.observedRows || [];
        if (had.length === rows.length && had.every((node, at) => node === rows[at])) return;
        const keep = new Set(rows);
        const old = new Set(had);
        had.forEach((node) => {
            if (!keep.has(node) && typeof sized.unobserve === "function") sized.unobserve(node);
        });
        rows.forEach((node) => {
            if (!old.has(node)) sized.observe(node);
        });
        this.observedRows = rows;
    };

    Shell.prototype.showJump = function (view) {
        const jump = this.nodes.jump;
        this.paintDock();
        if (!jump) return;
        jump.hidden = !!this.following;
        // Honest about which it is. "New response" on a button that has been
        // sitting there since before the reply started is a button nobody
        // believes the second time.
        jump.textContent = view && view.unread ? "New response" : "Jump to latest";
    };

    /** A message's words, drawn only when they are other words than it shows: drawn again
     *  with every piece of a reply being written, the word under a finger was gone before
     *  the tap ended, and no message's tap was heard while one was (2026-12-28). */
    function wordsInto(node, words) {
        if (node.drawnWords === words) return;
        node.drawnWords = words;
        node.innerHTML = drawWords(words);
    }

    Shell.prototype.bubble = function (row, view) {
        const node = element("article", "forge-assistant-bubble forge-assistant-"
            + (row.role === "assistant" ? "reply" : "mine"));
        node.dataset.index = String(row.index);
        node.style.maxWidth = this.settings.bubbleWidth + "%";
        const thinking = thinkingFold(row);
        if (thinking) node.appendChild(thinking);
        const text = element("div", "forge-assistant-text");
        wordsInto(text, this.wordsOf(row));
        node.appendChild(text);
        const saw = this.sawFold(row);
        if (saw) node.appendChild(saw);
        if (row.provisional) node.classList.add("forge-assistant-provisional");
        if (row.attachment) node.appendChild(this.messagePictures(row.attachment));
        const bar = this.actions(row, view);
        node.appendChild(bar);
        // A bubble with anything to offer is something you tap. Reachable by
        // keyboard too: focusable, and Enter or Space does what a tap does.
        if (bar.children.length) {
            node.dataset.actions = String(bar.children.length);
            node.setAttribute("tabindex", "0");
            node.setAttribute("aria-expanded", "false");
        }
        return node;
    };

    /** A message's picture -- or, where there is none to show, a placeholder.
     *
     * Never the file's name. The picture used to be an <img> pointed straight
     * at its ticket, which the route refuses without the page's key, so it
     * never loaded: the browser drew the alternative text -- the name -- and a
     * caption under it said the name again. The store fetches it with the key
     * (`Store.picture`); until it arrives the frame is empty, and if it cannot
     * arrive, or the file is gone, the frame says so without naming anything.
     */
    Shell.prototype.figure = function (attachment) {
        const figure = element("figure", "forge-assistant-attachment");
        let image = null;
        // Once: a fetch that fails and a picture that will not decode can both
        // report, and the frame says it once.
        const missing = () => {
            if (figure.classList.contains("forge-assistant-attachment-missing")) return;
            if (image) {
                try {
                    figure.removeChild(image);
                } catch (error) { /* not in the frame */ }
                image = null;
            }
            figure.classList.remove("forge-assistant-attachment-coming");
            figure.classList.add("forge-assistant-attachment-missing");
            figure.appendChild(element("span", "forge-assistant-attachment-note",
                                       "\u{1F5BC} Picture unavailable"));
        };
        const store = this.store;
        if (!attachment.url || !attachment.available || !store
            || typeof store.picture !== "function") {
            missing();
            return figure;
        }
        image = element("img");
        image.alt = "Attached picture";
        image.addEventListener("error", missing);
        figure.appendChild(image);
        const shown = (made) => {
            if (image) image.src = made;
        };
        const plus = window.forgeAssistant && window.forgeAssistant.plus;
        if (plus && typeof plus.ownPicture === "function") {
            figure.classList.add("forge-assistant-attachment-coming");
            image.addEventListener("load", () => figure.classList.remove("forge-assistant-attachment-coming"));
            plus.ownPicture(figure, image, store, attachment.url, shown, missing);
        } else store.picture(attachment.url).then(shown, missing);
        return figure;
    };

    /** A message's pictures: its one as it always was, or, for a message of
     *  several, every one in a row, the first first (`attachment.more`). */
    Shell.prototype.messagePictures = function (attachment) {
        const more = attachment.more || [];
        if (!more.length) return this.figure(attachment);
        const row = element("div", "forge-assistant-attachments");
        [attachment].concat(more).forEach((one) => row.appendChild(this.figure(one)));
        return row;
    };

    Shell.prototype.updateBubble = function (node, row) {
        const text = node.querySelector(".forge-assistant-text");
        // The box is kept, open or shut as the reader left it (`keepFolds`),
        // and only its words, its header and whether its reply is still being
        // written follow the reply.
        const fold = node.querySelector(".forge-assistant-thinking");
        const thinking = row.role === "assistant" ? String(row.thinking || "") : "";
        if (fold && !thinking && !row.provisional) {
            fold.parentNode.removeChild(fold);
        } else if (fold) {
            const label = fold.querySelector(".forge-assistant-thinking-label");
            const size = fold.querySelector(".forge-assistant-thinking-size");
            const words = fold.querySelector(".forge-assistant-thinking-text");
            const heading = thinkingHeading(row);
            const counted = thinkingSize(thinking);
            if (label && label.textContent !== heading) label.textContent = heading;
            if (size && size.textContent !== counted) size.textContent = counted;
            if (words && words.textContent !== thinking) words.textContent = thinking;
            const live = row.provisional ? "live" : "done";
            if (fold.getAttribute("data-thinking") !== live) fold.setAttribute("data-thinking", live);
        } else {
            const made = thinkingFold(row);
            if (made) node.insertBefore(made, text || node.firstChild);
        }
        if (text) wordsInto(text, this.wordsOf(row));
        this.keepSaw(node, row, text);
        node.classList.toggle("forge-assistant-provisional", !!row.provisional);
    };

    // -- What a character saw in a video ------------------------------------- //
    //
    // Under a reply to a message of yours with a video: what the character wrote
    // down about it once it had watched it (mc_llm_media, mc_media.js) -- what
    // the next messages carry in the video's place. Folded shut, with Edit and
    // Delete; deleted, the video is watched again the next time it is attached.

    Shell.prototype.sawFold = function (row) {
        const media = window.mcMedia;
        if (!media || typeof media.sawFold !== "function" || !row || row.role !== "assistant"
            || !row.saw || row.provisional) return null;
        const made = media.sawFold(document, row.saw, {
            prefix: "forge-assistant",
            changed: () => this.lookAgain(),
            failed: (said) => this.tell(said, "warn"),
        });
        if (made) {
            made.setAttribute("data-saw-mark", sawMark(row.saw));
            keepSawOpen(this, made, row.saw.id);
        }
        return made;
    };

    /** A box stays open or shut as the reader left it while the page lives --
     *  through every bubble made again when the thread moves on. */
    function keepSawOpen(owner, made, id) {
        const open = owner.sawOpen || (owner.sawOpen = new Set());
        const name = String(id);
        if (open.has(name)) made.open = true;
        made.addEventListener("toggle", () => {
            if (made.open) open.add(name);
            else open.delete(name);
        });
    }
    NS.keepSawOpen = keepSawOpen;

    /** A reply's box as its description now is: kept as it is -- open or shut
     *  as the reader left it -- while the description is the same. */
    Shell.prototype.keepSaw = function (node, row, text) {
        const held = Array.prototype.find.call(node.children || [], (child) =>
            child.classList && child.classList.contains("forge-assistant-saw")) || null;
        const saw = row && row.role === "assistant" && !row.provisional ? row.saw : null;
        const mark = saw ? sawMark(saw) : "";
        if (held && held.getAttribute("data-saw-mark") === mark) return;
        const made = this.sawFold(row);
        if (held && made) {
            made.open = held.open;
            node.replaceChild(made, held);
        } else if (held) {
            node.removeChild(held);
        } else if (made) {
            const after = text ? text.nextSibling : null;
            node.insertBefore(made, after);
        }
    };

    /** Which description a box shows, as it stood: its id and when it changed. */
    function sawMark(saw) {
        return saw ? String(saw.id) + ":" + String(saw.changed || saw.written || "") : "";
    }
    NS.sawMark = sawMark;

    /** The conversation read again: a description edited or deleted. */
    Shell.prototype.lookAgain = function () {
        const store = this.store;
        if (!store || typeof store.look !== "function") return;
        try {
            const looked = store.look();
            if (looked && typeof looked.catch === "function") looked.catch(() => null);
        } catch (error) { /* the next look brings it */ }
    };

    // -- Conversation+'s cards ---------------------------------------------------- //
    //
    // A reply that ran a macro shows a card for it here as Conversation+'s own
    // room does (2026-12-09: a MOSS macro "did not generate an image or return
    // one inline" -- the panel drew the call as markup and nothing of what it
    // made): what the macro is doing, what it made, Cancel and Again, and Run
    // when the thread asks first. The cards are forge_assistant_plus.js's
    // (`NS.plus.Cards`), each bubble's in a shadow root of its own, so neither
    // the page's rules nor the panel's reach them; this says where they go.

    /** A message's words as they are shown: in a Conversation+ thread, and in a
     *  reply that ran a macro, its calls by name and its result lines left to
     *  the cards; anywhere else as written. */
    Shell.prototype.wordsOf = function (row) {
        const plus = NS.plus;
        if (plus && typeof plus.wordsOf === "function") return plus.wordsOf(this.transcriptView, row);
        return String((row && row.text) || "");
    };

    /** A reply's words as a prompt box takes them: no call, no result line. */
    Shell.prototype.promptWords = function (row) {
        const plus = NS.plus;
        if (plus && typeof plus.promptOf === "function") {
            return plus.promptOf(this.transcriptView || this.store.snapshot(), row);
        }
        return String((row && row.text) || "");
    };

    Shell.prototype.plusCards = function () {
        if (this.cards) return this.cards;
        const plus = NS.plus;
        if (!plus || typeof plus.Cards !== "function") return null;
        this.cards = new plus.Cards({
            doc: () => document,
            store: () => this.store,
            shown: () => this.cardsShown(),
            bubbles: () => this.cardBubbles(),
            holder: (node, wanted) => this.cardHolder(node, wanted),
            tell: (words, kind) => this.tell(words, kind),
            // A card that grows its bubble is followed by the rows' own watch
            // (`observeRows`) while the conversation is docked at its end.
            drawn: () => {},
            // A reply's cards show their details while its actions show, and a tap on a
            // card is a tap on its message (2026-12-21: "The reply and the message media
            // gallery options should show / hide at the same time"; `reveal`).
            messageOpen: (node) => !!this.revealed && !!node && !!node.dataset
                && !!node.dataset.actions && node.dataset.key === this.revealed,
            tapMessage: (node) => {
                if (!node || !node.dataset || !node.dataset.actions) return false;
                const key = node.dataset.key || "";
                this.reveal(this.revealed === key ? "" : key);
                return true;
            },
        });
        return this.cards;
    };

    Shell.prototype.renderPlus = function (view) {
        const cards = this.plusCards();
        if (!cards) return;
        try {
            cards.draw(view);
        } catch (error) {
            console.warn("Forge Assistant: Conversation+'s cards could not be drawn", error);
        }
    };

    /** On screen: the panel open on its conversation, and the page showing. */
    Shell.prototype.cardsShown = function () {
        const transcript = this.nodes && this.nodes.transcript;
        if (!this.state.panelOpen || !transcript || document.visibilityState === "hidden") return false;
        return typeof transcript.getClientRects !== "function" || transcript.getClientRects().length > 0;
    };

    Shell.prototype.cardBubbles = function () {
        const transcript = this.nodes && this.nodes.transcript;
        const view = this.transcriptView;
        const messages = (view && view.conversation && view.conversation.messages) || [];
        const rows = new Map(messages.map((row) => [row.index, row]));
        if (!transcript) return [];
        const found = [];
        Array.prototype.forEach.call(transcript.children || [], (node) => {
            if (!node.dataset || node.dataset.index === undefined) return;
            const written = node.classList && node.classList.contains("forge-assistant-provisional");
            const index = Number(node.dataset.index);
            // The reply being written is its row as drawn, `provisional`: its gallery's
            // frames are painted from its words while they come (Cards' `provisional`).
            const row = written
                ? (this.drawnRows || []).find((one) => one.provisional && one.index === index)
                : rows.get(index);
            found.push({node, row: row || null});
        });
        return found;
    };

    /** A bubble's box for its cards: a shadow root of its own, after the words
     *  and before the actions. */
    Shell.prototype.cardHolder = function (node, wanted) {
        let host = Array.prototype.find.call(node.children || [], (child) =>
            child.classList && child.classList.contains("forge-assistant-plus")) || null;
        if (!host && !wanted) return null;
        if (!host) {
            host = element("div", "forge-assistant-plus");
            let root = null;
            try {
                root = host.attachShadow({mode: "open"});
            } catch (error) {
                return null;
            }
            const style = document.createElement("style");
            style.textContent = ":host { display: block; }\n" + ((NS.plus && NS.plus.CARD_STYLE) || "");
            root.appendChild(style);
            root.appendChild(element("div", "jobs"));
            node.insertBefore(host, actionsOf(node));
        }
        const box = host.shadowRoot && host.shadowRoot.querySelector(".jobs");
        return box ? {box, host} : null;
    };

    /** Whether `view` is on a Conversation+ thread: where @ names are tools. */
    function plusThread(view) {
        const conversation = view && view.conversation;
        return !!(conversation && conversation.plus && conversation.plus.on);
    }
    NS.plusThread = plusThread;

    /** The @media list on `input` (mc_media.js) -- at once when the page has
     *  the module, else at the box's first focus or key: Forge loads this file
     *  before that one. */
    function withMedia(input, options) {
        const now = () => {
            const media = window.mcMedia;
            return media && typeof media.attach === "function" ? media.attach(input, options) : null;
        };
        if (!input || now()) return;
        const later = () => {
            const made = now();
            if (!made) return;
            input.removeEventListener("focus", later);
            input.removeEventListener("input", later);
            made.update();
        };
        input.addEventListener("focus", later);
        input.addEventListener("input", later);
    }
    NS.withMedia = withMedia;

    /** "Thinking…" while the answer has not begun, "Thinking" after. */
    function thinkingHeading(row) {
        return row.provisional && !String(row.text || "").trim() ? "Thinking\u2026" : "Thinking";
    }

    /** How much a box holds, said on its header while it is shut. */
    function thinkingSize(thinking) {
        const words = String(thinking || "").split(/\s+/).filter(Boolean).length;
        if (!words) return "";
        return words.toLocaleString("en-US") + (words === 1 ? " word" : " words");
    }

    /** A reply's thinking, in a box of its own above its answer: the model's
     *  working, shown as written (text, never Markdown or HTML), and never
     *  part of what is copied, sent or read aloud -- those read the answer.
     *  Its header is the whole of its top row, a target the size of a button
     *  (2026-12-08: "Its too hard to tap it"). Made shut: whether it is open
     *  is the reader's (`keepFolds`). Nothing for a reply without it. */
    function thinkingFold(row) {
        const thinking = row && row.role === "assistant" ? String(row.thinking || "") : "";
        if (!thinking.trim()) return null;
        const fold = element("details", "forge-assistant-thinking");
        fold.setAttribute("data-thinking", row.provisional ? "live" : "done");
        const head = element("summary", "forge-assistant-thinking-head");
        const mark = element("span", "forge-assistant-thinking-mark");
        mark.setAttribute("aria-hidden", "true");
        head.appendChild(mark);
        head.appendChild(element("span", "forge-assistant-thinking-label", thinkingHeading(row)));
        head.appendChild(element("span", "forge-assistant-thinking-size", thinkingSize(thinking)));
        fold.appendChild(head);
        fold.appendChild(element("div", "forge-assistant-thinking-text", thinking));
        return fold;
    }
    NS.thinkingFold = thinkingFold;
    NS.thinkingSize = thinkingSize;

    // -- A reply's thinking, as the reader leaves it --------------------------- //
    //
    // The same rules as LLM Studio's (llm_studio.js, the thinking's section):
    // each box's open or shut is kept for the reply it belongs to -- the thread
    // and the reply's index -- and given back to every new copy of the box
    // before it is drawn, with where the reader had scrolled its words to; a
    // bubble is made again when its reply is saved and when the thread moves
    // on, and the box used to come back shut (2026-12-08: "it should stay open
    // when I open it"). A reply's box starts the way the reader last left one
    // in this browser (FOLD_OPEN), shut until one is opened; one already
    // written when it was first drawn starts shut. A box at that index with
    // other words at its start is another reply's, and one being written again
    // after it was written (Regenerate, Continue) is a new reply. A press on
    // the header opens or shuts it with the header kept under the finger --
    // or, for a reply being written while the transcript follows it, the
    // newest of its thinking in view -- and is no tap on the message.
    const FOLD_OPEN = "forge-assistant:thinking-open";
    const FOLD_HEAD_CHARS = 80;

    function foldWanted() {
        try {
            return !!window.localStorage && window.localStorage.getItem(FOLD_OPEN) === "open";
        } catch (error) {
            return false;
        }
    }

    function keepFoldWanted(open) {
        try {
            if (window.localStorage) window.localStorage.setItem(FOLD_OPEN, open ? "open" : "shut");
        } catch (error) { /* a browser that keeps nothing keeps the box alone */ }
    }

    function foldText(fold) {
        const words = fold.querySelector(".forge-assistant-thinking-text");
        return String((words && words.textContent) || "");
    }

    Shell.prototype.foldFor = function (key, fold) {
        if (!this.folds) this.folds = new Map();
        const live = fold.getAttribute("data-thinking") === "live";
        const head = foldText(fold).slice(0, FOLD_HEAD_CHARS);
        let kept = this.folds.get(key);
        if (kept && ((live && !kept.live) || !(kept.head.indexOf(head) === 0
                                                || head.indexOf(kept.head) === 0))) {
            kept = null;
        }
        if (!kept) {
            kept = {open: live && foldWanted(), head, live, follow: live, scroll: 0};
            this.folds.set(key, kept);
        }
        if (head.length > kept.head.length) kept.head = head;
        kept.live = live;
        return kept;
    };

    Shell.prototype.keepFolds = function (transcript) {
        if (!transcript || typeof transcript.querySelectorAll !== "function") return;
        const shown = transcript.querySelectorAll("details.forge-assistant-thinking");
        Array.prototype.forEach.call(shown, (fold) => {
            const bubble = typeof fold.closest === "function"
                ? fold.closest(".forge-assistant-bubble") : null;
            if (!bubble || !bubble.dataset) return;
            const key = String(this.foldThread || "") + "#" + bubble.dataset.index;
            const kept = this.foldFor(key, fold);
            fold.foldKey = key;
            if (!!fold.open !== kept.open) fold.open = kept.open;
            if (kept.open) placeFoldWords(fold, kept);
        });
    };

    function placeFoldWords(fold, kept) {
        const words = fold.querySelector(".forge-assistant-thinking-text");
        if (!words) return;
        const wanted = kept.follow ? words.scrollHeight : kept.scroll;
        if (words.scrollTop !== wanted) words.scrollTop = wanted;
    }

    /** A press on a thinking box's header: the box opened or shut here rather
     *  than by the browser, and the press goes no further (`tapBubble`). */
    Shell.prototype.pressFold = function (event) {
        const target = event && event.target;
        const head = target && typeof target.closest === "function" ? target.closest("summary") : null;
        const fold = head && head.parentNode;
        const transcript = this.nodes && this.nodes.transcript;
        if (!fold || fold.tagName !== "DETAILS" || !fold.classList
            || !fold.classList.contains("forge-assistant-thinking")
            || !transcript || !transcript.contains(fold)) return false;
        event.preventDefault();
        event.stopPropagation();
        const open = !fold.open;
        const kept = (this.folds && this.folds.get(fold.foldKey)) || null;
        if (kept) {
            kept.open = open;
            // A written reply's thinking opened is read from its beginning.
            if (open && !kept.live && kept.follow) {
                kept.follow = false;
                kept.scroll = 0;
            }
        }
        keepFoldWanted(open);
        const before = head.getBoundingClientRect().top;
        fold.open = open;
        if (open && kept) placeFoldWords(fold, kept);
        if (kept && kept.live && this.following) {
            // A reply being written that the transcript follows: the newest of
            // its thinking stays in view.
            this.followNow();
            return true;
        }
        // Any other: the header where it was under the finger, and the end
        // followed only if it can still be seen.
        const moved = head.getBoundingClientRect().top - before;
        if (moved) transcript.scrollTop += moved;
        this.following = distanceToEnd(transcript) <= FOLLOW_END_PX;
        this.noteScroll();
        this.showJumpNow();
        return true;
    };

    /** The reader scrolling a box's words: followed again once at their end. */
    Shell.prototype.scrolledFold = function (event) {
        const words = event && event.target;
        if (!words || !words.classList
            || !words.classList.contains("forge-assistant-thinking-text")) return;
        const fold = words.parentNode;
        const kept = fold && fold.open && this.folds ? this.folds.get(fold.foldKey) : null;
        if (!kept) return;
        kept.scroll = words.scrollTop;
        kept.follow = words.scrollHeight - words.scrollTop - words.clientHeight <= FOLLOW_END_PX;
    };

    // The actions the panel offers, and which message each belongs on.
    //
    // There were eight of them and a version pager, on every message. At panel
    // width that wrapped onto three rows under every bubble, so a thread was
    // more chrome than conversation, and the ones aimed at a message in the
    // middle of it were the heavy ones -- branch, truncate, renumber -- which
    // want the room the tab has to explain what they are about to do. So the
    // panel keeps what you want on the thing you just said or just read. The
    // rest of the set is unchanged in the tab: nothing here removes an action
    // from the conversation, only from this view of it.
    //
    // And none of them is drawn until you ask. They sat under the newest
    // message all the time, which was asked to stop: "i want these buttons to
    // only show up when i tap on the reply". A tap on a message shows its row;
    // a tap anywhere else, or on the message again, puts it away. See
    // `tapBubble`.
    //
    // `newest` is the newest message only; `role` is the kind of message.
    //
    // * Edit, Regenerate and Delete are the newest message's, as they were.
    //   Regenerate is a reply's: on an unanswered message of yours there is no
    //   reply to ask for again.
    // * Send to prompt is every reply's. It changes nothing in the conversation
    //   -- it writes the reply into the image prompt -- so there is no reason
    //   to keep it off an older one. See `sendToPrompt`.
    // * Send again is your own newest message's: the state a deleted, stopped
    //   or failed reply leaves, where the thread ends with you and the only
    //   useful thing left is to ask again. The server answers that message in
    //   place (`_plan_resend`); further up the thread it would branch, and the
    //   tab is where branching is explained.
    //
    // `\u21bb` is the same glyph the tab draws on a reply for Regenerate
    // (`javascript/llm_studio.js`), so the two views agree on what it means.
    // `\u27a4` is the send arrow asked for ("just looks like a send icon on a
    // button"); Send again's hooked arrow is a send that goes round again.
    const ACTIONS = [
        {action: "edit_message", glyph: "\u270e", label: "Edit", newest: true},
        {action: "regenerate", glyph: "\u21bb", label: "Regenerate", newest: true,
         role: "assistant"},
        {action: "delete_message", glyph: "\u2715", label: "Delete", newest: true},
        {action: "send_prompt", glyph: "\u27a4", label: "Send to prompt",
         role: "assistant"},
        {action: "resend_from_user", glyph: "\u21aa", label: "Send again", newest: true,
         role: "user"},
    ];

    // Each button carries the (index, version, revision) captured at the moment
    // it was drawn -- a stale one is refused by the server rather than quietly
    // reinterpreted as the current last message. A reply still being written
    // has nothing to offer yet, nor a message of yours the thread does not hold
    // yet (the store's `sentRow`).
    Shell.prototype.actions = function (row, view) {
        const bar = element("div", "forge-assistant-actions");
        bar.hidden = true;
        if (row.provisional || row.sending) return bar;
        const messages = (view.conversation && view.conversation.messages) || [];
        const newest = messages.length > 0 && row.index === messages.length - 1;
        const revision = view.conversation && view.conversation.conversation
            && view.conversation.conversation.revision;
        const role = row.role === "assistant" ? "assistant" : "user";
        ACTIONS.forEach((spec) => {
            if (spec.newest && !newest) return;
            if (spec.role && spec.role !== role) return;
            const button = element("button", "forge-assistant-action", spec.glyph);
            button.type = "button";
            button.dataset.action = spec.action;
            // An icon with no accessible name is a button only sighted people
            // have. Both, because `title` is the hover and the long press and
            // `aria-label` is what a screen reader reads.
            button.title = spec.label;
            button.setAttribute("aria-label", spec.label);
            if (spec.action === "send_prompt") this.drawSendMode(button);
            button.addEventListener("click", () => {
                // Pressed is chosen: the row goes away, whatever the action
                // does next.
                this.reveal("");
                this.act(spec.action, row, revision);
            });
            bar.appendChild(button);
        });
        return bar;
    };

    // With Send to Generate on, the reply's send button says so -- a play
    // glyph and its own name -- because the same press now starts a
    // generation, and that should never be a surprise. U+FE0E keeps the glyph
    // text rather than a coloured emoji.
    const SEND_PROMPT = {glyph: "\u27a4", label: "Send to prompt"};
    const SEND_GENERATE = {glyph: "\u25b6\ufe0e", label: "Send to Generate"};

    Shell.prototype.drawSendMode = function (button) {
        const mode = this.state.sendToGenerate ? SEND_GENERATE : SEND_PROMPT;
        if (button.textContent !== mode.glyph) button.textContent = mode.glyph;
        button.title = mode.label;
        button.setAttribute("aria-label", mode.label);
        button.dataset.generate = String(!!this.state.sendToGenerate);
    };

    /** Redraw every reply's send button: bubbles are kept across renders, so
     *  the ones already on the page are told when the switch moves. */
    Shell.prototype.renderSendMode = function () {
        const transcript = this.nodes.transcript;
        if (!transcript) return;
        Array.prototype.forEach.call(transcript.children || [], (node) => {
            const bar = actionsOf(node);
            if (!bar) return;
            Array.prototype.forEach.call(bar.children || [], (button) => {
                if (button.dataset && button.dataset.action === "send_prompt") {
                    this.drawSendMode(button);
                }
            });
        });
    };

    function actionsOf(node) {
        return Array.prototype.find.call(node.children || [], (child) =>
            child.classList && child.classList.contains("forge-assistant-actions")) || null;
    }

    /** A tap on the transcript: show a message's actions, or put them away.
     *
     * Delegated from the transcript rather than bound per bubble, because
     * bubbles are rebuilt whenever the thread moves and a listener on each is a
     * listener to lose. A press on a control or a link inside the bubble is
     * that control's, and text being selected is somebody reading, not
     * tapping -- neither toggles anything.
     */
    Shell.prototype.tapBubble = function (event) {
        const target = event && event.target;
        if (!target || typeof target.closest !== "function") return false;
        if (target.closest("button, a, input, textarea, select, summary, .forge-assistant-plus")) return false;
        const node = target.closest(".forge-assistant-bubble");
        if (!node || !node.dataset || !node.dataset.actions) return false;
        const selection = typeof window.getSelection === "function"
            ? window.getSelection() : null;
        if (selection && !selection.isCollapsed && selection.anchorNode
            && typeof node.contains === "function" && node.contains(selection.anchorNode)) {
            return false;
        }
        const key = node.dataset.key || "";
        this.reveal(this.revealed === key ? "" : key);
        return true;
    };

    /** Enter or Space on a focused message does what a tap does. */
    Shell.prototype.bubbleKey = function (event) {
        // A key that reads back is the reader's hand; the browser scrolls, and
        // the scroll is what undocks.
        if (readsBack(event)) {
            this.holdTranscript();
            return false;
        }
        if (!event || (event.key !== "Enter" && event.key !== " ")) return false;
        const node = event.target;
        if (!node || !node.dataset || !node.dataset.actions) return false;
        if (!node.classList || !node.classList.contains("forge-assistant-bubble")) return false;
        event.preventDefault();
        const key = node.dataset.key || "";
        this.reveal(this.revealed === key ? "" : key);
        return true;
    };

    /** A press anywhere but on the open message puts its actions away.
     *
     * In the capture phase, so it runs before the press lands: a tap on
     * another message closes this one here and opens that one in `tapBubble`,
     * and a tap on the open message itself is left to `tapBubble` to close.
     */
    Shell.prototype.dismissActions = function (event) {
        if (!this.revealed) return false;
        const transcript = this.nodes.transcript;
        const open = transcript && Array.prototype.find.call(transcript.children || [],
            (node) => node.dataset && node.dataset.key === this.revealed);
        const target = event && event.target;
        if (open && target && typeof open.contains === "function" && open.contains(target)) {
            return false;
        }
        this.reveal("");
        return true;
    };

    /** Show the actions of the message with this key, and nobody else's.
     *
     * Kept as a key rather than as a node, and applied again after every
     * redraw: a reply arriving token by token redraws the transcript once a
     * frame, and a row that closed whenever a word arrived could not be used
     * while a reply was being written. A key that is no longer on the page --
     * the thread moved, the action ran -- shows nothing and is forgotten.
     */
    Shell.prototype.reveal = function (key) {
        this.revealed = key || "";
        const transcript = this.nodes.transcript;
        if (!transcript) return;
        let found = null;
        Array.prototype.forEach.call(transcript.children || [], (node) => {
            if (!node.dataset || !node.dataset.actions) return;
            const open = !!this.revealed && node.dataset.key === this.revealed;
            if (open) found = node;
            const bar = actionsOf(node);
            if (bar && bar.hidden === open) bar.hidden = !open;
            if (node.classList) node.classList.toggle("forge-assistant-revealed", open);
            if (node.getAttribute && node.getAttribute("aria-expanded") !== String(open)) {
                node.setAttribute("aria-expanded", String(open));
            }
        });
        if (!found) this.revealed = "";
        // Its cards' details with its actions (Cards' `messageOpen`).
        if (this.cards && typeof this.cards.syncDetails === "function") this.cards.syncDetails();
        if (!found) return;
        // A row opened under the last message would open below the fold.
        if (typeof found.getBoundingClientRect === "function"
            && typeof transcript.getBoundingClientRect === "function") {
            const box = found.getBoundingClientRect();
            const edge = transcript.getBoundingClientRect();
            if (box.bottom > edge.bottom) {
                transcript.scrollTop += box.bottom - edge.bottom;
                this.noteScroll();
            }
        }
    };

    // -- Send to prompt --------------------------------------------------------- //
    //
    // "The send prompt button ... should take that reply, and automatically
    // replace the current prompt in the positive prompt field. It should
    // replace everything except lora or content inside a literal command ...
    // prepend the LLM prompt following by a new line for separation. Pressing
    // the SEND PROMPT button should just apply the text work, it should not
    // cause an image to be auto generated."
    //
    // What is kept is what this extension already refuses to let a language
    // model rewrite, read the same way:
    //
    // * a literal command -- `[[...]]`, `+[[...]]` or `-[[...]]` -- exactly as
    //   typed. The grammar is `prompt_master/krea/literals.py`'s: the first
    //   `]]` closes, an empty one carries nothing, and one never closed is
    //   ordinary text (so it goes, like any other text);
    // * an extra-network tag -- `<lora:...>`, `<lyco:...>`, `<hypernet:...>`,
    //   any case -- outside a literal command. The closed list is
    //   `prompt_master/krea/extra_networks.py`'s, and for its reason: an open
    //   `<word:...>` shape would keep other people's syntax by accident.
    //
    // Kept in the order they were in, one space apart, on a line after the
    // reply. The reply goes in as written: it is the reply you chose, and
    // guessing which of its sentences are "the prompt" is how a sentence you
    // wanted disappears.

    const LITERAL_OPEN = "[[";
    const LITERAL_CLOSE = "]]";
    const EXTRA_NETWORK = /<(?:lora|lyco|hypernet):[^<>]*>/gi;

    function keptFromPrompt(prompt) {
        const source = String(prompt || "");
        const kept = [];
        const spans = [];
        let position = 0;
        for (;;) {
            const start = source.indexOf(LITERAL_OPEN, position);
            if (start < 0) break;
            const end = source.indexOf(LITERAL_CLOSE, start + LITERAL_OPEN.length);
            if (end < 0) break;
            const signed = start > 0 && (source[start - 1] === "+" || source[start - 1] === "-");
            const from = signed ? start - 1 : start;
            const to = end + LITERAL_CLOSE.length;
            if (source.slice(start + LITERAL_OPEN.length, end).trim()) {
                kept.push({at: from, text: source.slice(from, to)});
            }
            spans.push([from, to]);
            position = to;
        }
        EXTRA_NETWORK.lastIndex = 0;
        let match = EXTRA_NETWORK.exec(source);
        while (match) {
            const at = match.index;
            if (!spans.some((span) => at >= span[0] && at < span[1])) {
                kept.push({at, text: match[0]});
            }
            match = EXTRA_NETWORK.exec(source);
        }
        kept.sort((a, b) => a.at - b.at);
        return kept.map((item) => item.text);
    }

    function promptFrom(reply, current) {
        const body = String(reply || "").trim();
        const kept = keptFromPrompt(current);
        if (!kept.length) return body;
        return body ? body + "\n" + kept.join(" ") : kept.join(" ");
    }

    // Which prompt: the image tab you are on, and txt2img from anywhere else.
    const PROMPT_TARGETS = {
        tab_img2img: {id: "img2img_prompt", label: "img2img", tab: "tab_img2img",
                      name: "img2img"},
    };
    const DEFAULT_PROMPT_TARGET = {id: "txt2img_prompt", label: "txt2img",
                                   tab: "tab_txt2img", name: "txt2img"};

    function promptTarget(workspace) {
        return PROMPT_TARGETS[workspace] || DEFAULT_PROMPT_TARGET;
    }

    /** Whether a workspace is LLM Studio's tab, by its id or its name. */
    function inLlmStudio(workspace) {
        return !!workspace && /llm[_-]?studio/i.test(String(workspace));
    }

    function hostElement(id) {
        const app = typeof gradioApp === "function" ? gradioApp() : null;
        return (app && typeof app.querySelector === "function"
            && app.querySelector("#" + id)) || document.getElementById(id);
    }

    function promptBox(id) {
        const holder = hostElement(id);
        if (!holder) return null;
        if (holder.tagName === "TEXTAREA") return holder;
        return typeof holder.querySelector === "function"
            ? holder.querySelector("textarea") : null;
    }

    // Gradio binds to the input event, so setting `value` alone changes the
    // page and tells Gradio nothing -- the next Generate would send the old
    // prompt. Forge ships `updateInput` for exactly this; the fallback is what
    // it does. Nothing here presses anything: an input event is typing.
    function publish(box, value) {
        box.value = value;
        if (typeof updateInput === "function") {
            updateInput(box);
            return;
        }
        box.dispatchEvent(new Event("input", {bubbles: true}));
    }

    Shell.prototype.sendToPrompt = function (row) {
        if (this.state.sendToGenerate) return this.sendToGenerate(row);
        const target = promptTarget(this.host.getActiveWorkspace());
        const box = promptBox(target.id);
        if (!box) {
            this.tell("There is no " + target.label + " prompt on this page.", "warn");
            return false;
        }
        const words = this.promptWords(row);
        if (!words.trim()) {
            this.tell("That reply has no words to send.", "warn");
            return false;
        }
        publish(box, promptFrom(words, box.value));
        this.tell("Prompt sent to " + target.label + ".", "info");
        return true;
    };

    // -- Send to Generate -------------------------------------------------------- //
    //
    // "I want a toggle that enhances the "send to prompt" with a "Send to
    // Generate" ... pressing the button under a reply would send the prompt in
    // to replace the current, and invoke a generation as if user pressed the
    // button. All the settings on the page still applied, just generated with
    // the LLM reply as prompt (respecting our lora and literals)."
    //
    // The prompt is written exactly as Send to prompt writes it -- the reply,
    // then what is kept of the old prompt -- and then the tab's own Generate
    // is pressed. Pressed, not imitated: everything that button does with the
    // page, the pipeline, the literal boxes and whatever else is on it happens
    // because it is the button. Four details.
    //
    // * Where. The image tab you are on; from any other tab, txt2img, and the
    //   panel switches there first so the generation is watched rather than
    //   started out of sight. Focus mode comes along, as it does for the
    //   workspace picker. A switch that fails still generates, and says where.
    // * When. Gradio reads the prompt from its own state, which the input
    //   event updates; the press waits for the page to paint twice, so the
    //   generation is of the new prompt and never of the old one. If the box
    //   no longer holds what was written by then, nothing is pressed.
    // * Not twice. Forge covers Generate with Interrupt and Skip while a run
    //   is on, so a person cannot press it then; neither does this. The
    //   prompt is left in place and the status line says to press Generate
    //   when the run ends.
    // * Honest. Every way it stops short says so, and what it did do.

    Shell.prototype.sendToGenerate = function (row) {
        const words = this.promptWords(row);
        if (!words.trim()) {
            this.tell("That reply has no words to send.", "warn");
            return Promise.resolve(false);
        }
        const active = this.host.getActiveWorkspace();
        const target = promptTarget(active);
        const arrive = active === target.tab ? Promise.resolve(target.tab)
            : this.switchWorkspace(target.tab);
        return arrive.then((reached) => {
            const box = promptBox(target.id);
            if (!box) {
                this.tell("There is no " + target.label + " prompt on this page.", "warn");
                return false;
            }
            const wanted = promptFrom(words, box.value);
            publish(box, wanted);
            const generate = hostElement(target.name + "_generate");
            if (!generate) {
                this.tell("Prompt sent to " + target.label + ", but there is no Generate "
                          + "button to press on this page.", "warn");
                return false;
            }
            return afterPaint().then(() => {
                if (box.value !== wanted) {
                    this.tell("The " + target.label + " prompt changed before Generate "
                              + "was pressed, so it was not pressed.", "warn");
                    return false;
                }
                // Asked at the moment of the press, which is the moment that
                // matters: a run can start in the frames just waited.
                if (generating(target.name) || generate.disabled) {
                    this.tell(target.label + " is already generating. The prompt is in "
                              + "place: press Generate when it finishes.", "warn");
                    return false;
                }
                generate.click();
                this.tell(reached === target.tab || active === target.tab
                    ? "Prompt sent to " + target.label + " and generating."
                    : "Prompt sent to " + target.label + " and generating there -- its "
                      + "tab could not be opened.", "info");
                return true;
            });
        });
    };

    // A run is on while Forge shows Interrupt, Skip or Interrupting... over
    // Generate (`setSubmitButtonsVisibility` writes their display), or has
    // hidden Generate itself. Computed, not inline: idle, the stylesheet is
    // what hides them.
    function generating(name) {
        const shown = (id) => {
            const node = hostElement(id);
            if (!node) return null;
            const style = typeof window.getComputedStyle === "function"
                ? window.getComputedStyle(node) : null;
            const display = (style && style.display) || (node.style && node.style.display);
            return display ? display !== "none" : null;
        };
        if (["_interrupt", "_skip", "_interrupting"].some((suffix) =>
            shown(name + suffix) === true)) return true;
        return shown(name + "_generate") === false;
    }

    // Two frames, or a quarter of a second in a tab the browser is not
    // painting: long enough for Gradio to have taken the input event, short
    // enough that the press still feels like the press.
    function afterPaint() {
        return new Promise((resolve) => {
            let done = false;
            const finish = () => {
                if (done) return;
                done = true;
                resolve();
            };
            if (typeof window.requestAnimationFrame === "function") {
                window.requestAnimationFrame(() => window.requestAnimationFrame(finish));
            }
            setTimeout(finish, 250);
        });
    }

    Shell.prototype.act = function (action, row, revision) {
        if (action === "edit_message") {
            this.startEdit(row, revision);
            return;
        }
        if (action === "send_prompt") {
            this.sendToPrompt(row);
            return;
        }
        if (RAM_DISK_ACTIONS.indexOf(action) >= 0 && ramDiskHolds()) return;
        const envelope = this.store.envelope(action, {
            target: {index: row.index, version: row.active},
            expected_revision: revision === undefined || revision === null ? null
                : (typeof revision === "number" ? {kind: "revision", value: revision}
                    : {kind: "legacy", fingerprint: String(revision)}),
        });
        envelope.payload = {};
        this.store.send(envelope).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message)
                    || "That could not be done.", "warn");
            }
        });
    };

    // -- Editing a message ------------------------------------------------------ //
    //
    // "This is what happens when i try to edit a prompt in the flyout view ...
    // I dont want the browser doing this, i need UI in our flyout." And then:
    // "when i choose to edit, i want a simple pop up. It should have the
    // current text in an input field, cancel, and a done button ... For both
    // LLM studio conversation and our flyout menu."
    //
    // It was `window.prompt`, then the panel's own box: the draft went away,
    // a strip said which message the box held, Send read Save, and the
    // paperclip and the microphone stood aside. Now Edit opens
    // `mcMessageEditor` -- a dialog of this extension's own, which LLM
    // Studio's Edit opened too until its edit row in the send box's place
    // became the editor (2026-12-07) -- over the panel, with the message's
    // words in a box, Cancel and Done. The composer is never touched:
    // whatever was half-typed stays exactly where it was, and nothing in the
    // panel changes shape around an edit except the outline on the message
    // being changed.
    //
    // Done replaces the words and does nothing else -- no new reply, as the
    // service's own `_edit` says (a rewritten question keeps the answer under
    // it). A save the server refuses leaves the dialog open, with the words
    // in it and why under them; Cancel and Escape leave the message as it
    // was. The save is aimed by `editing` -- the conversation the edit began
    // in -- and not by the selection, so a thread that changes under an open
    // dialog changes nothing about where Done goes.

    Shell.prototype.startEdit = function (row, revision) {
        const editor = window.mcMessageEditor;
        if (!editor || typeof editor.open !== "function") {
            this.tell("The message editor is not loaded. Reload the page to edit.", "warn");
            return false;
        }
        const view = this.store.snapshot();
        const character = view.selection.character;
        const thread = view.selection.thread;
        const key = NS.conversationKey(character, thread);
        const current = this.editing;
        if (current && current.key === key && current.index === row.index
            && editor.isOpen()) {
            // Already open on this message. Not reopened: what is being typed
            // in it is not thrown away by a second press on the way in.
            return true;
        }
        const conversation = view.conversation && view.conversation.conversation;
        const who = (conversation && conversation.character) || character;
        const editing = {key, character, thread, index: row.index, version: row.active,
                         revision, text: String(row.text || ""), role: row.role, who,
                         saving: false};
        this.editing = editing;
        this.markEditTarget(true);
        editor.open({
            title: row.role === "assistant"
                ? "Edit " + (who || "the character") + "’s reply"
                : "Edit your message",
            text: editing.text,
            placeholder: "The message’s new words…",
            picture: this.editPicture(row),
            textSize: this.typingSize(),
            done: (text) => this.saveEdit(text),
            // Its own edit's, not whichever is current: Edit on another
            // message replaces the dialog, and the first request is told it
            // was given up only once the second has begun.
            cancel: () => {
                if (this.editing === editing) this.cancelEdit();
            },
        });
        return true;
    };

    /** The edited message's picture for the dialog (2026-12-06: "I should see
     *  that message image in the edit pop up"): fetched with the page's key,
     *  as the bubble's is (`Store.picture`), or the frame saying it is gone;
     *  null for a message without one. */
    Shell.prototype.editPicture = function (row) {
        const attachment = row && row.attachment;
        if (!attachment) return null;
        const store = this.store;
        if (!attachment.url || !attachment.available || !store
            || typeof store.picture !== "function") {
            return {missing: true, alt: "This message’s picture"};
        }
        return {alt: "This message’s picture", load: () => store.picture(attachment.url)};
    };

    /** Whether Done can take effect now: the conversation is there, and no
     *  reply is being written into it. */
    Shell.prototype.canSaveEdit = function (view) {
        const editing = this.editing;
        if (!editing || editing.saving) return false;
        if (!view.ready || view.error || !view.conversation) return false;
        if (view.operation && !view.operation.terminal) return false;
        return true;
    };

    /** Done, with the dialog's words. Answers the dialog: `{ok: true}` closes
     *  it, `{ok: false, message}` keeps it open with the message under the
     *  box. Always a promise, so the dialog has one thing to wait on. */
    Shell.prototype.saveEdit = function (text) {
        const editing = this.editing;
        if (!editing) return Promise.resolve({ok: false, message: "Nothing is being edited."});
        if (editing.saving) return Promise.resolve({ok: false, message: "Still saving…"});
        text = String(text === undefined || text === null ? "" : text);
        if (!text.trim()) {
            return Promise.resolve({ok: false, message:
                "Type the message’s new words, or press Cancel to keep it."});
        }
        if (text.trim() === editing.text.trim()) {
            this.finishEdit();
            this.tell("Nothing was changed.", "info");
            return Promise.resolve({ok: true});
        }
        const view = this.store.snapshot();
        if (!this.canSaveEdit(view)) {
            return Promise.resolve({ok: false, message:
                view.operation && !view.operation.terminal
                    ? "A reply is being written. Wait for it to finish, then press Done."
                    : "The conversation is not ready to be edited."});
        }
        const revision = editing.revision;
        const envelope = this.store.envelope("edit_message", {
            // The conversation the edit began in, whatever is selected by the
            // time the request goes.
            conversation: {character: editing.character, thread_id: editing.thread},
            target: {index: editing.index, version: editing.version},
            expected_revision: typeof revision === "number"
                ? {kind: "revision", value: revision}
                : (revision ? {kind: "legacy", fingerprint: String(revision)} : null),
        });
        envelope.payload = {text, image_action: "keep"};
        editing.saving = true;
        this.say("Saving your edit…", "info");
        return this.store.send(envelope).then((outcome) => outcome, (error) => ({
            ok: false, error: {message: (error && error.message) || ""},
        })).then((outcome) => {
            editing.saving = false;
            if (this.editing !== editing) return {ok: !!(outcome && outcome.ok)};
            if (outcome && outcome.ok) {
                this.finishEdit();
                this.tell("Message edited.", "info");
                return {ok: true};
            }
            const why = (outcome && outcome.error && outcome.error.message)
                || "That edit was refused.";
            this.tell(why + " Your edit is still in the editor.", "warn");
            return {ok: false, message: why};
        });
    };

    /** The edit is over, saved or not: the outline comes off the message. */
    Shell.prototype.finishEdit = function () {
        if (!this.editing) return false;
        this.editing = null;
        this.markEditTarget();
        return true;
    };

    Shell.prototype.cancelEdit = function () {
        if (!this.finishEdit()) return false;
        this.tell("Edit cancelled. The message is as it was.", "info");
        return true;
    };

    /** Outline the message being edited, and bring it into view when asked.
     *
     * Only on the conversation the edit is in: the thread on screen can
     * change under an open dialog, and the same index there is somebody
     * else's message. */
    Shell.prototype.markEditTarget = function (show) {
        const transcript = this.nodes.transcript;
        if (!transcript) return;
        const editing = this.editing;
        const view = this.store && typeof this.store.snapshot === "function"
            ? this.store.snapshot() : null;
        const shown = view && view.selection
            ? NS.conversationKey(view.selection.character, view.selection.thread) : "";
        const here = !!editing && editing.key === shown;
        let found = null;
        Array.prototype.forEach.call(transcript.children || [], (node) => {
            const on = here && !!node.dataset && node.dataset.index === String(editing.index);
            if (on) found = node;
            if (node.classList) node.classList.toggle("forge-assistant-edit-target", on);
        });
        if (show && found && typeof found.scrollIntoView === "function") {
            try {
                found.scrollIntoView({block: "nearest"});
            } catch (error) { /* an older engine's scrollIntoView takes no options */ }
        }
    };

    // How long a reply has to have been on its way, with no words yet, before
    // the status line says for how long. Under this a count reads as nerves.
    const PROGRESS_AFTER = 10000;

    /** What the status line says about a reply on its way: its phase, and
     * once it has been a while with no words yet, for how long -- three
     * minutes of prompt reading should look like three minutes and not like
     * a hang. While the words are coming they are the progress, so no count
     * is kept beside them. `stalled` is the store saying the server has not
     * been answering the questions it asks about the reply. */
    function progressLine(view) {
        const operation = (view && view.operation) || {};
        // A reply's own word while the server has said none (docs/07 §72).
        let line = operation.status || "Writing…";
        // A reading that says how far it has got says how long is left, and
        // its bar fills: no count beside it.
        if (!(view && view.writing) && operation.since && !operation.progress) {
            const waited = Math.max(0, Math.round((Date.now() - operation.since) / 1000));
            if (waited * 1000 >= PROGRESS_AFTER) {
                const minutes = Math.floor(waited / 60);
                const seconds = String(waited % 60).padStart(2, "0");
                line += " " + minutes + ":" + seconds;
            }
        }
        if (view && view.stalled) line += " The server has not answered lately; still asking.";
        return line;
    }
    NS.progressLine = progressLine;

    /** The status line's Ready once a Conversation+ thread's next message has been read
     *  ahead, the notes it carries in the cache already (mc_llm_next_turn.READY_LINE). */
    const READY_AHEAD = "Ready: your next message starts at once.";
    NS.READY_AHEAD = READY_AHEAD;

    Shell.prototype.renderStatus = function (view) {
        // Send again stands beside whatever the line says, for as long as the
        // thread ends with a message of yours that nothing is answering.
        this.showRetry(!!(view.ready && !view.error && view.unanswered));
        if (!view.ready) {
            this.say(view.error || "Connecting…", view.error ? "warn" : "info");
            return;
        }
        if (view.error) {
            this.say(view.error, "warn");
            return;
        }
        // The feed is closed on purpose whenever nothing is coming, which is
        // most of the time. That is not a connection problem and says nothing.
        if (!view.connected && !view.idle) {
            // "Reconnecting" is only true the second time. Saying it on a feed
            // that has never opened describes a drop that never happened, and
            // it was the first thing on screen when the panel came up with
            // nothing in it -- a sentence pointing at the wrong problem.
            if (!view.everConnected) {
                this.say("Connecting…", "info");
                return;
            }
            this.say(view.polling
                ? "Reconnecting… Following along by polling. Your draft is safe."
                : "Reconnecting… Your draft is safe.", "warn");
            return;
        }
        // A warning about a press -- a picture left out, a prompt with nowhere
        // to go -- is read before the progress of the reply that press started,
        // or it is on screen for one frame. See `tell`.
        const fresh = this.told && Date.now() - this.told.at < TOLD_FOR;
        if (fresh && this.told.kind === "warn") {
            this.say(this.told.text, "warn");
            return;
        }
        if (view.operation && !view.operation.terminal) {
            // The phase, and once it has been a while, for how long: three
            // minutes of prompt reading should look like three minutes -- and
            // a reading that says how far it has got, a bar that fills.
            const reading = view.operation.progress;
            this.say(progressLine(view), "info", reading ? reading.share : undefined);
            return;
        }
        // The answer to a press, while it is fresh. See `tell`.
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
        // The conversation being read again in the background, after a change
        // of emotion or a reply started from your words. Quiet: nothing waits
        // on it until a message is sent, and
        // that message's own progress then says it is waiting for it.
        // The thread being compacted (the server's mc_llm_compact): quiet as
        // the cache update is, since nothing waits on it unless a message is
        // sent, which is then refused with a sentence.
        const compacting = view.selection.thread ? shownContext(view) : null;
        if (compacting && contextCompacting(compacting)) {
            const progress = compacting.compacting || {};
            const written = Number(progress.written || 0);
            this.say(progress.phase === "writing" && written
                ? "Summarizing\u2026 " + written.toLocaleString("en-US") + " characters"
                : (progress.status || "Compacting\u2026"), "updating");
            return;
        }
        if (view.cacheUpdate && view.selection.thread) {
            // And how far it has read, once llama-server has said.
            const reading = view.cacheReading;
            this.say((reading && reading.line) || "Updating cache…", "updating",
                     reading ? reading.share : undefined);
            return;
        }
        // Connected, with nothing chosen to show. Worth saying: an empty
        // transcript under the word "Ready" reads like a conversation that
        // lost its messages rather than one that was never picked.
        if (!view.selection.thread) {
            this.say(view.characters && view.characters.length
                ? "Pick a conversation to begin."
                : "No conversations yet. Start one in LLM Studio.", "info");
            return;
        }
        // A message of yours with nothing answering it -- after a reload, a
        // stop, a reply that ended in another window: Send again is beside it.
        // Ready says more once the next message has been read ahead (mc_llm_next_turn).
        this.say(view.unanswered ? "Your last message has no reply."
            : (view.readyAhead ? READY_AHEAD : "Ready."), "info");
    };

    Shell.prototype.dispose = function () {
        this.stopMemory();
        if (this._studioFollow) {
            window.clearTimeout(this._studioFollow.timer);
            this._studioFollow = null;
        }
        if (this.drag && this.drag.pan && this.drag.pan.stop) this.drag.pan.stop();
        this.unlockScroll();
        window.clearTimeout(this._generateShown);
        window.clearTimeout(this._launcherShown);
        this.cancelHold(true);
        this.resetTaps();
        this.resetHeaderTaps();
        this.closeTextSizes(false);
        this.disposers.forEach((off) => {
            try {
                off();
            } catch (error) { /* already gone */ }
        });
        this.disposers = [];
        // A docked settings column goes back to the page with the panel.
        if (NS.dock) NS.dock.release();
        if (this.nodes.root && this.nodes.root.parentElement) {
            this.nodes.root.parentElement.removeChild(this.nodes.root);
        }
        this.nodes = {};
    };

    /** Free memory as the header shows it: "RAM 61.2  5090 18.4  3090 7.1",
     * gigabytes to one place, each figure held to its name so a narrow panel
     * wraps between them, and the long form for the tooltip. */
    function memoryText(found) {
        const gb = (bytes) => (Math.max(0, Number(bytes) || 0) / 1073741824).toFixed(1);
        const parts = [];
        const long = [];
        const ram = found && found.ram;
        if (ram && ram.free > 0) {
            parts.push("RAM\u00a0" + gb(ram.free));
            long.push("System RAM " + gb(ram.free) + (ram.total ? " of " + gb(ram.total) : "")
                      + " GB");
        }
        ((found && found.cards) || []).forEach((card) => {
            if (!card || !card.name) return;
            parts.push(String(card.name).replace(/ /g, "\u00a0") + "\u00a0" + gb(card.free));
            long.push((card.full_name || card.name) + " " + gb(card.free)
                      + (card.total ? " of " + gb(card.total) : "") + " GB");
        });
        const lora = found && found.lora;
        if (lora && lora.merged && lora.originals_bytes > 0) {
            long.push("LoRA originals " + gb(lora.originals_bytes) + " GB in system RAM (Warm LoRA)");
        } else if (lora && lora.blob) {
            long.push("LoRA baked in (Cold LoRA)");
        }
        return {text: parts.join("\u2002"),
                title: long.length ? "Free: " + long.join("; ") : ""};
    }

    // -- mounting --------------------------------------------------------------- //

    function settingsFrom(document_) {
        // Read off the Settings page's own controls where they exist, so the
        // panel follows them without a second copy of the values. Absent
        // controls leave the defaults, which is what an installation that has
        // never opened Settings has.
        const read = (id, fallback) => {
            const node = document_.getElementById(id);
            if (!node) return fallback;
            const input = node.querySelector ? node.querySelector("input, textarea, select")
                : null;
            const value = (input || node).value;
            return value === undefined || value === "" ? fallback : value;
        };
        return {
            label: read("setting_forge_assistant_label", "Forge Assistant"),
            appearance: read("setting_forge_assistant_appearance", "text"),
            defaultAnchor: read("setting_forge_assistant_default_anchor", DEFAULT_ANCHOR),
            bubbleWidth: Number(read("setting_forge_assistant_bubble_width", 75)) || 75,
        };
    }

    function enabled() {
        const node = document.getElementById("setting_forge_assistant_enabled");
        if (!node) return true;
        const input = node.querySelector("input[type=checkbox]");
        return !input || input.checked;
    }

    let shell = null;

    function mount() {
        if (shell) return;
        if (!enabled()) return;
        // Forge loads javascript/*.js alphabetically, so this file is parsed
        // before the store, the host adapter and the focus registry. Mounting
        // happens on `onUiLoaded`, by which time all four are there -- but the
        // check is here rather than assumed, because a file that failed to
        // parse would otherwise take the panel down with a TypeError instead
        // of simply not drawing it.
        if (typeof NS.store !== "function" || typeof NS.host !== "function"
            || !NS.focus) {
            console.warn("Forge Assistant: its other scripts did not load; "
                         + "the panel is not drawn and nothing else is affected");
            return;
        }
        const store = NS.store();
        const host = NS.host();
        const focus = NS.focus;
        shell = new Shell(store, host, focus);
        Object.assign(shell.settings, settingsFrom(document));
        try {
            if (!shell.mount()) {
                shell = null;
                return;
            }
        } catch (error) {
            console.error("Forge Assistant: the panel could not be built", error);
            // Leave nothing behind: no backdrop, no inert siblings, no root.
            try {
                focus.exit();
            } catch (nested) { /* nothing was entered */ }
            const orphan = document.getElementById(ROOT_ID);
            if (orphan && orphan.parentElement) orphan.parentElement.removeChild(orphan);
            shell = null;
            return;
        }
        NS.shell = shell;
        store.start();
        try {
            shell.watchChurn();
        } catch (error) { /* a page without Forge's hooks; the watch is a diagnostic */ }
    }

    NS.memoryText = memoryText;
    NS.anchorPoint = anchorPoint;
    NS.nearestAnchor = nearestAnchor;
    NS.fitBox = fitBox;
    NS.dragRoom = dragRoom;
    NS.besideRail = besideRail;
    NS.promptFrom = promptFrom;
    NS.showingPicture = showingPicture;
    NS.fileNameOf = fileNameOf;
    NS.stageable = stageable;
    NS.keptFromPrompt = keptFromPrompt;
    NS.ANCHORS = ANCHORS;
    NS.Shell = Shell;
    NS.mount = mount;
    NS.viewport = viewport;
    NS.railSide = railSide;
    NS.RAIL_ATTRIBUTE = RAIL_ATTRIBUTE;

    // The tab bar's side before Gradio draws the bar, so a page whose tab bar
    // is a rail (Transpose View) never draws it along the top first: every
    // script has loaded by the document's DOMContentLoaded, the store's
    // `basePath` with them, and the app draws after it. The shell says it
    // again when it is built.
    function earlyTranspose() {
        try {
            const html = document.documentElement;
            if (!html || html.hasAttribute(RAIL_ATTRIBUTE) || typeof NS.basePath !== "function") return;
            const found = JSON.parse(window.localStorage.getItem(
                "forge-assistant-transpose:" + (NS.basePath() || "/")) || "null");
            const side = railSide(found && found.tabs);
            if (side) html.setAttribute(RAIL_ATTRIBUTE, side);
        } catch (error) { /* the shell says it when it is built */ }
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", earlyTranspose);
    }

    if (typeof onUiLoaded === "function") {
        onUiLoaded(() => {
            try {
                mount();
            } catch (error) {
                console.error("Forge Assistant: could not start", error);
            }
        });
    } else if (document.readyState !== "loading") {
        mount();
    } else {
        document.addEventListener("DOMContentLoaded", mount);
    }
})();
