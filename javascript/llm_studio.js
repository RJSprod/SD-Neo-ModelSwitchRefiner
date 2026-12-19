// Model Chain -- LLM Studio polish.
//
// Section 5 draws the line this file stays on the right side of: "keep custom
// JavaScript focused on enhancement, not core business logic. Python should
// remain authoritative for model state, persistence, inference, and memory
// decisions." Nothing here talks to a model, stores anything, or decides
// anything. It does eight things a browser is better placed to do than a
// server round trip:
//
//   * Ctrl/Cmd+Enter submits the composer that has focus;
//   * the transcript follows a streaming reply while the reader is at the end
//     of it, and holds their place when they are not;
//   * Escape stops a run;
//   * every message in the transcript gets a row of actions, shown by a tap
//     on it: the version pager, Edit, Regenerate or Send again, Continue,
//     Branch, Copy, Send to Voice Box, Play, Delete and Delete from here;
//   * the conversation workspace is measured against the window, so the layout
//     can fit the space it actually has rather than a space guessed in a
//     stylesheet;
//   * a status line that says something is in progress counts the seconds it
//     has been in progress for;
//   * the WebUI's footer is taken off the page, if the setting says so;
//   * Edit puts the message's words in the box in the send box's place, with
//     the keyboard in it, and gives the send box the keyboard back after an
//     edit ended from its keys.
//
// The counter is the one that has to justify itself, because the server could
// in principle have written the number. It could not have kept writing it: a
// status is repainted when the run yields, and the whole complaint that led to
// this was runs that yield nothing for a minute at a time while llama-server
// loads and reprocesses a prompt. A clock that stops during the wait it is
// there to measure is worse than no clock. So the sweeping bar is CSS, which
// runs without this file, and the number beside it is here, which is the only
// place a second can pass without a round trip.
//
// The measuring is the one that needs a word. The workspace is meant to fit the
// window -- the page does not scroll, the transcript does -- and how much room
// it has depends on where it starts on screen, which depends on the browser
// chrome, the host's header, the width the tabs wrapped to, the rows the top
// bar wrapped to and any theme in play. None of that is knowable from CSS. So
// the distance from the top of the workspace to the bottom of the viewport is
// measured here and published as one custom property, --mc-llm-available, and
// style.css does the layout. Every var() reading it carries a fallback that is
// a pure-CSS estimate of the same number, so the tab is laid out correctly
// without this file and exactly with it.
//
// The action row is the one that had to be here rather than in Python, and
// for a plain reason: a Gradio 4.40 Chatbot draws its own bubbles and there is
// nowhere in one to put a component. So the row is drawn here, inside the
// bubble, the way the Forge Assistant draws its own under a message -- "I
// like how in conversation mode flyout, I can access the action right in the
// message" -- and a button in it does exactly one thing when tapped: it says
// *which message* it is on, into a hidden box, and presses a hidden button
// for its action. Everything after that is Python's: loading the thread,
// branching it, streaming the reply, saving it. The browser nominates and
// decides nothing, which is the line this file stays on.
//
// Three buttons in the row never reach Python at all, because what they do is
// the browser's or the Voice Box's: Copy puts the message's words on the
// clipboard; Send to Voice Box hands them to the Voice Box tab on this same
// page (`window.mcVoiceBox`), which renders them with whatever it is set up
// with -- the engine in use there, VibeVoice or another; Play plays the render
// that came back. Which render belongs to which
// message is a key Python writes into the bubble, and the Voice Box files the
// render under it, so a reload finds it again.
//
// Everything is found by this extension's own element ids. Section 5 again:
// no selector below depends on a class Gradio generated, so a theme that
// replaces Gradio's internal DOM -- Lobe replaces a great deal of it -- changes
// how these panels look and cannot stop them working. If an id is missing, the
// feature it drives is skipped and the rest carry on; the tab is fully usable
// with this file absent, which is the test of whether it is really polish.
//
// The bubbles are the single exception, and they are why the paragraph above
// is worth keeping honest rather than quietly widening. A bubble is the host's
// element and carries no id of ours, so the shapes Gradio 4 and the themes
// that reskin it are known to use are tried in turn -- and when none of them
// matches, no row is drawn and nothing else changes. There is no sheet behind
// the row any more, so a theme this cannot read costs the per-message actions
// on that theme; the shapes below are the ones Gradio 4.40 and the Lobe theme
// on the user's own page draw.

(function () {
    "use strict";

    const PANELS = [
        {composer: "mc-llm-prompt-intent", submit: "mc-llm-prompt-generate", stop: "mc-llm-prompt-stop"},
        {composer: "mc-llm-chat-message", submit: "mc-llm-chat-send", stop: "mc-llm-chat-stop"},
        {composer: "mc-llm-minimax-prompt", submit: "mc-llm-minimax-enhance", stop: "mc-llm-minimax-stop"},
        {composer: "mc-llm-krea-prompt", submit: "mc-llm-krea-generate", stop: "mc-llm-krea-stop"},
    ];

    // Docked to the end of the transcript, and leaving it -- the same rule as
    // the Forge Assistant's conversation (`scrolledTranscript` there), as
    // asked for: "The moment i scroll away from the bottom of the view, i
    // should be undocked from the bottom ... If i scroll to the bottom again,
    // and reach the end of scroll, then i become docked again"; and then, on
    // 2026-12-06: "make it so it always shows the last reply unless I
    // explicitly scroll. It seems like a screen resize or window resize or
    // some other actions cause it to lose the dock".
    //
    // So only a scroll the reader makes undocks. A hand on the transcript --
    // a wheel turned up, a finger, a press, a key that reads back -- is not a
    // scroll: a tap trembles, a pinch and a Ctrl+wheel zoom the page, a key
    // can be a button's. It holds the transcript still for HOLD_MS after it
    // was last heard (`hold`), and a mouse's or a pen's press for as long as
    // it is down (`handDown`), so a reply arriving meanwhile is not followed
    // out from under a scroll that is starting, and the scroll it makes, if
    // it makes one, is what undocks (`scrolled`).
    //
    // Every other scroll is the layout's, whatever it looks like, and docked,
    // the transcript goes back to its end for it, as it does for every change
    // of size (`wireTranscript`'s observers). That is the user's word, after
    // the first build of this rule still lost the dock (2026-12-06): "i only
    // want the docking to stop when i explicitly scroll away, it should not be
    // any other event but me touching the screen, dpad, or scroll wheel. No
    // other event should un dock it." The first build also took a scroll
    // with the box and its content as they were for the reader's, and the
    // composer made exactly that on every key: Gradio's Textbox fits itself
    // by setting its height to one pixel, reading its scroll height and
    // setting it back, all in one go (its `resize`), and in between the
    // transcript is taller by the composer and the browser pulls its scroll
    // into range -- so after a key the transcript was the same size as before
    // and a few pixels short of its end, which read as the reader leaving
    // (found on a real Gradio 4.40 page, tests/live/llm_studio_dock_live.py).
    // While docked the browser's scroll anchoring is off (`paintDock`): its
    // whole work is moving the scroll when content above the fold changes,
    // and that moved it upward.
    //
    // There is no slack. This used to count the last 100 px as "the end", to
    // agree with Gradio's own Chatbot -- and both of them put a reader who had
    // scrolled up less than that back at the end with every streamed chunk.
    // Gradio's autoscroll is off now (`autoscroll=False` in
    // mc_llm_chat_panel.py) and this is the only thing that follows.
    // FOLLOW_END_PX is for the fractional pixels of a scaled page.
    const FOLLOW_END_PX = 2;
    // A finger moved this far up the glass, at the end, is the reader pushing
    // past the latest, not the tremble of a tap.
    const LEAVE_TOUCH_PX = 4;
    // A wheel reported in lines (Firefox does) or pages, as pixels.
    const WHEEL_LINE_PX = 16;
    // How long the reader's hand is taken to be on the transcript after it was
    // last heard: a wheel, a finger, a press, a key, or a scroll it made.
    const HOLD_MS = 300;

    function root() {
        const app = typeof gradioApp === "function" ? gradioApp() : document;
        return app || document;
    }

    function byId(id) {
        return root().querySelector("#" + id);
    }

    function clickable(id) {
        const holder = byId(id);
        if (!holder) return null;
        // Gradio wraps a Button in an element carrying the id; the button
        // itself is inside it, and sometimes *is* it.
        return holder.tagName === "BUTTON" ? holder : holder.querySelector("button");
    }

    function press(id) {
        const button = clickable(id);
        if (!button || button.disabled) return false;
        button.click();
        return true;
    }

    // -- Ctrl+Enter to submit, Escape to stop ------------------------------ //

    // The Conversation's other boxes with a button of their own: the edit
    // row's Save and Start reply with's Set. Both are one line tall, so Enter
    // there is Gradio's, as in the send box -- the button, and Shift+Enter a
    // new line -- and Ctrl/Cmd+Enter is the button as well, as in every
    // composer, and kept from Forge's own Ctrl+Enter, which presses the tab's
    // Generate from the document. Escape in the edit row's box is its Cancel,
    // as it was in the message editor's dialog the row stands in for since
    // 2026-12-07 (`wireEditRow`); Start reply with has no Escape of its own.
    const CONVERSATION_ACTIONS = [
        {composer: "mc-llm-chat-editor", submit: "mc-llm-chat-edit-save",
         cancel: "mc-llm-chat-edit-cancel"},
        {composer: "mc-llm-chat-start-text", submit: "mc-llm-chat-start-set"},
    ];

    function wireComposer(panel) {
        const holder = byId(panel.composer);
        if (!holder || holder.dataset.mcLlmWired === "1") return;
        const field = holder.tagName === "TEXTAREA" ? holder : holder.querySelector("textarea");
        if (!field) return;
        holder.dataset.mcLlmWired = "1";

        field.addEventListener("keydown", function (event) {
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                // Ctrl/Cmd+Enter submits from any composer, however tall it
                // is, as a click on its button -- so a Send whose picture is
                // still uploading waits for it (`onSendPress`). Plain Enter is
                // left to the host: Gradio submits a box declared one line
                // tall -- the Conversation's -- and breaks the line in the
                // taller ones, which is what a composer somebody is writing a
                // paragraph in should do.
                if (press(panel.submit)) {
                    event.preventDefault();
                    event.stopPropagation();
                }
            } else if (event.key === "Escape") {
                // An Escape that ends a composition (an IME's) is the
                // composition's, and gives up nothing.
                if (event.isComposing || event.keyCode === 229) return;
                const target = panel.stop || panel.cancel;
                if (target && press(target)) {
                    event.preventDefault();
                    event.stopPropagation();
                }
            }
        });
    }

    // -- follow a streaming reply ------------------------------------------ //

    function scroller(element) {
        // The scrolling element is whichever box the browser lets scroll and
        // that overflows. Asked for rather than assumed, because which one it
        // is depends on the theme.
        //
        // Overflowing is not enough. While a reply is pending, Gradio 4.40's
        // Chatbot puts a line for screen readers (`span.sr-only`, absolutely
        // placed) after the messages, and its containing block is the wrapper
        // *around* the scroller: for as long as it shows, the wrapper and the
        // transcript's own box -- `overflow: hidden` in style.css -- overflow
        // by the whole thread. A script can scroll a box the reader cannot,
        // and the first build of this function chose the transcript's own box
        // then: moved to its end, it carried the whole transcript up out of
        // its frame, and a second dock state on it painted Jump to latest
        // against the first (found on a real Gradio 4.40 page,
        // tests/live/llm_studio_dock_live.py).
        if (overflows(element) && scrollable(element)) return element;
        const children = element.querySelectorAll("div");
        for (let index = 0; index < children.length; index += 1) {
            const child = children[index];
            if (overflows(child) && scrollable(child)) return child;
        }
        return null;
    }

    function overflows(element) {
        return element.scrollHeight > element.clientHeight + 1;
    }

    // Whether the browser lets the reader scroll this box: `overflow-y` auto,
    // scroll or overlay. A page with no styles to ask -- the node harness's
    // stand-ins -- is taken at its overflow.
    function scrollable(element) {
        if (typeof window.getComputedStyle !== "function") return true;
        let overflow = "";
        try {
            const style = window.getComputedStyle(element);
            overflow = String((style && (style.overflowY || style.overflow)) || "");
        } catch (error) {
            return true;
        }
        return !overflow || /^(auto|scroll|overlay)$/.test(overflow);
    }

    function bottomGap(target) {
        return target.scrollHeight - target.scrollTop - target.clientHeight;
    }

    function clock() {
        const timing = typeof performance === "object" && performance;
        return timing && typeof timing.now === "function" ? timing.now() : Date.now();
    }

    // A key whose own work is scrolling back -- a keyboard's or a remote's
    // d-pad -- pressed on the transcript or with nothing focused, and not in a
    // box being typed in.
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

    // Whether the reader is docked, decided by what they do rather than read
    // after the fact.
    //
    // The first version of this asked "are we near the bottom?" from inside
    // the MutationObserver, which by definition runs after the new content is
    // in the DOM -- so a reply that added more than the slack made the answer
    // "no" for a reader who had been at the bottom a millisecond earlier.
    // Whether to follow is a question about where you *were*. So it is
    // answered from the scrolls the reader makes (`scrolled`), with their hand
    // holding the transcript still while they make them (`hold`), and the
    // observers do what that says. Moves this file makes itself are written
    // into `last` (`note`), so they are never read as the reader's.
    function watch(target) {
        if (target.mcLlmAnchor) return target.mcLlmAnchor;
        // A scroller seen for the first time is a thread that has just been
        // opened, and a thread opens at its newest message.
        const state = {pinned: true, offset: target.scrollTop, last: target.scrollTop,
                       height: target.scrollHeight, box: target.clientHeight,
                       touchY: null, heldUntil: 0, pressing: false, timer: false, target};
        target.mcLlmAnchor = state;
        wireHands();
        target.addEventListener("scroll", function () {
            scrolled(state, target);
        }, {passive: true});
        target.addEventListener("wheel", function (event) {
            // Ctrl or Cmd with the wheel zooms the page -- a touchpad's pinch
            // arrives as exactly that -- and scrolls nothing here.
            if (!event || event.ctrlKey || event.metaKey) return;
            let dy = Number(event.deltaY) || 0;
            if (event.deltaMode === 1) dy *= WHEEL_LINE_PX;
            else if (event.deltaMode === 2) dy *= target.clientHeight || 400;
            wheeled(state, target, dy);
        }, {passive: true});
        target.addEventListener("touchstart", function (event) {
            const touches = event && event.touches;
            // One finger is read for a push past the end; two are a pinch,
            // which zooms the page and scrolls nothing here.
            state.touchY = touches && touches.length === 1 ? touches[0].clientY : null;
            hold(state, target);
        }, {passive: true});
        target.addEventListener("touchmove", function (event) {
            hold(state, target);
            const touches = event && event.touches;
            if (!touches || touches.length !== 1 || typeof state.touchY !== "number") return;
            // A finger up the glass at the very end, where nothing can scroll
            // and no scroll event comes: the reader pushing past the latest.
            if (touches[0].clientY - state.touchY <= -LEAVE_TOUCH_PX) arrived(state, target);
        }, {passive: true});
        // A press: on a scroll bar, before it is dragged; on a message, before
        // its row opens.
        target.addEventListener("pointerdown", function (event) {
            handDown(state, target, event);
        }, {passive: true});
        target.addEventListener("keydown", function (event) {
            if (readsBack(event)) hold(state, target);
        });
        paintDock(state, target);
        return state;
    }

    // The reader's hand on the transcript, heard now: nothing moves the
    // transcript for HOLD_MS, and then it is put where it belongs (`letGo`).
    function hold(state, target) {
        state.heldUntil = clock() + HOLD_MS;
        letGoLater(state, target, HOLD_MS);
    }

    function held(state) {
        return !!state.pressing || clock() < state.heldUntil;
    }

    // The transcript a mouse or a pen is pressed on, until it is let go
    // anywhere on the page.
    let pressedOn = null;

    // A press on the transcript is the reader's hand for as long as it is
    // down, not HOLD_MS: on a scroll bar's thumb it can rest a while before it
    // drags, and the drag is the reader's. A finger is the touch listeners':
    // its scroll comes as a stream of moves, each heard again.
    function handDown(state, target, event) {
        hold(state, target);
        if (event && event.pointerType === "touch") return;
        state.pressing = true;
        pressedOn = state;
    }

    // Let go: what the press set going -- the scroll bar's last move, a smooth
    // scroll -- is still the hand's for HOLD_MS, and then the transcript is
    // put where it belongs.
    function handUp() {
        const state = pressedOn;
        pressedOn = null;
        if (!state || !state.pressing) return;
        state.pressing = false;
        hold(state, state.target);
    }

    // With nothing focused the browser scrolls the box last pressed, which can
    // be the transcript, and the key goes to the page rather than to it.
    function unfocused(node) {
        return !node || node === document || node === document.body
            || node === document.documentElement;
    }

    function wireHands() {
        if (window.mcLlmHandsWired || typeof window.addEventListener !== "function") return;
        window.mcLlmHandsWired = true;
        window.addEventListener("pointerup", handUp, true);
        window.addEventListener("pointercancel", handUp, true);
        // A release the page was not told of -- a scroll bar that kept the
        // mouse to itself, a button let go outside the window: the next move
        // with no button down says so.
        window.addEventListener("pointermove", function (event) {
            if (pressedOn && event && event.pointerType !== "touch" && event.buttons === 0) handUp();
        }, true);
        window.addEventListener("blur", handUp);
        window.addEventListener("keydown", function (event) {
            if (!event || !unfocused(event.target) || !readsBack(event)) return;
            const holder = byId("mc-llm-chat-transcript");
            const target = holder && scroller(holder);
            if (target && target.mcLlmAnchor) hold(target.mcLlmAnchor, target);
        }, true);
    }

    // One timer at a time, never two. A stand-in clock that runs a timer the
    // moment it is set is not the hand having let go: the next thing that
    // would move the transcript does the settling instead.
    function letGoLater(state, target, delay) {
        if (state.timer || typeof window.setTimeout !== "function") return;
        state.timer = true;
        let returned = false;
        window.setTimeout(function () {
            state.timer = false;
            if (returned) letGo(state, target);
        }, Math.max(1, Math.ceil(delay)));
        returned = true;
    }

    // The hand let go: the transcript is put where it belongs -- at its end if
    // the reader is docked, a reply having perhaps arrived meanwhile. A press
    // still down is let go of by its release (`handUp`).
    function letGo(state, target) {
        if (state.pressing) return;
        const left = state.heldUntil - clock();
        if (left > 0) {
            letGoLater(state, target, left);
            return;
        }
        follow(state, target);
    }

    // Where the transcript should be, now (`anchorTo`), and the move written
    // down as this file's own.
    function follow(state, target) {
        const wanted = anchorTo(state, {
            scrollTop: target.scrollTop,
            scrollHeight: target.scrollHeight,
            clientHeight: target.clientHeight,
        });
        if (wanted !== null && wanted !== target.scrollTop) {
            target.scrollTop = wanted;
        }
        note(state, target);
        paintJump(state, target);
    }

    // The scroll, and the box and content it was in, as last known: a scroll
    // event that reads the same is the echo of a move already counted.
    function note(state, target) {
        state.last = target.scrollTop;
        state.height = target.scrollHeight;
        state.box = target.clientHeight;
    }

    // A scroll. The reader's is one made while their hand is on the
    // transcript (`held`): upward and away from the end it undocks; downward
    // and reaching the end it docks. Any other scroll is the layout's -- the
    // composer fitting itself, a window resized or turned, the page zoomed, a
    // picture that grew, the browser keeping the scroll in range -- however
    // much or little else changed with it, and it undocks nothing: docked, the
    // transcript goes back to its end. Coming down to the end docks whoever
    // made it (a scroll bar in a browser that tells the page nothing of the
    // press, a search that went to the last word): there is nothing to lose
    // by following from the end.
    function scrolled(state, target) {
        const moved = target.scrollTop - state.last;
        const gap = bottomGap(target);
        if (!held(state)) {
            if (moved > 0 && gap <= FOLLOW_END_PX) state.pinned = true;
            follow(state, target);
            if (target.scrollTop > 0) state.offset = target.scrollTop;
            return;
        }
        note(state, target);
        state.offset = target.scrollTop;
        if (moved < 0 && gap > FOLLOW_END_PX) state.pinned = false;
        else if (moved > 0 && gap <= FOLLOW_END_PX) state.pinned = true;
        // A scroll the hand is making keeps it on the transcript.
        hold(state, target);
        paintJump(state, target);
    }

    // A wheel. Turned up, it is the reader's hand (`hold`), not yet a scroll:
    // the scroll it makes is what undocks, and it makes none in a transcript
    // that has nowhere to go. Turned down at the very end, where nothing can
    // scroll and no scroll event comes, it is the reader arriving.
    function wheeled(state, target, dy) {
        if (dy < 0) hold(state, target);
        else if (dy > 0) arrived(state, target);
        paintJump(state, target);
    }

    // Pushing past the end: docked, when the end is where the reader is.
    function arrived(state, target) {
        if (state.pinned || bottomGap(target) > FOLLOW_END_PX) return;
        state.pinned = true;
        paintJump(state, target);
    }

    // No scroll anchoring while docked. The browser's anchoring keeps what is
    // on screen still when content above it changes size -- a reflowed
    // message, a formula typeset, a window turned -- by moving the scroll,
    // and a move upward away from the end is what undocking reads. Docked,
    // the end is what is kept, by this file. Reading, the browser's is the
    // right help, and it is given back.
    function paintDock(state, target) {
        const style = target && target.style;
        if (!style) return;
        const wanted = state.pinned ? "none" : "";
        if ((style.overflowAnchor || "") !== wanted) style.overflowAnchor = wanted;
    }

    // Jump to latest: shown while the reader is away from the end, never at
    // it. Asked for: "if i am scrolled away from the most recent message, i
    // should see a option to scroll back and scroll locks to the bottom ... a
    // button that does not appear when i am at the bottom already". Pressed,
    // the transcript is docked again and goes to its end (`toLatest`).
    const JUMP_CLASS = "mc-llm-jump";

    function jumpWanted(state, position) {
        return !!state && !state.pinned && bottomGap(position) > FOLLOW_END_PX;
    }

    function paintJump(state, position) {
        if (state) paintDock(state, position);
        const button = state && state.jump;
        if (!button) return;
        const hidden = !jumpWanted(state, position);
        if (button.hidden !== hidden) button.hidden = hidden;
    }

    // Pressed, Jump to latest is the reader asking for the end: nothing their
    // hand was doing a moment ago holds it back.
    function toLatest(state, target) {
        state.pinned = true;
        state.heldUntil = 0;
        state.pressing = false;
        target.scrollTop = target.scrollHeight;
        note(state, target);
        state.offset = target.scrollTop;
        paintJump(state, target);
    }

    // The thread the transcript shows, read off its first message's marker,
    // whose key is the thread and a digest of the words (`_meta` in
    // mc_llm_chat_panel.py); null while it shows no message.
    function threadOf(holder) {
        const marker = holder && holder.querySelector ? holder.querySelector("." + META_CLASS) : null;
        const key = marker && marker.getAttribute ? marker.getAttribute("data-mc-key") : null;
        if (!key) return null;
        const cut = key.lastIndexOf(":");
        return cut > 0 ? key.slice(0, cut) : key;
    }

    // What the scroll position should be once new content has landed, or null
    // to leave it exactly where it is. Split out from the DOM so the decision
    // can be tested without a browser.
    function anchorTo(state, position) {
        if (state.pinned) {
            // Clamped by the browser to the real maximum, which is what we
            // want: "the end", not a number.
            return position.scrollHeight;
        }
        // Not pinned, and the position has collapsed to the top. That is not
        // something a reader did -- it is what happens when a re-render empties
        // the list for an instant, because scrollTop is clamped to a
        // scrollHeight that was briefly zero. Put them back where they were
        // reading rather than at the top of an hour-old conversation.
        if (position.scrollTop === 0 && state.offset > 0) {
            return state.offset;
        }
        return null;
    }

    function jumpButton(holder) {
        if (!holder || typeof holder.appendChild !== "function"
            || typeof document.createElement !== "function") return null;
        const children = holder.children || [];
        let button = null;
        for (let index = 0; index < children.length; index += 1) {
            const child = children[index];
            if (child.classList && child.classList.contains(JUMP_CLASS)) button = child;
        }
        if (button) return button;
        button = document.createElement("button");
        button.type = "button";
        button.className = JUMP_CLASS;
        button.textContent = "\u2193 Jump to latest";
        button.setAttribute("aria-label", "Jump to the latest message");
        button.hidden = true;
        button.addEventListener("click", function () {
            const target = scroller(holder);
            if (target) toLatest(watch(target), target);
            button.hidden = true;
        });
        holder.appendChild(button);
        return button;
    }

    // The boxes whose size says where the end is: the holder, the scroller,
    // and what the scroller holds -- a message that grows without a node
    // added (a picture arriving, a formula's font, a row shown by a class)
    // grows these and nothing the MutationObserver hears. Observed again only
    // when what is there changed.
    function observeContent(holder, target) {
        const sized = holder.mcLlmSized;
        if (!sized) return;
        const wanted = [holder, target];
        const children = target.children || [];
        for (let index = 0; index < children.length; index += 1) wanted.push(children[index]);
        const had = holder.mcLlmObserved || [];
        if (had.length === wanted.length && had.every(function (node, at) { return node === wanted[at]; })) {
            return;
        }
        had.forEach(function (node) {
            if (wanted.indexOf(node) < 0 && typeof sized.unobserve === "function") sized.unobserve(node);
        });
        wanted.forEach(function (node) {
            if (had.indexOf(node) < 0) sized.observe(node);
        });
        holder.mcLlmObserved = wanted;
    }

    // -- a reply's thinking, as the reader leaves it ------------------------ //
    //
    // A reply that thinks has its thinking in a box above its answer
    // (`_folded_thinking` in mc_llm_chat_panel.py), drawn shut by the server
    // every time -- and drawn again with every piece of a reply being written,
    // and with the whole transcript after it. So a box the reader opened was
    // shut again at the next piece, and the thinking could not be watched
    // (2026-12-08: "it should stay open when I open it. The box closes while
    // an active reply is being written"; found on a real Gradio 4.40 page, and
    // in a Gecko build, which does give a press inside Gradio's message button
    // to the box). Here each box's open or shut is kept for the reply it
    // belongs to -- the thread and which of its replies it is -- and given to
    // every new copy of the box before the browser draws it (`keepFolds`, from
    // the transcript's MutationObserver, which runs before the paint), with
    // where the reader had scrolled its words to. A press on the box's header
    // is the box's: it opens or shuts it, keeps the header where it was under
    // the finger, and opens no row of actions (`pressFold`).
    //
    // A reply's box starts the way the reader last left one, in this browser
    // (`FOLD_OPEN`): shut until one is opened, and then open -- so the
    // thinking of every reply after it can be watched as it comes -- until
    // one is shut again. A reply already written when the page drew it starts
    // shut.
    //
    // Which reply a box is: the thread and the box's reply's place among the
    // replies, which a reply being written keeps from its first piece to its
    // last and to the transcript drawn after it -- its words, and so the
    // marker's key, change with every piece. A box that comes back at that
    // place with other words at its start (a message deleted above it) is
    // another reply's, and one that comes back still being written after it
    // had been written (Regenerate, Continue) is a new reply.
    const FOLD_OPEN = "mc-llm:thinking-open";
    const FOLD_HEAD_CHARS = 80;
    const folds = new Map();

    function foldWanted() {
        try {
            return window.localStorage && window.localStorage.getItem(FOLD_OPEN) === "open";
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
        const box = fold.querySelector ? fold.querySelector("." + THINKING_CLASS + "-text") : null;
        return String((box && box.textContent) || "");
    }

    function foldLive(fold) {
        return !!fold.getAttribute && fold.getAttribute("data-mc-thinking") === "live";
    }

    // Every box on screen, with its reply's place among the replies.
    function foldsIn(holder) {
        const shown = holder && holder.querySelectorAll
            ? holder.querySelectorAll("details." + THINKING_CLASS) : [];
        if (!shown || !shown.length) return [];
        const order = new Map();
        replyBubbles(holder).forEach(function (bubble, index) { order.set(bubble, index); });
        const found = [];
        for (let at = 0; at < shown.length; at += 1) {
            let node = shown[at];
            while (node && node !== holder && !order.has(node)) node = node.parentNode;
            if (node && order.has(node)) found.push({fold: shown[at], place: order.get(node)});
        }
        return found;
    }

    // What is kept for the reply a box belongs to, made the first time it is
    // seen: open as the reader last left a box for a reply being written,
    // shut for one already written; its words followed while it is written.
    function foldFor(key, fold) {
        const live = foldLive(fold);
        const head = foldText(fold).slice(0, FOLD_HEAD_CHARS);
        let kept = folds.get(key);
        if (kept && ((live && !kept.live) || !(kept.head.indexOf(head) === 0
                                                || head.indexOf(kept.head) === 0))) {
            kept = null;
        }
        if (!kept) {
            kept = {open: live && foldWanted(), head, live, follow: live, scroll: 0};
            folds.set(key, kept);
        }
        if (head.length > kept.head.length) kept.head = head;
        kept.live = live;
        return kept;
    }

    // Every box as the reader left it, before the browser draws it.
    function keepFolds(holder) {
        const thread = threadOf(holder) || "";
        foldsIn(holder).forEach(function (found) {
            const fold = found.fold;
            const key = thread + "#" + found.place;
            const kept = foldFor(key, fold);
            fold.mcLlmFold = key;
            if (!!fold.open !== kept.open) fold.open = kept.open;
            if (kept.open) placeFoldWords(fold, kept);
        });
    }

    // The words where the reader had them: following the newest while a
    // reply is written and they had not scrolled up, else where they left
    // them.
    function placeFoldWords(fold, kept) {
        const box = fold.querySelector ? fold.querySelector("." + THINKING_CLASS + "-text") : null;
        if (!box) return;
        const wanted = kept.follow ? box.scrollHeight : kept.scroll;
        if (box.scrollTop !== wanted) box.scrollTop = wanted;
    }

    // The header of a box a press landed on, or null.
    function foldHeadAt(holder, target) {
        const head = target && typeof target.closest === "function" ? target.closest("summary") : null;
        const fold = head && head.parentNode;
        if (!fold || fold.tagName !== "DETAILS" || !fold.classList
            || !fold.classList.contains(THINKING_CLASS)) return null;
        return holder.contains && holder.contains(fold) ? head : null;
    }

    // A press on a box's header: the box opened or shut by this file rather
    // than the browser, so the header stays under the finger, and the press
    // goes no further -- it is no tap on the message (`wireTaps`) and no
    // select of Gradio's.
    function pressFold(holder, event) {
        const head = foldHeadAt(holder, event && event.target);
        if (!head) return;
        event.preventDefault();
        event.stopPropagation();
        const fold = head.parentNode;
        const open = !fold.open;
        const kept = folds.get(fold.mcLlmFold) || null;
        if (kept) {
            kept.open = open;
            // A written reply's thinking opened is read from its beginning.
            if (open && !kept.live && kept.follow) {
                kept.follow = false;
                kept.scroll = 0;
            }
        }
        keepFoldWanted(open);
        turnFold(holder, fold, head, open, kept);
    }

    // Open or shut, and the transcript where the reader would have it: a
    // reply being written that the transcript follows is followed still, so
    // the newest of its thinking stays in view; any other keeps the header
    // where it was, and the transcript follows the end only if it can still
    // see it.
    function turnFold(holder, fold, head, open, kept) {
        const target = scroller(holder);
        const state = target ? watch(target) : null;
        const before = head.getBoundingClientRect().top;
        fold.open = open;
        if (open && kept) placeFoldWords(fold, kept);
        if (!target || !state) return;
        if (kept && kept.live && state.pinned) {
            follow(state, target);
            return;
        }
        const moved = head.getBoundingClientRect().top - before;
        if (moved) target.scrollTop += moved;
        state.pinned = bottomGap(target) <= FOLLOW_END_PX;
        note(state, target);
        state.offset = target.scrollTop;
        paintJump(state, target);
    }

    // The reader scrolling a box's words: followed again once at their end.
    function scrolledFold(event) {
        const box = event && event.target;
        if (!box || !box.classList || !box.classList.contains(THINKING_CLASS + "-text")) return;
        const fold = box.parentNode;
        const kept = fold && fold.open ? folds.get(fold.mcLlmFold) : null;
        if (!kept) return;
        kept.scroll = box.scrollTop;
        kept.follow = box.scrollHeight - box.scrollTop - box.clientHeight <= FOLLOW_END_PX;
    }

    function wireFolds(holder) {
        if (!holder || holder.dataset.mcLlmFolds === "1") return;
        holder.dataset.mcLlmFolds = "1";
        // In the capture phase, ahead of the tap that opens a message's row
        // and of Gradio's own select on the message's button.
        holder.addEventListener("click", function (event) { pressFold(holder, event); }, true);
        holder.addEventListener("click", function (event) { pressSaw(holder, event); }, true);
        holder.addEventListener("keydown", function (event) { keySaw(holder, event); }, true);
        holder.addEventListener("scroll", scrolledFold, true);
        keepFolds(holder);
    }

    // -- what the character saw in a video ------------------------------------ //

    // Under a reply that watched a video, Python draws what the character wrote
    // down about it (mc_llm_chat_panel._folded_saw), folded shut, with Edit and
    // Delete (asked on 2026-12-09: "some way to manage that description and
    // delete it"). A press inside the box is the box's: no tap on the message
    // and no select of Gradio's. Edit opens the description on the pop-over and
    // Delete takes two presses (mc_media.js); the box shows the change at once,
    // and the transcript drawn next draws it from the library.
    const SAW_CLASS = "mc-llm-saw";
    const SAW_CONFIRM_MS = 4000;

    function pressSaw(holder, event) {
        const target = event && event.target;
        if (!target || typeof target.closest !== "function") return;
        const fold = target.closest("details." + SAW_CLASS);
        if (!fold || !holder.contains || !holder.contains(fold)) return;
        event.preventDefault();
        event.stopPropagation();
        const action = target.closest("[data-mc-saw-action]");
        if (!action) {
            if (target.closest("summary")) fold.open = !fold.open;
            return;
        }
        const media = window.mcMedia;
        const id = fold.getAttribute("data-mc-saw") || "";
        if (!media || !id) {
            sayHeld("The video descriptions did not load. Reload the page.");
            return;
        }
        const kind = action.getAttribute("data-mc-saw-action");
        if (kind === "edit") {
            media.editDescription(id, {
                after: function (entry) {
                    const box = fold.querySelector("." + SAW_CLASS + "-text");
                    if (box && entry && typeof entry.text === "string") box.textContent = entry.text;
                    const span = fold.querySelector("." + SAW_CLASS + "-span");
                    if (span && entry) span.textContent = [entry.span, "edited"].filter(Boolean).join(" · ");
                },
                failed: sayHeld,
            });
            return;
        }
        if (kind !== "delete") return;
        if (action.dataset.mcArmed !== "1") {
            action.dataset.mcArmed = "1";
            action.textContent = "Delete? Press again";
            window.setTimeout(function () {
                if (action.dataset.mcArmed !== "1") return;
                delete action.dataset.mcArmed;
                action.textContent = "Delete";
            }, SAW_CONFIRM_MS);
            return;
        }
        delete action.dataset.mcArmed;
        action.textContent = "Delete";
        media.deleteDescription(id, {
            after: function () {
                if (fold.parentNode) fold.parentNode.removeChild(fold);
            },
            failed: sayHeld,
        });
    }

    function keySaw(holder, event) {
        if (event.key !== "Enter" && event.key !== " ") return;
        const target = event.target;
        if (!target || !target.getAttribute || !target.getAttribute("data-mc-saw-action")) return;
        if (!holder.contains || !holder.contains(target)) return;
        event.preventDefault();
        event.stopPropagation();
        target.click();
    }

    // More's Video descriptions: the library on the pop-over (mc_media.js),
    // opened on the character the Conversation is with.
    let libraryWired = false;

    function wireLibrary() {
        if (libraryWired) return;
        libraryWired = true;
        document.addEventListener("click", function (event) {
            const target = event.target;
            const row = target && typeof target.closest === "function"
                ? target.closest("[data-mc-library]") : null;
            if (!row) return;
            event.preventDefault();
            const media = window.mcMedia;
            if (!media || typeof media.library !== "function") {
                sayHeld("The video descriptions did not load. Reload the page.");
                return;
            }
            const whose = {character: row.getAttribute("data-mc-library-character") || ""};
            if (row.getAttribute("data-mc-library") === "picture-notes"
                    && typeof media.notesLibrary === "function") {
                media.notesLibrary(whose);
                return;
            }
            media.library(whose);
        });
    }

    // -- @media: not here ------------------------------------------------------- //

    // LLM Studio's own send box has no @ list: @ names are Conversation+'s alone, and its
    // room draws its own (2026-12-15: "I actually don't want any of these tools to be
    // available to the normal conversation mode. That @ symbol to open up a tool is
    // intended to only be used in the conversation+ mode").

    function wireTranscript() {
        const holder = byId("mc-llm-chat-transcript");
        if (holder) wireFolds(holder);
        if (!holder || holder.dataset.mcLlmFollow === "1") return;
        if (typeof MutationObserver !== "function") return;
        holder.dataset.mcLlmFollow = "1";

        // Where the transcript should be, now: on new content, on a box or a
        // message that changed size -- the tab shown again after a reply
        // landed while it was hidden, when nothing could scroll a box with no
        // height; the window resized, turned or zoomed; a picture or a formula
        // that grew -- and on a thread opened.
        const anchor = function () {
            // The thinking's boxes first: open or shut, they are part of the
            // height the end is measured from.
            keepFolds(holder);
            const target = scroller(holder);
            if (!target) return;
            const state = watch(target);
            state.jump = jumpButton(holder);
            observeContent(holder, target);
            // A thread opens at its newest message, whatever the reader did
            // in the one before: Gradio keeps the same scroller for every
            // thread, so a reader who had scrolled up stayed undocked in the
            // next. Read off the first message's marker.
            const thread = threadOf(holder);
            if (thread && thread !== holder.mcLlmThread) {
                if (holder.mcLlmThread !== undefined) {
                    state.pinned = true;
                    state.heldUntil = 0;
                    state.pressing = false;
                }
                holder.mcLlmThread = thread;
            }
            if (held(state)) {
                // The reader's hand is on the transcript: nothing is followed
                // out from under it until it lets go (`letGo`). A re-render
                // that collapsed it to the top is still put back, before its
                // scroll event can read as the reader's.
                if (target.scrollTop === 0 && state.last > 0) {
                    target.scrollTop = state.pinned ? state.last : state.offset;
                }
                letGoLater(state, target, HOLD_MS);
                paintJump(state, target);
                return;
            }
            // Ours, not the reader's: the scroll event this fires changes
            // nothing.
            follow(state, target);
        };
        // The jump button's own show and hide are attribute changes, which
        // this does not hear.
        const observer = new MutationObserver(anchor);
        observer.observe(holder, {childList: true, subtree: true, characterData: true});
        if (typeof ResizeObserver === "function") {
            holder.mcLlmSized = new ResizeObserver(anchor);
            holder.mcLlmSized.observe(holder);
            holder.mcLlmObserved = [holder];
        }

        // Start watching now rather than at the first mutation, so the reader's
        // position is already being recorded when the first reply arrives.
        const target = scroller(holder);
        if (target) {
            const state = watch(target);
            state.jump = jumpButton(holder);
            observeContent(holder, target);
            holder.mcLlmThread = threadOf(holder);
            paintJump(state, target);
        }
    }

    // -- a row of actions in every bubble ----------------------------------- //

    // The shapes a bubble is known to come in, most specific first. Tried in
    // turn; the first that matches anything wins, and if none does the rows
    // are not drawn. See the note at the top of this file: this is the one
    // place that reads the host's DOM.
    const REPLY_SELECTORS = [
        '[data-testid="bot"]',
        ".message-row.bot-row",
        ".bot-row",
        ".message.bot",
    ];
    const PROMPT_SELECTORS = [
        '[data-testid="user"]',
        ".message-row.user-row",
        ".user-row",
        ".message.user",
    ];

    // What the browser presses and writes. The box is one, the buttons one
    // per action, named by Python (mc_llm_chat_panel.NOMINATED_ACTIONS) and
    // compared across the two files by a test.
    const ACTION_AT = "mc-llm-chat-action-at";
    const ACTION_PREFIX = "mc-llm-chat-";
    const ACTION_SUFFIX = "-now";

    // What Python puts in every bubble for this row to read: the role, the
    // versions and the one showing, and the key the Voice Box files a render
    // under. A bubble without it is drawn from what can be seen -- its role,
    // from which list it was found in.
    const META_CLASS = "mc-llm-meta";

    // A reply's thinking, folded above its answer (mc_llm_chat_panel's
    // `_folded_thinking`): the model's working, never part of what Copy and
    // Send to Voice Box take from the message.
    const THINKING_CLASS = "mc-llm-thinking";

    const ROW_CLASS = "mc-llm-message-actions";
    const BUTTON_CLASS = "mc-llm-message-action";
    const REVEALED_CLASS = "mc-llm-revealed";

    // A waveform, because that is what the Voice Box makes and "that's vibey".
    // Drawn rather than typed: there is no glyph for it, and a picture inside a
    // button is one Lobe's icon swap never touches, since it has no text.
    const WAVEFORM = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" '
        + 'focusable="false"><g fill="currentColor"><rect x="2" y="9" width="2.5" height="6" '
        + 'rx="1"/><rect x="6.5" y="5" width="2.5" height="14" rx="1"/><rect x="11" y="2" '
        + 'width="2.5" height="20" rx="1"/><rect x="15.5" y="6" width="2.5" height="12" '
        + 'rx="1"/><rect x="20" y="10" width="2.5" height="4" rx="1"/></g></svg>';

    // The row, in the order it is drawn: the version pager where there are
    // versions to page; the actions that change the thread; the three that
    // take the words elsewhere; and last, behind a gap of their own, the two
    // that lose something. `role` limits a button to one kind of bubble;
    // `local` marks the ones this file answers itself. Every glyph is a
    // symbol and not an emoji, and none is the cross Lobe's icon swap
    // replaces (CLAUDE.md, "The host's theme rewrites the page"); U+FE0E
    // keeps the play triangle text rather than a coloured emoji.
    const ACTIONS = [
        {action: "edit", glyph: "✎", label: "Edit"},
        // "\u21bb", spelt as the Forge Assistant spells it: one glyph for one
        // action in both views of the conversation, and a test compares them.
        {action: "regenerate", glyph: "\u21bb", label: "Regenerate", role: "assistant"},
        {action: "resend", glyph: "↪", label: "Send again from here", role: "user"},
        {action: "continue", glyph: "⇢", label: "Continue", role: "assistant"},
        {action: "branch", glyph: "⎇", label: "Branch from here"},
        {action: "copy", glyph: "⧉", label: "Copy message", local: true},
        {action: "vibe", svg: WAVEFORM, label: "Send to Voice Box", local: true},
        {action: "play", glyph: "▶︎", label: "Play Voice Box", local: true},
        {action: "delete", glyph: "✕", label: "Delete message", destructive: true},
        {action: "delete_from", glyph: "⤓", label: "Delete from here", destructive: true},
    ];
    const PAGER = [
        {action: "back", glyph: "‹", label: "Show the previous version"},
        {action: "forward", glyph: "›", label: "Show the next version"},
        {action: "drop", glyph: "⊗", label: "Delete this version"},
    ];

    // How long a note in the row stays, and a copied tick on its button.
    const NOTE_MS = 4000;
    const COPIED_MS = 1200;
    // The Voice Box's poll runs at a second while a job of its is live, so
    // asking it more often than that reads the same answer twice.
    const WATCH_MS = 1000;
    // A job the Voice Box no longer lists (it keeps the last fifty) is given
    // this many looks before the message is told its render is lost.
    const WATCH_PATIENCE = 20;

    function bubblesIn(holder, selectors) {
        for (let index = 0; index < selectors.length; index += 1) {
            const found = holder.querySelectorAll(selectors[index]);
            if (found && found.length) {
                const bubbles = [];
                for (let at = 0; at < found.length; at += 1) {
                    const bubble = bubbleOf(found[at]);
                    if (bubbles.indexOf(bubble) < 0) bubbles.push(bubble);
                }
                return bubbles;
            }
        }
        return [];
    }

    // Gradio 4.40 draws a message as `div.message > button[data-testid]`: the
    // button is its select target and holds the words, the div is the bubble
    // the theme paints. The row belongs beside the button, inside the bubble,
    // not inside the button -- a button inside a button is a tap that presses
    // both -- so a matched button stands for its wrapper. Anything else (a
    // theme's own shape, the stand-ins the tests use) is the bubble itself.
    function bubbleOf(node) {
        if (node && node.tagName === "BUTTON" && node.parentNode
            && node.parentNode.classList && node.parentNode.classList.contains("message")) {
            return node.parentNode;
        }
        return node;
    }

    // The host's own select button inside a bubble, when the bubble has one:
    // a tap on it is a tap on the message, and Enter or Space on it already
    // becomes a click, which is why the bubble gets no tabindex of its own.
    function messageButtonOf(bubble) {
        if (!bubble) return null;
        if (bubble.tagName === "BUTTON") return bubble;
        if (typeof bubble.querySelector !== "function") return null;
        return bubble.querySelector("button[data-testid]");
    }

    function replyBubbles(holder) {
        return bubblesIn(holder, REPLY_SELECTORS);
    }

    function promptBubbles(holder) {
        return bubblesIn(holder, PROMPT_SELECTORS);
    }

    // Which message this is, counted down the transcript among its role,
    // asked at the moment of the tap rather than remembered from when the row
    // was drawn. A thread that has had a message deleted out of the middle of
    // it has renumbered every bubble below, and an ordinal captured in a
    // closure would name the wrong one -- which for a delete means deleting a
    // message the reader did not point at.
    function ordinalOf(holder, bubble, role) {
        const current = role === "user" ? promptBubbles(holder) : replyBubbles(holder);
        for (let index = 0; index < current.length; index += 1) {
            if (current[index] === bubble) return index;
        }
        return -1;
    }

    // What Python wrote into the bubble, or what can be seen of it.
    function metaOf(bubble, role) {
        const found = bubble.querySelector ? bubble.querySelector("." + META_CLASS) : null;
        const read = function (name, fallback) {
            const value = found && found.getAttribute ? found.getAttribute(name) : null;
            return value === null || value === undefined || value === "" ? fallback : value;
        };
        const versions = Math.max(1, parseInt(read("data-mc-versions", "1"), 10) || 1);
        const active = Math.max(0, Math.min(parseInt(read("data-mc-active", "0"), 10) || 0,
                                            versions - 1));
        return {role: read("data-mc-role", role), versions: versions, active: active,
                key: read("data-mc-key", "")};
    }

    // Hand a nomination to Python and let go. Nothing is decided here: which
    // message that is, whether the action applies to it, and whether doing it
    // branches the thread are all answered on the other side of the button.
    function nominate(holder, bubble, role, action) {
        if (RAM_DISK_ACTIONS.indexOf(action) >= 0 && ramDiskHolds()) return true;
        const ordinal = ordinalOf(holder, bubble, role);
        if (ordinal < 0) return false;
        const box = byId(ACTION_AT);
        if (!box) return false;
        const field = box.tagName === "TEXTAREA" || box.tagName === "INPUT"
            ? box : box.querySelector("textarea, input");
        if (!field) return false;
        field.value = role + ":" + ordinal;
        // Gradio learns a value from the event, not from the property: a box
        // written to without this is a box the server still reads as empty.
        field.dispatchEvent(new Event("input", {bubbles: true}));
        // Next tick, so the value is in the host's store before the press that
        // sends it.
        window.setTimeout(function () {
            press(ACTION_PREFIX + action.replace(/_/g, "-") + ACTION_SUFFIX);
        }, 0);
        return true;
    }

    function actionButton(spec) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = BUTTON_CLASS + (spec.destructive ? " mc-llm-message-action-destructive" : "");
        if (spec.svg) button.innerHTML = spec.svg;
        else button.textContent = spec.glyph;
        button.title = spec.label;
        button.setAttribute("aria-label", spec.label);
        button.setAttribute("data-action", spec.action);
        return button;
    }

    // The words of a message, for the clipboard and the Voice Box: the
    // bubble's text without the row, the marker and anything else this file
    // put in it. A copy is taken so nothing on screen moves.
    //
    // A formula is its TeX again, between the dollars it is usually written
    // with ($…$, $$…$$ displayed), the way KaTeX's own copy-tex gives it: the
    // typeset formula is a hidden MathML copy beside the drawing, and the text
    // of the two together was "→\rightarrow→" where the message said one arrow.
    function messageText(bubble) {
        const copy = typeof bubble.cloneNode === "function" ? bubble.cloneNode(true) : null;
        if (copy && copy.querySelectorAll) {
            const strays = copy.querySelectorAll("." + ROW_CLASS + ", ." + META_CLASS
                                                  + ", ." + THINKING_CLASS + ", .mc-llm-saw");
            for (let index = 0; index < strays.length; index += 1) {
                const stray = strays[index];
                if (stray.parentNode && stray.parentNode.removeChild) {
                    stray.parentNode.removeChild(stray);
                }
            }
            texBack(copy);
            const text = typeof copy.innerText === "string" ? copy.innerText : copy.textContent;
            return String(text || "").trim();
        }
        return String(bubble.dataset && bubble.dataset.mcLlmText || bubble.textContent || "").trim();
    }

    function texBack(root) {
        const maths = root.querySelectorAll(".katex");
        for (let index = 0; index < maths.length; index += 1) {
            const math = maths[index];
            const note = math.querySelector('annotation[encoding="application/x-tex"]');
            if (!note) continue;
            const holder = math.parentNode;
            const display = !!(holder && holder.classList && holder.classList.contains("katex-display"));
            const tex = String(note.textContent || "");
            (display ? holder : math).textContent = display ? "$$" + tex + "$$" : "$" + tex + "$";
        }
    }

    // -- the row itself ------------------------------------------------------ //

    // Which message's row is open, by key; re-applied after every redraw, so a
    // reply arriving token by token does not close the row somebody opened.
    let revealed = "";

    function keyOf(bubble, role, holder) {
        const meta = metaOf(bubble, role);
        if (meta.key) return meta.key;
        return role + ":" + ordinalOf(holder, bubble, role);
    }

    function rowFor(holder, bubble, role) {
        const meta = metaOf(bubble, role);
        const key = keyOf(bubble, role, holder);
        const bar = document.createElement("div");
        bar.className = ROW_CLASS;
        bar.hidden = true;
        bar.setAttribute("data-key", key);
        if (meta.role === "assistant" && meta.versions > 1) {
            const cluster = document.createElement("span");
            cluster.className = "mc-llm-message-actions-versions";
            const back = actionButton(PAGER[0]);
            back.disabled = meta.active <= 0;
            const pager = document.createElement("span");
            pager.className = "mc-llm-message-actions-pager";
            pager.textContent = (meta.active + 1) + "/" + meta.versions;
            const forward = actionButton(PAGER[1]);
            forward.disabled = meta.active >= meta.versions - 1;
            const drop = actionButton(PAGER[2]);
            [back, forward, drop].forEach(function (button) {
                button.addEventListener("click", function (event) {
                    event.preventDefault();
                    event.stopPropagation();
                    nominate(holder, bubble, meta.role, button.getAttribute("data-action"));
                });
            });
            cluster.appendChild(back);
            cluster.appendChild(pager);
            cluster.appendChild(forward);
            cluster.appendChild(drop);
            bar.appendChild(cluster);
        }
        ACTIONS.forEach(function (spec) {
            if (spec.role && spec.role !== meta.role) return;
            const button = actionButton(spec);
            button.addEventListener("click", function (event) {
                // Stopped here, and deliberately: the bubble under this row
                // is what a tap toggles the row with, and a click that reached
                // it would put the row away under the finger.
                event.preventDefault();
                event.stopPropagation();
                if (spec.local) {
                    local(spec.action, holder, bubble, bar, key, button);
                    return;
                }
                // Pressed is chosen: the row goes away, and the transcript
                // that comes back is drawn afresh.
                reveal(holder, "");
                nominate(holder, bubble, meta.role, spec.action);
            });
            bar.appendChild(button);
        });
        const note = document.createElement("span");
        note.className = "mc-llm-message-actions-note";
        note.hidden = true;
        bar.appendChild(note);
        return bar;
    }

    function rowOf(bubble) {
        if (!bubble.querySelector) return null;
        const rows = bubble.querySelectorAll("." + ROW_CLASS);
        for (let index = 0; index < rows.length; index += 1) {
            if (rows[index].parentNode === bubble) return rows[index];
        }
        return null;
    }

    function noteIn(bar, text) {
        const note = bar.querySelector ? bar.querySelector(".mc-llm-message-actions-note") : null;
        if (!note) return;
        note.textContent = text || "";
        note.hidden = !text;
        if (note.mcLlmTimer) window.clearTimeout(note.mcLlmTimer);
        if (text) {
            note.mcLlmTimer = window.setTimeout(function () {
                note.textContent = "";
                note.hidden = true;
            }, NOTE_MS);
        }
    }

    // One bubble: its row drawn once, and drawn again when the marker changed
    // under it -- a version paged, a reply still arriving -- because the row
    // reads the marker when it is built. Idempotent, because this runs after
    // every update the host makes.
    function wireBubble(holder, bubble, role) {
        // A node without an element's methods -- a stand-in, or something a
        // theme put where a bubble goes -- gets no row and costs nothing else.
        if (!bubble.dataset || typeof bubble.setAttribute !== "function"
            || typeof bubble.appendChild !== "function"
            || typeof bubble.querySelectorAll !== "function") return;
        const key = keyOf(bubble, role, holder);
        const meta = metaOf(bubble, role);
        const stamp = key + "|" + meta.versions + "|" + meta.active;
        let bar = rowOf(bubble);
        if (bar && bubble.dataset.mcLlmActions === stamp) {
            applyVibe(bubble, bar, key);
            return;
        }
        if (bar && bar.parentNode && bar.parentNode.removeChild) bar.parentNode.removeChild(bar);
        bubble.dataset.mcLlmActions = stamp;
        bubble.setAttribute("data-mc-role", meta.role);
        // Focusable from the keyboard -- unless the host's own message button
        // is there to be focused, in which case a second tab stop on the same
        // message would be one too many.
        if (!bubble.getAttribute("tabindex") && !messageButtonOf(bubble)) {
            bubble.setAttribute("tabindex", "0");
        }
        bar = rowFor(holder, bubble, role);
        bubble.appendChild(bar);
        applyVibe(bubble, bar, key);
    }

    function wireBubbles() {
        const holder = byId("mc-llm-chat-transcript");
        if (!holder) return;
        const replies = replyBubbles(holder);
        for (let index = 0; index < replies.length; index += 1) {
            wireBubble(holder, replies[index], "assistant");
        }
        const prompts = promptBubbles(holder);
        for (let index = 0; index < prompts.length; index += 1) {
            wireBubble(holder, prompts[index], "user");
        }
        wireTaps(holder);
        reveal(holder, revealed);
        if (replies.length || prompts.length) recoverVibe(holder);
    }

    // -- tap to reveal ------------------------------------------------------- //

    function bubbleAt(holder, target) {
        if (!target || typeof target.closest !== "function") return null;
        // A selection inside the bubble is reading, not a tap.
        const selection = typeof window.getSelection === "function" ? window.getSelection() : null;
        if (selection && !selection.isCollapsed) return null;
        const selectors = REPLY_SELECTORS.concat(PROMPT_SELECTORS);
        let bubble = null;
        for (let index = 0; index < selectors.length && !bubble; index += 1) {
            const found = bubbleOf(target.closest(selectors[index]));
            if (found && holder.contains && holder.contains(found) && found.dataset
                && found.dataset.mcLlmActions) {
                bubble = found;
            }
        }
        if (!bubble) return null;
        // A press on a control inside the bubble is that control's -- a link
        // in the words, a button of the row -- except the host's own message
        // button, which *is* the message: Gradio 4.40 wraps every message's
        // words in one, so a tap anywhere on the words lands inside it.
        // A thinking box's header is the box's (`pressFold`).
        const control = target.closest("button, a, input, textarea, select, summary, ." + ROW_CLASS);
        if (control && control !== bubble && control !== messageButtonOf(bubble)) return null;
        return bubble;
    }

    function roleOf(bubble) {
        return bubble.getAttribute && bubble.getAttribute("data-mc-role") === "user"
            ? "user" : "assistant";
    }

    // Show one message's row and nobody else's. Kept as a key rather than a
    // node and applied again after every redraw: a reply arriving token by
    // token redraws the transcript once a frame, and a row that closed
    // whenever a word arrived could not be used while a reply was arriving.
    function reveal(holder, key) {
        revealed = key || "";
        const all = Array.prototype.slice.call(replyBubbles(holder))
            .concat(Array.prototype.slice.call(promptBubbles(holder)));
        let found = null;
        all.forEach(function (bubble) {
            const bar = rowOf(bubble);
            if (!bar) return;
            const open = !!revealed && bar.getAttribute("data-key") === revealed;
            if (open) found = bubble;
            if (bar.hidden === open) bar.hidden = !open;
            if (bubble.classList) bubble.classList.toggle(REVEALED_CLASS, open);
            if (bubble.getAttribute("aria-expanded") !== String(open)) {
                bubble.setAttribute("aria-expanded", String(open));
            }
        });
        if (!found) revealed = "";
    }

    function toggle(holder, bubble) {
        const key = keyOf(bubble, roleOf(bubble), holder);
        reveal(holder, revealed === key ? "" : key);
    }

    function wireTaps(holder) {
        if (holder.dataset.mcLlmTaps === "1") return;
        holder.dataset.mcLlmTaps = "1";
        // Delegated, because bubbles are rebuilt whenever the thread moves.
        holder.addEventListener("click", function (event) {
            const bubble = bubbleAt(holder, event.target);
            if (bubble) toggle(holder, bubble);
        });
        // Enter or Space on a focused message does what a tap does. A message
        // that is a button already turns those keys into a click, which the
        // handler above takes; toggling here as well would open and close it.
        holder.addEventListener("keydown", function (event) {
            if (!event || (event.key !== "Enter" && event.key !== " ")) return;
            const bubble = event.target;
            if (!bubble || !bubble.dataset || !bubble.dataset.mcLlmActions) return;
            if (bubble.tagName === "BUTTON") return;
            event.preventDefault();
            toggle(holder, bubble);
        });
        // A press anywhere but on the open message puts its row away, in the
        // capture phase so it runs before the press lands: a tap on another
        // message closes this one here and opens that one above.
        if (!window.mcLlmDismissWired) {
            window.mcLlmDismissWired = true;
            window.addEventListener("pointerdown", function (event) {
                if (!revealed) return;
                const open = openBubble(holder);
                const target = event && event.target;
                if (open && target && typeof open.contains === "function" && open.contains(target)) {
                    return;
                }
                reveal(holder, "");
            }, true);
            // Escape puts the open row away from anywhere on the page, the
            // way it closes everything else of this tab's.
            window.addEventListener("keydown", function (event) {
                if (!revealed || !event || event.key !== "Escape") return;
                reveal(holder, "");
            }, true);
        }
    }

    function openBubble(holder) {
        const all = Array.prototype.slice.call(replyBubbles(holder))
            .concat(Array.prototype.slice.call(promptBubbles(holder)));
        for (let index = 0; index < all.length; index += 1) {
            const bar = rowOf(all[index]);
            if (bar && bar.getAttribute("data-key") === revealed) return all[index];
        }
        return null;
    }

    // -- Copy, Send to Voice Box, Play --------------------------------------- //

    function local(action, holder, bubble, bar, key, button) {
        if (action === "copy") copyMessage(bubble, bar, button);
        else if (action === "vibe") sendToVibe(holder, bubble, bar, key);
        else if (action === "play") playVibe(holder, bubble, bar, key, button);
    }

    function copyMessage(bubble, bar, button) {
        const text = messageText(bubble);
        const done = function () {
            const was = button.textContent;
            button.textContent = "✓";
            window.setTimeout(function () { button.textContent = was; }, COPIED_MS);
        };
        const clipboard = typeof navigator !== "undefined" && navigator.clipboard;
        if (clipboard && typeof clipboard.writeText === "function") {
            clipboard.writeText(text).then(done, function () {
                if (copyByCommand(text)) done();
                else noteIn(bar, "The browser would not copy. Select the text and copy it.");
            });
            return;
        }
        if (copyByCommand(text)) done();
        else noteIn(bar, "The browser would not copy. Select the text and copy it.");
    }

    // The old way, for a page that is not a secure context: a box off screen,
    // selected and copied with the command the browser still honours.
    function copyByCommand(text) {
        try {
            const box = document.createElement("textarea");
            box.value = text;
            box.setAttribute("readonly", "");
            box.style.position = "fixed";
            box.style.left = "-9999px";
            document.body.appendChild(box);
            box.select();
            const copied = typeof document.execCommand === "function" && document.execCommand("copy");
            document.body.removeChild(box);
            return !!copied;
        } catch (error) {
            return false;
        }
    }

    // The Voice Box tab on this page, when it is there and has grown the bridge.
    function voiceBox() {
        const box = window.mcVoiceBox;
        if (!box || typeof box.renderText !== "function" || typeof box.canRender !== "function") {
            return null;
        }
        return box;
    }

    // What each message has asked of the Voice Box, by key: the job in
    // flight, the output that came back, and whether it has been played. One
    // record per message, replaced by the next press -- "it should be 1 to 1.
    // Only play the audio from the last vibe voice button press" -- so a
    // render that comes back for a press that has been superseded is left to
    // the Voice Box's own list and never offered here.
    const records = {};
    let watcher = 0;
    let recovered = "";
    let audio = null;

    function recordOf(key) {
        return records[key] || null;
    }

    function applyVibe(bubble, bar, key) {
        const record = recordOf(key);
        const state = !record ? "" : (record.pending ? "rendering"
            : (record.output ? (record.played ? "played" : "ready") : ""));
        if ((bubble.getAttribute("data-mc-vibe") || "") !== state) {
            if (state) bubble.setAttribute("data-mc-vibe", state);
            else bubble.removeAttribute("data-mc-vibe");
        }
        const buttons = bar.querySelectorAll ? bar.querySelectorAll("button") : [];
        for (let index = 0; index < buttons.length; index += 1) {
            const button = buttons[index];
            const action = button.getAttribute("data-action");
            if (action === "play") {
                const playable = !!(record && record.output && !record.pending);
                if (button.disabled !== !playable) button.disabled = !playable;
                const playing = !!(audio && audio.mcLlmKey === key && !audio.paused);
                const glyph = playing ? "‖" : "▶︎";
                if (button.textContent !== glyph) button.textContent = glyph;
                button.title = playing ? "Pause Voice Box" : "Play Voice Box";
                button.setAttribute("aria-label", button.title);
            } else if (action === "vibe") {
                const box = voiceBox();
                const why = box ? "" : "Voice Box is not on this page.";
                if (button.disabled !== !!why) button.disabled = !!why;
                const label = why ? "Send to Voice Box — " + why
                    : (record && record.pending ? "Rendering in the Voice Box…"
                       : "Send to Voice Box");
                if (button.title !== label) {
                    button.title = label;
                    button.setAttribute("aria-label", label);
                }
            }
        }
    }

    function sendToVibe(holder, bubble, bar, key) {
        const box = voiceBox();
        if (!box) {
            noteIn(bar, "Voice Box is not on this page.");
            return;
        }
        const text = messageText(bubble);
        const why = box.canRender(text);
        if (why) {
            noteIn(bar, why);
            return;
        }
        const record = {job: "", output: "", pending: true, played: false, looks: 0};
        records[key] = record;
        applyVibe(bubble, bar, key);
        noteIn(bar, "Sent to the Voice Box…");
        const opening = text.replace(/\s+/g, " ").slice(0, 40);
        let asked;
        try {
            asked = box.renderText(text, {
                name: "LLM Studio · " + opening,
                origin: {kind: "llm", key: key, label: "LLM Studio"},
            });
        } catch (error) {
            asked = Promise.reject(error);
        }
        Promise.resolve(asked).then(function (job) {
            // Superseded by a later press while the request was out: that
            // press's record is the one that counts.
            if (records[key] !== record) return;
            record.job = job && job.id ? String(job.id) : "";
            if (!record.job) {
                record.pending = false;
                noteIn(bar, "The Voice Box took the message but named no job.");
            }
            applyVibe(bubble, bar, key);
            watchRenders(holder);
        }, function (error) {
            if (records[key] !== record) return;
            record.pending = false;
            applyVibe(bubble, bar, key);
            noteIn(bar, (error && error.message) || "The Voice Box refused the message.");
        });
    }

    // The jobs in flight, looked at once a second while there is one. The
    // Voice Box's own poll keeps its job list current; this reads it.
    function watchRenders(holder) {
        if (watcher) return;
        watcher = window.setInterval(function () { lookAtRenders(holder); }, WATCH_MS);
        lookAtRenders(holder);
    }

    function lookAtRenders(holder) {
        const box = voiceBox();
        let pending = 0;
        Object.keys(records).forEach(function (key) {
            const record = records[key];
            if (!record.pending || !record.job) return;
            const job = box && typeof box.jobById === "function" ? box.jobById(record.job) : null;
            if (!job) {
                record.looks += 1;
                if (record.looks > WATCH_PATIENCE) {
                    record.pending = false;
                    settleRender(holder, key, "The Voice Box no longer lists that render.");
                } else {
                    pending += 1;
                }
                return;
            }
            record.looks = 0;
            if (job.live) {
                pending += 1;
                return;
            }
            record.pending = false;
            if (job.phase === "done" && job.output_id) {
                record.output = String(job.output_id);
                record.played = false;
                settleRender(holder, key, "");
            } else {
                settleRender(holder, key, job.warning || ("The render was " + (job.phase || "not finished") + "."));
            }
        });
        if (!pending && watcher) {
            window.clearInterval(watcher);
            watcher = 0;
        }
    }

    // A record has changed: the bubble it belongs to, if it is still on the
    // page, shows it.
    function settleRender(holder, key, note) {
        const bubble = bubbleFor(holder, key);
        if (!bubble) return;
        const bar = rowOf(bubble);
        if (!bar) return;
        applyVibe(bubble, bar, key);
        if (note) noteIn(bar, note);
    }

    function bubbleFor(holder, key) {
        const all = Array.prototype.slice.call(replyBubbles(holder))
            .concat(Array.prototype.slice.call(promptBubbles(holder)));
        for (let index = 0; index < all.length; index += 1) {
            const bar = rowOf(all[index]);
            if (bar && bar.getAttribute("data-key") === key) return all[index];
        }
        return null;
    }

    // The renders already made for this thread, read once per thread from the
    // Voice Box's outputs by their origin keys: a reload, or a thread opened
    // again, finds Play where it was. Newest first, so the latest render of a
    // message is the one offered; a record this page made is never replaced.
    function recoverVibe(holder) {
        const box = voiceBox();
        if (!box || typeof box.outputsFor !== "function") return;
        const first = replyBubbles(holder)[0] || promptBubbles(holder)[0];
        if (!first) return;
        const key = keyOf(first, roleOf(first), holder);
        const thread = key.indexOf(":") > 0 ? key.slice(0, key.lastIndexOf(":") + 1) : "";
        if (!thread || thread === recovered) return;
        recovered = thread;
        let asked;
        try {
            asked = box.outputsFor(thread);
        } catch (error) {
            asked = Promise.reject(error);
        }
        Promise.resolve(asked).then(function (outputs) {
            (outputs || []).forEach(function (output) {
                const origin = output && output.render && output.render.origin;
                const found = origin && typeof origin.key === "string" ? origin.key : "";
                if (!found || records[found]) return;
                records[found] = {job: "", output: String(output.id || ""), pending: false,
                                  played: true, looks: 0};
            });
            Object.keys(records).forEach(function (known) { settleRender(holder, known, ""); });
        }, function () {
            // The next thread asks again; this one is simply not recovered.
            recovered = "";
        });
    }

    // One player for the whole transcript, made when first needed. Playing
    // claims the page's audio focus, so Voice Chat and the Voice Box go
    // quiet, and anybody else claiming it pauses this.
    const FOCUS_EVENT = "mc:audio-focus";
    const FOCUS_OWNER = "llm-studio";

    function player(holder) {
        if (audio) return audio;
        audio = document.createElement("audio");
        audio.preload = "auto";
        audio.mcLlmKey = "";
        const refresh = function () {
            if (audio.mcLlmKey) settleRender(holder, audio.mcLlmKey, "");
        };
        ["play", "pause", "ended"].forEach(function (name) {
            audio.addEventListener(name, refresh);
        });
        if (typeof document.addEventListener === "function") {
            document.addEventListener(FOCUS_EVENT, function (event) {
                const detail = event && event.detail;
                if (!detail || detail.owner === FOCUS_OWNER) return;
                if (!audio.paused && typeof audio.pause === "function") audio.pause();
            });
        }
        return audio;
    }

    function claimFocus() {
        if (typeof CustomEvent !== "function" || typeof document.dispatchEvent !== "function") {
            return;
        }
        try {
            document.dispatchEvent(new CustomEvent(FOCUS_EVENT,
                                                   {detail: {owner: FOCUS_OWNER, kind: "playback"}}));
        } catch (error) { /* a page without the event is a page as before */ }
    }

    function playVibe(holder, bubble, bar, key, button) {
        const record = recordOf(key);
        if (!record || !record.output || record.pending) {
            noteIn(bar, record && record.pending ? "The Voice Box is still rendering this message."
                   : "Send this message to the Voice Box first.");
            return;
        }
        const box = voiceBox();
        if (!box || typeof box.outputAudioUrl !== "function") {
            noteIn(bar, "Voice Box is not on this page.");
            return;
        }
        const sound = player(holder);
        if (sound.mcLlmKey === key && !sound.paused) {
            sound.pause();
            return;
        }
        record.played = true;
        applyVibe(bubble, bar, key);
        let asked;
        try {
            asked = box.outputAudioUrl(record.output);
        } catch (error) {
            asked = Promise.reject(error);
        }
        Promise.resolve(asked).then(function (url) {
            if (records[key] !== record) return;
            claimFocus();
            if (sound.mcLlmKey !== key || sound.src !== url) {
                sound.src = url;
                sound.mcLlmKey = key;
            }
            const started = sound.play();
            return Promise.resolve(started).catch(function (error) {
                noteIn(bar, "Playback was refused by the browser" + (error && error.message
                    ? ": " + error.message : "."));
            });
        }, function (error) {
            noteIn(bar, (error && error.message) || "The render could not be fetched.");
        });
    }

    // -- a section that opens stays where it can be read -------------------- //

    // Conversation's pop-up is a fixed-height scrolling sheet, in the room the
    // workspace has. Open a section near the bottom of it -- the character
    // editor, Generation, You -- and what you opened is below the fold, which
    // is a thing browsers do not fix for you: the click landed on the heading,
    // and the heading was already visible.
    //
    // So the section is brought back after it has opened. Not by the browser's
    // own scrollIntoView: that scrolls every scrollable ancestor including the
    // page, and the page is not meant to move. This scrolls the sheet, by the
    // smallest amount that helps, and nothing else.

    // How long to wait for the section to have opened. A frame is not enough
    // -- Gradio re-renders on its own schedule -- and anything long enough to
    // notice would feel like the panel jumping on its own.
    const OPEN_SETTLE_MS = 80;

    // What the sheet's scroll position should become once a section has
    // opened, or null to leave it alone. Split out from the DOM so the rule
    // can be read and tested as arithmetic.
    function sectionScroll(section, view) {
        const top = section.top;
        const bottom = top + section.height;
        const seen = view.scrollTop + view.clientHeight;
        if (top >= view.scrollTop && bottom <= seen) return null;   // all of it is there
        // Taller than the sheet: show its beginning, because that is where
        // the control you just pressed is.
        if (section.height >= view.clientHeight) return top;
        // Otherwise the smallest move that brings the end of it into view.
        if (bottom > seen) return bottom - view.clientHeight;
        return top;
    }

    // The section a heading opened: the block it heads in the sheet -- or, on
    // the Conversation pop-up, whose children are screens since 2026-12-05
    // (below), in the screen it is on. The screen itself, brought into view,
    // would take the reader to its top.
    function onAScreen(node) {
        const parent = node.parentElement;
        return !!(parent && parent.classList && parent.classList.contains("mc-llm-screen"));
    }

    function keepInView(sheet, target) {
        let section = target;
        while (section && section.parentElement !== sheet && !onAScreen(section)) {
            section = section.parentElement;
        }
        if (!section) return;
        const wanted = sectionScroll(
            {top: section.offsetTop - sheet.offsetTop, height: section.offsetHeight},
            {scrollTop: sheet.scrollTop, clientHeight: sheet.clientHeight});
        if (wanted !== null) sheet.scrollTop = wanted;
    }

    // The scrolling surfaces this applies to, by this extension's own ids.
    const SHEETS = [
        "mc-llm-chat-conversation",
        "mc-llm-model-sheet",
        "mc-llm-mode-sheet",
    ];

    // A section's own toggle: Gradio 4.40 draws an Accordion's heading as
    // `button.label-wrap`, with the class `open` while it is open.
    function toggleOf(target, sheet) {
        let node = target;
        while (node && node !== sheet) {
            if (node.classList && node.classList.contains("label-wrap")) return node;
            node = node.parentElement;
        }
        return null;
    }

    // Only a press that opens something moves the sheet: a section's heading,
    // once the section has opened. A press on anything in a section -- a
    // slider, a box, a switch, a row of a list, a button -- leaves the sheet
    // where the reader put it, and so does a heading that closed its section
    // (2026-11-09: "interacting with the options in the conversation menu
    // often makes the menu scroll without me taking action"). The first build
    // moved the sheet after every press in it, and with Generation open --
    // taller than the sheet -- every slider and box in it sent the sheet back
    // to Generation's heading. + New and Edit, which brought the character
    // editor into view, step into a screen of their own since 2026-12-05 (the
    // pop-up's screens, below): a screen starts at its top.
    function wireSheet(id) {
        const sheet = byId(id);
        if (!sheet || sheet.dataset.mcLlmInView === "1") return;
        sheet.dataset.mcLlmInView = "1";
        sheet.addEventListener("click", function (event) {
            const toggle = toggleOf(event.target, sheet);
            if (!toggle) return;
            window.setTimeout(function () {
                try {
                    if (!(toggle.classList && toggle.classList.contains("open"))) return;
                    keepInView(sheet, toggle);
                } catch (error) {
                    console.error("Model Chain: could not keep the sheet in view", error);
                }
            }, OPEN_SETTLE_MS);
        });
    }

    function wireSheets() {
        SHEETS.forEach(wireSheet);
    }

    // -- the Conversation pop-up, a screen at a time ------------------------ //

    // The pop-up is screens, one step at a time (2026-12-05: "the views are
    // hard to navigate ... top layer to nest: new thread, system prompt,
    // character, generation settings that are simple not the complicated
    // ones like repeat and penalty"). Python draws every screen
    // (mc_llm_chat_panel); which one shows is this page's: the steps taken are
    // kept here, the last of them is written on the pop-up as
    // `data-mc-screen`, and the stylesheet shows that screen alone. A step in
    // or out asks nothing of the server, and a step back to the top or to
    // More has them drawn again (`screen-now`), so what a screen below changed
    // -- a star, a rename, an emotion -- shows there.
    //
    // What a row asks for is written on it: `data-mc-go` steps into a screen,
    // `data-mc-long` opens the shared sheet's large box (window.mcSheet, this
    // extension's own) over the hidden text box it names, `data-mc-system`
    // the full-window system prompt editor, `data-mc-ask` asks before a
    // delete, and `data-mc-press` presses the hidden button it names. The
    // head's ‹ goes back a step -- a person's press; from the top it closes
    // the pop-up, which is its own Gradio handler's to do, and a tap outside
    // (a script's press of it) always closes. A handler that moves the pop-up
    // when it is done -- a character saved goes back a step, one deleted to
    // the top -- says so in a hidden channel, stamped because Gradio applies a
    // string equal to the last as no change.
    const CONV_SHEET = "mc-llm-chat-conversation";
    const CONV_CHIP = "mc-llm-chat-to-conversation";
    const CONV_BACK = "mc-llm-chat-conversation-back";
    const CONV_TITLE = "mc-llm-chat-conversation-title";
    const CONV_NAV = "mc-llm-chat-conversation-nav";
    const SCREEN_NOW = "mc-llm-chat-screen-now";
    const SYSTEM_NOW = "mc-llm-chat-system-now";
    const CHARACTER_AT = "mc-llm-chat-character-at";
    const CHARACTER_NOW = "mc-llm-chat-character-now";
    const CHARACTER_TEXTS = "mc-llm-chat-character-texts";
    const CHARACTER_ROW = ".mc-llm-character-row";
    // Dispatched on the document by the full-window editor after it saved or
    // restored a character's system prompt (forge_assistant_system.js).
    const SYSTEM_SAVED = "mc:system-prompt-saved";
    // The shared sheet's view for the pop-up's long texts: one text size for
    // all four (mc_sheet.js keeps a size per view).
    const TEXT_SHEET = "conversation-text";
    const SCREEN_TITLES = {
        top: "Conversation", threads: "Threads", characters: "Talking to",
        "generation-more": "More generation settings", defaults: "Generation defaults",
        "defaults-more": "More generation settings", more: "More", emotion: "Emotion",
        start: "Start reply with", context: "Context window", injection: "Injection",
        voice: "Voice", you: "You",
    };
    // What ‹ says on the screen after these: where it goes back to.
    const SCREEN_SHORTS = {
        top: "Conversation", threads: "Threads", characters: "Talking to",
        defaults: "Defaults", more: "More",
    };
    // Gradio's own buttons that step somewhere as well as doing what they do.
    const STEP_BUTTONS = {
        "mc-llm-chat-go-threads": "threads",
        "mc-llm-chat-edit-character": "character",
        "mc-llm-chat-new-character": "character",
        "mc-llm-chat-new-character-list": "character",
    };
    const BACK_BUTTONS = ["mc-llm-chat-editor-cancel"];
    // Presses that answer a delete's question, either way.
    const ANSWERS = ["mc-llm-chat-thread-keep", "mc-llm-chat-character-keep",
                     "mc-llm-chat-delete-thread", "mc-llm-chat-delete-character"];
    const REDRAWN = ["top", "more"];
    let steps = [{screen: "top", scroll: 0}];
    let characterTitle = "";
    let lastNav = "";
    let screensWired = false;

    function screenNow() {
        return steps[steps.length - 1].screen;
    }

    function screenTitle(screen) {
        if (screen === "character") return characterTitle || "Character";
        return SCREEN_TITLES[screen] || "Conversation";
    }

    // ‹ and what it says: the screen a step back, or "Chat" from the top,
    // where it closes the pop-up.
    function backLabel() {
        if (steps.length < 2) return "Chat";
        return SCREEN_SHORTS[steps[steps.length - 2].screen] || "Back";
    }

    // The text of an element, changed in its own text node: a Gradio button's
    // label is the text node Svelte holds, and replacing it would leave Svelte
    // holding a node no longer on the page. Written only when it differs.
    function writeText(node, text) {
        if (!node) return;
        for (let child = node.firstChild; child; child = child.nextSibling) {
            if (child.nodeType === 3 && String(child.nodeValue || "").trim()) {
                if (child.nodeValue !== text) child.nodeValue = text;
                return;
            }
        }
        if (node.textContent !== text) node.textContent = text;
    }

    function drawScreen() {
        const sheet = byId(CONV_SHEET);
        if (!sheet) return null;
        const screen = screenNow();
        if (sheet.getAttribute("data-mc-screen") !== screen) sheet.setAttribute("data-mc-screen", screen);
        const holder = byId(CONV_TITLE);
        const heading = holder && (holder.querySelector(".mc-llm-screen-title") || holder);
        writeText(heading, screenTitle(screen));
        const back = clickable(CONV_BACK);
        if (back) {
            const label = backLabel();
            writeText(back, "‹ " + label);
            const says = steps.length > 1 ? "Back to " + label : "Close Conversation";
            if (back.getAttribute("aria-label") !== says) back.setAttribute("aria-label", says);
        }
        return screen;
    }

    // A step taken: the question a delete asked is put away, the screen and
    // its words drawn, and the pop-up scrolled where the reader left it (the
    // top of a screen stepped into).
    function settle(scroll) {
        const sheet = byId(CONV_SHEET);
        if (sheet && sheet.hasAttribute("data-mc-asking")) sheet.removeAttribute("data-mc-asking");
        drawScreen();
        if (sheet) sheet.scrollTop = scroll || 0;
    }

    function keepScroll() {
        const sheet = byId(CONV_SHEET);
        if (sheet) steps[steps.length - 1].scroll = sheet.scrollTop || 0;
    }

    function goTo(screen) {
        if (!screen || screen === screenNow()) return false;
        keepScroll();
        steps.push({screen: screen, scroll: 0});
        settle(0);
        return true;
    }

    function goBack() {
        if (steps.length < 2) return false;
        steps.pop();
        const entry = steps[steps.length - 1];
        settle(entry.scroll);
        if (REDRAWN.indexOf(entry.screen) >= 0) press(SCREEN_NOW);
        return true;
    }

    function goHome() {
        steps = [{screen: "top", scroll: 0}];
        settle(0);
        return true;
    }

    function stepsTo(path) {
        steps = path.map(function (screen) { return {screen: screen, scroll: 0}; });
        settle(0);
        return screenNow();
    }

    // -- what the rows ask for -- //

    function fieldOf(id) {
        const holder = byId(id);
        if (!holder) return null;
        if (holder.tagName === "TEXTAREA" || holder.tagName === "INPUT") return holder;
        return holder.querySelector("textarea, input");
    }

    // Written as typing would write it, so Gradio hears it (Forge's own
    // `updateInput` where it is on the page).
    function writeField(field, text) {
        field.value = text;
        if (typeof updateInput === "function") {
            updateInput(field);
        } else {
            field.dispatchEvent(new Event("input", {bubbles: true}));
        }
    }

    // A long text -- a character's Greeting and Context, Injection's words,
    // About you -- in the shared sheet's large box (2026-12-05: "i tried to make
    // it a common component"). Done writes the hidden box under the row; Cancel
    // leaves it. Without the sheet the box is shown where it is.
    function openLong(row) {
        const id = row.getAttribute("data-mc-long") || "";
        const field = fieldOf(id);
        if (!field) return false;
        const shared = window.mcSheet;
        if (!shared || typeof shared.prompt !== "function") {
            const holder = byId(id);
            if (holder && holder.classList) holder.classList.add("mc-llm-long-shown");
            if (typeof field.focus === "function") field.focus();
            return true;
        }
        shared.prompt({
            name: TEXT_SHEET,
            title: row.getAttribute("data-mc-long-title") || "Text",
            subtitle: row.getAttribute("data-mc-long-subtitle") || "",
            placeholder: row.getAttribute("data-mc-long-placeholder") || "",
            text: field.value,
            done: function (text, info) {
                if (info && info.changed === false) return;
                // Gradio may have drawn the box again while the sheet was open.
                const now = fieldOf(id);
                if (now) writeField(now, text);
            },
        });
        return true;
    }

    // A character's system prompt: the full-window editor, the one place a
    // system prompt is edited (forge_assistant_system.js, shared with the
    // Forge Assistant's ⋯ menu). It reads and writes through the assistant's
    // routes itself, and says when it has saved (SYSTEM_SAVED).
    function openSystem(who) {
        const editor = window.forgeAssistant && window.forgeAssistant.systemEditor;
        if (editor && typeof editor.open === "function") {
            editor.open(who || "");
            return true;
        }
        console.warn("Model Chain: the system prompt editor is not on this page");
        return false;
    }

    function chooseCharacter(row) {
        nominateTo(CHARACTER_AT, CHARACTER_NOW, {character: row.getAttribute("data-character") || ""});
        goHome();
    }

    function holds(id, target) {
        const node = byId(id);
        return !!(node && node.contains(target));
    }

    function onScreenClick(event) {
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        if (holds(CONV_CHIP, target)) {
            // The chip opens the pop-up at its top, whatever it showed last.
            goHome();
            return;
        }
        const sheet = byId(CONV_SHEET);
        if (!sheet || !sheet.contains(target)) return;
        const go = target.closest("[data-mc-go]");
        if (go) {
            goTo(go.getAttribute("data-mc-go"));
            return;
        }
        const long = target.closest("[data-mc-long]");
        if (long) {
            openLong(long);
            return;
        }
        const system = target.closest("[data-mc-system]");
        if (system) {
            openSystem(system.getAttribute("data-mc-system"));
            return;
        }
        const ask = target.closest("[data-mc-ask]");
        if (ask) {
            sheet.setAttribute("data-mc-asking", ask.getAttribute("data-mc-ask") || "");
            return;
        }
        const pressing = target.closest("[data-mc-press]");
        if (pressing) {
            press(pressing.getAttribute("data-mc-press"));
            return;
        }
        const character = target.closest(CHARACTER_ROW);
        if (character) {
            chooseCharacter(character);
            return;
        }
        for (const id of Object.keys(STEP_BUTTONS)) {
            const button = clickable(id);
            if (button && button.contains(target)) {
                if (STEP_BUTTONS[id] === "character") {
                    characterTitle = id === "mc-llm-chat-edit-character"
                        ? String(button.textContent || "").trim() || "Character" : "New character";
                }
                goTo(STEP_BUTTONS[id]);
                return;
            }
        }
        if (BACK_BUTTONS.some(function (id) { return holds(id, target); })) {
            goBack();
            return;
        }
        if (ANSWERS.some(function (id) { return holds(id, target); })) {
            sheet.removeAttribute("data-mc-asking");
        }
    }

    // ‹, pressed by a person on a screen below the top: a step back, and
    // nothing for Gradio's handler, which would close the pop-up. Heard on the
    // window's capture phase, before the button's own. A script's press -- the
    // tap outside's -- and a press at the top are left to close it.
    function onBackPress(event) {
        if (!event.isTrusted || steps.length < 2) return;
        const back = clickable(CONV_BACK);
        if (!back || !event.target || !back.contains(event.target)) return;
        event.preventDefault();
        event.stopPropagation();
        if (typeof event.stopImmediatePropagation === "function") event.stopImmediatePropagation();
        goBack();
    }

    function readNav(acting) {
        const holder = byId(CONV_NAV);
        const mark = holder && holder.querySelector("[data-mc-nav]");
        if (!mark) return "";
        const stamp = mark.getAttribute("data-mc-stamp") || "";
        if (!stamp || stamp === lastNav) return "";
        lastNav = stamp;
        if (!acting) return "";
        const where = mark.getAttribute("data-mc-nav") || "";
        if (where === "top") goHome();
        else if (where === "back") goBack();
        return where;
    }

    function readCharacterTitle() {
        const texts = byId(CHARACTER_TEXTS);
        const marked = texts && texts.querySelector("[data-mc-title]");
        const title = marked ? marked.getAttribute("data-mc-title") || "" : "";
        if (!title || title === characterTitle) return;
        characterTitle = title;
        if (screenNow() === "character") drawScreen();
    }

    function watchOnce(id, flag, options, heard) {
        const node = byId(id);
        if (!node || !node.dataset || node.dataset[flag] === "1") return;
        node.dataset[flag] = "1";
        new MutationObserver(heard).observe(node, options);
    }

    function wireScreens() {
        if (!screensWired) {
            screensWired = true;
            document.addEventListener("click", onScreenClick);
            window.addEventListener("click", onBackPress, true);
            document.addEventListener(SYSTEM_SAVED, function () { press(SYSTEM_NOW); });
        }
        // Whatever the channel holds as it is first found is an old answer.
        if (!lastNav) readNav(false);
        watchOnce(CONV_NAV, "mcLlmNav", {childList: true, subtree: true, attributes: true},
                  function () { readNav(true); });
        watchOnce(CHARACTER_TEXTS, "mcLlmTitle", {childList: true, subtree: true, attributes: true,
                                                  attributeFilter: ["data-mc-title"]},
                  readCharacterTitle);
        drawScreen();
    }

    // -- how long the request in flight has been in flight ------------------ //

    // The status lines that can be busy. Named rather than searched for, for
    // the same reason everything else here is: this file may not depend on
    // Gradio's own DOM, and an id this extension chose is the only thing it
    // can rely on being there.
    const STATUSES = ["mc-llm-prompt-status", "mc-llm-chat-status", "mc-llm-minimax-status",
                      "mc-llm-krea-status"];

    // Below this the number says nothing anybody needs: every request is
    // "starting" for a moment, and a readout that flickers 0s-1s-gone on a
    // reply that arrived immediately is noise where the point was reassurance.
    const ELAPSED_QUIET_SECONDS = 2;

    function elapsedLabel(seconds) {
        const whole = Math.max(Math.floor(seconds), 0);
        if (whole < ELAPSED_QUIET_SECONDS) return "";
        if (whole < 60) return whole + "s";
        return Math.floor(whole / 60) + "m " + (whole % 60) + "s";
    }

    // One status line, at one moment. Returns the label it wrote, which is
    // what makes the rule testable without a browser: a busy line that has
    // just appeared starts the clock, a busy line that was already there keeps
    // the clock it started with, and a line that is not busy stops it.
    //
    // The start time is kept on the holder rather than on the notice, because
    // the notice is replaced wholesale every time the run says something new
    // -- "Starting…", "Replying…" are three separate elements -- and a clock
    // stored on it would restart at each of them. The holder is the component,
    // and it survives the run.
    function tickStatus(holder, now) {
        const busy = holder.querySelector(".mc-llm-busy");
        if (!busy) {
            delete holder.dataset.mcLlmSince;
            return "";
        }
        if (!holder.dataset.mcLlmSince) holder.dataset.mcLlmSince = String(now);

        // A line that says how far a prompt has been read says how long is
        // left, and its bar fills (mc_llm_ui, mc_llm_reading): no count beside
        // it. The clock runs on underneath, for the lines after it.
        const measured = (" " + busy.className + " ").indexOf(" mc-llm-measured ") >= 0;
        const label = measured ? ""
            : elapsedLabel((now - Number(holder.dataset.mcLlmSince)) / 1000);
        let readout = busy.querySelector(".mc-llm-busy-elapsed");
        if (!readout) {
            readout = document.createElement("span");
            readout.className = "mc-llm-busy-elapsed";
            busy.appendChild(readout);
        }
        if (readout.textContent !== label) readout.textContent = label;
        return label;
    }

    function tick() {
        const now = Date.now();
        STATUSES.forEach(function (id) {
            const holder = byId(id);
            if (holder) tickStatus(holder, now);
        });
    }

    function watchActivity() {
        if (window.mcLlmElapsedWired) return;
        window.mcLlmElapsedWired = true;
        // A second, because the number is in seconds. Three querySelectors a
        // second on an idle tab is not a cost worth optimising away, and an
        // observer would fire far more often for the same answer.
        window.setInterval(tick, 1000);
    }

    // -- the paperclip opens the file picker -------------------------------- //

    // Conversation's picture chip is a Gradio Image, and a Gradio Image is an
    // upload area with a file input inside it. Tapping the area opens the
    // browser's own picker; the paperclip beside it forwards a press to that
    // same input, so there is one way in and it is the ordinary one.
    //
    // The alternative was what used to be there: a full-width drop target above
    // the composer, opened by the paperclip and taking a panel's worth of room
    // to say "no picture yet". Reported as exactly that.
    //
    // Python still handles the press as well -- it makes the chip visible and
    // says whether the model running can be shown a picture at all -- so a
    // browser where this script did not run has a target to click rather than
    // nothing.
    //
    // A chip wired here is marked (`data-mc-llm-chip`), and for a marked chip
    // the stylesheet goes by what it holds rather than by the visibility
    // Python wrote: in the row, the buttons' height, whenever it holds a
    // picture or one is uploading; out of sight but still drawn while it is
    // empty, so its file input can be pressed at once, inside the press
    // (2026-12-07: "i want the currently attached image to always show. It
    // shouldn't have to be revealed by tapping that attachment button").
    const PICKERS = [
        {button: "mc-llm-chat-attach", picker: "mc-llm-chat-image"},
        {button: "mc-llm-chat-edit-attach", picker: "mc-llm-chat-edit-image"},
    ];

    function pickerInput(id) {
        const holder = byId(id);
        return holder ? holder.querySelector('input[type="file"]') : null;
    }

    function wirePicker(pair) {
        const chip = byId(pair.picker);
        if (chip && chip.getAttribute("data-mc-llm-chip") !== "1") {
            chip.setAttribute("data-mc-llm-chip", "1");
        }
        const button = clickable(pair.button);
        if (!button || button.dataset.mcLlmPicker) return;
        button.dataset.mcLlmPicker = "1";
        button.addEventListener("click", function () {
            // Inside the press where the input is there: a browser opens a
            // picker for a press it can still tie to a person's. A chip
            // holding a picture keeps its input too, so a new picture takes
            // the place of the one there. Without one -- a chip not drawn
            // yet -- once Python's answer has drawn it.
            const input = pickerInput(pair.picker);
            if (input) {
                if (pair.picker === VIDEO_PICKER) offerVideo(input);
                input.click();
                return;
            }
            window.setTimeout(function () {
                const late = pickerInput(pair.picker);
                if (!late) return;
                if (pair.picker === VIDEO_PICKER) offerVideo(late);
                late.click();
            }, 60);
        });
    }

    // -- a video from the paperclip ------------------------------------------ //

    // Asked on 2026-12-09: "enhance conversation mode with the ability to
    // attach video". The composer's chip is Gradio's picture component, which
    // would refuse a video, so its file input is offered videos as well and a
    // video picked there is taken before Gradio hears of it (the window's
    // capture phase), cut in the trimmer (mc_video_trimmer.js) and handed to
    // Python by its token over the paste bridge (`_attach_staged`): the chip
    // then shows the clip's contact sheet, and Send sends the clip in its
    // place. A picture picked there is Gradio's, as it always was. The edit
    // row's chip is offered pictures only: a message's video is kept through
    // an edit of its words, never replaced by another.
    const VIDEO_PICKER = "mc-llm-chat-image";
    const VIDEO_AT = "mc-llm-chat-paste-token";
    const VIDEO_NOW = "mc-llm-chat-paste-now";
    let videoWired = false;

    function videoTrimmer() {
        const found = window.mcVideoTrimmer;
        return found && typeof found.open === "function" ? found : null;
    }

    /** The chip's file input, offered videos as well as pictures. Said again
     *  at every wiring and press: Gradio draws the input again with its own
     *  `accept` when the chip changes. */
    function offerVideo(input) {
        if (!videoTrimmer()) return;
        const field = input || pickerInput(VIDEO_PICKER);
        if (!field) return;
        const accept = field.getAttribute("accept") || "";
        if (accept.indexOf("video/") >= 0) return;
        field.setAttribute("accept", accept ? accept + ",video/*" : "image/*,video/*");
    }

    function onPickedVideo(event) {
        const input = event.target;
        if (!input || input.tagName !== "INPUT" || input.type !== "file") return;
        const chip = byId(VIDEO_PICKER);
        if (!chip || !chip.contains(input)) return;
        const file = input.files && input.files[0];
        const found = videoTrimmer();
        if (!file || !found || typeof found.isVideo !== "function" || !found.isVideo(file)) return;
        // Gradio's picture component never hears of it.
        event.stopImmediatePropagation();
        try { input.value = ""; } catch (ignored) { /* a list the browser keeps */ }
        takeVideo(file);
    }

    /** A video for the next message: cut in the trimmer, and the clip handed
     *  to Python by its token, which draws its contact sheet in the chip. */
    function takeVideo(file) {
        const found = videoTrimmer();
        if (!found) return;
        // Whose conversation the clip goes to, by its thread: a part its
        // character watched before is sent as what it wrote down about it.
        const thread = threadOf(byId("mc-llm-chat-transcript")) || "";
        found.open({file: file, name: file.name, thread: thread}).then(function (staged) {
            if (!staged) return;
            if (staged.refused) {
                sayHeld(staged.refused);
                return;
            }
            const box = fieldOf(VIDEO_AT);
            if (!box || !staged.token) {
                sayHeld("The clip was cut, but this page could not attach it. Reload the page "
                        + "and choose the video again.");
                return;
            }
            writeField(box, staged.token);
            window.setTimeout(function () { press(VIDEO_NOW); }, 0);
        }, function () {
            sayHeld("The video trimmer could not be opened. Reload the page.");
        });
    }

    function wireVideo() {
        offerVideo();
        if (videoWired) return;
        videoWired = true;
        window.addEventListener("change", onPickedVideo, true);
        window.addEventListener("paste", onPasted, true);
    }

    // -- a picture or a video pasted into the send box ---------------------- //

    // Asked on 2026-12-11: "i need the ability to copy and paste files into
    // the reply box if they have accepted file types". A picture pasted into
    // the send box goes into its chip as one picked with the paperclip does --
    // handed to Gradio's own file input, which uploads it -- and a video to
    // the trimmer, as the paperclip's does. The edit row's box takes a
    // picture, as its chip does. The words pasted with them stay in the box
    // (the Forge Assistant's `pastedFiles`, which reads every reply box's
    // paste); any other paste is the box's own.
    const PASTE_BOXES = [
        {box: "mc-llm-chat-message", picker: "mc-llm-chat-image", videos: true},
        {box: "mc-llm-chat-editor", picker: "mc-llm-chat-edit-image", videos: false},
    ];

    function onPasted(event) {
        const target = event.target;
        const pair = PASTE_BOXES.find(function (one) {
            const holder = byId(one.box);
            return !!holder && (holder === target || holder.contains(target));
        });
        const shared = window.forgeAssistant;
        if (!pair || !shared || typeof shared.pastedFiles !== "function") return;
        const files = shared.pastedFiles(event, target, {videos: pair.videos && !!videoTrimmer()});
        if (!files.length) return;
        const trimmer = videoTrimmer();
        const video = trimmer && typeof trimmer.isVideo === "function"
            ? files.find(function (file) { return trimmer.isVideo(file); }) : null;
        if (video) {
            takeVideo(video);
            if (files.length > 1) noteHeld("A video goes alone in its message, so only the video was taken.");
            return;
        }
        const input = pickerInput(pair.picker);
        if (!input) {
            sayHeld("The picture could not be attached here. Use the paperclip.");
            return;
        }
        handTo(input, files[0]);
        if (files.length > 1) {
            noteHeld("A message here takes one picture: the first one you pasted is attached.");
        }
    }

    /** `file` handed to a Gradio file input as a picked file is: set on it,
     *  and its change sent, which Gradio's upload hears (`target.files`). */
    function handTo(input, file) {
        try {
            const transfer = new DataTransfer();
            transfer.items.add(file);
            input.files = transfer.files;
        } catch (ignored) {
            sayHeld("This browser cannot attach a pasted picture. Use the paperclip.");
            return;
        }
        input.dispatchEvent(new Event("change", {bubbles: true}));
    }

    // -- a Send pressed while its picture is still uploading --------------- //

    // A Gradio 4.40 image chip holds nothing while its upload is in flight:
    // the picture is its value only once the upload has landed. A Send pressed
    // in between went without the picture, and the picture landed a moment
    // later in the chip Send had just emptied, to go with the next message
    // instead -- the words and their picture apart (reproduced on real Gradio
    // 4.40, on the tab's page with both bundles and on a plain page). The rest
    // of what the owner saw -- "when i tap the paper clip attachment icon, then
    // i see that the previous image is attached" (2026-12-07), a picture going
    // again with message after message -- was the server's clear, which
    // emptied the chip only once after a start (mc_llm_chat_panel._sent, the
    // CLAUDE.md trap). So a press of Send -- a click, Enter in its one-line
    // box, the click Ctrl+Enter makes (wireComposer) -- or of the edit row's
    // Save -- a click, Enter in its box, one line tall like the send box
    // since 2026-12-07, or Ctrl+Enter -- made while its chip uploads, is held,
    // the button saying that it waits, and made again once the picture is in.
    // A second press while it waits adds nothing. An upload that ends with no
    // picture sends nothing and says so; one still going at the deadline lets
    // the press go, sends nothing and says so, and Send can be pressed again.
    const HOLDS = [
        {send: "mc-llm-chat-send", box: "mc-llm-chat-message", chip: "mc-llm-chat-image",
         name: "Send"},
        {send: "mc-llm-chat-edit-save", box: "mc-llm-chat-editor",
         chip: "mc-llm-chat-edit-image", name: "Save"},
    ];
    const UPLOAD_WAIT_MS = 120000;
    // How long the chip has to stay without its progress before the picture
    // is looked for: Gradio draws the picture a frame or so after it takes
    // the progress away.
    const UPLOAD_SETTLE_MS = 60;
    const HELD_STATUS = "mc-llm-chat-status";
    const holding = {};
    let holdsWired = false;

    function uploading(chip) {
        return !!(chip && chip.querySelector(".uploading"));
    }

    function holdOfButton(target) {
        if (!target) return null;
        for (let index = 0; index < HOLDS.length; index += 1) {
            const button = clickable(HOLDS[index].send);
            if (button && (button === target || button.contains(target))) return HOLDS[index];
        }
        return null;
    }

    function holdOfBox(target) {
        if (!target) return null;
        for (let index = 0; index < HOLDS.length; index += 1) {
            const holder = HOLDS[index].box ? byId(HOLDS[index].box) : null;
            if (holder && (holder === target || holder.contains(target))) return HOLDS[index];
        }
        return null;
    }

    // Whether a press of this hold's button waits: a picture on its way, or a
    // press already waiting for one. (Not `held`: that is the dock's, above,
    // and a second declaration in this file would be the only one.)
    function waitsForPicture(hold) {
        return !!holding[hold.send] || uploading(byId(hold.chip));
    }

    // The RAM disk notice (javascript/mc_ram_disk.js, docs/07 §88): Send, Enter in the
    // send box, Regenerate, Continue and Send again from here hold, with the notice
    // open, while the RAM disk is off and that is not acknowledged. The server refuses
    // them then too (RAM_DISK_OFF), so a page that had not heard yet says so on its
    // status line and holds from the next press.
    const RAM_DISK_SEND = "mc-llm-chat-send";
    const RAM_DISK_ACTIONS = ["regenerate", "continue", "resend"];

    function ramDiskHolds() {
        const notice = window.mcRamDisk;
        return !!(notice && typeof notice.holds === "function" && notice.holds());
    }

    function ramDiskAsk() {
        const notice = window.mcRamDisk;
        if (notice && typeof notice.refresh === "function") notice.refresh(false);
    }

    function onSendPress(event) {
        const hold = holdOfButton(event.target);
        if (!hold) return;
        if (hold.send === RAM_DISK_SEND) {
            if (ramDiskHolds()) {
                event.preventDefault();
                event.stopImmediatePropagation();
                return;
            }
            ramDiskAsk();
        }
        if (!waitsForPicture(hold)) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        holdUntilUploaded(hold);
    }

    // Gradio sends from a box it drew one line tall -- the send box, the edit
    // row's -- on Enter, Ctrl or not, which it hears as a `keypress`: a
    // cancelled `keydown` sends none, and the `keypress` is taken as well, for
    // a browser that sends it anyway. Shift+Enter is a new line, and so is
    // Enter in a taller box, where Ctrl/Cmd+Enter is a click on the button
    // (wireComposer) and held as one.
    function onBoxKey(event) {
        if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
        if (!oneLine(event.target)) return;
        const hold = holdOfBox(event.target);
        if (!hold) return;
        if (hold.send === RAM_DISK_SEND && window.mcRamDisk && window.mcRamDisk.blocks()) {
            event.preventDefault();
            event.stopImmediatePropagation();
            if (event.type === "keydown") ramDiskHolds();
            return;
        }
        if (!waitsForPicture(hold)) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        if (event.type === "keydown") holdUntilUploaded(hold);
    }

    function oneLine(field) {
        return !!field && field.tagName === "TEXTAREA" && field.getAttribute("rows") === "1";
    }

    function sayHeld(text) {
        // On the status line, as the server's own lines are drawn, until the
        // server draws its next; and in the extension's log (mc_shown.js).
        const status = byId(HELD_STATUS);
        const line = status ? status.querySelector(".mc-llm-notice") : null;
        if (line) {
            line.className = "mc-llm-notice mc-llm-notice-warn";
            line.textContent = text;
        }
        try {
            const shown = window.mcShown;
            if (shown && typeof shown.say === "function") shown.say(text, "warn", "LLM Studio");
        } catch (ignored) { /* the log is never a second failure */ }
    }

    /** A line on the status line that tells and warns of nothing, as the
     *  server's own notes are drawn. */
    function noteHeld(text) {
        const status = byId(HELD_STATUS);
        const line = status ? status.querySelector(".mc-llm-notice") : null;
        if (line) {
            line.className = "mc-llm-notice mc-llm-notice-info";
            line.textContent = text;
        }
    }

    function holdUntilUploaded(hold) {
        if (holding[hold.send]) return;
        const chip = byId(hold.chip);
        const button = clickable(hold.send);
        if (!chip || !button) return;
        const waiting = {observer: null, timer: 0, settle: 0};
        holding[hold.send] = waiting;
        button.setAttribute("data-mc-waiting", "upload");
        button.setAttribute("aria-busy", "true");
        const end = function (outcome) {
            if (holding[hold.send] !== waiting) return;
            delete holding[hold.send];
            if (waiting.observer) waiting.observer.disconnect();
            window.clearTimeout(waiting.timer);
            window.clearTimeout(waiting.settle);
            button.removeAttribute("data-mc-waiting");
            button.removeAttribute("aria-busy");
            if (outcome === "in") {
                if (!press(hold.send)) sayHeld("The picture is in. Press " + hold.name + " to send it.");
            } else if (outcome === "late") {
                sayHeld("The picture is still uploading, so nothing was sent. Press "
                        + hold.name + " again once it shows.");
            } else {
                sayHeld("The picture did not upload, so nothing was sent. Attach it again, "
                        + "or send the words alone.");
            }
        };
        // Every change to the chip looks again, so a settle in progress is
        // cleared by an upload that starts again within it.
        const look = function () {
            window.clearTimeout(waiting.settle);
            if (uploading(chip)) return;
            waiting.settle = window.setTimeout(function () {
                end(chip.querySelector("img") ? "in" : "gone");
            }, UPLOAD_SETTLE_MS);
        };
        // Begun only while the chip uploads, so the first look is the
        // observer's, at the next change to it.
        waiting.observer = new MutationObserver(look);
        waiting.observer.observe(chip, {childList: true, subtree: true});
        waiting.timer = window.setTimeout(function () { end("late"); }, UPLOAD_WAIT_MS);
    }

    // The red "RAM disk off" chip after the Conversation chip in the header, and the RAM
    // disk asked after whenever the header comes into view: the Conversation's moment
    // of opening (docs/07 §88).
    let ramDiskSeen = null;

    function wireRamDisk() {
        const notice = window.mcRamDisk;
        const anchor = byId(CONV_CHIP);
        if (!notice || !anchor || !anchor.parentNode) return;
        const header = anchor.parentNode;
        if (!header.querySelector(".mc-ram-disk-chip")) {
            const chip = notice.chip(document);
            header.insertBefore(chip, anchor.nextSibling);
        }
        if (typeof IntersectionObserver !== "function") return;
        if (ramDiskSeen && ramDiskSeen.header === header) return;
        if (ramDiskSeen) ramDiskSeen.observer.disconnect();
        const observer = new IntersectionObserver(function (entries) {
            if (entries.some(function (entry) { return entry.isIntersecting; })) notice.opened();
        });
        observer.observe(header);
        ramDiskSeen = {header: header, observer: observer};
    }

    function wireHolds() {
        if (holdsWired) return;
        holdsWired = true;
        // The window's capture phase: before Gradio's own listeners on the
        // button and the box, and before anything a theme put between.
        window.addEventListener("click", onSendPress, true);
        window.addEventListener("keydown", onBoxKey, true);
        window.addEventListener("keypress", onBoxKey, true);
    }

    // -- the footer, which is not ours and is in the way -------------------- //

    // The workspace above is built to fit the window: the page does not scroll,
    // the transcript does. The footer defeats that from outside anything this
    // extension lays out -- it sits below the fold and takes real space, so the
    // page scrolls by exactly the height of a row of links and no measurement
    // here can prevent it. Reported as that, and asked for as "can we just make
    // the footer go away".
    //
    // Nothing is removed and no style is written on the element: an attribute
    // goes on the root and style.css does the hiding, so the rule is one a
    // theme or a user stylesheet can override, and turning the setting off puts
    // the footer straight back on the next update rather than at the next
    // reload.
    const FOOTER_ATTRIBUTE = "data-mc-footer";

    function setting(name, fallback) {
        // The host publishes every registered option on a global. Read
        // defensively: it does not exist before the settings have loaded, and
        // an exception here would take the rest of this file's wiring with it.
        try {
            if (typeof opts === "undefined" || opts === null) return fallback;
            const value = opts[name];
            return value === undefined || value === null ? fallback : value;
        } catch (error) {
            return fallback;
        }
    }

    function hideFooter() {
        const html = document.documentElement;
        if (!html) return;
        const wanted = setting("model_chain_hide_footer", true) ? "hidden" : "";
        if (!wanted) {
            if (html.getAttribute(FOOTER_ATTRIBUTE)) html.removeAttribute(FOOTER_ATTRIBUTE);
            return;
        }
        // Written only when it changes: this runs after every update the host
        // makes, and setting an attribute invalidates style whether or not the
        // value moved.
        if (html.getAttribute(FOOTER_ATTRIBUTE) !== wanted) {
            html.setAttribute(FOOTER_ATTRIBUTE, wanted);
        }
    }

    // -- fit the workspace to the window ------------------------------------ //

    // Left under the workspace so a status line or a wrapped row of buttons
    // has somewhere to grow into before anything is pushed off the bottom.
    const BOTTOM_MARGIN_PX = 16;

    // Below this there is no layout worth doing, and style.css hands the page
    // back its scroll bar instead. Matching the max-height media query there.
    const MIN_AVAILABLE_PX = 260;

    // What is measured, and what the height is published on. The *workspace*
    // and not the whole tab: the mode selector, the model chooser and the
    // status line sit above it, and measuring from the top of the tab gave the
    // workspace their height as well -- which is exactly how far below the fold
    // the composer ended up.
    // Conversation+'s room (docs/28) is fitted the same way: the conversation
    // forge_assistant_plus.js draws in it takes the height it is given.
    const FITTED = ["mc-llm-chat", "mc-plus-room"];

    function documentTop(element) {
        // The distance from the top of the *document*, not of the viewport.
        //
        // This is the whole correctness argument for this function, so it is
        // worth stating. getBoundingClientRect().top alone falls as the page
        // scrolls, so "innerHeight - top" grows as the page scrolls -- and
        // since this sets the height of an element on that page, a taller
        // element means more page to scroll, which means a larger measurement
        // next time. That is a feedback loop, and what it looks like from the
        // outside is a panel that grows a little every time you click, with
        // blank space under the messages.
        //
        // Adding the scroll offset back makes the measurement scroll-
        // invariant: it is where the element sits in the document, which does
        // not depend on the height being set here, because nothing above it
        // does either.
        const scrolled = window.scrollY || document.documentElement.scrollTop || 0;
        return element.getBoundingClientRect().top + scrolled;
    }

    function publish(element, height) {
        const wanted = Math.round(height) + "px";
        // Written only when it changes: this runs on every click, and setting
        // a custom property invalidates layout whether or not the value moved.
        if (element.style.getPropertyValue("--mc-llm-available") === wanted) return false;
        element.style.setProperty("--mc-llm-available", wanted);
        return true;
    }

    function fitOne(element) {
        // An element in a tab that is not open measures as nothing at all.
        // Publishing that would hand every tab a height of zero, so it is
        // skipped and the fallback in the CSS stands until this tab is looked
        // at. offsetParent is null for a display:none ancestor, which is how
        // Gradio hides the tab that is not showing.
        if (!element.offsetParent) return;

        const available = window.innerHeight - documentTop(element) - BOTTOM_MARGIN_PX;
        if (available < MIN_AVAILABLE_PX) {
            element.style.removeProperty("--mc-llm-available");
            return;
        }
        // Never taller than the window, whatever the arithmetic said. A
        // measurement that has somehow gone wrong should cost a workspace that
        // is a little short, never one that cannot be scrolled back out of.
        // And nothing after it. There was a pass here that read the page's own
        // scrollHeight and gave back whatever still hung below the fold, on the
        // theory that a strip left behind by a hidden footer could be found by
        // its effect rather than by a selector.
        //
        // It found the wrong thing. This page's scroll overflow is not all ours
        // -- the host's layout has its own -- so what the workspace gave back
        // was somebody else's, and the result was a band of empty space above
        // the strip it was trying to remove, with the page still scrolling.
        // Reported as "your fix added space instead of removed it".
        //
        // The strip was the theme's own footer, and a footer is a thing that
        // can be named. It is named in style.css and hidden there. A measurement
        // that cannot tell whose overflow it is measuring should not be acting
        // on it.
        publish(element, Math.min(available, window.innerHeight - BOTTOM_MARGIN_PX));
    }

    function fit() {
        FITTED.forEach(function (id) {
            const element = byId(id);
            if (element) fitOne(element);
        });
    }

    function watchWindow() {
        if (window.mcLlmFitWired) return;
        window.mcLlmFitWired = true;
        // Conversation+ hides LLM Studio's shell bar while its room shows, which moves
        // the room up without a click or a resize: it asks for the fit itself.
        window.mcLlmFit = fit;
        window.addEventListener("resize", fit);
        // A tab switch changes where the workspace starts without resizing
        // anything, and nothing fires for it, so the click that does it is
        // what is listened to. Deliberately not scroll: the measurement above
        // does not depend on the scroll position, and re-running it on every
        // scroll event would be work for a value that cannot have changed.
        document.addEventListener("click", function () {
            window.setTimeout(fit, 0);
        }, true);
    }

    // -- editing in the send box's place ----------------------------------- //
    //
    // Edit puts the row under the transcript in the send box's place: "✎
    // Editing" over the message's words, in a box drawn as the send box is and
    // at its typing size, the paperclip and the message's picture, Cancel and
    // Save where Send is. That row is the editor (2026-12-07: "now that we
    // have a pretty good edit view thanks to text resize, lets remove that
    // edit pop up. I noticed that the editable text shows up in the input
    // field anyways, so lets make it so, edits take place in the normal prompt
    // input field, and when done editing, whatever was in there before gets
    // returned"). Until then the message editor's dialog opened over the row
    // with its words and pressed its Save or Cancel with the answer; the Forge
    // Assistant's panel, which has no such row, still opens that dialog. The
    // send box is only put out of sight while the row shows, never emptied
    // (mc_llm_chat_panel), so whatever was in it -- words, a picture -- is
    // there again when Save or Cancel puts the row away.
    //
    // The keys are the send box's: Enter is Save and Shift+Enter a new line --
    // Gradio's, the box being one line tall as the send box is --
    // Ctrl/Cmd+Enter is Save as well and Escape is Cancel (`wireComposer`).
    // What the browser adds: the box takes the keyboard when the row appears,
    // the caret at the end of the words, as the dialog's did; and an edit
    // ended from the box's own keys gives the keyboard to the send box when
    // the row goes, so what was left there can be gone on with at once -- on a
    // phone, without the keyboard going down and coming up again. An edit
    // ended by a press is left where the press left it. The row is watched
    // rather than the Edit button, because the words come back from the server
    // with the row: only once it shows is there a message in the box.
    // `offsetParent` is how this file asks whether something shows -- null for
    // an element with `display: none` on it or on any ancestor.
    const EDIT_ROW = "mc-llm-chat-edit";
    const EDIT_BOX = "mc-llm-chat-editor";
    const SEND_BOX = "mc-llm-chat-message";
    // Whether the last thing done in the edit box was a key that ends the
    // edit -- Enter, Ctrl/Cmd+Enter or Escape -- with no other key or press
    // since.
    let editKeyed = false;

    function textareaOf(id) {
        const holder = byId(id);
        return holder ? (holder.tagName === "TEXTAREA" ? holder
            : holder.querySelector("textarea")) : null;
    }

    function wireEditRow() {
        const row = byId(EDIT_ROW);
        if (!row || row.dataset.mcLlmEditRow === "1") return;
        row.dataset.mcLlmEditRow = "1";
        let was = !!row.offsetParent;
        const observer = new MutationObserver(function () {
            const now = !!row.offsetParent;
            if (now && !was) startEdit();
            else if (was && !now) endEdit();
            was = now;
        });
        observer.observe(row, {attributes: true, attributeFilter: ["class", "style"]});
        // On the window's capture phase, so a box Gradio draws again is heard
        // as well, and a key the hold takes (`onBoxKey`) still counts.
        window.addEventListener("keydown", noteEditKey, true);
        window.addEventListener("pointerdown", function () { editKeyed = false; }, true);
        if (was) startEdit();
    }

    function noteEditKey(event) {
        const box = textareaOf(EDIT_BOX);
        if (!box || event.target !== box) return;
        if (event.isComposing || event.keyCode === 229) return;
        editKeyed = (event.key === "Enter" && !event.shiftKey) || event.key === "Escape";
    }

    /** A frame later: the row and the words in its box arrive in one update,
     *  and the observer may run on the first of them. */
    function nextFrame(work) {
        if (typeof window.requestAnimationFrame === "function") {
            window.requestAnimationFrame(work);
        } else {
            work();
        }
    }

    function startEdit() {
        editKeyed = false;
        nextFrame(function () {
            const box = textareaOf(EDIT_BOX);
            if (!box || !box.offsetParent) return;
            box.focus();
            try {
                const end = box.value.length;
                box.setSelectionRange(end, end);
            } catch (ignored) { /* a box that takes no caret still takes the words */ }
            // A long message scrolls inside its box: to its end, where the
            // caret is.
            box.scrollTop = box.scrollHeight;
        });
    }

    function endEdit() {
        const keyed = editKeyed;
        editKeyed = false;
        if (!keyed) return;
        nextFrame(function () {
            // Not when the keyboard has gone somewhere else in the meantime:
            // only from the edit box, or from nothing.
            const active = document.activeElement;
            const row = byId(EDIT_ROW);
            if (active && active !== document.body && !(row && row.contains(active))) return;
            const box = textareaOf(SEND_BOX);
            if (!box || !box.offsetParent) return;
            box.focus();
            try {
                const end = box.value.length;
                box.setSelectionRange(end, end);
            } catch (ignored) { /* the words are there either way */ }
        });
    }

    // -- the conversation's text sizes --------------------------------------- //
    //
    // "I want the conversation view to have a scroll bar just like that one we
    // added to the gear icon in the text to image / image to image prompt input
    // pop up ... I should be able to not only resize the text in the
    // conversation, but resize the text in the input field i use to send"
    // (2026-12-06). The Aa button in the header opens two sliders under it --
    // Messages and Typing, drawn by javascript/mc_text_size.js and kept in this
    // browser -- and each size is a custom property on the tab's root with an
    // attribute saying one is chosen, which the stylesheet reads: the messages'
    // as Gradio's own --chatbot-body-text-size on the transcript, the typing
    // size on the send box and the edit row's box. A size not chosen is the
    // page's own, and nothing is written for it.
    const TEXT_SIZE_BUTTON = "mc-llm-chat-text-size";
    // The sliders' box is the script's own, so its id is outside the
    // mc-llm-chat- names, which are the components Python builds
    // (tests/test_llm_conversation_screens.py holds every one of those).
    const TEXT_SIZES_PANEL = "mc-llm-text-sizes";
    const TEXT_SIZE_VIEW = "llm-studio";
    const TEXT_SIZE_KINDS = ["messages", "typing"];
    const TEXT_SIZE_VARIABLE = {messages: "--mc-llm-message-size",
                                typing: "--mc-llm-typing-size"};
    const TEXT_SIZE_MARK = {messages: "data-mc-message-size", typing: "data-mc-typing-size"};
    let textSizes = null;

    function textSizer() {
        const sizes = window.mcTextSize;
        return sizes && typeof sizes.kept === "function" && typeof sizes.rows === "function"
            ? sizes : null;
    }

    /** One size onto the tab's root. Writes only what changed: this runs on
     *  every update the host makes. */
    function applyTextSize(kind, size) {
        const studio = byId(STUDIO_ROOT);
        if (!studio || !TEXT_SIZE_VARIABLE[kind]) return;
        const name = TEXT_SIZE_VARIABLE[kind];
        const mark = TEXT_SIZE_MARK[kind];
        const was = studio.getAttribute(mark);
        if (size) {
            const value = size + "px";
            if (studio.style.getPropertyValue(name) !== value) studio.style.setProperty(name, value);
            if (was !== String(size)) studio.setAttribute(mark, String(size));
        } else {
            if (studio.style.getPropertyValue(name)) studio.style.removeProperty(name);
            if (was !== null) studio.removeAttribute(mark);
        }
        if (kind === "typing" && was !== (size ? String(size) : null)) refitTyping();
    }

    /** The send box and the edit row's box, fitted again to their words at a
     *  new typing size. Gradio fits a box only on `input`, so a box it has
     *  sized -- one with a height of its own written on it, which is any box
     *  typed into and every box after a send -- keeps the old size's height
     *  until the next key: a line cut in half, or room for a line that is not
     *  there. The box is asked through Gradio's own listener, with an `input`
     *  that does not bubble and changes no value, so nothing but the fitting
     *  hears it. A box Gradio never sized is as tall as its line already. */
    function refitTyping() {
        ["mc-llm-chat-message", "mc-llm-chat-editor"].forEach(function (id) {
            const holder = byId(id);
            const field = holder && (holder.tagName === "TEXTAREA" ? holder
                : holder.querySelector("textarea"));
            if (!field || !field.style || !field.style.height) return;
            field.dispatchEvent(new Event("input"));
        });
    }

    /** What the page shows now, for a slider with nothing kept. */
    function drawnTextSize(kind) {
        let node = null;
        if (kind === "typing") {
            const holder = byId("mc-llm-chat-message");
            node = holder && (holder.tagName === "TEXTAREA" ? holder
                : holder.querySelector("textarea"));
        } else {
            const transcript = byId("mc-llm-chat-transcript");
            node = transcript && (transcript.querySelector(".message") || transcript);
        }
        if (!node || typeof window.getComputedStyle !== "function") return 0;
        return Math.round(parseFloat(window.getComputedStyle(node).fontSize)) || 0;
    }

    function wireTextSizes() {
        const sizes = textSizer();
        if (!sizes) return;
        TEXT_SIZE_KINDS.forEach(function (kind) {
            applyTextSize(kind, sizes.kept(TEXT_SIZE_VIEW, kind));
        });
        const button = clickable(TEXT_SIZE_BUTTON);
        if (!button || button.dataset.mcLlmTextSize === "1") return;
        button.dataset.mcLlmTextSize = "1";
        button.setAttribute("aria-expanded", "false");
        button.setAttribute("aria-controls", TEXT_SIZES_PANEL);
        button.title = "Text size";
        button.setAttribute("aria-label", "Text size");
        button.addEventListener("click", function (event) {
            event.preventDefault();
            if (textSizes) closeTextSizes(false);
            else openTextSizes(button);
        });
    }

    function openTextSizes(button) {
        const sizes = textSizer();
        const stage = byId("mc-llm-chat-stage");
        if (!sizes || !stage) return false;
        const panel = document.createElement("div");
        panel.id = TEXT_SIZES_PANEL;
        panel.className = "mc-llm-text-sizes";
        panel.setAttribute("role", "dialog");
        panel.setAttribute("aria-label", "Text size");
        panel.appendChild(sizes.rows({view: TEXT_SIZE_VIEW, kinds: TEXT_SIZE_KINDS,
                                      apply: applyTextSize, drawn: drawnTextSize}));
        // Under the header, whatever the header's height is today.
        const header = stage.querySelector(".mc-llm-chat-header");
        if (header) panel.style.top = Math.round((header.offsetTop || 0)
                                                 + (header.offsetHeight || 0) + 4) + "px";
        stage.appendChild(panel);
        const outside = function (event) {
            const shown = textSizes;
            if (!shown) return;
            const target = event.target;
            if (shown.panel.contains(target) || shown.button.contains(target)) return;
            closeTextSizes(false);
        };
        const keyed = function (event) {
            if (event.key !== "Escape" || !textSizes) return;
            event.preventDefault();
            event.stopPropagation();
            closeTextSizes(true);
        };
        document.addEventListener("pointerdown", outside, true);
        document.addEventListener("keydown", keyed, true);
        textSizes = {panel, button, outside, keyed};
        button.setAttribute("aria-expanded", "true");
        const first = panel.querySelector("input");
        if (first && typeof first.focus === "function") first.focus();
        return true;
    }

    function closeTextSizes(refocus) {
        const shown = textSizes;
        if (!shown) return false;
        textSizes = null;
        document.removeEventListener("pointerdown", shown.outside, true);
        document.removeEventListener("keydown", shown.keyed, true);
        if (shown.panel.parentNode) shown.panel.parentNode.removeChild(shown.panel);
        shown.button.setAttribute("aria-expanded", "false");
        if (refocus && typeof shown.button.focus === "function") shown.button.focus();
        return true;
    }

    // Each concern on its own. Polish must never be able to break the tab it is
    // polishing -- and one piece of polish must never be able to break another,
    // which a single try around all of them does not give you: these are
    // independent features, and the first of them throwing took the six after
    // it down with it. They are wired in no particular order and none of them
    // needs any other to have run.
    // -- the thread's emotion, and the rows of the Conversation pop-up ----- //

    // Rows Python draws and the browser presses, in the one Conversation
    // pop-up (2026-11-06, which replaced the Emotion and Start with chips and
    // their pickers under the bar with sections of it). A press is nominated
    // through one hidden box and one hidden button, as the action row's are:
    // which line and what to do with it for the Emotion section
    // (mc_llm_chat_panel._emotion_pressed), which thread, whose, and whether
    // to open it or star it for Favourites and Threads (_thread_pressed). Each
    // is named by what it is, never by its place, so a list changed in the
    // other window meanwhile cannot turn a press on one row into an answer
    // about another. Which line is on, which thread is starred, and every
    // change to either, is Python's.
    const EMOTION_AT = "mc-llm-chat-emotion-at";
    const EMOTION_NOW = "mc-llm-chat-emotion-now";
    const EMOTION_ROWS = ".mc-llm-emotion-choice, .mc-llm-emotion-delete, .mc-llm-emotion-mode";
    const THREAD_AT = "mc-llm-chat-thread-at";
    const THREAD_NOW = "mc-llm-chat-thread-now";
    const THREAD_ROWS = ".mc-llm-thread-open, .mc-llm-thread-star";
    let rowsWired = false;

    function nominateTo(boxId, buttonId, value) {
        const box = byId(boxId);
        if (!box) return false;
        const field = box.tagName === "TEXTAREA" || box.tagName === "INPUT"
            ? box : box.querySelector("textarea, input");
        if (!field) return false;
        field.value = JSON.stringify(value);
        field.dispatchEvent(new Event("input", {bubbles: true}));
        window.setTimeout(function () { press(buttonId); }, 0);
        return true;
    }

    function nominateEmotion(what, line) {
        return nominateTo(EMOTION_AT, EMOTION_NOW, {do: what, line: line});
    }

    function nominateThread(what, character, thread) {
        return nominateTo(THREAD_AT, THREAD_NOW, {do: what, character: character, thread: thread});
    }

    function onRowClick(event) {
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        const thread = target.closest(THREAD_ROWS);
        if (thread) {
            if (thread.disabled) return;
            const opens = !thread.classList.contains("mc-llm-thread-star");
            nominateThread(opens ? "open" : "star",
                           thread.getAttribute("data-character") || "",
                           thread.getAttribute("data-thread") || "");
            // The thread opened is what the top of the pop-up shows: back there.
            if (opens) goHome();
            return;
        }
        const row = target.closest(EMOTION_ROWS);
        if (!row || row.disabled) return;
        if (row.classList.contains("mc-llm-emotion-mode")) {
            // The way every thread's emotion steers: system prompt or prefill.
            nominateEmotion("mode", row.getAttribute("data-emotion-mode") || "");
        } else {
            nominateEmotion(row.classList.contains("mc-llm-emotion-delete") ? "delete"
                : "choose", row.getAttribute("data-emotion") || "");
        }
    }

    function wireRows() {
        if (rowsWired) return;
        rowsWired = true;
        document.addEventListener("click", onRowClick);
    }

    // -- a tap outside a sheet puts it away ------------------------------- //

    // "I need the pop ups in LLM studio to close when i tap outside of them"
    // (2026-11-06). The pop-ups are LLM Studio's sheets (mc_llm_overlays): the
    // shell's Workspace and Model and runtime, and Conversation's one pop-up.
    // Each closes by its own button -- a shell sheet's ✕, the pop-up's ‹ Back
    // -- whose handler answers for every surface at once
    // (mc_llm_overlays.showing), so a tap outside presses that button as a
    // person would, and nothing about which sheet shows is decided here.
    //
    // A tap is what the Forge Assistant's Tap Outside to Close calls one
    // (docs/22 §3.42, §3.45): a primary press of the first button, trusted,
    // let go within SHEET_TAP_SLOP pixels of where it went down, and not
    // cancelled -- the browser cancels a press it takes for a scroll. And, as
    // there, the first tap outside does only that: the press is taken from the
    // page as it goes down (no focus, no selection, nothing under it pressed)
    // and the click after it too, so a tap beside a sheet does not also open a
    // message's action row or switch a tab. A pan is never the press's to
    // take (cancelling a pointerdown stops no scroll), and a press on a scroll
    // bar is not taken at all.
    //
    // Outside is anywhere on the page but the sheet while LLM Studio is the
    // tab on screen: on a phone a sheet covers the whole workspace, so what is
    // left to tap is the page around it. Not outside: the bars that open the
    // sheets (their own handlers toggle them, and a close pressed as well
    // would open one again), the Forge Assistant -- exempt both ways, as
    // mc_llm_overlays says -- and any dialog or editor drawn over the page.
    const SHEET_TAP_SLOP = 16;
    const SHEET_TRAIL_MS = 1000;
    const STUDIO_ROOT = "mc-llm-studio";
    const SHEET_CLOSE = ".mc-llm-sheet-head .mc-llm-sheet-back, .mc-llm-sheet-head .mc-llm-icon-button";
    const NOT_OUTSIDE = [
        ".mc-llm-chat-header", "#mc-llm-shellbar",
        ".forge-assistant", ".forge-assistant-panel", ".forge-assistant-launcher",
        "dialog", "[role='dialog']", "[aria-modal='true']", ".toast-wrap", ".mc-lv", ".mc-lv-scrim",
    ].join(", ");
    let sheetPress = null;
    let sheetTrailUntil = 0;
    let sheetTapsWired = false;

    function drawn(node) {
        if (!node || typeof node.getClientRects !== "function" || !node.getClientRects().length) return false;
        try {
            return window.getComputedStyle(node).visibility !== "hidden";
        } catch (error) {
            return true;
        }
    }

    // The sheet on screen, if one is: there is only ever one (mc_llm_overlays).
    function openSheet() {
        const studio = byId(STUDIO_ROOT);
        if (!drawn(studio)) return null;
        const sheets = studio.querySelectorAll(".mc-llm-sheet");
        for (let i = 0; i < sheets.length; i += 1) {
            if (drawn(sheets[i])) return sheets[i];
        }
        return null;
    }

    // A press on a scroll bar -- the page's or a box's -- is a scroll, not a tap.
    function onScrollbar(event) {
        const page = document.documentElement;
        if (page && (event.clientX >= page.clientWidth || event.clientY >= page.clientHeight)) return true;
        let node = event.target;
        while (node && node.nodeType === 1) {
            if (node.scrollHeight > node.clientHeight || node.scrollWidth > node.clientWidth) {
                const box = node.getBoundingClientRect();
                const right = box.left + node.clientLeft + node.clientWidth;
                const bottom = box.top + node.clientTop + node.clientHeight;
                if ((event.clientX >= right && event.clientX <= box.right)
                        || (event.clientY >= bottom && event.clientY <= box.bottom)) {
                    return true;
                }
            }
            node = node.parentElement;
        }
        return false;
    }

    function take(event) {
        event.preventDefault();
        event.stopPropagation();
        if (typeof event.stopImmediatePropagation === "function") event.stopImmediatePropagation();
    }

    function inRoomBar(event) {
        const path = typeof event.composedPath === "function" ? event.composedPath() : [];
        return path.some(function (node) {
            return !!(node && node.getAttribute && node.getAttribute("data-mc-llm-bar") !== null);
        });
    }

    function closeSheet(sheet) {
        const button = sheet && sheet.querySelector(SHEET_CLOSE);
        if (!button || button.disabled || !drawn(sheet)) return false;
        button.click();
        return true;
    }

    function onSheetDown(event) {
        if (!event.isTrusted) return;
        // A new press ends the last one's trail: a tap that made no click (a
        // finger that strayed) must not cost the next tap its click.
        sheetTrailUntil = 0;
        if (event.isPrimary === false || event.button !== 0) return;
        const sheet = openSheet();
        if (!sheet) return;
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        if (sheet.contains(target) || target.closest(NOT_OUTSIDE)) return;
        // Conversation+'s top bar carries LLM Studio's own ☰ and model chip, inside its
        // room's shadow root: a press there opens or closes the sheet itself.
        if (inRoomBar(event)) return;
        if (onScrollbar(event)) return;
        sheetPress = {id: event.pointerId, x: event.clientX, y: event.clientY, sheet: sheet};
        take(event);
    }

    function onSheetUp(event) {
        if (!sheetPress || event.pointerId !== sheetPress.id) return;
        const press = sheetPress;
        sheetPress = null;
        take(event);
        sheetTrailUntil = Date.now() + SHEET_TRAIL_MS;
        const moved = Math.hypot(event.clientX - press.x, event.clientY - press.y);
        if (moved <= SHEET_TAP_SLOP) closeSheet(press.sheet);
    }

    function onSheetCancel(event) {
        if (sheetPress && event.pointerId === sheetPress.id) sheetPress = null;
    }

    // What follows a taken press -- a mouse's own events, a long press's
    // context menu, the click -- is the press's too, until the click or the
    // trail's end. Only the browser's: a click the page makes (a Gradio
    // button pressed by a script, the close pressed above) is never held.
    function onSheetTrail(event) {
        if (!event.isTrusted) return;
        if (!sheetPress && Date.now() > sheetTrailUntil) return;
        take(event);
        if (event.type === "click") sheetTrailUntil = 0;
    }

    function wireSheetTaps() {
        if (sheetTapsWired) return;
        sheetTapsWired = true;
        window.addEventListener("pointerdown", onSheetDown, true);
        window.addEventListener("pointerup", onSheetUp, true);
        window.addEventListener("pointercancel", onSheetCancel, true);
        ["click", "mousedown", "mouseup", "contextmenu"].forEach(function (type) {
            window.addEventListener(type, onSheetTrail, true);
        });
    }

    // -- how full the context is -------------------------------------------- //

    // The thread's context meter (mc_llm_window): Python draws it into a hidden
    // box, and it is shown here at the right end of the status line -- where
    // "Replying…" and "Ready." are -- quiet numbers, "4,401 / 8,192"
    // (2026-11-09: "make it something subtle, like where the status message
    // is"). It is asked for again through a hidden button whenever the line
    // changes: a reply ending, a thread opened, a trim. One request a change,
    // never a poll. A press on it opens the Conversation pop-up at its Context
    // section, where it can be trimmed or compacted.
    const CONTEXT_SOURCE = "mc-llm-chat-context";
    const CONTEXT_NOW = "mc-llm-chat-context-now";
    const CONTEXT_STATUS = "mc-llm-chat-status";
    const CONTEXT_CHIP = "mc-llm-chat-to-conversation";
    const CONTEXT_SHEET = "mc-llm-chat-conversation";
    const CONTEXT_SHOWN = "mc-llm-context-shown";
    const CONTEXT_ASK_MS = 400;
    const CONTEXT_WAY = ["top", "more", "context"];
    let contextAsk = 0;

    function showContext() {
        const source = byId(CONTEXT_SOURCE);
        const status = byId(CONTEXT_STATUS);
        if (!source || !status) return null;
        const reading = source.querySelector(".mc-llm-context");
        let shown = status.querySelector("." + CONTEXT_SHOWN);
        if (!reading || !reading.textContent.trim()) {
            if (shown) shown.remove();
            return null;
        }
        if (!shown) {
            shown = document.createElement("button");
            shown.type = "button";
            shown.className = CONTEXT_SHOWN;
            shown.addEventListener("click", function (event) {
                event.preventDefault();
                openContext();
            });
            status.appendChild(shown);
        }
        const text = reading.textContent.trim();
        if (shown.textContent !== text) shown.textContent = text;
        const title = reading.getAttribute("title") || "";
        if (shown.title !== title) {
            shown.title = title;
            shown.setAttribute("aria-label", "Context: " + title);
        }
        const state = reading.getAttribute("data-state") || "ok";
        if (shown.getAttribute("data-state") !== state) shown.setAttribute("data-state", state);
        return shown;
    }

    function askContext() {
        window.clearTimeout(contextAsk);
        contextAsk = window.setTimeout(function () { press(CONTEXT_NOW); }, CONTEXT_ASK_MS);
    }

    // Whether a change to the status line was only one of the two things this
    // script keeps on it -- the meter, and the seconds a busy line counts --
    // rather than a new line. The seconds change once a second while a reply
    // is written, and are no reason to ask again.
    const CONTEXT_OWN = [CONTEXT_SHOWN, "mc-llm-busy-elapsed"];

    function own(node) {
        const element = node && node.nodeType === 1 ? node : node && node.parentElement;
        return !!(element && element.classList
                  && CONTEXT_OWN.some(function (name) { return element.classList.contains(name); }));
    }

    function meterOnly(mutations) {
        return mutations.every(function (mutation) {
            if (own(mutation.target)) return true;
            const nodes = Array.prototype.slice.call(mutation.addedNodes || [])
                .concat(Array.prototype.slice.call(mutation.removedNodes || []));
            return nodes.length > 0 && nodes.every(own);
        });
    }

    // The pop-up opened -- or, open, taken -- to More, then Context: a press
    // on the chip comes back to the top of the pop-up, and the steps are then
    // put there at once, so ‹ More and ‹ Conversation lead back the way a
    // person would have come.
    function openContext() {
        if (!drawn(byId(CONTEXT_SHEET))) press(CONTEXT_CHIP);
        stepsTo(CONTEXT_WAY);
    }

    function wireContext() {
        const source = byId(CONTEXT_SOURCE);
        const status = byId(CONTEXT_STATUS);
        if (!source || !status || status.dataset.mcLlmContext === "1") return;
        status.dataset.mcLlmContext = "1";
        new MutationObserver(function () { showContext(); })
            .observe(source, {childList: true, subtree: true, characterData: true, attributes: true});
        new MutationObserver(function (mutations) {
            if (meterOnly(mutations)) return;
            showContext();
            askContext();
        }).observe(status, {childList: true, subtree: true, characterData: true});
        showContext();
        askContext();
    }

    // -- the pictures your next message carries ----------------------------- //

    // The thread's earlier pictures that go with the next message, said in a
    // few quiet words in the composer's tools row (mc_llm_chat_panel.
    // _pictures_strip, drawn with the meter from one reading) where a strip of
    // their thumbnails stood over the composer (2026-12-07: "Images that are
    // previous in the conversation dont need that wide strip line. Maybe a
    // very subtle hint somewhere that says "All previous images included"").
    // A press opens the Conversation pop-up at its top, with the pictures'
    // card in view: the choice, and Stop showing, which puts them out of
    // view, are there; its Stop showing and Show again are the pop-up's own
    // `data-mc-press`.
    const PICTURES_STRIP = "mc-llm-chat-pictures";
    const PICTURES_CARD = "mc-llm-chat-pictures-choice";
    // The card watched for six seconds after the press, a look a tenth of a
    // second: long enough for Gradio's answers to the press to be drawn.
    const PICTURES_TRIES = 60;
    const PICTURES_TRY_MS = 100;
    // The pop-up's top screen, whose height changes as its cards are drawn.
    const PICTURES_SCREEN = "mc-llm-chat-screen-top";
    // What says the reader has taken the pop-up's scroll for themselves.
    const READER_TAKES = ["wheel", "touchstart", "pointerdown", "keydown"];
    let picturesWired = false;
    let picturesReveal = null;

    function onPicturesClick(event) {
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        const hint = byId(PICTURES_STRIP);
        if (!hint || !hint.contains(target) || !target.closest("button")) return;
        event.preventDefault();
        openPictures();
    }

    function openPictures() {
        if (!drawn(byId(CONTEXT_SHEET))) press(CONTEXT_CHIP);
        stepsTo(["top"]);
        revealPictures();
    }

    // Where the card is in the pop-up's scrolled content, read off the screen:
    // its offsets are its screen's, not the pop-up's.
    function placeOf(card, sheet) {
        const at = card.getBoundingClientRect();
        const frame = sheet.getBoundingClientRect();
        return {top: (sheet.scrollTop || 0) + at.top - frame.top, height: at.height};
    }

    // The card in view by the smallest move -- the in-view rule's own -- and
    // whether it already was.
    function showCard(card, sheet) {
        const wanted = sectionScroll(placeOf(card, sheet),
                                     {scrollTop: sheet.scrollTop || 0,
                                      clientHeight: sheet.clientHeight});
        if (wanted === null) return true;
        sheet.scrollTop = wanted;
        return false;
    }

    // The pictures' card brought into view and kept there while the pop-up is
    // drawn. Gradio draws the screen's cards after the press, and answers to
    // the press can land a second later, so a card scrolled to once was pushed
    // back out (the live check on real Gradio 4.40: the card shown, then the
    // screen drawn shorter and the scroll clamped under it; a first build that
    // stopped watching once the pop-up had kept its size for 300 ms stopped
    // before the last answer). Watched for PICTURES_TRIES looks, and before
    // the browser paints whenever the screen changes size -- unless the reader
    // scrolls, presses or types in the pop-up, or it closes or leaves its top
    // screen: the scroll is theirs from then on.
    function revealPictures() {
        if (picturesReveal) picturesReveal();
        const sheet = byId(CONTEXT_SHEET);
        let looks = 0;
        let seen = false;
        let ended = false;
        let watcher = null;
        const end = function () {
            if (ended) return;
            ended = true;
            if (picturesReveal === end) picturesReveal = null;
            if (watcher) watcher.disconnect();
            if (sheet) {
                READER_TAKES.forEach(function (type) {
                    sheet.removeEventListener(type, end, true);
                });
            }
        };
        picturesReveal = end;
        if (sheet) {
            READER_TAKES.forEach(function (type) {
                sheet.addEventListener(type, end, {capture: true, passive: true});
            });
        }
        const show = function () {
            if (ended) return;
            const holder = byId(CONTEXT_SHEET);
            const open = !!holder && drawn(holder);
            if (seen && (!open || screenNow() !== "top")) {
                end();
                return;
            }
            seen = seen || open;
            const card = byId(PICTURES_CARD);
            if (open && card && drawn(card)) showCard(card, holder);
        };
        const look = function () {
            if (ended) return;
            show();
            looks += 1;
            if (looks < PICTURES_TRIES) window.setTimeout(look, PICTURES_TRY_MS);
            else end();
        };
        const screen = byId(PICTURES_SCREEN);
        if (screen && typeof window.ResizeObserver === "function") {
            watcher = new window.ResizeObserver(show);
            watcher.observe(screen);
        }
        window.setTimeout(look, 0);
    }

    function wirePictures() {
        if (picturesWired) return;
        picturesWired = true;
        document.addEventListener("click", onPicturesClick);
    }

    function attempt(what, run) {
        try {
            run();
        } catch (error) {
            console.error("Model Chain: LLM Studio could not " + what, error);
            // And the extension's log (mc_shown.js), once: a tab that did
            // not wire is a tab that draws wrong with nothing said.
            try {
                const shown = window.mcShown;
                if (shown && typeof shown.caught === "function") {
                    shown.caught("LLM Studio could not " + what, error, "LLM Studio");
                }
            } catch (ignored) { /* the log is never a second failure */ }
        }
    }

    function wire() {
        attempt("hide the footer", hideFooter);
        attempt("wire the attachment pickers", function () { PICKERS.forEach(wirePicker); });
        attempt("offer a video from the paperclip", wireVideo);
        attempt("hold a Send while its picture uploads", wireHolds);
        attempt("show the RAM disk notice's chip", wireRamDisk);
        attempt("wire the composers", function () { PANELS.forEach(wireComposer); });
        attempt("give the edit row and Start reply with their keys", function () {
            CONVERSATION_ACTIONS.forEach(wireComposer);
        });
        attempt("follow the transcript", wireTranscript);
        attempt("draw the action rows", wireBubbles);
        attempt("keep the sheets in view", wireSheets);
        attempt("step through the Conversation pop-up", wireScreens);
        attempt("close a sheet on a tap outside it", wireSheetTaps);
        attempt("edit in the send box's place", wireEditRow);
        attempt("wire the pop-up's rows", wireRows);
        attempt("count the seconds", function () { watchActivity(); tick(); });
        attempt("show how full the context is", wireContext);
        attempt("open the pictures from the composer", wirePictures);
        attempt("size the conversation's text", wireTextSizes);
        attempt("open the video descriptions", wireLibrary);
        attempt("fit the workspace", function () { watchWindow(); fit(); });
    }

    // The tab's contents are rebuilt on some UI updates, so the wiring is
    // re-applied rather than installed once. Each wiring is idempotent through
    // the dataset flags above, so re-running it costs a query and nothing else.
    if (typeof onUiLoaded === "function") {
        onUiLoaded(wire);
    } else if (document.readyState !== "loading") {
        wire();
    } else {
        document.addEventListener("DOMContentLoaded", wire);
    }

    if (typeof onAfterUiUpdate === "function") {
        onAfterUiUpdate(wire);
    }
})();
