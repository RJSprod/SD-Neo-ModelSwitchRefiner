// Model Chain -- the conversation's text sizes.
//
// Asked for on 2026-12-06, of the Conversation tab: "I want the conversation
// view to have a scroll bar just like that one we added to the gear icon in
// the text to image / image to image prompt input pop up ... I should be able
// to not only resize the text in the conversation, but resize the text in the
// input field i use to send ... my big problem right now is font size and text
// editing, because its so small right now."
//
// So two sizes, each a slider drawn as the prompt editor's is (mc_sheet.js's
// `textSizer`: a small A, the range, a large A, 12 to 40 pixels), kept in this
// browser per view and per kind:
//
//   messages   the words of every message in the transcript
//   typing     the words being typed: the send box, and the message editor's
//              box when a message is edited (mc_message_editor.js `textSize`)
//
// LLM Studio's Conversation tab draws them under its Aa button
// (javascript/llm_studio.js), the Forge Assistant's panel in its ⋯ menu
// (javascript/forge_assistant.js); each says where a size goes, as custom
// properties on its own root, and this file only keeps the numbers and draws
// the rows. Nothing here is sent anywhere: a size is how this browser shows a
// conversation, not something about the conversation.
//
// A size not chosen is 0, and 0 means the page's own: the theme's, or the
// Settings page's Conversation text size where it reaches. Reset puts both
// back to that.
//
//   window.mcTextSize.kept(view, kind)       -> pixels, or 0
//   window.mcTextSize.keep(view, kind, size) -> the size kept (0 forgets it)
//   window.mcTextSize.rows({view, kinds, apply, drawn, onReset})
//                                            -> an element with a row per kind
//
// Forge loads this after the scripts that use it, so they ask for
// `window.mcTextSize` when they draw, never when they load.

(function () {
    "use strict";

    const KEY = "mc-text-size:";
    const MIN = 12;
    const MAX = 40;
    const NAMES = {messages: "Messages", typing: "Typing"};
    const TITLES = {
        messages: "The size of the words in every message",
        typing: "The size of the words you type: the send box and the edit pop-up",
    };

    function make(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function storage() {
        try {
            return window.localStorage || null;
        } catch (error) {
            return null;
        }
    }

    function valid(size) {
        const pixels = Math.round(Number(size));
        return Number.isFinite(pixels) && pixels >= MIN && pixels <= MAX ? pixels : 0;
    }

    // What this page has chosen, whatever the browser's storage did with it:
    // a browser that keeps nothing (a private window, a full quota) still has
    // the size for as long as the page is open, and says the same size it
    // shows.
    const chosen = {};

    /** The size this browser keeps for ``kind`` in ``view``, or 0. */
    function kept(view, kind) {
        const key = KEY + view + ":" + kind;
        if (Object.prototype.hasOwnProperty.call(chosen, key)) return chosen[key];
        const store = storage();
        if (!store) return 0;
        let found = null;
        try {
            found = store.getItem(key);
        } catch (error) {
            return 0;
        }
        return found === null ? 0 : valid(found);
    }

    /** Keep ``size`` for ``kind`` in ``view``; 0, or anything outside the
     *  range, forgets it. Answers what is kept now. */
    function keep(view, kind, size) {
        const key = KEY + view + ":" + kind;
        const pixels = valid(size);
        chosen[key] = pixels;
        const store = storage();
        if (store) {
            try {
                if (pixels) store.setItem(key, String(pixels));
                else store.removeItem(key);
            } catch (error) { /* this page keeps it until it is reloaded */ }
        }
        return pixels;
    }

    /**
     * A row per kind, each a slider, and Reset under them.
     *
     *   view      whose sizes: "llm-studio", "panel"
     *   kinds     which, in order: ["messages", "typing"]
     *   apply(kind, size)   told the size at once and on every move; 0 is the
     *                       page's own
     *   drawn(kind)         the size the page shows now, for a slider with no
     *                       size kept to start from
     */
    function rows(options) {
        options = options || {};
        const view = String(options.view || "");
        const kinds = (options.kinds || ["messages", "typing"])
            .filter((kind) => Object.prototype.hasOwnProperty.call(NAMES, kind));
        const apply = typeof options.apply === "function" ? options.apply : () => undefined;
        const drawn = typeof options.drawn === "function" ? options.drawn : () => 0;
        const group = make("div", "mc-text-size");
        group.setAttribute("role", "group");
        group.setAttribute("aria-label", "Text size");
        const ranges = {};
        const values = {};
        const shown = (kind) => {
            const size = kept(view, kind) || valid(drawn(kind)) || 16;
            ranges[kind].value = String(Math.min(MAX, Math.max(MIN, size)));
            const said = kept(view, kind) ? size + " px" : "Default";
            values[kind].textContent = said;
            ranges[kind].setAttribute("aria-valuetext", kept(view, kind)
                ? size + " pixels" : "the page's own size");
        };
        kinds.forEach((kind) => {
            const row = make("label", "mc-text-size-row");
            row.dataset.kind = kind;
            row.title = TITLES[kind];
            row.appendChild(make("span", "mc-text-size-name", NAMES[kind]));
            const small = make("span", "mc-text-size-small", "A");
            const large = make("span", "mc-text-size-large", "A");
            small.setAttribute("aria-hidden", "true");
            large.setAttribute("aria-hidden", "true");
            const range = make("input", "mc-text-size-range");
            range.type = "range";
            range.min = String(MIN);
            range.max = String(MAX);
            range.step = "1";
            range.setAttribute("aria-label", NAMES[kind] + " text size");
            const value = make("span", "mc-text-size-value");
            ranges[kind] = range;
            values[kind] = value;
            range.addEventListener("input", () => {
                const size = keep(view, kind, range.value);
                if (!size) return;
                apply(kind, size);
                shown(kind);
            });
            row.appendChild(small);
            row.appendChild(range);
            row.appendChild(large);
            row.appendChild(value);
            group.appendChild(row);
            shown(kind);
        });
        const reset = make("button", "mc-text-size-reset", "Reset");
        reset.type = "button";
        reset.title = "Back to the page's own sizes";
        reset.addEventListener("click", () => {
            kinds.forEach((kind) => {
                keep(view, kind, 0);
                apply(kind, 0);
                shown(kind);
            });
            if (typeof options.onReset === "function") options.onReset();
        });
        group.appendChild(reset);
        return group;
    }

    window.mcTextSize = {MIN, MAX, kept, keep, rows, valid};
})();
