// LLM Studio's Setup: Change… on a row of the device/file table, and Move… on a
// model in a folder.
//
// Both are plain HTML buttons Python draws inside the Setup's HTML blocks
// (mc_llm_setup_panel.table_html and folders_html), because a row of a table
// is not somewhere Gradio can put a component. A press writes what it is about
// into one hidden box -- {"action": "change", "place": "card:0"} or
// {"action": "move", "key": "..."} -- and presses one hidden button, the way
// llm_studio.js nominates a message's actions; Python reads the nomination
// against what is on disk now and opens the tier picker or the move panel.
//
// One delegated listener on the document, added once. Nothing here runs on
// Forge's after-update callbacks, and nothing is written into the page but the
// hidden box's value.
(function () {
    "use strict";

    if (window.mcLlmSetup) return;

    const BOX = "mc-llm-setup-nominee";
    const BUTTON = "mc-llm-setup-nominate";
    const STUDIO = "mc-llm-studio";

    function root() {
        const app = typeof gradioApp === "function" ? gradioApp() : document;
        return app || document;
    }

    function byId(id) {
        return root().querySelector("#" + id);
    }

    function press(id) {
        const holder = byId(id);
        if (!holder) return false;
        // Gradio wraps a Button in an element carrying the id; the button
        // itself is inside it, and sometimes *is* it.
        const button = holder.tagName === "BUTTON" ? holder : holder.querySelector("button");
        if (!button || button.disabled) return false;
        button.click();
        return true;
    }

    // What a press is about, or null for a press on anything else.
    function payloadOf(target) {
        if (!target || typeof target.closest !== "function") return null;
        if (!target.closest("#" + STUDIO)) return null;
        const change = target.closest(".mc-llm-setup-change[data-place]");
        if (change) {
            const place = change.getAttribute("data-place") || "";
            return place ? {action: "change", place: place} : null;
        }
        const move = target.closest(".mc-llm-setup-move[data-key]");
        if (move) {
            const key = move.getAttribute("data-key") || "";
            return key ? {action: "move", key: key} : null;
        }
        return null;
    }

    function nominate(payload) {
        const box = byId(BOX);
        if (!box) return false;
        const field = box.tagName === "TEXTAREA" || box.tagName === "INPUT"
            ? box : box.querySelector("textarea, input");
        if (!field) return false;
        field.value = JSON.stringify(payload);
        field.dispatchEvent(new Event("input", {bubbles: true}));
        // After the input event, so the box's value rides in the same request
        // as the press.
        window.setTimeout(function () { press(BUTTON); }, 0);
        return true;
    }

    function onClick(event) {
        const payload = payloadOf(event.target);
        if (!payload) return;
        event.preventDefault();
        nominate(payload);
    }

    document.addEventListener("click", onClick);

    window.mcLlmSetup = {payloadOf: payloadOf, nominate: nominate};
})();
