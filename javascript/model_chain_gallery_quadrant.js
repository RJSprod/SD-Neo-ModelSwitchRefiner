// Model Chain -- Gallery Quadrant.
//
// The user's own sd-gallery-quadrant extension, carried in as it was so that
// one extension is installed instead of two (mc_gallery_quadrant.py says why
// and what changed). It splits the gallery preview image into five
// interaction zones:
//
//   ┌───────────┬───────────┬───────────┐
//   │⬇ Download │  ✕ Unfocus│  💾 Save  │
//   ├─────────────────┬─────────────────┤
//   │     ◀ Prev      │      Next ▶     │
//   └─────────────────┴─────────────────┘
//
// Enable/disable via Settings → Model Chain: Gallery Quadrant. The one
// change from the standalone: the top-left zone's destination is a setting
// there -- the browser's downloads, as before, or a folder on this machine
// that the WebUI writes the picture into over a route of this extension's
// (ROUTE below); the zone then says "⬇ Folder" and shows what happened.
//
// The class names and the data markers are the standalone's: a page where it
// is still enabled draws one overlay, because whichever script reaches a
// gallery first marks it and the other skips it.
//
// The second change, 2026-12-01: on a wide preview with a mouse the five
// zones are a PAD at one side of the picture rather than the whole of it --
// "the gallery buttons overlay ... was never meant for that wide of a page
// ... allow the user to drag the section of buttons that lives as the
// overlay from side left or right side, it doesnt need to be full width"
// (the gallery alone, its settings column in the Forge Assistant's panel).
// See "The pad" below.

(function () {
    "use strict";

    var HINT_DURATION_MS      = 500;
    var HIGHLIGHT_DURATION_MS = 250;
    var REFUSED_DURATION_MS   = 600;

    // The options Python registers (mc_gallery_quadrant.py).
    var OPT_ENABLED     = "model_chain_gallery_quadrant";
    var OPT_DESTINATION = "model_chain_gallery_quadrant_destination";
    var DESTINATION_FOLDER = "A folder on this machine";
    var ROUTE = "/model-chain/gallery-quadrant/save";

    var ZONE_TL = 0;
    var ZONE_TM = 1;
    var ZONE_TR = 2;
    var ZONE_BL = 3;
    var ZONE_BR = 4;

    var TITLE_DOWNLOAD = "⬇ Download";
    var TITLE_FOLDER   = "⬇ Folder";

    // The pad (see "The pad" below). A preview at least PAD_FROM_PX wide and
    // PAD_ASPECT times as wide as it is tall -- the gallery alone across the
    // window, not the split view's column -- with a mouse.
    var OPT_PAD      = "model_chain_gallery_quadrant_pad";
    var PAD_FROM_PX  = 900;
    var PAD_ASPECT   = 1.5;
    var PAD_INSET    = 8;
    var PAD_SIDE_KEY = "mc-gallery-quadrant:pad-side";
    var MOUSE        = "(hover: hover) and (pointer: fine)";
    // A press on the grip that moves this far is a drag; less is a click,
    // which sends the pad to the other side.
    var DRAG_PX      = 4;
    // The click a drag ends with arrives this soon after it, and is the drag's.
    var DRAG_CLICK_MS = 400;

    function setting(name, fallback) {
        try {
            if (typeof opts === "undefined" || opts === null) return fallback;
            var value = opts[name];
            return value === undefined || value === null ? fallback : value;
        } catch (error) {
            return fallback;
        }
    }

    function enabled() {
        return !!setting(OPT_ENABLED, true) && !setting("js_modal_lightbox", false);
    }

    function savesToFolder() {
        return setting(OPT_DESTINATION, "") === DESTINATION_FOLDER;
    }

    // ------------------------------------------------------------------ //
    //  Browser download (top-left, the browser's downloads)
    // ------------------------------------------------------------------ //
    function galleryDownloadToBrowser(imgSrc) {
        fetch(imgSrc)
            .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.blob(); })
            .then(function (blob) {
                var url = URL.createObjectURL(blob);
                var a = document.createElement("a");
                a.href = url;
                a.download = imgSrc.split("?")[0].split("/").pop() || "image.png";
                a.style.display = "none";
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
            })
            .catch(function (e) { console.error("[GQA] download failed:", e); });
    }

    // ------------------------------------------------------------------ //
    //  Save to the folder (top-left, a folder on this machine)
    //  The page posts the preview's src -- a Gradio file URL -- and the server
    //  finds the file it names under Forge's output folders and copies it into
    //  the folder the settings name. The tap shows nothing but the zone's own
    //  flash, as Forge's Save in the top-right zone does ("I don't want there
    //  to be any dialogue when I tap, I just want the transparent tap
    //  indication"); a refusal tints the zone red for a moment and its reason
    //  goes to the console.
    // ------------------------------------------------------------------ //
    function gallerySaveToFolder(imgSrc, galleryEl) {
        var cell = galleryEl.querySelector(".gqa-overlay .gqa-tl");
        return fetch(ROUTE, {
            method: "POST",
            credentials: "same-origin",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({src: imgSrc}),
        }).then(function (r) {
            return r.json().catch(function () { return {}; }).then(function (body) {
                if (r.ok && body && body.ok) return;
                var reason = (body && body.error) || ("HTTP " + r.status);
                console.error("[GQA] save to folder refused:", reason);
                showRefused(cell);
            });
        }).catch(function (e) {
            console.error("[GQA] save to folder failed:", e);
            showRefused(cell);
        });
    }

    function showRefused(cell) {
        if (!cell) return;
        cell.classList.add("gqa-refused-visible");
        if (cell.gqaRefusedTimer) clearTimeout(cell.gqaRefusedTimer);
        cell.gqaRefusedTimer = setTimeout(function () {
            cell.gqaRefusedTimer = null;
            cell.classList.remove("gqa-refused-visible");
        }, REFUSED_DURATION_MS);
    }

    // ------------------------------------------------------------------ //
    //  Exit preview (top-middle)
    //  Gradio 4.40 Gallery.svelte: handle_click(i) sets selected = selected===i ? null : i
    //  So clicking the already-selected thumbnail button toggles it to null → grid view.
    //  selected_gallery_button() (defined in ui.js) returns that element.
    //  NOTE: do NOT dispatch any synthetic keyboard events here — global keydown
    //  listeners in edit-attention.js / edit-order.js call composedPath() on synthetic
    //  events and crash with "target.matches is not a function".
    // ------------------------------------------------------------------ //
    function galleryExitPreview(galleryEl) {
        // Gradio 4.40 renders a button[aria-label="Clear"] inside the gallery
        // when in preview mode. Clicking it returns to the grid view.
        var clearBtn = galleryEl.querySelector("button[aria-label='Clear']");
        if (clearBtn) {
            clearBtn.click();
        }
    }

    // ------------------------------------------------------------------ //
    //  Zone index
    // ------------------------------------------------------------------ //
    function zoneAt(relX, relY, width, height) {
        var isTop = relY < height / 2;
        if (isTop) {
            var third = width / 3;
            if (relX < third)     return ZONE_TL;
            if (relX < third * 2) return ZONE_TM;
            return ZONE_TR;
        }
        return relX < width / 2 ? ZONE_BL : ZONE_BR;
    }

    function getZoneIndex(evt, imageButton) {
        // Use the image-button rect (the actual image area, excluding icon-buttons overlay)
        var rect = imageButton.getBoundingClientRect();
        return zoneAt(evt.clientX - rect.left, evt.clientY - rect.top, rect.width, rect.height);
    }

    // ------------------------------------------------------------------ //
    //  Action dispatcher
    // ------------------------------------------------------------------ //
    function galleryZoneAction(evt, imageButton, galleryEl) {
        zoneAction(getZoneIndex(evt, imageButton), imageButton, galleryEl);
    }

    function zoneAction(zone, imageButton, galleryEl) {
        if (zone === ZONE_TL) {
            var img = imageButton && imageButton.querySelector("img");
            if (!img) return;
            if (savesToFolder()) gallerySaveToFolder(img.src, galleryEl);
            else galleryDownloadToBrowser(img.src);
        } else if (zone === ZONE_TM) {
            galleryExitPreview(galleryEl);
        } else if (zone === ZONE_TR) {
            saveImage();
        } else if (zone === ZONE_BL) {
            modalImageSwitch(-1);
        } else {
            modalImageSwitch(1);
        }
    }

    // ------------------------------------------------------------------ //
    //  Per-gallery delegated click listener
    // ------------------------------------------------------------------ //
    function findImageButton(target, galleryEl) {
        // Returns the BUTTON.image-button inside button.preview if the click
        // landed on the image area. Returns null if the click was on:
        //   - a thumbnail (inside .thumbnails or .grid-wrap)
        //   - the icon-buttons overlay (Gradio's own Download/Clear icons)
        //   - anything outside button.preview
        var iconButtons = galleryEl.querySelector(".icon-buttons");
        if (iconButtons && iconButtons.contains(target)) return null; // let Gradio handle

        var thumbnails = galleryEl.querySelector(".thumbnails");
        if (thumbnails && thumbnails.contains(target)) return null;

        var gridWrap = galleryEl.querySelector(".grid-wrap");
        if (gridWrap && gridWrap.contains(target)) return null;

        // Walk up to find BUTTON.image-button inside button.preview
        var el = target;
        while (el && el !== galleryEl) {
            if (el.tagName === "BUTTON" && el.classList.contains("image-button")) return el;
            el = el.parentElement;
        }
        return null;
    }

    function attachGalleryListener(galleryEl) {
        if (galleryEl.dataset.gqaAttached) return;
        galleryEl.dataset.gqaAttached = true;
        // This copy's listener, which reads the pad; the standalone's reads
        // only the whole preview, so a pad is drawn only under this one.
        galleryEl.dataset.gqaPads = "1";
        galleryEl.addEventListener("click", function (evt) {
            if (!enabled())       return;
            if (evt.button !== 0) return;
            if (padClick(evt, galleryEl)) return;
            var imageBtn = findImageButton(evt.target, galleryEl);
            if (!imageBtn) return;
            evt.preventDefault();
            evt.stopPropagation();
            evt.stopImmediatePropagation();
            galleryZoneAction(evt, imageBtn, galleryEl);
        }, true);
    }

    // ------------------------------------------------------------------ //
    //  Overlay: titles flash on gallery entry
    // ------------------------------------------------------------------ //
    function setupOverlayHints(previewButton, overlay) {
        var timer = null, showing = false, armed = true;
        previewButton.addEventListener("mouseenter", function () {
            if (!armed || showing) return;
            showing = true; armed = false;
            overlay.classList.add("gqa-titles-visible");
            timer = setTimeout(function () {
                overlay.classList.remove("gqa-titles-visible");
                showing = false; timer = null;
            }, HINT_DURATION_MS);
        });
        previewButton.addEventListener("mouseleave", function () {
            armed = true;
            if (timer) { clearTimeout(timer); timer = null; }
            overlay.classList.remove("gqa-titles-visible");
            showing = false;
        });
    }

    // ------------------------------------------------------------------ //
    //  Overlay: cell highlight flashes on zone entry (tracked via mousemove)
    // ------------------------------------------------------------------ //
    function setupCellHighlights(previewButton, cells) {
        var timers  = cells.map(function () { return null; });
        var showing = cells.map(function () { return false; });
        var armed   = cells.map(function () { return true; });
        var lastIdx = -1;

        function showCell(idx) {
            if (!armed[idx] || showing[idx]) return;
            showing[idx] = true; armed[idx] = false;
            cells[idx].classList.add("gqa-highlight-visible");
            timers[idx] = setTimeout(function () {
                cells[idx].classList.remove("gqa-highlight-visible");
                showing[idx] = false; timers[idx] = null;
            }, HIGHLIGHT_DURATION_MS);
        }
        function resetCell(idx) {
            armed[idx] = true;
            if (timers[idx]) { clearTimeout(timers[idx]); timers[idx] = null; }
            cells[idx].classList.remove("gqa-highlight-visible");
            showing[idx] = false;
        }

        previewButton.addEventListener("mousemove", function (evt) {
            var idx;
            var pad = padOf(previewButton);
            if (pad) {
                // The pad's own cells, and none outside it.
                idx = padZoneAt(pad, evt.clientX, evt.clientY);
            } else {
                // Use the image-button's rect so zone boundaries match click detection
                var imageBtn = previewButton.querySelector("button.image-button");
                var referenceEl = imageBtn || previewButton;
                idx = getZoneIndex(evt, referenceEl);
            }
            if (idx !== lastIdx) {
                if (lastIdx !== -1) resetCell(lastIdx);
                lastIdx = idx;
                if (idx !== -1) showCell(idx);
            }
        });
        previewButton.addEventListener("mouseleave", function () {
            if (lastIdx !== -1) resetCell(lastIdx);
            lastIdx = -1;
        });
    }

    // ------------------------------------------------------------------ //
    //  Inject overlay DOM once per preview button
    // ------------------------------------------------------------------ //
    function attachQuadrantOverlay(previewButton) {
        if (previewButton.dataset.gqaOverlay) return;
        if (!enabled()) return;
        previewButton.dataset.gqaOverlay = true;

        var overlay = document.createElement("div");
        overlay.className = "gqa-overlay";
        var cells = [];
        [
            { cls: "gqa-tl", text: savesToFolder() ? TITLE_FOLDER : TITLE_DOWNLOAD },
            { cls: "gqa-tm", text: "✕ Unfocus"  },
            { cls: "gqa-tr", text: "💾 Save"     },
            { cls: "gqa-bl", text: "◀ Prev"      },
            { cls: "gqa-br", text: "Next ▶"      },
        ].forEach(function (z) {
            var cell = document.createElement("div");
            cell.className = "gqa-cell " + z.cls;
            cell.textContent = z.text;
            overlay.appendChild(cell);
            cells.push(cell);
        });
        // The pad's grip, drawn only while the overlay is a pad.
        var grip = document.createElement("div");
        grip.className = "gqa-grip";
        grip.title = "Drag to either side, or click to send it to the other side";
        overlay.appendChild(grip);
        previewButton.appendChild(overlay);
        setupOverlayHints(previewButton, overlay);
        setupCellHighlights(previewButton, cells);
        setupPadDrag(previewButton, overlay, grip);
        if (typeof ResizeObserver === "function") {
            // The preview's own size, which this never sets.
            new ResizeObserver(function () { layoutPad(previewButton); }).observe(previewButton);
        }
        layoutPad(previewButton);
    }

    // ------------------------------------------------------------------ //
    //  The pad
    //  On a preview at least PAD_FROM_PX wide and PAD_ASPECT times as wide as
    //  it is tall, with a mouse (a phone and the split view's column keep the
    //  whole preview), the overlay is a column at one side of the picture:
    //  a grip, then the same five zones in the same places within it. A
    //  click is read against the pad's cells; a click on the picture outside
    //  the pad is taken and does nothing, so it never leaves the preview by
    //  surprise (Gradio's own click on the picture would). The grip drags the
    //  pad along the preview, and where it is let go it goes to the nearer
    //  side; a click on the grip sends it to the other side. The side is kept
    //  per browser. Only the pad itself takes the pointer, so the thumbnails
    //  under the picture are Gradio's as ever.
    // ------------------------------------------------------------------ //
    function finePointer() {
        try { return !!(window.matchMedia && window.matchMedia(MOUSE).matches); } catch (e) { return false; }
    }

    function padSide() {
        try { return window.localStorage.getItem(PAD_SIDE_KEY) === "left" ? "left" : "right"; } catch (e) { return "right"; }
    }

    function keepPadSide(side) {
        try { window.localStorage.setItem(PAD_SIDE_KEY, side); } catch (e) { /* this page's alone */ }
    }

    function padAllowed(previewButton) {
        var owner = previewButton.closest ? previewButton.closest("[data-gqa-attached]") : null;
        return !!owner && owner.dataset.gqaPads === "1";
    }

    function padWanted(previewButton) {
        if (!enabled() || !setting(OPT_PAD, true) || !finePointer()) return false;
        var width = previewButton.clientWidth, height = previewButton.clientHeight;
        return width >= PAD_FROM_PX && width >= height * PAD_ASPECT;
    }

    /** This preview's overlay when it is a pad, or null. */
    function padOf(previewButton) {
        var overlay = previewButton && previewButton.querySelector(".gqa-overlay");
        return overlay && overlay.classList.contains("gqa-pad") ? overlay : null;
    }

    // This runs after every update the host makes and on every change of the
    // preview's size, so it writes only what changed (a class or an attribute
    // written again is a mutation every observer on the page hears; a style
    // property set to the value it holds is none).
    function layoutPad(previewButton) {
        var overlay = previewButton.querySelector(".gqa-overlay");
        if (!overlay || !overlay.querySelector(".gqa-grip")) return;  // the standalone's
        var on = padAllowed(previewButton) && padWanted(previewButton);
        if (overlay.classList.contains("gqa-pad") !== on) overlay.classList.toggle("gqa-pad", on);
        if (!on) return;
        var side = padSide();
        if (overlay.dataset.side !== side) overlay.dataset.side = side;
        // The picture's part of the preview, which Gradio puts first in it:
        // the thumbnails under it stay clear.
        var image = previewButton.querySelector("button.image-button");
        var height = image ? image.offsetHeight : previewButton.clientHeight;
        overlay.style.setProperty("--gqa-pad-height", Math.max(0, height - 2 * PAD_INSET) + "px");
    }

    function inside(rect, x, y) {
        return x >= rect.left && x < rect.right && y >= rect.top && y < rect.bottom;
    }

    /** The zone under a point in the pad's cells, or -1. */
    function padZoneAt(pad, x, y) {
        var first = pad.querySelector(".gqa-tl"), last = pad.querySelector(".gqa-br");
        if (!first || !last) return -1;
        var a = first.getBoundingClientRect(), b = last.getBoundingClientRect();
        var area = {left: a.left, top: a.top, right: b.right, bottom: b.bottom};
        if (!inside(area, x, y)) return -1;
        return zoneAt(x - area.left, y - area.top, area.right - area.left, area.bottom - area.top);
    }

    /** A click while the preview is a pad: true when the pad has taken it. */
    function padClick(evt, galleryEl) {
        var previewButton = galleryEl.querySelector("button.preview");
        var pad = padOf(previewButton);
        if (!pad) return false;
        var take = function () {
            evt.preventDefault();
            evt.stopPropagation();
            evt.stopImmediatePropagation();
            return true;
        };
        if (pad.gqaDragged && Date.now() - pad.gqaDragged < DRAG_CLICK_MS) return take();
        var grip = pad.querySelector(".gqa-grip");
        if (grip && inside(grip.getBoundingClientRect(), evt.clientX, evt.clientY)) {
            take();
            movePad(previewButton, pad, pad.dataset.side === "left" ? "right" : "left");
            return true;
        }
        var zone = padZoneAt(pad, evt.clientX, evt.clientY);
        if (zone !== -1) {
            take();
            zoneAction(zone, previewButton.querySelector("button.image-button"), galleryEl);
            return true;
        }
        // The rest of the picture does nothing; the thumbnails are Gradio's.
        if (findImageButton(evt.target, galleryEl)) return take();
        return false;
    }

    function movePad(previewButton, pad, side) {
        keepPadSide(side);
        pad.style.transform = "";
        layoutPad(previewButton);
    }

    function setupPadDrag(previewButton, overlay, grip) {
        var drag = null;
        grip.addEventListener("pointerdown", function (evt) {
            if (!overlay.classList.contains("gqa-pad")) return;
            if (!evt.isPrimary || (evt.pointerType === "mouse" && evt.button !== 0)) return;
            // No selection and no native drag of the picture under it.
            evt.preventDefault();
            var box = overlay.getBoundingClientRect(), room = previewButton.getBoundingClientRect();
            drag = {id: evt.pointerId, x: evt.clientX, moved: false,
                    min: room.left + PAD_INSET - box.left,
                    max: room.right - PAD_INSET - box.right,
                    left: box.left, width: box.width, room: room};
            try { grip.setPointerCapture(evt.pointerId); } catch (e) { /* gone already */ }
        });
        grip.addEventListener("pointermove", function (evt) {
            if (!drag || evt.pointerId !== drag.id) return;
            var dx = evt.clientX - drag.x;
            if (!drag.moved && Math.abs(dx) < DRAG_PX) return;
            if (!drag.moved) { drag.moved = true; overlay.classList.add("gqa-pad-dragging"); }
            drag.dx = Math.max(drag.min, Math.min(drag.max, dx));
            overlay.style.transform = "translateX(" + drag.dx + "px)";
        });
        var end = function (evt, cancelled) {
            if (!drag || evt.pointerId !== drag.id) return;
            var done = drag;
            drag = null;
            overlay.classList.remove("gqa-pad-dragging");
            if (!done.moved) return;  // a click: the click itself moves it
            overlay.gqaDragged = Date.now();
            if (cancelled) { overlay.style.transform = ""; return; }
            // Let go: the nearer side.
            var middle = done.left + (done.dx || 0) + done.width / 2;
            movePad(previewButton, overlay, middle < done.room.left + done.room.width / 2 ? "left" : "right");
        };
        grip.addEventListener("pointerup", function (evt) { end(evt, false); });
        grip.addEventListener("pointercancel", function (evt) { end(evt, true); });
    }

    // The top-left title follows the destination setting, which can change
    // without a reload. Written only when it differs, and not over a result
    // being shown: this runs after every update the host makes.
    function syncTitle(previewButton) {
        var cell = previewButton.querySelector(".gqa-overlay .gqa-tl");
        if (!cell || cell.gqaResultTimer) return;
        var wanted = savesToFolder() ? TITLE_FOLDER : TITLE_DOWNLOAD;
        if (cell.textContent !== wanted) cell.textContent = wanted;
    }

    // ------------------------------------------------------------------ //
    //  onAfterUiUpdate
    // ------------------------------------------------------------------ //
    function update() {
        ["txt2img_gallery", "img2img_gallery", "extras_gallery"].forEach(function (id) {
            var el = gradioApp().getElementById(id);
            if (el) attachGalleryListener(el);
        });
        gradioApp().querySelectorAll(".gradio-gallery > button.preview").forEach(function (previewButton) {
            attachQuadrantOverlay(previewButton);
            syncTitle(previewButton);
            layoutPad(previewButton);
        });
    }


    if (typeof onAfterUiUpdate === "function") {
        onAfterUiUpdate(function () {
            try { update(); } catch (error) { console.error("[GQA] update failed:", error); }
        });
    }

    window.mcGalleryQuadrant = {
        OPT_ENABLED: OPT_ENABLED, OPT_DESTINATION: OPT_DESTINATION,
        DESTINATION_FOLDER: DESTINATION_FOLDER, ROUTE: ROUTE,
        TITLE_DOWNLOAD: TITLE_DOWNLOAD, TITLE_FOLDER: TITLE_FOLDER,
        OPT_PAD: OPT_PAD, PAD_FROM_PX: PAD_FROM_PX, PAD_ASPECT: PAD_ASPECT, PAD_SIDE_KEY: PAD_SIDE_KEY,
        zoneAt: zoneAt, update: update,
    };
})();
