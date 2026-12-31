/*
 * MOSS Ref Fast's one-time download (mc_moss_ref_setup), drawn into its row of
 * Settings -> Model Chain: MOSS Ref Fast: whether the adapter is here, Download with its
 * progress, and Cancel. The controls of a generation are Forge's own, on Txt2Img.
 *
 * Nothing is asked until the row is on screen, nothing is held open, and it asks again
 * once a second only while a download runs and the row shows. A failure is said here and
 * goes to the log through mcShown.
 *
 * And the accordion's Last image (2026-12-29: "I want to see the image that has been
 * upscaled and be able to go full screen"): the reference as the model last read it, from
 * mc_moss_ref_pictures. Asked for while it is on screen, once it is seen and after the page
 * changed, as it does through a generation, at most every LAST_MS. A press shows it in
 * Conversation+'s full-screen view, which has the wheel's zoom.
 */
(function () {
    "use strict";

    if (window.mcMossRef) { return; }

    const PREFIX = "/model-chain/moss-ref";
    const HOST = '[data-mc-moss-ref="settings"]';
    const DEADLINE_MS = 20000;
    const LAST = '[data-mc-moss-ref="last"]';
    const EVERY_MS = 1000;
    const LAST_MS = 2000;

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) { node.className = className; }
        if (text) { node.textContent = text; }
        return node;
    }

    function ask(path, method) {
        const stop = new AbortController();
        const timer = setTimeout(function () { stop.abort(); }, DEADLINE_MS);
        return fetch(PREFIX + path, {method: method || "GET", credentials: "same-origin",
                                     cache: "no-store", signal: stop.signal})
            .then(function (answer) {
                return answer.json().catch(function () { return {}; }).then(function (body) {
                    if (!answer.ok && !body.error) { body.error = "The WebUI refused that request (" + answer.status + ")."; }
                    return body;
                });
            })
            .catch(function () { return {unreached: true, error: "The WebUI could not be reached."}; })
            .finally(function () { clearTimeout(timer); });
    }

    function megabytes(bytes) { return Math.round((bytes || 0) / 1e6); }

    function mount(host) {
        host.dataset.mcMossRefDrawn = "true";
        host.textContent = "";
        const box = el("div", "mc-moss-ref-setup");
        const line = el("div", "mc-moss-ref-line");
        line.setAttribute("role", "status");
        const bar = el("div", "mc-moss-ref-bar");
        const fill = el("div", "mc-moss-ref-fill");
        bar.appendChild(fill);
        const row = el("div", "mc-moss-ref-row");
        const press = el("button", "mc-moss-ref-button mc-moss-ref-download", "Download");
        const stop = el("button", "mc-moss-ref-button mc-moss-ref-cancel", "Cancel");
        press.type = stop.type = "button";
        const source = el("a", "mc-moss-ref-source", "From its author's page on Hugging Face");
        source.target = "_blank";
        source.rel = "noopener noreferrer";
        row.appendChild(press);
        row.appendChild(stop);
        row.appendChild(source);
        box.appendChild(line);
        box.appendChild(bar);
        box.appendChild(row);
        host.appendChild(box);
        let timer = 0;
        let said = "";

        function paint(found) {
            const running = found.state === "running";
            const older = Boolean(found.installed) && found.newest === false;
            const extras = [
                found.sharpener === false ? "SeedVR2 sharpens the reference picture and is what @upscale runs." : "",
                found.masks === false ? "SAM2 outlines what @mask finds." : ""].filter(Boolean);
            const extra = Boolean(found.installed) && !older && extras.length > 0;
            const wrong = found.error || (found.state === "failed" ? found.message : "");
            let words = "Not downloaded yet.";
            if (wrong) {
                words = wrong;
            } else if (running) {
                words = "Downloading… " + megabytes(found.done) + " of " + megabytes(found.total) + " MB";
                if (found.done >= found.total) { words = "Checking the file…"; }
            } else if (older) {
                words = found.message || "You have an older adapter. A newer one, trained far longer, is ready to download.";
            } else if (extra) {
                words = found.message || "Ready to download: " + extras.join(" ") + " Everything else is here.";
            } else if (found.installed && (found.adapters || []).length > 1) {
                words = "Ready. On Txt2Img, press ↻ beside Adapter in MOSS Ref Fast and choose the newest one.";
            } else if (found.installed) {
                words = "Ready: turn on MOSS Ref Fast on Txt2Img, with a MOSS-Image checkpoint and a picture in ImageStitch.";
            } else if (found.message) {
                words = found.message;
            }
            line.textContent = words;
            box.dataset.state = wrong ? "wrong" : running ? "running" : found.installed && !older && !extra ? "ready" : "none";
            bar.hidden = !running;
            fill.style.width = (running && found.total ? Math.min(100, 100 * found.done / found.total) : 0) + "%";
            press.hidden = running || (Boolean(found.installed) && !older && !extra && !wrong);
            press.textContent = (older ? "Download the newer one (" : "Download (") + megabytes(found.total) + " MB)";
            stop.hidden = !running;
            if (found.source) { source.href = found.source; }
            source.hidden = !found.source;
            if (wrong && wrong !== said && window.mcShown && typeof window.mcShown.say === "function") {
                window.mcShown.say(wrong, "warn", "MOSS Ref Fast's download");
            }
            said = wrong;
            clearTimeout(timer);
            if (running) { timer = setTimeout(look, EVERY_MS); }
        }

        function look() {
            if (!host.isConnected) { return; }
            if (!host.offsetParent) { timer = setTimeout(look, EVERY_MS); return; }
            ask("").then(paint);
        }

        function pressed(path) {
            return function () {
                press.disabled = stop.disabled = true;
                ask(path, "POST").then(function (found) {
                    press.disabled = stop.disabled = false;
                    paint(found);
                });
            };
        }
        press.addEventListener("click", pressed("/download"));
        stop.addEventListener("click", pressed("/cancel"));
        bar.hidden = press.hidden = stop.hidden = source.hidden = true;
        // The Settings page is on every load of the WebUI and mostly out of sight: asked
        // for the first time the row is seen, and again each time it is.
        if (typeof IntersectionObserver === "function") {
            new IntersectionObserver(function (seen) {
                if (seen.some(function (each) { return each.isIntersecting; })) { look(); }
            }).observe(host);
        } else {
            look();
        }
    }

    function mountLast(host) {
        host.dataset.mcMossRefDrawn = "true";
        host.textContent = "";
        const box = el("div", "mc-moss-ref-last");
        const title = el("div", "mc-moss-ref-last-title", "Last image");
        const press = el("button", "mc-moss-ref-last-open");
        press.type = "button";
        press.title = "Show it full screen";
        press.setAttribute("aria-label", "Show the last image full screen");
        const picture = el("img");
        picture.alt = "The reference picture as the model last read it";
        press.appendChild(picture);
        const words = el("div", "mc-moss-ref-last-words");
        box.appendChild(title);
        box.appendChild(press);
        box.appendChild(words);
        host.appendChild(box);
        press.hidden = true;
        let shown = null;
        let asking = false;

        function paint(found) {
            // Unreached, or signed out: what shows stays.
            if (!found.ok) { return; }
            const last = found.last || null;
            const name = last ? last.name : "";
            if (name === shown) { return; }
            shown = name;
            press.hidden = !last;
            if (last) {
                picture.src = PREFIX + "/picture/" + encodeURIComponent(name);
                words.textContent = (last.sharpened ? "Sharpened, then resized to " : "Resized to ")
                    + last.width + " x " + last.height + ". Press it for full screen.";
            } else {
                picture.removeAttribute("src");
                words.textContent = "The reference as the model reads it shows here after your first picture.";
            }
        }

        // Every change of the page asks in LAST_MS, so the last of a burst is never missed.
        function soon(wait) {
            if (asking) { return; }
            asking = true;
            setTimeout(function () {
                asking = false;
                if (host.isConnected && host.offsetParent) { ask("/last").then(paint); }
            }, wait);
        }
        host.mcMossRefLook = function () { if (host.offsetParent) { soon(LAST_MS); } };
        press.addEventListener("click", function () {
            const plus = window.forgeAssistant && window.forgeAssistant.plus;
            if (plus && typeof plus.fullScreen === "function") { plus.fullScreen(picture, {alone: true}); }
        });
        if (typeof IntersectionObserver === "function") {
            new IntersectionObserver(function (seen) {
                if (seen.some(function (each) { return each.isIntersecting; })) { soon(0); }
            }).observe(host);
        } else {
            soon(0);
        }
    }

    function scan() {
        document.querySelectorAll(LAST).forEach(function (host) {
            if (host.dataset.mcMossRefDrawn !== "true") { mountLast(host); }
            else if (host.mcMossRefLook) { host.mcMossRefLook(); }
        });
        document.querySelectorAll(HOST).forEach(function (host) {
            if (host.dataset.mcMossRefDrawn !== "true") { mount(host); }
        });
    }

    try {
        if (typeof onUiLoaded === "function") { onUiLoaded(scan); }
        if (typeof onAfterUiUpdate === "function") { onAfterUiUpdate(scan); }
    } catch (e) { /* a page without Forge's hooks */ }
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", scan);
    } else {
        scan();
    }
    window.mcMossRef = {version: 1, scan: scan};
})();
