/**
 * Model Chain -- the video trimmer: choose the part of a video the model is
 * shown, and have it cut.
 *
 * Asked on 2026-12-09: "enhance conversation mode with the ability to attach
 * video or reasonable length (maybe need a quick trimmer option)", and then
 * "yes to all" -- twenty seconds to start with. Qwen 3.5 and Qwen4 read a video
 * at two frames a second, each pair of frames costing what a picture costs
 * (mc_llm_video.py), so what a clip costs is said here before it is cut, and a
 * minute is the most it can be.
 *
 * One trimmer for every door: LLM Studio's paperclip, the Forge Assistant's,
 * and the studio's Show the model, which offers the video WanGP's gallery
 * shows. It is drawn on the pop-over (window.mcSheet, mc_sheet.js), so it
 * looks, stacks and closes as every other editor over the page does.
 *
 *   window.mcVideoTrimmer.open({file})          a video picked from this device
 *   window.mcVideoTrimmer.open({wangp: {src}})  WanGP's gallery video
 *
 * with `character` (the panel's and the studio's) or `thread` (LLM Studio's)
 * beside either: whose conversation the clip goes to. A part of a video that
 * character has watched before is sent as what it wrote down about it
 * (mc_llm_media), and the trimmer says so, with a switch to have it watched
 * again instead (asked on 2026-12-09: "some sort of operation ... that says
 * reanalyze this rather than using the existing description").
 *
 * resolves with the staged clip -- ``{token, name, kind: "VIDEO", video:
 * {seconds, frames, tokens, preview, ...}}``, sent with a message as a staged
 * picture's token is -- or with ``{refused: sentence}`` when no video can be
 * sent to the model as it is set up, or with ``null`` when closed without one.
 *
 * WHILE THE PART IS CHOSEN THE VIDEO IS ALREADY ON ITS WAY. A picked file
 * plays here from this device at once and is sent to the server beside it, so
 * on a slow connection the wait is spent choosing; Use waits only for what is
 * left. The server cuts the clip (two frames a second, at the size the model
 * reads them) and lets the whole video go.
 *
 * NOTHING IS HELD OPEN. Every request is one with a deadline and an answer:
 * the upload's deadline grows with the file, a minute plus a second for every
 * 50 KB, at most an hour; closing the trimmer aborts it and gives the video up.
 */
window.mcVideoTrimmer = window.mcVideoTrimmer || (function () {
    "use strict";

    const VERSION = 1;
    const ROUTE = "/model-chain/conversation/v2/videos";
    const KEY_FIELD = "mc-llm-chat-conversation-key";
    const HEADER = "x-mc-conversation-key";
    const NAME_HEADER = "x-mc-video-name";
    const CLASS = "mc-video";

    const CAPABILITY_DEADLINE = 10000;
    const DESCRIBED_DEADLINE = 10000;
    const DESCRIBED_WAIT = 400;               // ms after the part last moved
    const WANGP_DEADLINE = 30000;
    const CUT_DEADLINE = 180000;
    const UPLOAD_BASE = 60000;
    const UPLOAD_BYTES_PER_MS = 50;           // 50 KB a second
    const UPLOAD_MOST = 3600000;
    const STEP = 0.5;                         // seconds an arrow moves a handle
    const BIG_STEP = 5;

    /** The numbers the estimate falls back on before the server has said:
     *  mc_llm_video's own. */
    const DEFAULTS = {factor: 32, fps: 2, max_side: 640, max_seconds: 60, default_seconds: 20,
                      min_seconds: 1, min_pixels: 4096, max_pixels: 25165824,
                      min_frames: 4, max_frames: 768, stamp_tokens: 6, wrap_tokens: 2,
                      way: "video", frames_most: 20, still_tokens: 300, note_tokens: 40};

    // -- the estimate, as mc_llm_video.py works it out ----------------------- //
    //
    // Python's round() is half to even, and so is C's nearbyint: the two sides
    // agree only if this rounds the same way (tests/test_video_trimmer_js.py
    // holds them to one table).

    function roundEven(value) {
        const floor = Math.floor(value);
        const rest = value - floor;
        if (rest > 0.5) return floor + 1;
        if (rest < 0.5) return floor;
        return floor % 2 === 0 ? floor : floor + 1;
    }

    function smartResize(width, height, frames, c) {
        const factor = Math.max(Math.trunc(c.factor) || 1, 1);
        let h = Math.max(Math.trunc(height) || 0, 1);
        let w = Math.max(Math.trunc(width) || 0, 1);
        frames = Math.max(Math.trunc(frames) || 0, 1);
        if (h < factor || w < factor) {
            const scale = Math.max(factor / h, factor / w);
            h = Math.trunc(h * scale);
            w = Math.trunc(w * scale);
        }
        const tBar = roundEven(frames / 2) * 2;
        let hBar = roundEven(h / factor) * factor;
        let wBar = roundEven(w / factor) * factor;
        if (tBar * hBar * wBar > c.max_pixels) {
            const beta = Math.sqrt(frames * h * w / c.max_pixels);
            hBar = Math.floor(h / beta / factor) * factor;
            wBar = Math.floor(w / beta / factor) * factor;
        } else if (tBar * hBar * wBar < c.min_pixels) {
            const beta = Math.sqrt(c.min_pixels / (frames * h * w));
            hBar = Math.ceil(h * beta / factor) * factor;
            wBar = Math.ceil(w * beta / factor) * factor;
        }
        return [Math.max(factor, wBar), Math.max(factor, hBar)];
    }

    function fitted(width, height, maxSide) {
        width = Math.max(Number(width) || 0, 1);
        height = Math.max(Number(height) || 0, 1);
        const scale = Math.min(1, maxSide / Math.max(width, height));
        return [Math.max(roundEven(width * scale), 1), Math.max(roundEven(height * scale), 1)];
    }

    function frameSize(width, height, frames, c) {
        let size = fitted(width, height, c.max_side);
        for (let pass = 0; pass < 4; pass += 1) {
            const settled = smartResize(size[0], size[1], frames, c);
            if (settled[0] === size[0] && settled[1] === size[1]) break;
            size = settled;
        }
        return size;
    }

    function sampled(frames, c) {
        frames = Math.max(Math.trunc(frames) || 0, 0);
        return Math.min(Math.min(Math.max(frames, c.min_frames), c.max_frames), frames);
    }

    function tokens(width, height, frames, c) {
        const count = sampled(frames, c);
        if (count <= 0) return 0;
        const size = smartResize(width, height, count, c);
        const perPair = Math.floor(size[0] / c.factor) * Math.floor(size[1] / c.factor);
        return Math.ceil(count / 2) * (perPair + c.stamp_tokens) + c.wrap_tokens;
    }

    function framesFor(seconds, c) {
        return Math.max(2, roundEven(Math.max(Number(seconds) || 0, 0) * c.fps));
    }

    /** How many of a clip's `frames` go as pictures: every one up to
     *  `frames_most`, else that many spread evenly (mc_llm_video.frames_sent),
     *  whose places are then more than a frame apart, so every one differs. */
    function framesSent(frames, c) {
        const count = Math.max(Math.trunc(frames) || 0, 0);
        const most = Math.max(Math.trunc(c.frames_most) || 0, 1);
        return Math.min(count, most);
    }

    /** What a clip of `seconds` from a video shown at `width` by `height` would
     *  be: mc_llm_video.estimate -- as a video, or as its frames when the model
     *  running is sent them (`way`), with how many of them go. */
    function estimate(width, height, seconds, capability) {
        const c = Object.assign({}, DEFAULTS, capability || {});
        const count = framesFor(Math.min(Number(seconds) || 0, c.max_seconds), c);
        const size = frameSize(width, height, count, c);
        if (c.way === "frames") {
            const pictures = framesSent(count, c);
            return {frames: count, width: size[0], height: size[1], pictures,
                    tokens: pictures ? pictures * c.still_tokens + c.note_tokens : 0};
        }
        return {frames: count, width: size[0], height: size[1],
                tokens: tokens(size[0], size[1], count, c)};
    }

    // -- the server ------------------------------------------------------- //

    function basePath() {
        const path = (window.location && window.location.pathname) || "/";
        const marker = path.indexOf("/model-chain/");
        if (marker > 0) return path.slice(0, marker);
        const trimmed = path.replace(/\/[^/]*$/, "");
        return trimmed === "/" ? "" : trimmed;
    }

    function route(name) {
        return basePath() + ROUTE + (name || "");
    }

    function key() {
        const field = document.getElementById(KEY_FIELD);
        if (!field) return "";
        const input = field.tagName === "TEXTAREA" || field.tagName === "INPUT"
            ? field : field.querySelector("textarea, input");
        return (input && input.value) || "";
    }

    function headers(extra) {
        const found = Object.assign({}, extra || {});
        const held = key();
        if (held) found[HEADER] = held;
        return found;
    }

    function failure(body, status, fallback) {
        const said = body && body.error && body.error.message;
        const error = new Error(said || fallback || ("The server answered " + status));
        error.status = status;
        error.code = body && body.error && body.error.code;
        return error;
    }

    /** One request with a deadline. Rejects with `timeout` set once it passes. */
    function ask(path, options, ms, why) {
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        const settings = Object.assign({credentials: "same-origin"}, options || {});
        settings.headers = headers(settings.headers);
        if (controller) settings.signal = controller.signal;
        let timer = null;
        const expired = new Promise((resolve, reject) => {
            timer = window.setTimeout(() => {
                if (controller) {
                    try { controller.abort(); } catch (error) { /* already gone */ }
                }
                const error = new Error(why || "The server did not answer in time.");
                error.timeout = true;
                reject(error);
            }, ms);
        });
        const asked = fetch(route(path), settings).then((response) => response.json()
            .catch(() => ({})).then((body) => {
                if (!response.ok || (body && body.ok === false)) {
                    throw failure(body, response.status);
                }
                return body;
            }));
        return Promise.race([asked, expired]).then((value) => {
            window.clearTimeout(timer);
            return value;
        }, (error) => {
            window.clearTimeout(timer);
            throw error;
        });
    }

    function capability() {
        return ask("/capability", {method: "GET"}, CAPABILITY_DEADLINE,
                   "The server did not say whether a video can be sent.");
    }

    /** The file's bytes as the body, its progress told; `abort()` gives it up.
     *  An XMLHttpRequest because only it says how far an upload has got. */
    function upload(file, onProgress) {
        const request = new XMLHttpRequest();
        const deadline = Math.min(UPLOAD_MOST,
                                  UPLOAD_BASE + Math.ceil((file.size || 0) / UPLOAD_BYTES_PER_MS));
        const promise = new Promise((resolve, reject) => {
            request.open("POST", route(""));
            request.timeout = deadline;
            const sent = headers({"content-type": "application/octet-stream",
                                  [NAME_HEADER]: encodeURIComponent(file.name || "video")});
            Object.keys(sent).forEach((name) => request.setRequestHeader(name, sent[name]));
            request.upload.onprogress = (event) => {
                if (event.lengthComputable && typeof onProgress === "function") {
                    onProgress(event.loaded / Math.max(event.total, 1));
                }
            };
            request.onload = () => {
                let body = {};
                try { body = JSON.parse(request.responseText || "{}"); } catch (error) { body = {}; }
                if (request.status >= 200 && request.status < 300 && body.ok !== false) {
                    resolve(body);
                } else {
                    reject(failure(body, request.status, "That video could not be sent."));
                }
            };
            request.onerror = () => reject(new Error("The video could not be sent: the "
                                                     + "connection failed."));
            request.ontimeout = () => {
                const error = new Error("The video did not finish sending in time.");
                error.timeout = true;
                reject(error);
            };
            request.onabort = () => {
                const error = new Error("Cancelled.");
                error.cancelled = true;
                reject(error);
            };
            request.send(file);
        });
        return {promise, abort: () => { try { request.abort(); } catch (error) { /* gone */ } }};
    }

    function adoptWangp(src) {
        return ask("/wangp", {method: "POST", headers: {"content-type": "application/json"},
                              body: JSON.stringify({src: String(src || "")})},
                   WANGP_DEADLINE, "WanGP's video was not found in time.");
    }

    function cut(source, start, end, name, look) {
        return ask("/" + encodeURIComponent(source) + "/cut",
                   {method: "POST", headers: {"content-type": "application/json"},
                    body: JSON.stringify({start, end, name: name || "Video", look: !!look})},
                   CUT_DEADLINE, "The clip was not cut in time.");
    }

    /** Whether the conversation's character has written down what it saw in
     *  this part of this video: `{described: {...} | null}`. */
    function described(source, start, end, whose) {
        return ask("/" + encodeURIComponent(source) + "/described",
                   {method: "POST", headers: {"content-type": "application/json"},
                    body: JSON.stringify(Object.assign({start, end}, whose || {}))},
                   DESCRIBED_DEADLINE, "The library did not answer in time.");
    }

    function giveUp(source) {
        if (!source) return;
        ask("/" + encodeURIComponent(source), {method: "DELETE"}, CAPABILITY_DEADLINE)
            .catch(() => undefined);
    }

    /** A clip cut for a trimmer closed while it was being cut: given up as a
     *  staged picture is, by the conversation's own route. */
    function dropStaged(token) {
        if (!token) return;
        const path = basePath() + ROUTE.replace(/\/videos$/, "/attachments/")
            + encodeURIComponent(token);
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        const timer = window.setTimeout(() => {
            if (controller) {
                try { controller.abort(); } catch (error) { /* gone */ }
            }
        }, CAPABILITY_DEADLINE);
        fetch(path, {method: "DELETE", credentials: "same-origin", headers: headers(),
                     signal: controller ? controller.signal : undefined})
            .catch(() => undefined)
            .then(() => window.clearTimeout(timer));
    }

    // -- the page --------------------------------------------------------- //

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function clock(seconds) {
        seconds = Math.max(Number(seconds) || 0, 0);
        const whole = Math.floor(seconds);
        const minutes = Math.floor(whole / 60);
        const rest = seconds - minutes * 60;
        const shown = rest.toFixed(1).padStart(4, "0");
        return minutes + ":" + shown;
    }

    function length(seconds) {
        seconds = Math.max(Number(seconds) || 0, 0);
        return (seconds >= 10 ? Math.round(seconds) : Math.round(seconds * 10) / 10) + " s";
    }

    function say(text, kind) {
        try {
            if (window.mcShown && typeof window.mcShown.say === "function") {
                window.mcShown.say(text, kind || "warn", "the video trimmer");
            }
        } catch (error) { /* the log is never why the trimmer did not draw */ }
    }

    /** The trimmer's state: the chosen part, the video and the source. */
    function Trimmer(options, capability, sheet) {
        this.options = options;
        this.c = Object.assign({}, DEFAULTS, capability || {});
        this.sheet = sheet;
        this.duration = 0;
        this.start = 0;
        this.end = 0;
        this.width = 0;
        this.height = 0;
        this.source = null;
        this.sourceError = null;
        this.sent = 0;
        this.waiting = false;
        this.done = false;
        this.objectUrl = "";
        this.transfer = null;
        this.drag = null;
        this.seekFrame = 0;
        this.wanted = null;
        this.cutting = false;
        this.result = null;
        // What the library says of the chosen part, and the switch over it.
        this.described = null;
        this.look = false;
        this.describedTimer = 0;
        this.describedAsked = "";
    }

    Trimmer.prototype.build = function () {
        const body = this.sheet.body;
        const root = el("div", CLASS);
        const stage = el("div", CLASS + "-stage");
        const video = el("video", CLASS + "-player");
        video.muted = true;
        video.playsInline = true;
        video.setAttribute("playsinline", "");
        video.preload = "auto";
        stage.appendChild(video);
        const note = el("div", CLASS + "-note");
        note.hidden = true;
        stage.appendChild(note);
        root.appendChild(stage);

        const track = el("div", CLASS + "-track");
        track.setAttribute("role", "group");
        track.setAttribute("aria-label", "The part of the video to show the model");
        const rail = el("div", CLASS + "-rail");
        const band = el("div", CLASS + "-band");
        const head = el("div", CLASS + "-head");
        const first = el("button", CLASS + "-handle " + CLASS + "-handle-start");
        const last = el("button", CLASS + "-handle " + CLASS + "-handle-end");
        [first, last].forEach((handle, index) => {
            handle.type = "button";
            handle.setAttribute("role", "slider");
            handle.setAttribute("aria-label", index ? "End of the part" : "Start of the part");
            handle.setAttribute("aria-valuemin", "0");
        });
        track.appendChild(rail);
        track.appendChild(band);
        track.appendChild(head);
        track.appendChild(first);
        track.appendChild(last);
        root.appendChild(track);

        const times = el("div", CLASS + "-times");
        const from = el("span", CLASS + "-from");
        const span = el("span", CLASS + "-length");
        const to = el("span", CLASS + "-to");
        times.appendChild(from);
        times.appendChild(span);
        times.appendChild(to);
        root.appendChild(times);
        const cost = el("div", CLASS + "-cost");
        cost.setAttribute("role", "status");
        root.appendChild(cost);
        // Why a clip goes as its frames, when it does (mc_llm_video.frames_reason,
        // which the server says only then): the model reads pictures only, there is
        // no ffmpeg, or llama-server could not read a video earlier.
        const reason = String(this.c.frames_reason || "");
        const why = el("div", CLASS + "-why", reason);
        why.hidden = !reason;
        root.appendChild(why);
        const known = el("div", CLASS + "-described");
        known.hidden = true;
        const knownText = el("span", CLASS + "-described-text");
        const again = el("button", CLASS + "-again");
        again.type = "button";
        again.setAttribute("role", "switch");
        again.setAttribute("aria-checked", "false");
        const againTrack = el("span", CLASS + "-again-track");
        againTrack.setAttribute("aria-hidden", "true");
        againTrack.appendChild(el("span", CLASS + "-again-knob"));
        again.appendChild(againTrack);
        again.appendChild(el("span", CLASS + "-again-label", "Watch it again"));
        known.appendChild(knownText);
        known.appendChild(again);
        root.appendChild(known);
        const sending = el("div", CLASS + "-sending");
        const sendingText = el("span", CLASS + "-sending-text");
        const sendingBar = el("span", CLASS + "-sending-bar");
        sendingBar.setAttribute("aria-hidden", "true");
        sending.appendChild(sendingText);
        sending.appendChild(sendingBar);
        root.appendChild(sending);
        body.appendChild(root);

        const play = el("button", CLASS + "-play", "Play the part");
        play.type = "button";
        this.sheet.start.appendChild(play);
        const cancel = el("button", "mc-sheet-cancel", "Cancel");
        cancel.type = "button";
        const use = el("button", "mc-sheet-use " + CLASS + "-use", "Use");
        use.type = "button";
        use.disabled = true;
        this.sheet.end.appendChild(cancel);
        this.sheet.end.appendChild(use);

        Object.assign(this, {root, stage, video, note, track, rail, band, head, first, last,
                             from, span, to, cost, why, known, knownText, again, sending,
                             sendingText,
                             sendingBar, play, cancel, use});
        this.wire();
    };

    Trimmer.prototype.wire = function () {
        const video = this.video;
        video.addEventListener("loadedmetadata", () => {
            if (video.videoWidth && video.videoHeight) {
                this.width = video.videoWidth;
                this.height = video.videoHeight;
            }
            if (isFinite(video.duration) && video.duration > 0) this.know(video.duration);
        });
        video.addEventListener("error", () => {
            this.note.textContent = "This browser cannot show this video. Choose the part by its "
                + "times; the server reads it.";
            this.note.hidden = false;
            if (this.source) this.know(this.source.seconds);
        });
        video.addEventListener("timeupdate", () => this.played());
        video.addEventListener("pause", () => this.showPlaying());
        video.addEventListener("play", () => this.showPlaying());

        this.track.addEventListener("pointerdown", (event) => this.press(event));
        [this.first, this.last].forEach((handle) => {
            handle.addEventListener("keydown", (event) => this.key(event, handle === this.first));
        });
        this.play.addEventListener("click", () => this.togglePlay());
        this.again.addEventListener("click", () => {
            this.look = !this.look;
            this.drawDescribed();
        });
        this.cancel.addEventListener("click", () => this.sheet.request("cancel"));
        this.use.addEventListener("click", () => this.confirm());
    };

    /** The video's length is known: from the player, or from the server's
     *  reading when the browser cannot play it. The first part chosen is the
     *  default length from the start, or the whole of a shorter video. */
    Trimmer.prototype.know = function (seconds) {
        seconds = Number(seconds) || 0;
        if (seconds <= 0) return;
        const first = !this.duration;
        this.duration = seconds;
        if (first) {
            this.start = 0;
            this.end = Math.min(seconds, this.c.default_seconds, this.c.max_seconds);
        } else {
            this.end = Math.min(this.end, seconds);
            this.start = Math.min(this.start, Math.max(this.end - this.c.min_seconds, 0));
        }
        this.draw();
    };

    Trimmer.prototype.fraction = function (seconds) {
        return this.duration > 0 ? Math.min(Math.max(seconds / this.duration, 0), 1) : 0;
    };

    Trimmer.prototype.draw = function () {
        const left = this.fraction(this.start) * 100;
        const right = this.fraction(this.end) * 100;
        this.band.style.left = left + "%";
        this.band.style.width = Math.max(right - left, 0) + "%";
        this.first.style.left = left + "%";
        this.last.style.left = right + "%";
        [[this.first, this.start], [this.last, this.end]].forEach(([handle, value]) => {
            handle.setAttribute("aria-valuemax", String(Math.round(this.duration * 10) / 10));
            handle.setAttribute("aria-valuenow", String(Math.round(value * 10) / 10));
            handle.setAttribute("aria-valuetext", clock(value));
        });
        this.from.textContent = clock(this.start);
        this.to.textContent = clock(this.end);
        const chosen = this.end - this.start;
        this.span.textContent = length(chosen);
        const width = this.width || (this.source && this.source.width) || 0;
        const height = this.height || (this.source && this.source.height) || 0;
        if (width && height && chosen > 0) {
            const found = estimate(width, height, chosen, this.c);
            // Sent as its frames, the line says how many go as pictures.
            const frames = found.pictures !== undefined
                ? found.pictures + " frames as pictures" : found.frames + " frames";
            this.cost.textContent = length(chosen) + " · " + frames + " · about "
                + found.tokens.toLocaleString() + " tokens of the conversation";
        } else {
            this.cost.textContent = "";
        }
        this.use.textContent = chosen > 0 ? "Use " + length(chosen) : "Use";
        this.use.disabled = this.waiting || !(this.duration > 0 && chosen > 0)
            || !!this.sourceError;
        this.drawHead();
        this.askDescribed();
    };

    /** Whose conversation the clip goes to, as the library is asked about it. */
    Trimmer.prototype.whose = function () {
        const options = this.options;
        if (options.character) return {character: String(options.character)};
        if (options.thread) return {thread: String(options.thread)};
        return {};
    };

    /** Ask the library about the chosen part once it has stopped moving, and
     *  only when the part or the video changed since the last answer. */
    Trimmer.prototype.askDescribed = function () {
        if (!this.source || !this.source.source || this.done) return;
        const asked = [this.source.source, Math.round(this.start * 2) / 2,
                       Math.round((this.end - this.start) * 2) / 2].join(":");
        if (asked === this.describedAsked) return;
        if (this.describedTimer) window.clearTimeout(this.describedTimer);
        this.describedTimer = window.setTimeout(() => {
            this.describedTimer = 0;
            if (this.done || !this.source) return;
            this.describedAsked = asked;
            described(this.source.source, this.start, this.end, this.whose()).then((found) => {
                if (this.done || asked !== this.describedAsked) return;
                this.described = (found && found.described) || null;
                this.drawDescribed();
            }, () => {
                // Not knowing is not knowing: the server decides at the send.
                if (asked === this.describedAsked) this.describedAsked = "";
            });
        }, DESCRIBED_WAIT);
    };

    Trimmer.prototype.drawDescribed = function () {
        const found = this.described;
        this.known.hidden = !found;
        if (!found) return;
        const who = String(found.character || "The character");
        this.knownText.textContent = this.look
            ? who + " watches this part again, and writes down what it sees over what was written."
            : "Already described by " + who + ": what was written down is sent in the "
              + "video's place.";
        this.again.setAttribute("aria-checked", this.look ? "true" : "false");
        this.known.dataset.look = this.look ? "true" : "false";
    };

    Trimmer.prototype.drawHead = function () {
        const now = Number(this.video.currentTime) || 0;
        this.head.style.left = (this.fraction(now) * 100) + "%";
    };

    /** A handle moved to `seconds`: kept inside the video, the part at least
     *  the shortest and at most the longest clip, the other end following. */
    Trimmer.prototype.place = function (which, seconds) {
        const c = this.c;
        const most = this.duration;
        if (which === "start") {
            this.start = Math.min(Math.max(seconds, 0), Math.max(most - c.min_seconds, 0));
            if (this.end - this.start < c.min_seconds) this.end = Math.min(this.start + c.min_seconds, most);
            if (this.end - this.start > c.max_seconds) this.end = this.start + c.max_seconds;
        } else {
            this.end = Math.min(Math.max(seconds, c.min_seconds), most);
            if (this.end - this.start < c.min_seconds) this.start = Math.max(this.end - c.min_seconds, 0);
            if (this.end - this.start > c.max_seconds) this.start = this.end - c.max_seconds;
        }
        this.draw();
    };

    Trimmer.prototype.shift = function (seconds) {
        const chosen = this.end - this.start;
        const start = Math.min(Math.max(seconds, 0), Math.max(this.duration - chosen, 0));
        this.start = start;
        this.end = start + chosen;
        this.draw();
    };

    Trimmer.prototype.at = function (event) {
        const box = this.track.getBoundingClientRect();
        const fraction = box.width > 0 ? (event.clientX - box.left) / box.width : 0;
        return Math.min(Math.max(fraction, 0), 1) * this.duration;
    };

    /** A press on the track: a handle drags that end, the chosen part drags
     *  both, anywhere else moves the playhead there. */
    Trimmer.prototype.press = function (event) {
        if (!(this.duration > 0) || (event.button !== undefined && event.button !== 0)) return;
        const target = event.target;
        const seconds = this.at(event);
        let kind = "seek";
        if (target === this.first) kind = "start";
        else if (target === this.last) kind = "end";
        else if (target === this.band) kind = "band";
        event.preventDefault();
        this.pause();
        this.drag = {kind, from: seconds, start: this.start, id: event.pointerId};
        try { this.track.setPointerCapture(event.pointerId); } catch (error) { /* fine */ }
        const move = (moved) => {
            if (!this.drag || moved.pointerId !== this.drag.id) return;
            const now = this.at(moved);
            if (this.drag.kind === "start") {
                this.place("start", now);
                this.seek(this.start);
            } else if (this.drag.kind === "end") {
                this.place("end", now);
                this.seek(this.end);
            } else if (this.drag.kind === "band") {
                this.shift(this.drag.start + (now - this.drag.from));
                this.seek(this.start);
            } else {
                this.seek(now);
            }
        };
        const up = (ended) => {
            if (!this.drag || ended.pointerId !== this.drag.id) return;
            this.drag = null;
            this.track.removeEventListener("pointermove", move);
            this.track.removeEventListener("pointerup", up);
            this.track.removeEventListener("pointercancel", up);
        };
        this.track.addEventListener("pointermove", move);
        this.track.addEventListener("pointerup", up);
        this.track.addEventListener("pointercancel", up);
        if (kind === "seek") this.seek(seconds);
        else if (kind !== "band") (kind === "start" ? this.first : this.last).focus();
    };

    Trimmer.prototype.key = function (event, isStart) {
        const step = event.shiftKey ? BIG_STEP : STEP;
        const which = isStart ? "start" : "end";
        const value = isStart ? this.start : this.end;
        let next = null;
        if (event.key === "ArrowLeft" || event.key === "ArrowDown") next = value - step;
        else if (event.key === "ArrowRight" || event.key === "ArrowUp") next = value + step;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = this.duration;
        if (next === null) return;
        event.preventDefault();
        this.pause();
        this.place(which, next);
        this.seek(isStart ? this.start : this.end);
    };

    /** Show the frame at `seconds`, once an animation frame: a drag asks for
     *  many, and only the last of each frame is worth decoding. */
    Trimmer.prototype.seek = function (seconds) {
        this.wanted = seconds;
        if (this.seekFrame) return;
        this.seekFrame = window.requestAnimationFrame(() => {
            this.seekFrame = 0;
            const video = this.video;
            const wanted = this.wanted;
            if (wanted === null || !(video.readyState >= 1)) return;
            try {
                if (this.drag && typeof video.fastSeek === "function") video.fastSeek(wanted);
                else video.currentTime = wanted;
            } catch (error) { /* a video that cannot seek shows what it has */ }
            this.drawHead();
        });
    };

    Trimmer.prototype.togglePlay = function () {
        const video = this.video;
        if (!video.paused) {
            this.pause();
            return;
        }
        const now = Number(video.currentTime) || 0;
        if (now < this.start || now >= this.end - 0.05) {
            try { video.currentTime = this.start; } catch (error) { /* fine */ }
        }
        const playing = video.play();
        if (playing && typeof playing.catch === "function") playing.catch(() => this.showPlaying());
    };

    Trimmer.prototype.pause = function () {
        try { this.video.pause(); } catch (error) { /* fine */ }
    };

    /** Played to the end of the part: stopped there, back at its start. */
    Trimmer.prototype.played = function () {
        const video = this.video;
        this.drawHead();
        if (!video.paused && Number(video.currentTime) >= this.end) {
            this.pause();
            try { video.currentTime = this.start; } catch (error) { /* fine */ }
        }
    };

    Trimmer.prototype.showPlaying = function () {
        const playing = !this.video.paused;
        this.play.textContent = playing ? "Pause" : "Play the part";
        this.play.setAttribute("aria-pressed", playing ? "true" : "false");
    };

    Trimmer.prototype.showSending = function (text, fraction) {
        this.sending.hidden = !text;
        this.sendingText.textContent = text || "";
        const share = Number(fraction);
        if (isFinite(share)) {
            this.sending.style.setProperty("--mc-video-sent", (Math.min(Math.max(share, 0), 1) * 100) + "%");
            this.sending.dataset.measured = "true";
        } else {
            delete this.sending.dataset.measured;
        }
    };

    /** The source: the picked file sent up, or WanGP's video found. Started as
     *  the trimmer opens, so the time spent choosing is spent sending. */
    Trimmer.prototype.prepare = function () {
        const options = this.options;
        if (options.file) {
            this.transfer = upload(options.file, (share) => {
                this.sent = share;
                if (!this.source) this.showSending("Sending the video… " + Math.round(share * 100) + "%", share);
            });
            this.preparing = this.transfer.promise;
        } else {
            this.showSending("Finding WanGP's video…");
            this.preparing = adoptWangp(options.wangp && options.wangp.src);
        }
        this.preparing.then((found) => {
            this.transfer = null;
            if (this.done) {
                giveUp(found.source);
                return;
            }
            this.source = found;
            this.showSending("");
            if (!this.duration && this.video.error) this.know(found.seconds);
            this.draw();
        }, (error) => {
            this.transfer = null;
            if (this.done || (error && error.cancelled)) return;
            this.sourceError = error;
            const text = (error && error.message) || "That video could not be read.";
            this.showSending("");
            this.sheet.say(text, "error");
            this.draw();
        });
    };

    /** Use: wait for what is left of the sending, then have the part cut. */
    Trimmer.prototype.confirm = function () {
        if (this.waiting || this.done || !(this.end > this.start)) return;
        this.waiting = true;
        this.pause();
        this.sheet.say("");
        this.draw();
        if (!this.source) {
            this.showSending(this.options.file ? "Sending the video… "
                             + Math.round(this.sent * 100) + "%" : "Finding WanGP's video…",
                             this.options.file ? this.sent : undefined);
        }
        this.preparing.then(() => {
            if (this.done || !this.source) throw this.sourceError || new Error("The video was not sent.");
            this.showSending("Cutting the clip…");
            this.cutting = true;
            return cut(this.source.source, this.start, this.end,
                       this.options.name || (this.options.file && this.options.file.name)
                       || "Video", this.look && !!this.described);
        }).then((staged) => {
            this.cutting = false;
            this.source = null;            // let go of by the server with the cut
            if (this.done) {
                // Closed while it was cut: nobody is waiting for the clip.
                dropStaged(staged && staged.token);
                return;
            }
            this.result = staged;
            this.sheet.close("use");
        }).catch((error) => {
            const cutting = this.cutting;
            this.cutting = false;
            if (this.done) {
                // A cut that failed keeps its video for another try; a trimmer
                // closed meanwhile gives it up now that the cut has let go.
                if (cutting && this.source) giveUp(this.source.source);
                return;
            }
            this.waiting = false;
            this.showSending("");
            const text = (error && error.message) || "That clip could not be cut.";
            this.sheet.say(text, "error");
            if (error && (error.status === 404 || error.code === "expired")) this.sourceError = error;
            this.draw();
        });
    };

    Trimmer.prototype.close = function () {
        this.done = true;
        this.pause();
        if (this.describedTimer) window.clearTimeout(this.describedTimer);
        if (this.transfer) this.transfer.abort();
        // A video being cut is the cut's until it answers (above): giving it up
        // under the cut would race the cut's own read of it.
        if (this.source && !this.result && !this.cutting) giveUp(this.source.source);
        if (this.seekFrame) window.cancelAnimationFrame(this.seekFrame);
        try {
            this.video.removeAttribute("src");
            this.video.load();
        } catch (error) { /* gone */ }
        if (this.objectUrl) {
            try { URL.revokeObjectURL(this.objectUrl); } catch (error) { /* fine */ }
        }
    };

    /** Choose the part of a video to show the model. See the file's comment. */
    function open(options) {
        options = options || {};
        if (!window.mcSheet || typeof window.mcSheet.open !== "function") {
            return Promise.resolve({refused: "The video trimmer needs the pop-over, which did not load. "
                                    + "Reload the page."});
        }
        if (!options.file && !(options.wangp && options.wangp.src)) {
            return Promise.resolve(null);
        }
        return capability().then((found) => {
            if (!found.readable) {
                const reason = found.reason || "A video cannot be sent to the model running.";
                say(reason, "warn");
                return {refused: reason};
            }
            return show(options, found);
        }, (error) => {
            const reason = (error && error.message) || "Whether a video can be sent could not be found out.";
            say(reason, "warn");
            return {refused: reason};
        });
    }

    function show(options, capability) {
        return new Promise((resolve) => {
            let trimmer = null;
            const sheet = window.mcSheet.open({
                name: "video",
                kind: "video",
                title: "The part of the video to show the model",
                subtitle: options.label || options.name || (options.file && options.file.name) || "",
                submit: () => { if (trimmer) trimmer.confirm(); },
                closed: () => {
                    trimmer.close();
                    resolve(trimmer.result || null);
                },
            });
            trimmer = new Trimmer(options, capability, sheet);
            trimmer.build();
            if (options.file) {
                trimmer.objectUrl = URL.createObjectURL(options.file);
                trimmer.video.src = trimmer.objectUrl;
            } else {
                trimmer.video.src = String(options.wangp.src);
                if (options.wangp.seconds) trimmer.know(Number(options.wangp.seconds));
            }
            trimmer.prepare();
            trimmer.draw();
            try { trimmer.use.focus({preventScroll: true}); } catch (error) { /* fine */ }
        });
    }

    /** Whether a picked file is a video: by its type, else by its name. */
    function isVideo(file) {
        if (!file) return false;
        const type = String(file.type || "");
        if (type.indexOf("video/") === 0) return true;
        if (type) return false;
        return /\.(mp4|m4v|mov|webm|mkv|avi|3gp|mpg|mpeg|ogv)$/i.test(String(file.name || ""));
    }

    return {VERSION, open, isVideo, estimate, capability,
            // For the checks: the arithmetic the estimate is made of.
            _arithmetic: {roundEven, smartResize, fitted, frameSize, sampled, tokens, framesFor,
                          framesSent}};
})();
