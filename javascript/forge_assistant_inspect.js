/*
 * @inspect: everything noted of a picture, drawn in the reply (docs/28-conversation-plus.md).
 *
 * Asked for on 2026-12-29: "a note inspector ... that will show me the full notes of that
 * image. @inspect or @inspect.image2 for example"; "I would like to see things like the
 * actual depth map and the actual pose frames and the actual B boxes, not just code ... So
 * that can all go within the reply that I'm asking for".
 *
 *   Panel   what the reply to a message with @inspect holds under its words, a part for each
 *           picture or video it names: the pose drawn over the picture, each layout's boxes
 *           over it, the depth as a picture and its map, the 3D skeleton to turn; then the
 *           note whole and every finding, with the numbers behind a drawing folded under it.
 *
 * The server says what is kept (mc_plus_inspect.detail), asked for once as the panel is
 * first drawn and again by Refresh: one bounded POST, nothing held open. The pose and the
 * skeleton are drawn by the Picture notes' own hands (mc_media.js). The cards of the room,
 * the Forge Assistant's panel and the WanGP studio draw it (forge_assistant_plus.js,
 * `Cards`), each inside a shadow root with `STYLE` in it.
 */
(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const WORD = "inspect";
    const COLOURS = ["#4cc9f0", "#ffb703", "#7ee787", "#ff5d8f", "#b794ff", "#ff8c42", "#2ee6c5", "#f4f06a",
                     "#ff7b72", "#8ab4ff"];
    const TOOLS = {zoom: "Looked closer", scan: "Looked at every part", compare: "Compared", colors: "Colours",
                   frame: "A frame", check: "Checked", layout: "Boxes", pose: "Pose", depth: "Depth",
                   rotate: "Turned", spatial: "Pose and depth"};
    const NO_NOTES = "No notes are kept of it yet. A reply that is shown the picture writes them.";

    function make(doc, tag, name, text) {
        const node = doc.createElement(tag);
        if (name) node.className = name;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function when(seconds) {
        const at = Number(seconds) || 0;
        if (!at) return "";
        try {
            return new Date(at * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "numeric",
                                                           minute: "2-digit"});
        } catch (error) {
            return "";
        }
    }

    function media() {
        const found = window.mcMedia;
        return found && typeof found.drawPose === "function" && typeof found.turntable === "function" ? found : null;
    }

    /** What a box is called before what it says: a person, a part of one, or words drawn in
     *  the picture; a thing is what it says. */
    function boxName(item) {
        if (item.person) return "Person " + item.person + (item.part ? ", " + item.part : "");
        return String(item.part || item.text || "");
    }

    /** A picture of the page's, its place kept while it comes, and what is said without it. */
    function picture(panel, doc, url, alt) {
        const frame = make(doc, "div", "in-frame");
        const image = make(doc, "img");
        image.alt = alt || "";
        frame.appendChild(image);
        const missing = () => {
            frame.classList.add("missing");
            frame.replaceChildren(make(doc, "span", "in-quiet", "Not kept any more"));
        };
        image.addEventListener("error", missing);
        if (!url) missing();
        else panel.env.picture(url).then((made) => { image.src = made; }, missing);
        return {frame, image};
    }

    /** A drawing with its name under it; pressed, it takes the whole width, and again gives
     *  it back. */
    function figure(doc, name, content, still, sized) {
        const node = make(doc, "figure", "in-figure");
        node.appendChild(content);
        const words = make(doc, "figcaption", "in-caption", name);
        node.appendChild(words);
        if (still) return node;
        const press = make(doc, "button", "in-wide");
        press.type = "button";
        press.setAttribute("aria-pressed", "false");
        press.setAttribute("aria-label", name + ": larger");
        press.addEventListener("click", () => {
            const wide = node.classList.toggle("wide");
            press.setAttribute("aria-pressed", String(wide));
            if (sized) sized();
        });
        content.appendChild(press);
        return node;
    }

    function posed(panel, doc, url, pose, spatial) {
        const {frame, image} = picture(panel, doc, url, "The pose over the picture");
        const canvas = make(doc, "canvas", "in-over");
        canvas.setAttribute("aria-hidden", "true");
        frame.appendChild(canvas);
        // At the size it is shown, so its lines are as thick on a small one as on a large one.
        const paint = () => {
            const hands = media();
            if (!hands || !image.naturalWidth) return;
            const width = Math.round((frame.clientWidth || 320) * (window.devicePixelRatio || 1));
            canvas.width = width;
            canvas.height = Math.round(width * image.naturalHeight / image.naturalWidth);
            hands.drawPose(canvas, pose.people, spatial.points, spatial.bones);
        };
        image.addEventListener("load", paint);
        const count = pose.people.length;
        return figure(doc, "Pose \u00b7 " + (count === 1 ? "1 person" : count + " people"), frame, false, paint);
    }

    /** A layout's boxes over the picture, and what each one says beside its colour: pointed
     *  at or pressed in the list, a box is the only one lit. */
    function boxed(panel, doc, url, layout, name) {
        const {frame} = picture(panel, doc, url, "The boxes over the picture");
        const colours = new Map();
        const list = make(doc, "ol", "in-boxes");
        const boxes = [];
        let held = -1;
        const light = (at) => {
            boxes.forEach((box, index) => box.classList.toggle("dim", at >= 0 && index !== at));
        };
        (layout.items || []).forEach((item, index) => {
            const whose = item.person ? "p" + item.person : "b" + index;
            if (!colours.has(whose)) colours.set(whose, COLOURS[colours.size % COLOURS.length]);
            const box = make(doc, "span", "in-box" + (item.part ? " part" : ""));
            box.style.cssText = "left: " + item.box[0] / 10 + "%; top: " + item.box[1] / 10 + "%; width: "
                + (item.box[2] - item.box[0]) / 10 + "%; height: " + (item.box[3] - item.box[1]) / 10
                + "%; --in-colour: " + colours.get(whose);
            box.appendChild(make(doc, "b", "", String(index + 1)));
            frame.appendChild(box);
            boxes.push(box);
            const row = make(doc, "li", item.part ? "part" : "");
            row.style.setProperty("--in-colour", colours.get(whose));
            const press = make(doc, "button", "in-box-row");
            press.type = "button";
            press.appendChild(make(doc, "b", "", String(index + 1)));
            const said = make(doc, "span");
            const title = boxName(item);
            if (title) said.appendChild(make(doc, "strong", "", title));
            const caption = String(item.caption || (title ? "" : item.label));
            if (caption && caption !== title) said.appendChild(doc.createTextNode((title ? " " : "") + caption));
            press.appendChild(said);
            press.addEventListener("pointerenter", () => light(index));
            press.addEventListener("pointerleave", () => light(held));
            press.addEventListener("click", () => {
                held = held === index ? -1 : index;
                light(held);
            });
            row.appendChild(press);
            list.appendChild(row);
        });
        return {figure: figure(doc, name + " \u00b7 " + (boxes.length === 1 ? "1 box" : boxes.length + " boxes"), frame),
                list};
    }

    function folded(doc, name, content) {
        const fold = make(doc, "details", "in-fold");
        fold.appendChild(make(doc, "summary", "", name));
        fold.appendChild(content);
        return fold;
    }

    function words(doc, text) {
        return make(doc, "p", "in-words", text);
    }

    function Panel(env) {
        this.env = env;
        this.data = null;
        this.node = null;
        this.found = null;
        this.asked = 0;
    }

    /** What the message opens as the server says it now; the node to draw. */
    Panel.prototype.update = function (data) {
        const doc = this.env.doc();
        if (!this.node || this.node.ownerDocument !== doc) {
            this.node = make(doc, "section", "in");
            this.node.setAttribute("aria-label", "Notes");
            if (this.found) this.draw();
        }
        this.data = data;
        if (!this.asked) this.load();
        return this.node;
    };

    /** Ask for what is kept, once now. What is drawn stays until it has come. */
    Panel.prototype.load = function () {
        this.asked += 1;
        const mine = this.asked;
        const doc = this.node.ownerDocument;
        if (!this.found) this.node.replaceChildren(make(doc, "p", "in-quiet", "Reading the notes…"));
        const selection = this.env.selection();
        return this.env.api("/inspect", {json: {character: selection.character, thread: selection.thread,
                                                of: this.data.of}}).then((found) => {
            if (!found || !found.ok) throw new Error((found && found.error && found.error.message) || "");
            if (mine !== this.asked) return;
            this.found = found.items || [];
            this.draw();
        }).catch((error) => {
            if (mine !== this.asked) return;
            const said = (error && error.message) || "The notes could not be read.";
            this.env.tell(said, "warn");
            if (this.found) return;
            const again = make(doc, "button", "in-act", "Try again");
            again.type = "button";
            again.addEventListener("click", () => this.load());
            this.node.replaceChildren(make(doc, "p", "in-quiet", said), again);
        });
    };

    Panel.prototype.draw = function () {
        const doc = this.node.ownerDocument;
        this.node.replaceChildren(...this.found.map((item) => this.part(doc, item)));
    };

    Panel.prototype.part = function (doc, item) {
        const part = make(doc, "article", "in-part");
        const head = make(doc, "header", "in-head");
        head.appendChild(make(doc, "h4", "in-title", "Notes of " + item.word));
        const acts = make(doc, "span", "in-acts");
        const again = make(doc, "button", "in-act", "Refresh");
        again.type = "button";
        again.title = "Read the notes again";
        again.addEventListener("click", () => this.load());
        acts.appendChild(again);
        const library = window.mcMedia && window.mcMedia.notesLibrary;
        if ((item.notes || []).length && typeof library === "function") {
            const edit = make(doc, "button", "in-act", "Picture notes…");
            edit.type = "button";
            edit.title = "Change or delete a note";
            edit.addEventListener("click", () => library({character: this.env.selection().character}));
            acts.appendChild(edit);
        }
        head.appendChild(acts);
        part.appendChild(head);
        if (item.error) {
            part.appendChild(make(doc, "p", "in-quiet", item.error));
            return part;
        }
        const drawn = make(doc, "div", "in-figures");
        const under = make(doc, "div", "in-text");
        const notes = item.notes || [];
        const layouts = [];
        if (item.made && item.made.layout) layouts.push([item.made.layout, "Made from"]);
        notes.forEach((note) => (note.findings || []).forEach((finding) => {
            if (finding.layout) layouts.push([finding.layout, "Boxes noted " + when(finding.at)]);
        }));
        notes.forEach((note) => {
            const spatial = note.spatial;
            if (!spatial) return;
            if (spatial.pose && spatial.pose.people.length) {
                drawn.appendChild(posed(this, doc, item.url, spatial.pose, spatial));
            }
            if (spatial.depth) {
                drawn.appendChild(figure(doc, "Depth \u00b7 nearer is lighter",
                                         picture(this, doc, spatial.depth.url, "The depth, nearer lighter").frame));
            }
            if (spatial.map) {
                const map = picture(this, doc, spatial.map.url, "The depth map as the model is told it").frame;
                map.classList.add("in-map");
                drawn.appendChild(figure(doc, "Depth map \u00b7 " + spatial.map.regions + " regions", map));
            }
        });
        layouts.forEach(([layout, name]) => {
            const made = boxed(this, doc, item.url, layout, name);
            drawn.appendChild(made.figure);
            const held = make(doc, "div");
            if (layout.caption) held.appendChild(words(doc, layout.caption));
            if (layout.background) held.appendChild(words(doc, "Background: " + layout.background));
            held.appendChild(made.list);
            under.appendChild(folded(doc, name + ": what each box says", held));
        });
        notes.forEach((note) => {
            const skeleton = note.spatial && note.spatial.skeleton;
            const hands = media();
            if (!skeleton || !hands) return;
            const table = hands.turntable(note.spatial.bones);
            const frame = make(doc, "div", "in-frame in-turn");
            frame.appendChild(table.canvas);
            drawn.appendChild(figure(doc, "In 3D \u00b7 drag to turn", frame, true));
            // Drawn once the canvas has its width on the page.
            window.requestAnimationFrame(() => table.show(skeleton));
        });
        // The picture itself, where nothing is drawn over it.
        if (!drawn.querySelector(".in-over, .in-box")) {
            drawn.insertBefore(figure(doc, item.word, picture(this, doc, item.url, item.word).frame), drawn.firstChild);
        }
        part.appendChild(drawn);
        const text = make(doc, "div", "in-text");
        if (item.made) {
            text.appendChild(make(doc, "h5", "", item.made.macro ? "Made by @" + item.made.macro : "Made by a macro"));
            if (item.made.layout) text.appendChild(folded(doc, "Its prompt as text", words(doc, item.made.prompt)));
            else text.appendChild(words(doc, item.made.prompt));
        }
        if (item.kind === "video") {
            text.appendChild(make(doc, "h5", "", "What was seen"));
            text.appendChild(words(doc, item.saw || "Nothing is written down about it yet."));
        } else if (!notes.length) text.appendChild(make(doc, "p", "in-quiet", NO_NOTES));
        notes.forEach((note) => {
            if (note.text) {
                text.appendChild(make(doc, "h5", "", "Note" + (note.edited ? ", edited" : "")
                    + (note.updated ? " \u00b7 " + when(note.updated) : "")));
                text.appendChild(words(doc, note.text));
            }
            (note.findings || []).forEach((finding) => {
                const name = (TOOLS[finding.tool] || "Found") + (finding.at ? " \u00b7 " + when(finding.at) : "")
                    + (finding.replaced ? " \u00b7 replaced by a newer one" : "");
                // What is drawn above is code here: folded away for who wants it.
                if (finding.layout || finding.tool === "pose" || finding.tool === "depth") {
                    text.appendChild(folded(doc, name + ", as text", words(doc, finding.text)));
                    return;
                }
                text.appendChild(make(doc, "h5", "", name));
                text.appendChild(words(doc, finding.text));
            });
        });
        if (under.childNodes.length) part.appendChild(under);
        part.appendChild(text);
        return part;
    };

    /** The @ list's rows: the word itself, and after its dot the conversation's pictures and
     *  videos -- "@inspect.2" and "@inspect.image2" find @inspect.image.2. */
    function rows(query, references) {
        const wanted = String(query || "").toLowerCase();
        const prefix = WORD + ".";
        if (wanted.indexOf(prefix) !== 0) {
            return wanted && WORD.indexOf(wanted) === 0
                ? [{name: WORD, kind: "tool", detail: "Show everything noted of a picture; add . to pick one"}] : [];
        }
        const rest = wanted.slice(prefix.length).replace(/^(image|video)(?=\d)/, "$1.").replace(/^(?=\d)/, "image.");
        return (references || []).filter((one) => /^(image|video)\.\d/.test(one.name) && one.name.indexOf(rest) === 0)
            .map((one) => ({name: prefix + one.name, kind: "tool", detail: "Its notes \u00b7 " + one.detail}));
    }

    const STYLE = [
        ".in { width: 100vw; max-width: 100%; container-type: inline-size; box-sizing: border-box; line-height: 1.45;",
        "  --in-line: var(--border-color-primary, rgba(127, 127, 127, 0.35));",
        "  --in-quiet: var(--body-text-color-subdued, inherit); display: flex; flex-direction: column; gap: 10px; }",
        ".in *, .in *::before { box-sizing: border-box; }",
        ".in-part { display: flex; flex-direction: column; gap: 12px; padding: 12px; border-radius: 12px;",
        "  border: 1px solid var(--in-line); background: var(--background-fill-primary, transparent); }",
        ".in button { font: inherit; color: inherit; cursor: pointer; margin: 0; }",
        ".in button:focus-visible, .in summary:focus-visible, .in canvas:focus-visible {",
        "  outline: 2px solid var(--color-accent, currentColor); outline-offset: 2px; }",
        ".in-head { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; }",
        ".in-title { margin: 0; font-size: 1.05em; font-weight: 600; }",
        ".in-acts { margin-left: auto; display: flex; gap: 6px; }",
        ".in-act { min-height: 34px; padding: 4px 12px; border-radius: 999px; border: 1px solid var(--in-line);",
        "  background: none; font-size: 0.88em; }",
        ".in-quiet { margin: 0; color: var(--in-quiet); font-size: 0.92em; }",
        ".in-figures { display: grid; gap: 10px; grid-template-columns: repeat(auto-fit, minmax(min(100%, 150px), 1fr));",
        "  align-items: start; }",
        ".in-figure { margin: 0; min-width: 0; display: flex; flex-direction: column; gap: 4px; }",
        ".in-figure.wide { grid-column: 1 / -1; }",
        ".in-caption { font-size: 0.82em; color: var(--in-quiet); }",
        ".in-frame { position: relative; border-radius: 8px; overflow: hidden; background: rgba(127, 127, 127, 0.15); }",
        ".in-frame img { display: block; width: 100%; height: auto; min-height: 60px; }",
        ".in-frame.missing { display: grid; place-items: center; min-height: 90px; }",
        ".in-map img { background: #fff; }",
        ".in-over { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }",
        ".in .in-wide { position: absolute; inset: 0; width: 100%; height: 100%; padding: 0; border: 0;",
        "  background: none; opacity: 1; cursor: zoom-in; }",
        ".in .wide .in-wide { cursor: zoom-out; }",
        ".in-turn { background: #14161a; }",
        ".in-turn canvas { display: block; width: 100%; aspect-ratio: 1; cursor: grab; touch-action: none; }",
        ".in-box { position: absolute; border: 2px solid var(--in-colour); border-radius: 3px; transition: opacity 120ms;",
        "  box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.45); }",
        ".in-box.part { border-width: 1px; border-style: dashed; }",
        ".in-box.dim { opacity: 0.12; }",
        ".in-box b, .in-box-row b { font-size: 11px; line-height: 16px; min-width: 16px; padding: 0 4px; text-align: center;",
        "  color: #111; background: var(--in-colour); border-radius: 2px; font-weight: 700; }",
        ".in-box b { position: absolute; left: 0; top: 0; }",
        ".in-boxes { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 2px; }",
        ".in-boxes .part { margin-left: 18px; }",
        ".in .in-box-row { display: flex; align-items: baseline; gap: 8px; width: 100%; text-align: left; padding: 5px 4px;",
        "  border: 0; border-radius: 6px; background: none; font-size: 0.92em; white-space: normal; }",
        ".in .in-box-row:hover { background: rgba(127, 127, 127, 0.14); }",
        ".in-box-row b { flex: none; }",
        ".in-text { display: flex; flex-direction: column; gap: 6px; }",
        ".in-text h5 { margin: 6px 0 0; font-size: 0.92em; font-weight: 600; }",
        ".in-words { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }",
        ".in-fold { border-top: 1px solid var(--in-line); }",
        ".in-fold summary { cursor: pointer; min-height: 36px; padding: 8px 0; font-size: 0.92em; }",
        ".in-fold .in-words { font-size: 0.9em; padding-bottom: 8px; }",
        "@media (prefers-reduced-motion: reduce) { .in-box { transition: none; } }",
    ].join("\n");

    NS.inspector = {Panel, rows, STYLE};
})();
