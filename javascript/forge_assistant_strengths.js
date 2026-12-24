/*
 * A WanGP macro's LoRA strengths, edited by phase and by step (docs/28 §109).
 *
 * Asked for on 2026-12-24: "I want to be able to edit the schedule the same way I do in our
 * lora plugin in wan2gp, directly editing strength, phase, schedule for LTX and minimax
 * lora." Until then a macro's editor had one box for it, in WanGP's own notation
 * (`1,0.8;0.7,0.5`), which stays: the box is what is saved, and this is another way to
 * write in it. What the box holds is drawn, and only a change made here writes it, so
 * opening an editor changes nothing.
 *
 *   read(token, run)    what a token is worth in each phase: one strength, or a value a
 *                       step, spread as WanGP spreads a list (`spread`); `odd`, a sentence,
 *                       for one only the box can edit (branches, more phases than the run)
 *   write(phases)       the token those phases are
 *   attach(options)     a LoRA's editor under its row: a chip a phase, opened by a press --
 *                       one strength or per step, a slider, - and +, a number from -10 to
 *                       10, and a bar a step, tapped to choose one or dragged to set it
 *                       with the others following
 *
 * `run` is the server's (mc_plus_macros.lora_run): `phases` run, `capacity`, the parts WanGP
 * takes, `steps` of each phase, and `match`, the steps of phase 1 that phase 2 goes on from.
 */
(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const LOWEST = -10;
    const HIGHEST = 10;
    const SLIDER_STEP = 0.05;
    const NUDGE = 0.01;
    // A bar each up to here; a longer run is the box's.
    const MOST_STEPS = 120;
    const DENSE = 12;
    const DRAG_PX = 4;
    const PREFS = "forge-assistant:lora-bars";
    const MINUS = "\u2212";
    const PER_STEP = "\u223f Per step";

    // -- the token ---------------------------------------------------------------------- //

    function tidy(value) {
        const number = Math.round(Number(value) * 10000) / 10000;
        return isFinite(number) ? (number === 0 ? 0 : number) : 0;
    }

    function shown(value) {
        return String(tidy(value)).replace("-", MINUS);
    }

    /** `list` over `count` steps, as WanGP's expand_slist spreads it. */
    function spread(list, count) {
        return Array.from({length: count}, (_none, at) => list[Math.floor(at * list.length / count)]);
    }

    function numbers(text) {
        const parts = text.split(",").map((part) => part.trim());
        const found = parts.map(Number);
        return parts.every((part, at) => part && isFinite(found[at]) && found[at] >= LOWEST && found[at] <= HIGHEST)
            ? found : null;
    }

    /** One phase: `text` as written, `list` its numbers, `steps` how many it runs over (0
     *  unknown). `flat` is its one strength, null while it is a value a step. */
    function phaseOf(text, steps) {
        const list = numbers(text);
        if (!list) return null;
        const single = list.length === 1;
        return {text, steps, flat: single ? list[0] : null,
                values: single ? null : steps ? spread(list, steps) : list.slice()};
    }

    function read(token, run) {
        const text = String(token || "").replace(/\s+/g, "") || "1";
        const steps = (run && run.steps) || [];
        const count = Math.max(1, Number(run && run.phases) || 1);
        const capacity = Math.max(count, Number(run && run.capacity) || 1);
        if (text.indexOf(":") !== -1) {
            return {odd: "It has branches (:), which only the box above can edit."};
        }
        const parts = text.split(";");
        if (parts.length > capacity) {
            return {odd: "It has " + parts.length + " phases and this macro runs " + count
                + ": WanGP would refuse it. Edit it in the box above."};
        }
        // With no ";" every phase plays the same: a list is spread over each of them.
        const phases = [];
        for (let at = 0; at < count; at += 1) {
            phases.push(phaseOf(parts[Math.min(at, parts.length - 1)], Number(steps[at]) || 0));
        }
        // What a phase this run leaves out is worth is kept for when it is run.
        const rest = parts.slice(count);
        if (phases.some((phase) => !phase) || rest.some((part) => !numbers(part))) {
            return {odd: "That is not a strength WanGP reads: numbers from " + MINUS + "10 to 10, with a comma "
                + "between steps and a semicolon between phases."};
        }
        return {phases, rest};
    }

    function textOf(phase) {
        return phase.text;
    }

    function write(phases, rest) {
        const parts = phases.map(textOf).concat(rest || []);
        // One strength in every phase is written once, as WanGP reads it.
        if (parts.every((part) => part === parts[0] && part.indexOf(",") === -1)) return parts[0];
        return parts.join(";");
    }

    function setFlat(phase, value) {
        phase.flat = tidy(value);
        phase.values = null;
        phase.text = String(phase.flat);
    }

    function setValues(phase, values) {
        phase.flat = null;
        phase.values = values.map(tidy);
        phase.text = phase.values.join(",");
    }

    /** Every step's value once step `at` (from 0) has moved by `delta`: the one `d` steps away
     *  by delta * pull^d, on a grid of 0.01, and none pushed past the slider's 0 to 1 further
     *  than it was. */
    function pulled(start, at, delta, pull) {
        const grid = (value) => Math.round(value * 100) / 100;
        return start.map((value, index) => {
            const far = Math.abs(index - at);
            const next = grid(value + delta * (far ? Math.pow(pull, far) : 1));
            if (next === grid(value)) return value;
            return Math.min(Math.max(1, value), Math.max(Math.min(0, value), next));
        });
    }

    /** What phase 2 goes on with from the end of phase 1: its matching steps, where they are
     *  known, else the strength it ends at. */
    function carried(first, second, run) {
        const match = (run && run.match) || [];
        if (match.length === second.steps && match.every((step) => step <= first.values.length)) {
            return match.map((step) => first.values[step - 1]);
        }
        return Array.from({length: second.steps}, () => first.values[first.values.length - 1]);
    }

    // -- how the bars answer a pointer, kept in this browser ------------------------------ //

    function prefs() {
        if (!prefs.kept) {
            prefs.kept = {drag: false, pull: 0.5};
            try {
                const saved = JSON.parse(window.localStorage.getItem(PREFS) || "null");
                if (saved) {
                    prefs.kept.drag = saved.drag === true;
                    if (isFinite(saved.pull)) prefs.kept.pull = Math.max(0, Math.min(1, Number(saved.pull)));
                }
            } catch (error) { /* this visit only */ }
        }
        return prefs.kept;
    }

    function keepPrefs() {
        try {
            window.localStorage.setItem(PREFS, JSON.stringify(prefs.kept));
        } catch (error) { /* this visit only */ }
    }

    // What Copy took, for Paste on another LoRA of any macro on this page.
    let copied = "";

    // -- the page ------------------------------------------------------------------------- //

    function make(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function press(className, text, title, act) {
        const node = make("button", className, text);
        node.type = "button";
        if (title) node.title = title;
        node.addEventListener("click", act);
        return node;
    }

    /** `options`: `input`, the strength box, which holds what is saved; `run`; `opened()`, told
     *  when this editor opens, so the form shuts the others. Answers `{node, shut(),
     *  setRun(run)}`. */
    function attach(options) {
        const input = options.input;
        const node = make("div", "mc-plus-strengths");
        let run = options.run;
        let open = -1;
        let picked = 0;
        let held = null;
        let mine = false;
        // The editor open now, painted again without being made again under a drag.
        let live = null;
        // What a phase was before it changed between one strength and per step.
        const aside = [];

        const label = (at) => (held.phases.length > 1 ? "Phase " + (at + 1) : "Strength");

        const commit = () => {
            input.value = write(held.phases, held.rest);
            mine = true;
            input.dispatchEvent(new Event("input", {bubbles: true}));
            mine = false;
            paint();
        };

        /** A phase that runs another way now: what is drawn of it is of the old one. */
        const remake = () => {
            live = null;
            commit();
            draw();
        };

        const paint = () => {
            if (live) live();
            Array.prototype.forEach.call(node.querySelectorAll(".mc-plus-phase"), (chip, at) => {
                const phase = held.phases[at];
                chip.querySelector(".mc-plus-phase-value").textContent = phase.flat === null
                    ? PER_STEP : shown(phase.flat);
            });
        };

        // A control that changes no strength is no change of the macro's.
        const quiet = (control) => {
            ["input", "change"].forEach((name) => control.addEventListener(name, (event) => event.stopPropagation()));
            return control;
        };

        /** - slider number +: `value()` what is set, `set(value)` sets it. */
        const weightLine = (name, value, set) => {
            const line = make("div", "mc-plus-weight");
            const nudge = (delta) => {
                const next = tidy(value() + delta);
                if (next >= LOWEST && next <= HIGHEST) set(next);
            };
            const range = make("input", "mc-plus-weight-range");
            range.type = "range";
            range.min = "0";
            range.max = "1";
            range.step = String(SLIDER_STEP);
            range.setAttribute("aria-label", name + ", 0 to 1");
            range.addEventListener("input", (event) => {
                event.stopPropagation();
                set(Number(range.value));
            });
            const number = make("input", "mc-plus-number mc-plus-weight-number");
            number.type = "number";
            number.min = String(LOWEST);
            number.max = String(HIGHEST);
            number.step = String(NUDGE);
            number.setAttribute("aria-label", name);
            number.addEventListener("input", (event) => {
                event.stopPropagation();
                const typed = number.value.trim() === "" ? NaN : Number(number.value);
                if (isFinite(typed) && typed >= LOWEST && typed <= HIGHEST) set(tidy(typed));
            });
            number.addEventListener("blur", () => draw());
            const past = make("span", "mc-plus-hint mc-plus-weight-past");
            line.appendChild(press("mc-plus-nudge", MINUS, "0.01 less", () => nudge(-NUDGE)));
            line.appendChild(range);
            line.appendChild(number);
            line.appendChild(press("mc-plus-nudge", "+", "0.01 more", () => nudge(NUDGE)));
            line.appendChild(past);
            const draw = (quietly) => {
                const now = value();
                range.value = String(Math.max(0, Math.min(1, now)));
                // What is being typed is left as it is typed.
                if (document.activeElement !== number || quietly !== true) number.value = String(tidy(now));
                past.hidden = now >= 0 && now <= 1;
                past.textContent = past.hidden ? "" : shown(now) + " is past the slider's 0 to 1: the number is "
                    + "what applies.";
            };
            return {node: line, draw};
        };

        const paintBar = (bar, value, at) => {
            bar.querySelector(".mc-plus-bar-value").textContent = shown(value);
            bar.querySelector(".mc-plus-bar-up i").style.height = Math.max(0, Math.min(1, value)) * 100 + "%";
            bar.querySelector(".mc-plus-bar-down i").style.height = Math.max(0, Math.min(1, -value)) * 100 + "%";
            bar.classList.toggle("past", value > 1 || value < -1);
            bar.classList.toggle("picked", at === picked);
            bar.setAttribute("aria-pressed", String(at === picked));
            bar.setAttribute("aria-label", "Step " + (at + 1) + ", " + shown(value));
            bar.title = "Step " + (at + 1) + ": " + shown(value);
        };

        const barsOf = (phase, name) => {
            const strip = make("div", "mc-plus-bars" + (phase.values.length > DENSE ? " dense" : ""));
            strip.setAttribute("role", "group");
            strip.setAttribute("aria-label", name + ", a bar a step. Left and Right choose the step beside, Up and "
                + "Down set it");
            const bars = phase.values.map((_value, at) => {
                const bar = press("mc-plus-bar", undefined, "", () => {
                    picked = at;
                    paint();
                });
                bar.appendChild(make("span", "mc-plus-bar-value"));
                const up = make("span", "mc-plus-bar-up");
                up.appendChild(make("i"));
                const down = make("span", "mc-plus-bar-down");
                down.appendChild(make("i"));
                bar.appendChild(up);
                bar.appendChild(down);
                bar.appendChild(make("span", "mc-plus-bar-step", at + 1));
                strip.appendChild(bar);
                return bar;
            });
            const move = (from, at, delta) => {
                setValues(phase, pulled(from, at, delta, prefs().drag ? prefs().pull : 0));
                commit();
            };
            strip.addEventListener("keydown", (event) => {
                const at = bars.indexOf(event.target);
                if (at < 0 || event.altKey || event.ctrlKey || event.metaKey) return;
                if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
                    picked = Math.max(0, Math.min(bars.length - 1, at + (event.key === "ArrowLeft" ? -1 : 1)));
                    bars[picked].focus();
                    paint();
                } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
                    picked = at;
                    move(phase.values, at, (event.shiftKey ? 0.1 : NUDGE) * (event.key === "ArrowUp" ? 1 : -1));
                } else {
                    return;
                }
                event.preventDefault();
                event.stopPropagation();
            });
            strip.addEventListener("pointerdown", (event) => {
                const at = bars.findIndex((bar) => bar.contains(event.target));
                if (!prefs().drag || at < 0 || event.button > 0) return;
                event.preventDefault();
                picked = at;
                paint();
                const from = phase.values.slice();
                // A bar's height above zero is a strength of 1.
                const unit = bars[at].querySelector(".mc-plus-bar-up").getBoundingClientRect().height || 96;
                const start = event.clientY;
                let anchor = null;
                try {
                    strip.setPointerCapture(event.pointerId);
                } catch (error) { /* not every pointer can be */ }
                const moved = (next) => {
                    if (next.pointerId !== event.pointerId) return;
                    if (anchor === null) {
                        if (Math.abs(next.clientY - start) < DRAG_PX) return;
                        anchor = next.clientY;
                    }
                    move(from, at, (anchor - next.clientY) / unit);
                };
                const done = (last) => {
                    if (last.pointerId !== event.pointerId) return;
                    strip.removeEventListener("pointermove", moved);
                    window.removeEventListener("pointerup", done);
                    window.removeEventListener("pointercancel", done);
                };
                strip.addEventListener("pointermove", moved);
                window.addEventListener("pointerup", done);
                window.addEventListener("pointercancel", done);
            });
            // A finger on the bars is a drag's while Drag is on, and the page's otherwise.
            strip.addEventListener("touchmove", (event) => {
                if (prefs().drag && event.cancelable) event.preventDefault();
            }, {passive: false});
            return {node: strip, draw: () => {
                strip.classList.toggle("dragged", prefs().drag);
                bars.forEach((bar, at) => paintBar(bar, phase.values[at], at));
            }};
        };

        const choice = (className, name, items) => {
            const group = make("span", "mc-plus-choice " + className);
            group.setAttribute("role", "radiogroup");
            group.setAttribute("aria-label", name);
            items.forEach((item) => {
                const node = press("", item.label, item.title, () => {
                    if (!item.on) item.act();
                });
                node.setAttribute("role", "radio");
                node.setAttribute("aria-checked", String(!!item.on));
                node.disabled = !!item.off;
                group.appendChild(node);
            });
            return group;
        };

        const editorOf = (at) => {
            const phase = held.phases[at];
            const name = label(at);
            const box = make("div", "mc-plus-strength");
            const head = make("div", "mc-plus-strength-row");
            const perStep = phase.flat === null;
            const canStep = perStep || phase.steps > 1 && phase.steps <= MOST_STEPS;
            aside[at] = aside[at] || {};
            head.appendChild(choice("mc-plus-how", name + ": one strength or per step", [
                {label: "One strength", on: !perStep, title: "The same strength at every step", act: () => {
                    aside[at].values = phase.values;
                    const own = phase.values.filter((value) => value !== 0)[0];
                    setFlat(phase, aside[at].flat !== undefined ? aside[at].flat : own || 0);
                    remake();
                }},
                {label: PER_STEP, on: perStep, off: !canStep, title: canStep
                    ? "A strength of its own at each step" : "How many steps this phase runs is not known here",
                 act: () => {
                    const before = aside[at].values;
                    aside[at].flat = phase.flat;
                    setValues(phase, before && before.length === phase.steps ? before
                        : Array.from({length: phase.steps}, () => phase.flat));
                    remake();
                }}]));
            const first = held.phases[0];
            if (at === 1 && first.flat === null && phase.steps > 1) {
                head.appendChild(press("mc-plus-carry", "Fill from phase 1", "Phase 2 goes on from the end of phase 1: "
                    + carried(first, phase, run).map(shown).join(", "), () => {
                    if (phase.flat !== null) aside[at].flat = phase.flat;
                    setValues(phase, carried(first, phase, run));
                    remake();
                }));
            }
            box.appendChild(head);
            if (!perStep) {
                const line = weightLine(name, () => phase.flat, (value) => {
                    setFlat(phase, value);
                    commit();
                });
                box.appendChild(line.node);
                live = () => line.draw(true);
                line.draw();
                return box;
            }
            if (phase.values.length > MOST_STEPS) {
                box.appendChild(make("span", "mc-plus-hint", "It runs " + phase.values.length + " steps, more than "
                    + "there are bars for: edit it in the box above."));
                live = null;
                return box;
            }
            picked = Math.max(0, Math.min(picked, phase.values.length - 1));
            const bars = barsOf(phase, name);
            box.appendChild(bars.node);
            const row = make("div", "mc-plus-strength-row");
            const said = make("span", "mc-plus-hint mc-plus-step-said");
            row.appendChild(said);
            row.appendChild(choice("mc-plus-bar-mode", "The bars", [
                {label: "Tap", on: !prefs().drag, title: "Tap a step to choose it, then set it below",
                 act: () => { prefs().drag = false; keepPrefs(); draw(); }},
                {label: "Drag", on: prefs().drag, title: "Drag a step up or down to set it",
                 act: () => { prefs().drag = true; keepPrefs(); draw(); }}]));
            if (prefs().drag) {
                const follow = make("label", "mc-plus-follow");
                follow.title = "How much the other steps move with the one you drag: at 0% none, at 100% all of them by as "
                    + "much, and between them the nearer a step the more";
                follow.appendChild(make("span", "", "Others follow"));
                const pull = quiet(make("input"));
                pull.type = "range";
                pull.min = "0";
                pull.max = "100";
                pull.step = "5";
                pull.value = String(Math.round(prefs().pull * 100));
                const words = make("span", "mc-plus-follow-value", pull.value + "%");
                pull.addEventListener("input", () => {
                    prefs().pull = Number(pull.value) / 100;
                    words.textContent = pull.value + "%";
                    keepPrefs();
                });
                follow.appendChild(pull);
                follow.appendChild(words);
                row.appendChild(follow);
            }
            box.appendChild(row);
            const line = weightLine(name + ", the chosen step", () => phase.values[picked], (value) => {
                const next = phase.values.slice();
                next[picked] = value;
                setValues(phase, next);
                commit();
            });
            box.appendChild(line.node);
            live = () => {
                bars.draw();
                said.textContent = "Step " + (picked + 1) + " of " + phase.values.length;
                line.draw(true);
            };
            live();
            return box;
        };

        /** Everything made again: another phase, another way of running one, another token. */
        const draw = () => {
            // A choice pressed is made again: the keyboard stays on it.
            const at = document.activeElement;
            const group = at && node.contains(at) ? at.closest(".mc-plus-choice") : null;
            const back = group ? "." + group.className.split(" ")[1] + " [aria-checked=\"true\"]" : "";
            node.textContent = "";
            live = null;
            held = run ? read(input.value, run) : {odd: ""};
            if (held.odd !== undefined) {
                node.hidden = !held.odd;
                if (held.odd) node.appendChild(make("span", "mc-plus-hint mc-plus-odd", held.odd));
                return;
            }
            node.hidden = false;
            const chips = make("div", "mc-plus-strength-row mc-plus-phases");
            held.phases.forEach((phase, at) => {
                const chip = press("mc-plus-phase", undefined, open === at ? "Close" : "Edit "
                    + label(at).toLowerCase() + (phase.steps ? ", which runs " + phase.steps + " steps" : ""), () => {
                    const shut = open === at;
                    if (!shut && open === -1 && options.opened) options.opened();
                    open = shut ? -1 : at;
                    picked = 0;
                    draw();
                    const again = node.querySelectorAll(".mc-plus-phase")[at];
                    if (again) again.focus();
                });
                chip.setAttribute("aria-expanded", String(open === at));
                chip.appendChild(make("span", "", label(at)));
                chip.appendChild(make("span", "mc-plus-phase-value"));
                chips.appendChild(chip);
            });
            if (open !== -1) {
                const paste = press("mc-plus-paste", "Paste", "Give this LoRA what was copied", () => {
                    if (!copied) return;
                    input.value = copied;
                    held = read(copied, run);
                    mine = true;
                    input.dispatchEvent(new Event("input", {bubbles: true}));
                    mine = false;
                    draw();
                });
                paste.disabled = !copied;
                chips.appendChild(press("mc-plus-copy", "Copy", "Copy this LoRA's strengths, every phase and step", () => {
                    copied = write(held.phases, held.rest);
                    paste.disabled = false;
                }));
                chips.appendChild(paste);
            }
            node.appendChild(chips);
            if (open >= held.phases.length) open = -1;
            if (open !== -1) node.appendChild(editorOf(open));
            paint();
            const again = back ? node.querySelector(back) : null;
            if (again) again.focus();
        };

        input.addEventListener("input", () => {
            if (mine) return;
            aside.length = 0;
            draw();
        });
        draw();
        return {node, shut: () => {
            if (open === -1) return;
            open = -1;
            draw();
        }, setRun: (next) => {
            run = next || null;
            aside.length = 0;
            draw();
        }};
    }

    NS.loraStrengths = {read, write, spread, pulled, carried, attach};
}());
