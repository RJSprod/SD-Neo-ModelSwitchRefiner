"""Conversation+ in Forge: a snapshot of Generate's values, and a macro run as Generate runs.

The parameter lists below are Forge Neo's own (``modules/txt2img.py``'s
``txt2img_create_processing``, ``modules/img2img.py``'s ``img2img_function``), cut
after ``override_settings_texts`` -- what :func:`mc_plus_forge.positions` reads --
because the run puts the prompt, the size, the overrides and the picture in by name.
"""

from __future__ import annotations

import functools
import json
import logging
import sys
import threading
import time
import types

import pytest

import mc_plus_forge as forge


def txt2img_create_processing(id_task, request, prompt, negative_prompt, prompt_styles, n_iter,
                              batch_size, cfg_scale, distilled_cfg_scale, height, width,
                              enable_hr, denoising_strength, hr_scale, hr_upscaler,
                              hr_second_pass_steps, hr_resize_x, hr_resize_y, hr_checkpoint_name,
                              hr_additional_modules, hr_sampler_name, hr_scheduler, hr_prompt,
                              hr_negative_prompt, hr_cfg, hr_distilled_cfg, override_settings_texts,
                              *args, force_enable_hr=False):
    raise AssertionError("never called")


def img2img_function(id_task, request, mode, prompt, negative_prompt, prompt_styles, init_img,
                     sketch, sketch_fg, init_img_with_mask, init_img_with_mask_fg,
                     inpaint_color_sketch, inpaint_color_sketch_fg, init_img_inpaint,
                     init_mask_inpaint, mask_blur, mask_alpha, inpainting_fill, n_iter, batch_size,
                     cfg_scale, distilled_cfg_scale, image_cfg_scale, denoising_strength,
                     selected_scale_tab, height, width, scale_by, resize_mode, inpaint_full_res,
                     inpaint_full_res_padding, inpainting_mask_invert, img2img_batch_input_dir,
                     img2img_batch_output_dir, img2img_batch_inpaint_mask_dir,
                     override_settings_texts, *args):
    raise AssertionError("never called")


TXT2IMG_NAMES = ["id_task"] + list(txt2img_create_processing.__code__.co_varnames[2:27])
IMG2IMG_NAMES = ["id_task"] + list(img2img_function.__code__.co_varnames[2:37])


class Control:
    """A Gradio control as :mod:`mc_plus_forge` reads one."""

    def __init__(self, elem_id="", value=None, label="", kind="Textbox"):
        self.elem_id, self.value, self.label = elem_id, value, label
        self.__class__ = type(kind, (Control,), {})

    def preprocess(self, value):
        return ("pre", value)


class Script:
    def __init__(self, title, begin, end):
        self.args_from, self.args_to, self._title = begin, end, title

    def title(self):
        return self._title


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(forge, "_seen", {})
    monkeypatch.setattr(forge, "_wired", {})
    monkeypatch.setattr(forge, "_captures", {})


@pytest.fixture
def host(monkeypatch):
    """Forge's txt2img and img2img modules, its main thread, and the state calls a run makes."""
    import modules
    import modules_forge

    calls = []
    pictures = {"made": []}

    def generate(tab):
        def function(id_task, request, *args):
            calls.append({"tab": tab, "task": id_task, "user": request.username, "args": args,
                          "job": modules.shared.state.job,
                          "current": modules.progress.current_task})
            return (modules_gr_update(value=list(pictures["made"])), None, "{}", "", "")
        return function

    def modules_gr_update(**kwargs):
        return dict(kwargs, __type__="update")

    txt2img = types.ModuleType("modules.txt2img")
    txt2img.txt2img = generate("txt2img")
    txt2img.txt2img_create_processing = txt2img_create_processing
    img2img = types.ModuleType("modules.img2img")
    img2img.img2img = generate("img2img")
    img2img.img2img_function = img2img_function
    main_thread = types.ModuleType("modules_forge.main_thread")
    main_thread.last_exception = None
    for name, module in (("modules.txt2img", txt2img), ("modules.img2img", img2img),
                         ("modules_forge.main_thread", main_thread)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(modules, "txt2img", txt2img, raising=False)
    monkeypatch.setattr(modules, "img2img", img2img, raising=False)
    monkeypatch.setattr(modules_forge, "main_thread", main_thread, raising=False)

    events = []
    state = modules.shared.state

    def begin(job=""):
        events.append(("begin", job))
        state.job = job
        state.interrupted = False

    def end():
        events.append(("end", state.job))

    def interrupt():
        events.append(("interrupt", state.job))
        state.interrupted = True

    monkeypatch.setattr(state, "begin", begin, raising=False)
    monkeypatch.setattr(state, "end", end, raising=False)
    monkeypatch.setattr(state, "interrupt", interrupt, raising=False)
    recorded = []
    monkeypatch.setattr(modules.progress, "record_results",
                        lambda task, result: recorded.append(task), raising=False)
    return types.SimpleNamespace(modules=modules, calls=calls, pictures=pictures, events=events,
                                 recorded=recorded, txt2img=txt2img, img2img=img2img,
                                 main_thread=main_thread, state=state)


def wire_tab(monkeypatch, tab, inputs, runner=None):
    import modules

    forge._wired[tab] = {"inputs": inputs}
    runner = runner or types.SimpleNamespace(inputs=[], scripts=[])
    monkeypatch.setattr(modules.scripts, "scripts_" + tab, runner)
    return runner


CREATIVE_TITLE = "Krea Creative Mode"


def txt2img_inputs(stitch=True, extra_script=None, sampler=False, literals=False):
    """Forge's own inputs in its order, then the script selector and the scripts'.
    ``sampler``: Forge's Sampler script (steps, sampler, schedule type) as well;
    ``literals``: this extension's Krea Creative script, its switch and its two Literal
    Prompt boxes by their element ids."""
    own = [Control("", None, kind="State")]
    for name in TXT2IMG_NAMES[1:]:
        kind = "Slider" if name in ("width", "height", "n_iter", "batch_size") else "Textbox"
        own.append(Control("txt2img_" + name, None, kind=kind))
    selector = Control("script_list", "None", kind="Dropdown")
    custom, scripts = [selector], []
    if extra_script:
        control = Control("extra_" + extra_script, "extra default", kind="Checkbox")
        scripts.append(Script(extra_script, len(custom), len(custom) + 1))
        custom.append(control)
    if sampler:
        steps = Control("txt2img_steps", 20, kind="Slider")
        steps.minimum, steps.maximum, steps.step = 1, 150, 1
        name = Control("txt2img_sampling", "Euler", kind="Dropdown")
        name.choices = [("Euler", "Euler"), ("DPM++ 2M", "DPM++ 2M")]
        schedule = Control("txt2img_scheduler", "Simple", kind="Dropdown")
        schedule.choices = ["Automatic", "Simple", "Karras"]
        scripts.append(Script("Sampler", len(custom), len(custom) + 3))
        custom += [steps, name, schedule]
    if literals:
        creative = [Control("mc-krea-creative-enabled", False, kind="Checkbox"),
                    Control(forge.LITERAL_IDS["positive"], "", label="Positive Literal"),
                    Control(forge.LITERAL_IDS["negative"], "", label="Negative Literal")]
        scripts.append(Script(CREATIVE_TITLE, len(custom), len(custom) + 3))
        custom += creative
    if stitch:
        switch = Control("", False, label="Enable", kind="Checkbox")
        gallery = Control("txt2img_imagestitch_integrated_ref_latent", None, kind="Gallery")
        scripts.append(Script(forge.STITCH_TITLE, len(custom), len(custom) + 2))
        custom += [switch, gallery]
    seed = Control("txt2img_seed", -1, kind="Number")
    scripts.append(Script("Seed", len(custom), len(custom) + 1))
    custom.append(seed)
    return own + custom, types.SimpleNamespace(inputs=custom, scripts=scripts)


def place(names, name):
    return names.index(name)


class TestPlainValues:
    def test_plain_data_is_kept(self):
        assert forge._plain([1, 2.5, "a", None, True, {"k": [1]}]) == [1, 2.5, "a", None, True, {"k": [1]}]

    def test_a_picture_is_never_kept_nor_a_list_with_a_hole_where_it_was(self):
        picture = object()
        assert forge._plain(picture) == forge.SKIP
        assert forge._plain([(picture, None)]) == forge.SKIP
        assert forge._plain({"image": picture, "caption": "x"}) == forge.SKIP
        assert forge._plain(["a", [picture]]) == forge.SKIP

    def test_deep_long_and_wide_values_are_bounded(self):
        deep = [[[[[[[[1]]]]]]]]
        assert forge._plain(deep) == forge.SKIP
        assert len(forge._plain("x" * 30000)) == 20000
        assert len(forge._plain(list(range(400)))) == 256


class TestTheCapture:
    def test_a_capture_is_kept_under_its_token_and_handed_over_once(self, monkeypatch):
        inputs, runner = txt2img_inputs()
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        capture = forge._capture_for("txt2img")
        capture("0123456789abcdef", "a cat", 512, object())
        found = forge.captured("0123456789abcdef")
        assert found["tab"] == "txt2img"
        assert found["values"] == ["a cat", 512, forge.SKIP]
        assert len(found["descriptors"]) == len(inputs)
        assert forge.captured("0123456789abcdef") is None

    def test_a_token_that_is_not_one_is_ignored(self):
        capture = forge._capture_for("txt2img")
        for token in ("", "short", "0123456789ABCDEF", "../../0123456789abcdef", None):
            capture(token, "x")
        assert forge._captures == {}

    def test_a_stale_capture_is_no_capture(self, monkeypatch):
        capture = forge._capture_for("img2img")
        capture("0123456789abcdef", "x")
        forge._captures["0123456789abcdef"]["at"] -= forge.CAPTURE_TTL + 1
        assert forge.captured("0123456789abcdef") is None

    def test_only_the_newest_few_are_kept(self, monkeypatch):
        """Each capture is made older than the next, and every one older than a fresh one.

        The ages count back from the clock rather than being written as numbers. The monotonic
        clock counts from the machine's start, so an age written as 1000 is newer than a fresh
        capture on a machine that has been up for less than about seventeen minutes. Then the
        capture just made is the one dropped: this test failed that way on a container that had
        been up for fifteen minutes.
        """
        capture = forge._capture_for("txt2img")
        tokens = ["%016x" % n for n in range(forge.MAX_CAPTURES + 3)]
        for at, token in enumerate(tokens):
            capture(token, "x")
            forge._captures[token]["at"] = time.monotonic() - 1000.0 + at
        assert sorted(forge._captures) == tokens[3:]


class TestTheWiring:
    def test_each_generate_button_is_remembered_with_its_blocks(self, monkeypatch):
        root = object()
        monkeypatch.setitem(sys.modules, "gradio.context",
                            types.SimpleNamespace(Context=types.SimpleNamespace(root_block=root)))
        button = Control("txt2img_generate")
        forge.on_after_component(button, elem_id="txt2img_generate")
        forge.on_after_component(Control("txt2img_prompt"), elem_id="txt2img_prompt")
        assert forge._seen == {"txt2img": {"button": button, "root": root}}

    def test_generates_inputs_are_found_through_its_click(self):
        button = Control("txt2img_generate")
        button._id = 7
        inputs = [Control("a"), Control("txt2img_prompt")]
        # Laid out as Generate's and longer: only that they are not its click leaves them out.
        longer = [Control("txt2img_prompt"), Control("x"), Control("y")]
        root = types.SimpleNamespace(fns={
            1: types.SimpleNamespace(targets=[(7, "change")], inputs=longer),
            2: types.SimpleNamespace(targets=[(8, "click")], inputs=longer),
            3: types.SimpleNamespace(targets=[(7, "click")], inputs=inputs)})
        forge._seen["txt2img"] = {"button": button, "root": root}
        assert forge.generate_inputs("txt2img") == inputs
        assert forge.generate_inputs("img2img") is None

    def test_each_tab_gets_a_hidden_button_bound_to_generates_inputs_and_nothing_else(self):
        import gradio as gr

        button = Control("txt2img_generate")
        button._id = 7
        inputs = [Control("a"), Control("txt2img_prompt")]
        forge._seen["txt2img"] = {"button": button, "root": types.SimpleNamespace(
            fns=[types.SimpleNamespace(targets=[(7, "click")], inputs=inputs)])}
        made = forge.wire(gr)
        assert list(made) == ["txt2img"]
        assert made["txt2img"].elem_id == "mc-plus-capture-txt2img"
        assert made["txt2img"].visible is False
        (kind, bound), = made["txt2img"]._callbacks
        assert kind == "click"
        assert bound["inputs"][1:] == inputs
        assert bound["inputs"][0].elem_id == "mc-plus-capture-token"
        # Never another tab's component in an outputs list.
        assert bound["outputs"] == []
        # Out of the queue, and every press handed over: one made while the last is on
        # its way is not dropped, as Gradio 4.40's default would.
        assert bound["queue"] is False
        assert bound["trigger_mode"] == "multiple"
        assert forge.wired("txt2img") and not forge.wired("img2img")


class TestWhatEachInputIs:
    def test_forges_own_by_place_and_a_scripts_by_its_title(self, monkeypatch):
        inputs, runner = txt2img_inputs()
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        found = forge.describe("txt2img")
        own = len(TXT2IMG_NAMES)
        assert found[1] == {"type": "Textbox", "elem_id": "txt2img_prompt", "label": "", "fixed": 1}
        assert found[own] == {"type": "Dropdown", "elem_id": "script_list", "label": "",
                              "script": forge.SELECTOR, "arg": 0}
        assert (found[own + 1]["script"], found[own + 1]["arg"]) == (forge.STITCH_TITLE, 0)
        assert (found[own + 2]["script"], found[own + 2]["arg"]) == (forge.STITCH_TITLE, 1)
        assert (found[own + 3]["script"], found[own + 3]["arg"]) == ("Seed", 0)

    def test_a_control_no_script_owns_is_counted_after_the_selector(self, monkeypatch):
        inputs, runner = txt2img_inputs(stitch=False)
        runner.inputs.append(Control("loose", kind="Checkbox"))
        inputs.append(runner.inputs[-1])
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        assert forge.describe("txt2img")[-1]["custom"] == len(runner.inputs) - 1


class TestRebuild:
    def snapshot(self, monkeypatch, **layout):
        inputs, runner = txt2img_inputs(**layout)
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        values = ["task"] + ["v-" + name for name in TXT2IMG_NAMES[1:]] + \
            ["None"] + ([True, forge.SKIP] if layout.get("stitch", True) else []) + [1234]
        return {"values": values, "descriptors": forge.describe("txt2img")}

    def test_the_same_layout_gives_the_same_values(self, monkeypatch):
        frozen = self.snapshot(monkeypatch)
        args = forge.rebuild("txt2img", frozen)
        assert args[1] == "v-prompt" and args[place(TXT2IMG_NAMES, "width")] == "v-width"
        stitch = len(TXT2IMG_NAMES) + 1
        assert args[stitch] is True
        # The picture was never kept: the gallery takes its default.
        assert args[stitch + 1] == ("pre", None) or args[stitch + 1] is None

    def test_a_script_added_before_another_moves_nothing(self, monkeypatch):
        frozen = self.snapshot(monkeypatch)
        inputs, runner = txt2img_inputs(extra_script="Inserted")
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        args = forge.rebuild("txt2img", frozen)
        own = len(TXT2IMG_NAMES)
        assert args[own + 1] == ("pre", "extra default")  # the new control's default
        assert args[own + 2] is True                      # ImageStitch's switch, found by title
        assert args[own + 4] == 1234                      # the seed, found by its id

    def test_a_control_forge_adds_in_the_middle_moves_nothing(self, monkeypatch):
        frozen = self.snapshot(monkeypatch)
        inputs, runner = txt2img_inputs()
        inputs.insert(3, Control("txt2img_new_thing", "new default", kind="Textbox"))
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        args = forge.rebuild("txt2img", frozen)
        assert args[1] == "v-prompt"
        assert args[3] == ("pre", "new default")
        assert args[4] == "v-prompt_styles"
        assert args[place(TXT2IMG_NAMES, "width") + 1] == "v-width"

    def test_a_switch_forge_drew_ahead_of_another_does_not_take_its_value(self, monkeypatch):
        """Forge numbers its switches as it draws them. On 2.29 ImageStitch's was
        ``input-accordion-1``; 2.34 draws Sparse Attention first, by that very id, and a
        snapshot carried over the update turned Sparse Attention on and ImageStitch off."""
        def tab(*titles):
            inputs, runner = txt2img_inputs(stitch=False)
            for number, title in enumerate(titles, 1):
                switch = Control(f"input-accordion-{number}-checkbox", False, label=title, kind="Checkbox")
                runner.scripts.append(Script(title, len(runner.inputs), len(runner.inputs) + 1))
                runner.inputs.append(switch)
                inputs.append(switch)
            wire_tab(monkeypatch, "txt2img", inputs, runner)
            return len(inputs) - len(titles)

        first = tab(forge.STITCH_TITLE, "Spectrum Integrated")
        frozen = {"values": [None] * first + [True, True], "descriptors": forge.describe("txt2img")}
        first = tab("Sparse Attention Integrated", forge.STITCH_TITLE, "Spectrum Integrated")
        args, where = forge.laid_out("txt2img", frozen)

        assert args[first] == ("pre", False)  # the new one, at its default
        assert args[first + 1:] == [True, True]
        assert where[first] == first + 1 and where[first + 1] == first + 2

    @pytest.mark.parametrize("made_up", ["component-41", "input-accordion-3", "input-accordion-3-checkbox",
                                         "uuid_0f99f26d59a740c2a5ef6a5f2b7da448"])
    def test_an_id_made_as_the_page_is_drawn_names_no_control(self, made_up):
        assert forge._lasting_id({"elem_id": made_up}) == ""

    @pytest.mark.parametrize("named", ["txt2img_prompt", "script_list", "resize_mode", "component-size",
                                       "txt2img_imagestitch_integrated_ref_latent"])
    def test_an_id_given_by_name_is_the_controls(self, named):
        assert forge._lasting_id({"elem_id": named}) == named

    def test_an_id_two_controls_share_is_no_guide_to_either(self, monkeypatch):
        inputs, runner = txt2img_inputs(stitch=False)
        first, second = Control("dup", "d1", kind="Textbox"), Control("dup", "d2", kind="Textbox")
        runner.scripts.append(Script("Twins", len(runner.inputs), len(runner.inputs) + 2))
        runner.inputs += [first, second]
        inputs += [first, second]
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        values = [None] * (len(inputs) - 2) + ["one", "two"]
        args = forge.rebuild("txt2img", {"values": values, "descriptors": forge.describe("txt2img")})
        assert args[-2:] == ["one", "two"]

    def test_a_tab_never_wired_cannot_be_rebuilt(self):
        with pytest.raises(RuntimeError, match="could not be found"):
            forge.rebuild("img2img", {"values": [], "descriptors": []})


class TestReading:
    def test_where_forges_parameters_sit_among_generates_inputs(self, host):
        found = forge.positions("txt2img")
        assert found["prompt"] == 1 and found["override_settings_texts"] == len(TXT2IMG_NAMES) - 1
        assert "force_enable_hr" not in found and "id_task" not in found
        # Gradio's request is no input: the prompt is input 1, after the task id.
        assert "request" not in found and 0 not in found.values()
        img2img = forge.positions("img2img")
        assert img2img["mode"] == 1 and img2img["init_img"] == 5
        assert img2img["selected_scale_tab"] == place(IMG2IMG_NAMES, "selected_scale_tab")

    def test_what_a_snapshot_shows(self, host, monkeypatch):
        inputs, runner = txt2img_inputs()
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        values = [None] * len(inputs)
        values[1] = "A cat\n<lora:Fur:0.7>\n<lora:Light>\n"
        values[place(TXT2IMG_NAMES, "width")] = 832
        values[place(TXT2IMG_NAMES, "height")] = "1216"
        values[len(TXT2IMG_NAMES) + 1] = True
        found = forge.read("txt2img", values, forge.describe("txt2img"))
        assert found == {"prompt": "A cat", "size": {"width": 832, "height": 1216},
                         "loras": [{"name": "Fur", "weight": 0.7}, {"name": "Light", "weight": 1.0}],
                         "stitch": True, "ref": False}
        values[len(TXT2IMG_NAMES) + 1] = False
        values[place(TXT2IMG_NAMES, "width")] = None
        found = forge.read("txt2img", values, forge.describe("txt2img"))
        assert found["stitch"] is False and found["size"] is None


class TestPrepared:
    def frozen(self, monkeypatch, tab="txt2img"):
        if tab == "txt2img":
            inputs, runner = txt2img_inputs()
            names = TXT2IMG_NAMES
        else:
            names = IMG2IMG_NAMES
            inputs = [Control("img2img_" + name, kind="Textbox") for name in names]
            seed = Control("img2img_seed", -1, kind="Number")
            runner = types.SimpleNamespace(inputs=[Control("script_list", kind="Dropdown"), seed],
                                           scripts=[Script("Seed", 1, 2)])
            inputs += runner.inputs
        wire_tab(monkeypatch, tab, inputs, runner)
        values = ["v-" + name for name in names] + ["None"]
        values += [True, forge.SKIP, 1234] if tab == "txt2img" else [1234]
        values[place(names, "override_settings_texts")] = ["Model: old.safetensors", "VAE/TE: []",
                                                          "Clip skip: 2"]
        return {"values": values, "descriptors": forge.describe(tab)}

    def test_a_txt2img_run_puts_in_the_prompt_size_loras_model_and_a_new_seed(self, host, monkeypatch):
        frozen = self.frozen(monkeypatch)
        picture = object()
        args = forge.prepared("txt2img", frozen, prompt="  a grey cat ", size={"width": 640, "height": 960},
                              loras=[{"name": "Fur", "weight": 0.75}, {"name": "Light", "weight": 1}],
                              picture=picture, checkpoint="krea.safetensors", modules=["vae.st"])
        at = lambda name: place(TXT2IMG_NAMES, name)
        assert args[at("prompt")] == "a grey cat\n<lora:Fur:0.75>\n<lora:Light:1>"
        assert (args[at("width")], args[at("height")]) == (640, 960)
        assert (args[at("n_iter")], args[at("batch_size")]) == (1, 1)
        assert args[at("override_settings_texts")] == ["Clip skip: 2", "Model: krea.safetensors",
                                                       "VAE/TE: ['vae.st']"]
        stitch = len(TXT2IMG_NAMES) + 1
        assert args[stitch] is True and args[stitch + 1] == [(picture, None)]
        assert args[-1] == -1
        assert args[at("negative_prompt")] == "v-negative_prompt"

    def hires(self, monkeypatch, width, height, resize_x, resize_y, enable=True):
        frozen = self.frozen(monkeypatch)
        at = lambda name: place(TXT2IMG_NAMES, name)
        values = frozen["values"]
        values[at("width")], values[at("height")] = width, height
        values[at("enable_hr")] = enable
        values[at("hr_resize_x")], values[at("hr_resize_y")] = resize_x, resize_y
        return frozen, at

    def test_a_run_of_another_shape_carries_hires_resize_to_that_shape(self, host, monkeypatch):
        """2026-12-14: a portrait macro with Hires fix's *Resize width to* and *height to*
        both set, asked for a widescreen picture, made one and Forge squeezed it into the
        portrait -- Forge Neo upscales to exactly those two, with no crop."""
        frozen, at = self.hires(monkeypatch, 832, 1216, 1248, 1824)
        args = forge.prepared("txt2img", frozen, prompt="x", size={"width": 1344, "height": 768}, loras=[])
        assert (args[at("width")], args[at("height")]) == (1344, 768)
        wide, tall = args[at("hr_resize_x")], args[at("hr_resize_y")]
        assert wide > tall
        assert abs(wide / tall - 1344 / 768) < 0.02
        assert abs(wide * tall - 1248 * 1824) / (1248 * 1824) < 0.03

    def test_a_resize_to_the_snapshots_own_size_follows_the_run(self, host, monkeypatch):
        """2026-12-14, the user's card: @krea.fokima ran at 1344x768 and its picture came
        out 832x1024, the macro's own size -- Hires fix resizing to the size it starts at."""
        frozen, at = self.hires(monkeypatch, 832, 1024, 832, 1024)
        args = forge.prepared("txt2img", frozen, prompt="x", size={"width": 1344, "height": 768}, loras=[])
        assert (args[at("hr_resize_x")], args[at("hr_resize_y")]) == (1344, 768)

    def test_the_log_says_what_a_run_makes_and_a_resize_moved(self, host, monkeypatch, caplog):
        """2026-12-14: "Any markers worth adding to logs that can confirm what i
        experienced?" -- the first pass's size and Hires fix's, and a resize moved."""
        frozen, at = self.hires(monkeypatch, 832, 1024, 832, 1024)
        args = list(frozen["values"])
        args[at("width")], args[at("height")] = 1344, 768
        words = forge.shape_words("txt2img", args)
        assert words == ("first pass 1344x768, Hires fix to 832x1024 -- another shape, which "
                         "Forge squeezes the picture into")
        args[at("hr_resize_x")], args[at("hr_resize_y")] = 1344, 768
        assert forge.shape_words("txt2img", args) == "first pass 1344x768, Hires fix to 1344x768"
        args[at("hr_resize_x")], args[at("hr_resize_y")] = 0, 0
        assert forge.shape_words("txt2img", args) == "first pass 1344x768, Hires fix by its scale"
        args[at("enable_hr")] = False
        assert forge.shape_words("txt2img", args) == "first pass 1344x768, no Hires fix"
        with caplog.at_level(logging.INFO, logger="model_chain"):
            forge.prepared("txt2img", frozen, prompt="x", size={"width": 1344, "height": 768}, loras=[])
        assert ("Hires fix's resize moved from 832x1024 to 1344x768, the shape of a run at "
                "1344x768 where the macro's is 832x1024") in caplog.text

    def test_one_side_set_alone_is_carried_too(self, host, monkeypatch):
        for resize_x, resize_y in ((0, 1824), (1248, 0)):
            frozen, at = self.hires(monkeypatch, 832, 1216, resize_x, resize_y)
            args = forge.prepared("txt2img", frozen, prompt="x", size={"width": 1344, "height": 768}, loras=[])
            wide, tall = args[at("hr_resize_x")], args[at("hr_resize_y")]
            assert abs(wide / tall - 1344 / 768) < 0.02
            assert abs(wide * tall - 1248 * 1824) / (1248 * 1824) < 0.03

    def test_at_the_snapshots_size_a_resize_of_another_shape_is_put_in_the_first_passs(
            self, host, monkeypatch, caplog):
        """2026-12-19: a macro of 448x576 with Hires fix to 832x1024 -- 1.86 times across and
        1.78 down -- stretched every picture 4.5% wider ("only increase the scale of the
        image proportionally"): the first pass's shape at the same area."""
        frozen, at = self.hires(monkeypatch, 448, 576, 832, 1024)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            args = forge.prepared("txt2img", frozen, prompt="x", size={"width": 448, "height": 576},
                                  loras=[])
        assert (args[at("hr_resize_x")], args[at("hr_resize_y")]) == (816, 1048)
        assert ("Hires fix's resize moved from 832x1024 to 816x1048, the shape of the first pass at "
                "448x576, so Forge does not stretch the picture") in caplog.text
        assert forge.shape_words("txt2img", args) == "first pass 448x576, Hires fix to 816x1048"
        # The snapshot's own size, the run given none.
        args = forge.prepared("txt2img", frozen, prompt="x", size=None, loras=[])
        assert (args[at("hr_resize_x")], args[at("hr_resize_y")]) == (816, 1048)
        frozen, at = self.hires(monkeypatch, 832, 1216, 1024, 1024)
        args = forge.prepared("txt2img", frozen, prompt="x", size={"width": 832, "height": 1216}, loras=[])
        assert (args[at("hr_resize_x")], args[at("hr_resize_y")]) == (848, 1240)

    def test_at_the_snapshots_size_a_resize_in_its_shape_or_one_side_alone_is_left(self, host,
                                                                                   monkeypatch):
        for first, resize in (((832, 1216), (1248, 1824)), ((1024, 1536), (1864, 2792)),
                              ((448, 576), (832, 0)), ((448, 576), (0, 1024))):
            frozen, at = self.hires(monkeypatch, *first, *resize)
            args = forge.prepared("txt2img", frozen, prompt="x", size=dict(zip(("width", "height"), first)),
                                  loras=[])
            assert (args[at("hr_resize_x")], args[at("hr_resize_y")]) == resize

    def test_hires_is_left_alone_by_its_scale_or_off(self, host, monkeypatch):
        frozen, at = self.hires(monkeypatch, 832, 1216, 0, 0)
        args = forge.prepared("txt2img", frozen, prompt="x", size={"width": 1344, "height": 768}, loras=[])
        assert (args[at("hr_resize_x")], args[at("hr_resize_y")]) == (0, 0)
        frozen, at = self.hires(monkeypatch, 832, 1216, 1248, 1824, enable=False)
        args = forge.prepared("txt2img", frozen, prompt="x", size={"width": 1344, "height": 768}, loras=[])
        assert (args[at("hr_resize_x")], args[at("hr_resize_y")]) == (1248, 1824)

    def test_a_txt2img_run_without_a_picture_leaves_imagestitch_off(self, host, monkeypatch):
        frozen = self.frozen(monkeypatch)
        args = forge.prepared("txt2img", frozen, prompt="x", size=None, loras=[])
        stitch = len(TXT2IMG_NAMES) + 1
        assert args[stitch] is False and args[stitch + 1] == []
        assert args[place(TXT2IMG_NAMES, "prompt")] == "x"
        assert args[place(TXT2IMG_NAMES, "width")] == "v-width"

    def test_an_img2img_run_is_handed_its_picture_as_the_input(self, host, monkeypatch):
        frozen = self.frozen(monkeypatch, "img2img")
        picture = object()
        args = forge.prepared("img2img", frozen, prompt="night", size={"width": 512, "height": 768},
                              loras=[], picture=picture, checkpoint="moss.st")
        at = lambda name: place(IMG2IMG_NAMES, name)
        assert args[at("mode")] == 0 and args[at("init_img")] is picture
        assert args[at("selected_scale_tab")] == 0
        assert (args[at("width")], args[at("height")]) == (512, 768)
        assert args[at("override_settings_texts")] == ["Clip skip: 2", "Model: moss.st"]
        assert args[-1] == -1


class TestSeveralPictures:
    """2026-12-14: an edit of Krea 2 or MOSS-Image is handed several pictures, in order --
    Forge Neo reads the Img2Img picture and then ImageStitch's as one list."""

    def img2img(self, monkeypatch, creative=False):
        names = IMG2IMG_NAMES
        inputs = [Control("img2img_" + name, kind="Textbox") for name in names]
        custom = [Control("script_list", kind="Dropdown")]
        scripts = []
        if creative:
            scripts.append(Script(CREATIVE_TITLE, len(custom), len(custom) + 3))
            custom += [Control(elem, True, kind="Checkbox") for elem in forge.KREA_SWITCHES]
        scripts.append(Script(forge.STITCH_TITLE, len(custom), len(custom) + 2))
        custom += [Control("", False, label="Enable", kind="Checkbox"),
                   Control("img2img_imagestitch_integrated_ref_latent", None, kind="Gallery")]
        scripts.append(Script("Seed", len(custom), len(custom) + 1))
        custom.append(Control("img2img_seed", -1, kind="Number"))
        runner = types.SimpleNamespace(inputs=custom, scripts=scripts)
        wire_tab(monkeypatch, "img2img", inputs + custom, runner)
        values = ["v-" + name for name in names] + ["None"]
        values += [True, True, True] if creative else []
        values += [False, forge.SKIP, 1234]
        values[place(names, "override_settings_texts")] = []
        return {"values": values, "descriptors": forge.describe("img2img")}, len(names) + 1

    def test_txt2img_hands_imagestitch_every_picture_in_order(self, host, monkeypatch):
        frozen = TestPrepared().frozen(monkeypatch)
        first, second, third = object(), object(), object()
        args = forge.prepared("txt2img", frozen, prompt="x", size=None, loras=[], picture=first,
                              references=[second, third])
        stitch = len(TXT2IMG_NAMES) + 1
        assert args[stitch] is True
        assert args[stitch + 1] == [(first, None), (second, None), (third, None)]

    def test_img2img_takes_the_first_and_imagestitch_the_rest(self, host, monkeypatch):
        frozen, scripts = self.img2img(monkeypatch)
        first, second = object(), object()
        args = forge.prepared("img2img", frozen, prompt="x", size=None, loras=[], picture=first,
                              references=[second])
        assert args[place(IMG2IMG_NAMES, "init_img")] is first
        assert args[scripts] is True and args[scripts + 1] == [(second, None)]

    def test_img2img_with_one_picture_leaves_imagestitch_as_the_snapshot_had_it(self, host,
                                                                                monkeypatch):
        frozen, scripts = self.img2img(monkeypatch)
        args = forge.prepared("img2img", frozen, prompt="x", size=None, loras=[], picture=object())
        assert args[scripts] is False

    def test_creative_mode_and_spatial_layout_are_off_for_every_family_but_krea2(self, host,
                                                                                monkeypatch):
        frozen, _ = self.img2img(monkeypatch, creative=True)
        start = len(IMG2IMG_NAMES) + 1
        for family, expected in (("sdxl", [False, False, True]), ("moss", [False, False, True]),
                                 ("klein", [False, False, True]), ("krea2", [True, True, True]), ("", [True, True, True])):
            args = forge.prepared("img2img", frozen, prompt="x", size=None, loras=[],
                                  picture=object(), family=family)
            assert args[start:start + 3] == expected, family

    def test_an_sdxl_snapshot_with_imagestitch_on_is_refused(self):
        said = forge.reference_refusal("sdxl", True, {})
        assert "SDXL reads no ImageStitch pictures" in said
        assert forge.reference_refusal("sdxl", False, {}) == ""


# ------------------------------------------------------------------ the literals --


class TestWildcards:
    """A ``__wildcard__`` in the tab's prompt at a snapshot goes to the macro's Negative
    Literal (2026-12-10: "if there is already a wildcard in the promot being snap shot, it
    should automatically be treated as a negative literal")."""

    def test_those_in_a_list_are_taken_in_order_and_the_list_closed(self):
        assert forge.take_wildcards("a photo of a woman, __hair__, __outfit__, in a park") == (
            "a photo of a woman, in a park", ["__hair__", "__outfit__"])

    def test_at_either_end_on_a_line_of_its_own_and_among_words(self):
        assert forge.take_wildcards("__style__, a photo of a cat") == ("a photo of a cat", ["__style__"])
        assert forge.take_wildcards("a photo of a cat, __style__") == ("a photo of a cat", ["__style__"])
        assert forge.take_wildcards("A woman walks.\n__outfit__") == ("A woman walks.", ["__outfit__"])
        assert forge.take_wildcards("line one\n__a__, line two") == ("line one\nline two", ["__a__"])
        assert forge.take_wildcards("A woman wearing __outfit__ walks") == ("A woman wearing walks",
                                                                             ["__outfit__"])
        assert forge.take_wildcards("a cat __x__\nsitting") == ("a cat\nsitting", ["__x__"])
        assert forge.take_wildcards("a\n\n__x__\n\nb") == ("a\n\nb", ["__x__"])

    def test_each_once_and_whole_whatever_its_name_holds(self):
        assert forge.take_wildcards("__a__ again __a__") == ("again", ["__a__"])
        assert forge.take_wildcards("__my_wildcard__ __people/women__ __animals/*__ __x-1.v2__") == (
            "", ["__my_wildcard__", "__people/women__", "__animals/*__", "__x-1.v2__"])
        assert forge.take_wildcards("__a__,__b__") == ("", ["__a__", "__b__"])
        # The shortest that closes: two joined by a stop are two.
        assert forge.take_wildcards("with __hair__.__eyes__") == ("with .", ["__hair__", "__eyes__"])
        assert forge.take_wildcards("__a__.__b__") == (".", ["__a__", "__b__"])

    def test_one_inside_brackets_keeps_its_place(self):
        """A variant, a weight, a tag or a literal command is a wildcard's place in words:
        taken out, it would leave ``{red|}``, ``(:1.2)`` or ``[[]]`` behind."""
        source = "{red|__colors__} car, (__mood__:1.2), [[__grain__]], <lora:__x__:1>, \\(__y__\\)"
        assert forge.take_wildcards(source) == (source, [])
        assert forge.take_wildcards("(soft) __light__ [x]") == ("(soft) [x]", ["__light__"])
        # A bracket that closes nothing opens nothing either.
        assert forge.take_wildcards("smiling :) __mood__") == ("smiling :)", ["__mood__"])

    def test_underscores_inside_a_word_are_no_wildcard(self):
        source = "snake__case__x and a__b__ and ___"
        assert forge.take_wildcards(source) == (source, [])
        # Glued to the word after it as well: one left where it is, rather than leave a
        # word's tail behind.
        assert forge.take_wildcards("__animal__s") == ("__animal__s", [])

    def test_a_prompt_without_one_is_left_exactly_as_it_was(self):
        source = "  a cat,  on a mat ,\n\n\n "
        assert forge.take_wildcards(source) == (source, [])
        assert forge.take_wildcards(None) == ("", [])


def creative_frozen(monkeypatch, positive="", negative="", literals=True):
    """A Txt2Img snapshot whose Literal boxes held ``positive`` and ``negative``, wired as
    Generate is now."""
    inputs, runner = txt2img_inputs(literals=literals)
    wire_tab(monkeypatch, "txt2img", inputs, runner)
    values = ["v-" + name for name in TXT2IMG_NAMES] + ["None"]
    if literals:
        values += [False, positive, negative]
    values += [True, forge.SKIP, 1234]
    values[place(TXT2IMG_NAMES, "override_settings_texts")] = []
    return {"values": values, "descriptors": forge.describe("txt2img")}


class TestTheLiterals:
    """A Forge macro's own Positive and Negative Literal, put round the prompt the model
    wrote (2026-12-10: "the positive literal from the macro is placed upfront, or negative
    literal added to end")."""

    def boxes(self):
        start = len(TXT2IMG_NAMES) + 1
        return start + 1, start + 2

    def test_what_the_boxes_held_at_the_snapshot(self, monkeypatch):
        frozen = creative_frozen(monkeypatch, " <lora:x:1> ohwx ", "film grain\n")
        assert forge.literals_held(frozen) == {"positive": "<lora:x:1> ohwx", "negative": "film grain"}
        assert forge.literals_held(creative_frozen(monkeypatch, literals=False)) == {"positive": "",
                                                                                     "negative": ""}
        assert forge.literals_held(None) == {"positive": "", "negative": ""}
        frozen = creative_frozen(monkeypatch, "ohwx", None)
        frozen["values"][frozen["values"].index("ohwx")] = forge.SKIP
        assert forge.literals_held(frozen) == {"positive": "", "negative": ""}

    def test_a_snapshots_wildcards_go_after_what_the_negative_box_held_once_each(self, monkeypatch):
        frozen = creative_frozen(monkeypatch, "ohwx", "film grain, ")
        assert forge.snapshot_literals(frozen, ["__a__", "__b__"]) == {
            "positive": "ohwx", "negative": "film grain, __a__, __b__"}
        frozen = creative_frozen(monkeypatch, "", "x __a__")
        assert forge.snapshot_literals(frozen, ["__a__", "__b__"]) == {"positive": "", "negative": "x __a__, __b__"}
        assert forge.snapshot_literals({}, ["__a__"]) == {"positive": "", "negative": "__a__"}
        assert forge.snapshot_literals(frozen, []) == {"positive": "", "negative": "x __a__"}
        # With no wildcard, the box's words are kept to the last mark.
        assert forge.snapshot_literals(creative_frozen(monkeypatch, "", "film grain,"), []) == {
            "positive": "", "negative": "film grain,"}

    def test_the_boxes_are_found_by_their_ids_both_and_once_each(self):
        positive, negative = ({"elem_id": forge.LITERAL_IDS[side]} for side in ("positive", "negative"))
        assert forge.literal_places([{"elem_id": "a"}, negative, positive]) == {"positive": 2, "negative": 1}
        assert forge.literal_places([positive]) == {}
        assert forge.literal_places([positive, negative, dict(negative)]) == {}
        assert forge.literal_places([]) == {}

    def test_round_words_as_the_boxes_put_them(self):
        assert forge.around("  a cat ", {"positive": " ohwx ", "negative": " __bg__ "}) == "ohwx a cat __bg__"
        assert forge.around("a cat", {"negative": "__bg__"}) == "a cat __bg__"
        assert forge.around("a cat", None) == "a cat"

    def test_on_txt2img_they_go_in_its_two_literal_boxes_and_the_prompt_is_the_models(self, host,
                                                                                       monkeypatch):
        frozen = creative_frozen(monkeypatch, "the page's own", "the page's after")
        args = forge.prepared("txt2img", frozen, prompt=" a grey cat ", size=None,
                              loras=[{"name": "Fur", "weight": 0.75}],
                              literals={"positive": " ohwx woman ", "negative": "__outfits__"})
        positive, negative = self.boxes()
        assert args[place(TXT2IMG_NAMES, "prompt")] == "a grey cat\n<lora:Fur:0.75>"
        assert (args[positive], args[negative]) == ("ohwx woman", "__outfits__")
        # Literals of its own that say nothing empty the boxes.
        args = forge.prepared("txt2img", frozen, prompt="a", size=None, loras=[],
                              literals={"positive": "", "negative": ""})
        assert (args[positive], args[negative]) == ("", "")

    def test_a_macro_without_literals_of_its_own_runs_with_what_the_boxes_held(self, host, monkeypatch):
        frozen = creative_frozen(monkeypatch, "the page's own", "the page's after")
        args = forge.prepared("txt2img", frozen, prompt="a grey cat", size=None, loras=[])
        positive, negative = self.boxes()
        assert (args[positive], args[negative]) == ("the page's own", "the page's after")
        assert args[place(TXT2IMG_NAMES, "prompt")] == "a grey cat"

    def test_without_the_boxes_they_go_round_the_prompt_before_its_loras(self, host, monkeypatch):
        frozen = creative_frozen(monkeypatch, literals=False)
        args = forge.prepared("txt2img", frozen, prompt="a grey cat", size=None,
                              loras=[{"name": "Fur", "weight": 0.75}],
                              literals={"positive": "ohwx woman", "negative": "__outfits__"})
        assert args[place(TXT2IMG_NAMES, "prompt")] == "ohwx woman a grey cat __outfits__\n<lora:Fur:0.75>"

    def test_capital_and_and_or_go_to_forge_in_lower_case_in_the_prompt_and_both_boxes(
            self, host, monkeypatch, caplog):
        """Forge reads a capital AND as one prompt ending and another starting
        (mc_prompt_capitals): a run's words and both Literal boxes reach it in lower case,
        an extra network's tag as written, and the log says how many, never the words."""
        caplog.set_level(logging.INFO, logger="model_chain")
        frozen = creative_frozen(monkeypatch, "the page's own", "the page's after")
        args = forge.prepared("txt2img", frozen, prompt='{"description": "a cat AND a dog OR two"}',
                              size=None, loras=[{"name": "AND", "weight": 1}],
                              literals={"positive": "ohwx AND", "negative": "film OR grain"})
        positive, negative = self.boxes()
        assert args[place(TXT2IMG_NAMES, "prompt")] == '{"description": "a cat and a dog or two"}\n<lora:AND:1>'
        assert (args[positive], args[negative]) == ("ohwx and", "film or grain")
        said = [record.getMessage() for record in caplog.records if "capital AND" in record.getMessage()]
        assert len(said) == 1 and said[0].endswith(
            "Conversation+: 4 capital AND or OR in a run's prompt were written in lower case, so Forge "
            "reads it as one prompt")
        assert "cat" not in said[0] and "ohwx" not in said[0]
        # What the boxes held at the snapshot, for a macro without literals of its own.
        frozen = creative_frozen(monkeypatch, "kept AND", "after OR")
        args = forge.prepared("txt2img", frozen, prompt="x", size=None, loras=[])
        assert (args[positive], args[negative]) == ("kept and", "after or")
        # Without the boxes, round the prompt.
        args = forge.prepared("txt2img", creative_frozen(monkeypatch, literals=False), prompt="a AND b",
                              size=None, loras=[], literals={"positive": "OR", "negative": ""})
        assert args[place(TXT2IMG_NAMES, "prompt")] == "or a and b"

    def test_on_img2img_round_the_prompt(self, host, monkeypatch):
        frozen = TestPrepared().frozen(monkeypatch, "img2img")
        args = forge.prepared("img2img", frozen, prompt="night", size=None, loras=[],
                              picture=object(), literals={"positive": "ohwx", "negative": "__sky__"})
        assert args[place(IMG2IMG_NAMES, "prompt")] == "ohwx night __sky__"


class TestTheRun:
    def test_a_run_is_forges_own_with_its_task_and_comes_back_with_one_picture(self, host):
        from PIL import Image

        first, second = Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))
        host.pictures["made"] = [first, second]
        host.state.interrupted = True
        host.state.job_count = 4
        task = forge.task_id()
        assert task.startswith("task(plus-") and task.endswith(")")
        found = forge.run("txt2img", ["ignored", "a", "b"], task)
        assert found == [first]
        (call,) = host.calls
        assert (call["task"], call["args"], call["user"]) == (task, ("a", "b"), None)
        # Forge's progress route knows it while it runs.
        assert call["job"] == task and call["current"] == task
        assert host.events == [("begin", task), ("end", task)]
        assert host.recorded == [task]
        assert task in host.modules.progress.finished_tasks
        assert task not in host.modules.progress.pending_tasks
        # What Forge's wrapper puts back after Generate.
        assert (host.state.interrupted, host.state.skipped, host.state.stopping_generation,
                host.state.job_count, host.state.job) == (False, False, False, 0, "")

    def test_img2img_runs_forges_img2img(self, host):
        from PIL import Image

        host.pictures["made"] = [Image.new("RGB", (8, 8))]
        forge.run("img2img", ["ignored", 0], "task(plus-1)")
        assert host.calls[0]["tab"] == "img2img"

    def test_a_job_stopped_while_it_waited_behind_somebodys_generate_is_never_begun(self, host):
        import modules

        stop = threading.Event()
        found = {}
        modules.call_queue.queue_lock.acquire()

        def waiting():
            try:
                forge.run("txt2img", ["x"], "task(plus-2)", stop)
            except Exception as error:
                found["error"] = error

        worker = threading.Thread(target=waiting)
        worker.start()
        time.sleep(0.1)
        assert worker.is_alive() and "task(plus-2)" in modules.progress.pending_tasks
        stop.set()
        modules.call_queue.queue_lock.release()
        worker.join(5)
        assert isinstance(found["error"], forge.Stopped)
        assert host.calls == [] and host.events == []
        assert "task(plus-2)" not in modules.progress.pending_tasks

    def test_a_stop_that_came_once_the_queue_was_ours_interrupts_before_the_run(self, host):
        from PIL import Image

        host.pictures["made"] = [Image.new("RGB", (8, 8))]
        answers = iter([False, True])
        stop = types.SimpleNamespace(is_set=lambda: next(answers))
        forge.run("txt2img", ["x"], "task(plus-3)", stop)
        assert host.events[:2] == [("begin", "task(plus-3)"), ("interrupt", "task(plus-3)")]
        assert len(host.calls) == 1

    def test_a_run_forge_failed_says_forges_words(self, host):
        host.txt2img.txt2img = lambda *args: None
        host.main_thread.last_exception = "OOM"
        with pytest.raises(RuntimeError, match="^OOM$"):
            forge.run("txt2img", ["x"], "task(plus-4)")
        host.main_thread.last_exception = None
        with pytest.raises(RuntimeError, match="did not finish"):
            forge.run("txt2img", ["x"], "task(plus-5)")
        assert host.events[-1] == ("end", "task(plus-5)")

    def test_a_run_that_raises_still_gives_forge_back(self, host):
        host.state.job_count = 3

        def broken(*args):
            raise ValueError("boom")

        host.txt2img.txt2img = broken
        with pytest.raises(ValueError):
            forge.run("txt2img", ["x"], "task(plus-6)")
        assert host.events == [("begin", "task(plus-6)"), ("end", "task(plus-6)")]
        assert host.modules.progress.current_task is None
        assert host.state.job_count == 0 and host.state.job == ""
        assert host.modules.call_queue.queue_lock.acquire(False)
        host.modules.call_queue.queue_lock.release()

    def test_a_run_without_a_picture_says_why(self, host):
        host.pictures["made"] = []
        with pytest.raises(RuntimeError, match="without a picture"):
            forge.run("txt2img", ["x"], "task(plus-7)")
        host.modules.shared.opts.do_not_show_images = True
        with pytest.raises(RuntimeError, match="Do not show any images"):
            forge.run("txt2img", ["x"], "task(plus-8)")


class TestTheBatch:
    """A thread's Batch size and Batch count (docs/28 §22): Generate is handed them, and
    every picture it made past its grid comes back."""

    def test_generate_is_handed_the_threads_batch(self, host, monkeypatch):
        frozen = TestPrepared().frozen(monkeypatch)
        at = lambda name: place(TXT2IMG_NAMES, name)
        args = forge.prepared("txt2img", frozen, prompt="x", size=None, loras=[],
                              batch={"size": 4, "count": 3})
        assert (args[at("batch_size")], args[at("n_iter")]) == (4, 3)
        # One picture without one, whatever the snapshot's sliders held ("v-...").
        args = forge.prepared("txt2img", frozen, prompt="x", size=None, loras=[])
        assert (args[at("batch_size")], args[at("n_iter")]) == (1, 1)

    def test_img2img_is_handed_it_too(self, host, monkeypatch):
        frozen = TestPrepared().frozen(monkeypatch, "img2img")
        at = lambda name: place(IMG2IMG_NAMES, name)
        args = forge.prepared("img2img", frozen, prompt="night", size=None, loras=[], picture=object(),
                              batch={"size": 2, "count": 5})
        assert (args[at("batch_size")], args[at("n_iter")]) == (2, 5)

    def made(self, count):
        from PIL import Image

        return [Image.new("RGB", (8, 8), (at, 0, 0)) for at in range(count)]

    def test_the_grid_forge_shows_first_is_left_out(self):
        grid, *pictures = self.made(5)
        info = json.dumps({"index_of_first_image": 1, "seed": 7})
        result = ({"value": [grid] + pictures, "__type__": "update"}, None, info, "", "")
        assert forge.made_pictures(result, 4) == pictures
        # One asked for with a grid of one in front (Settings: a grid even for one).
        assert forge.made_pictures(({"value": [grid, pictures[0]]}, None, info), 1) == [pictures[0]]

    def test_what_a_script_adds_after_them_is_left_out(self):
        made = self.made(6)
        info = json.dumps({"index_of_first_image": 0})
        assert forge.made_pictures(({"value": made}, None, info), 4) == made[:4]

    def test_a_run_stopped_part_way_keeps_what_it_made(self):
        grid, *pictures = self.made(3)
        info = json.dumps({"index_of_first_image": 1})
        assert forge.made_pictures(({"value": [grid] + pictures}, None, info), 9) == pictures

    @pytest.mark.parametrize("info", [None, "{}", "not json", json.dumps({"index_of_first_image": "x"}),
                                      json.dumps([1, 2]), json.dumps(["index_of_first_image"]),
                                      json.dumps({"index_of_first_image": [1]})])
    def test_info_that_cannot_be_read_is_one_picture_as_before(self, info):
        made = self.made(3)
        assert forge.made_pictures(({"value": made}, None, info), 1) == made[:1]

    def test_nothing_back_is_nothing(self):
        assert forge.made_pictures(None, 3) == []
        assert forge.made_pictures(({"value": None}, None, "{}"), 3) == []

    def test_a_run_comes_back_with_every_picture(self, host):
        grid, *pictures = self.made(5)
        info = json.dumps({"index_of_first_image": 1})

        def generate(id_task, request, *args):
            return ({"value": [grid] + pictures, "__type__": "update"}, None, info, "", "")

        host.txt2img.txt2img = generate
        assert forge.run("txt2img", ["ignored", "a"], "task(plus-9)", wanted=4) == pictures


class TestInterrupt:
    def test_only_its_own_run_is_interrupted(self, host):
        host.state.job = "task(theirs)"
        assert forge.interrupt("task(plus-9)") is False
        assert forge.interrupt("") is False
        host.state.job = ""
        assert forge.interrupt("") is False
        assert host.events == []
        host.state.job = "task(plus-9)"
        assert forge.interrupt("task(plus-9)") is True
        assert host.events == [("interrupt", "task(plus-9)")]


class TestLoraTags:
    def test_one_a_line_weights_as_short_as_they_go(self):
        assert forge.lora_tags([{"name": "a", "weight": 1.0}, {"name": "b", "weight": -0.25}]) == \
            "<lora:a:1>\n<lora:b:-0.25>"
        assert forge.lora_tags([]) == ""


# ------------------------------------------- which of Generate's events is Forge's --


def forges_own_txt2img(keep_names=True):
    """Forge's Generate function as its button runs it: ``modules.txt2img.txt2img``
    inside wrappers. Forge's own (``wrap_gradio_gpu_call``) copy its name with
    ``functools.wraps``; ``keep_names=False`` is a wrapper that keeps only
    ``__wrapped__``, so only unwrapping finds whose it is."""
    def txt2img(id_task, request, *args):
        return None

    txt2img.__module__ = "modules.txt2img"

    def queued(*args, **kwargs):
        return txt2img(*args, **kwargs)

    if keep_names:
        queued = functools.wraps(txt2img)(queued)
    else:
        queued.__wrapped__ = txt2img
    return functools.wraps(queued)(lambda *args, **kwargs: queued(*args, **kwargs)) if keep_names else queued


def an_extensions_hook(*args):
    return None


an_extensions_hook.__module__ = "sd_some_extension.hooks"


def said(caplog) -> list:
    """The log's lines, without the logger's prefix and time."""
    return [record.getMessage().split("]: ", 1)[-1] for record in caplog.records]


def event(inputs, fn=None, target=7, kind="click"):
    return types.SimpleNamespace(targets=[(target, kind)], inputs=inputs, fn=fn)


def generate_with(*events):
    button = Control("txt2img_generate")
    button._id = 7
    forge._seen["txt2img"] = {"button": button, "root": types.SimpleNamespace(fns=list(events))}


class TestWhichEventIsGenerates:
    """2026-12-09, on the user's Forge: another extension's event on Generate's click came
    first, with a handful of inputs; the snapshot took its values for Generate's, and every
    run failed laying them out (an IndexError)."""

    def test_forges_own_is_taken_though_another_extensions_comes_first(self, host):
        inputs, _ = txt2img_inputs()
        theirs = event([Control("txt2img_prompt"), Control("extra")], an_extensions_hook)
        own = event(inputs, forges_own_txt2img())
        generate_with(theirs, own)
        assert forge.choose("txt2img", forge.bound("txt2img")) is own
        assert forge.generate_inputs("txt2img") == inputs

    def test_forges_own_is_found_by_its_function_inside_whatever_wraps_it(self):
        # No Forge to read here: only the function says which event is Forge's.
        theirs = event([Control("txt2img_prompt"), Control("a"), Control("b"), Control("c")],
                       an_extensions_hook)
        own = event([Control("txt2img_prompt")], forges_own_txt2img(keep_names=False))
        generate_with(theirs, own)
        assert forge.forges_own("txt2img", own) and not forge.forges_own("txt2img", theirs)
        assert forge.choose("txt2img", forge.bound("txt2img")) is own
        assert not forge.forges_own("img2img", own)
        # A function of an extension's called txt2img is not Forge's.
        named_alike = lambda *args: None
        named_alike.__module__, named_alike.__name__ = "sd_some_extension.hooks", "txt2img"
        assert not forge.forges_own("txt2img", event([], named_alike))
        # Where Forge cannot be read, the tab's prompt among the inputs is what is laid out.
        assert forge.shaped("txt2img", [Control("x"), Control("txt2img_prompt")])
        assert not forge.shaped("txt2img", [Control("x"), Control("img2img_prompt")])

    def test_without_forges_function_the_one_laid_out_as_forge_reads_is_taken(self, host):
        inputs, _ = txt2img_inputs()
        # The prompt where Forge reads it, and too few values for Forge's function.
        short = event([Control("task"), Control("txt2img_prompt")], an_extensions_hook)
        misplaced = event([Control("txt2img_prompt")] + inputs, an_extensions_hook)
        laid_out = event(inputs, an_extensions_hook)
        longer = event(inputs + [Control("more")], an_extensions_hook)
        assert not forge.shaped("txt2img", short.inputs)
        assert not forge.shaped("txt2img", misplaced.inputs)
        assert forge.shaped("txt2img", laid_out.inputs)
        assert forge.choose("txt2img", [short, misplaced, laid_out]) is laid_out
        assert forge.choose("txt2img", [short, laid_out, longer]) is longer

    def test_an_event_that_is_not_generates_is_never_taken(self, host):
        inputs, _ = txt2img_inputs()
        page_only = event([], forges_own_txt2img())
        generate_with(page_only, event([Control("other"), Control("extra")], an_extensions_hook))
        assert forge.choose("txt2img", forge.bound("txt2img")) is None
        assert forge.generate_inputs("txt2img") is None

    def test_wiring_says_what_else_generate_runs(self, host, caplog):
        import gradio as gr

        inputs, _ = txt2img_inputs()
        generate_with(event([Control("txt2img_prompt"), Control("extra")], an_extensions_hook),
                      event(inputs, forges_own_txt2img()))
        with caplog.at_level(logging.INFO, logger="model_chain"):
            made = forge.wire(gr)
        (kind, bound), = made["txt2img"]._callbacks
        assert bound["inputs"][1:] == inputs
        assert ("Conversation+: txt2img's Generate runs 1 other event(s) too "
                f"(sd_some_extension.hooks.an_extensions_hook); a snapshot reads Forge's own, "
                f"{len(inputs)} values") in said(caplog)

    def test_a_generate_with_none_of_forges_is_left_unwired_and_says_whose_it_has(self, caplog):
        import gradio as gr

        generate_with(event([Control("other")], an_extensions_hook))
        with caplog.at_level(logging.INFO, logger="model_chain"):
            made = forge.wire(gr)
        assert "txt2img" not in made and not forge.wired("txt2img")
        assert ("Conversation+ found 1 event(s) on txt2img's Generate and none is "
                "Forge's own (sd_some_extension.hooks.an_extensions_hook); it cannot be "
                "snapshotted as a macro") in said(caplog)

    def test_what_an_event_runs_is_named_without_a_path(self):
        assert forge._named(event([], None)) == "a page script"
        named = lambda: None
        named.__module__, named.__qualname__ = "C:\\ext/odd", "x" * 200
        assert "/" not in forge._named(event([], named)) and "\\" not in forge._named(event([], named))
        assert len(forge._named(event([], named))) == 80

    def test_the_first_generate_a_blocks_makes_is_kept_and_a_new_blocks_replaces_it(self, monkeypatch):
        context = types.SimpleNamespace(root_block=object())
        monkeypatch.setitem(sys.modules, "gradio.context", types.SimpleNamespace(Context=context))
        first, later = Control("txt2img_generate"), Control("txt2img_generate")
        forge.on_after_component(first, elem_id="txt2img_generate")
        forge.on_after_component(later, elem_id="txt2img_generate")
        assert forge._seen["txt2img"]["button"] is first
        context.root_block = object()
        forge.on_after_component(later, elem_id="txt2img_generate")
        assert forge._seen["txt2img"]["button"] is later


class TestASnapshotOfGeneratesOwnValues:
    def frozen(self, monkeypatch):
        inputs, runner = txt2img_inputs()
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        values = ["v-" + name for name in TXT2IMG_NAMES] + ["None", True, forge.SKIP, 1234]
        return {"values": values, "descriptors": forge.describe("txt2img")}

    def the_users(self):
        """The handful another extension's event was bound to: a prompt among them."""
        return {"values": ["a cat", 0.5],
                "descriptors": [{"type": "Textbox", "elem_id": "txt2img_prompt", "label": "", "fixed": 0},
                                {"type": "Slider", "elem_id": "", "label": "", "fixed": 1}]}

    def test_generates_own_values_are_covered(self, host, monkeypatch):
        assert forge.covers("txt2img", self.frozen(monkeypatch))

    def test_another_events_handful_is_not(self, host, monkeypatch):
        self.frozen(monkeypatch)
        assert not forge.covers("txt2img", self.the_users())

    def test_nor_values_whose_prompt_is_not_where_forge_reads_it(self, host, monkeypatch):
        frozen = self.frozen(monkeypatch)
        moved = dict(frozen, descriptors=[dict(item) for item in frozen["descriptors"]])
        moved["descriptors"][1]["elem_id"] = "txt2img_negative_prompt"
        assert not forge.covers("txt2img", moved)
        scripted = dict(frozen, descriptors=[dict(item) for item in frozen["descriptors"]])
        scripted["descriptors"][1] = {"elem_id": "txt2img_prompt", "script": "Prompt", "arg": 0}
        assert not forge.covers("txt2img", scripted)
        assert not forge.covers("txt2img", dict(frozen, values=frozen["values"][:-1]))
        # The prompt where Forge reads it, and too few values for Forge's function.
        assert not forge.covers("txt2img", {"values": ["task", "a cat"], "descriptors": [
            {"fixed": 0}, {"fixed": 1, "elem_id": "txt2img_prompt"}]})
        assert not forge.covers("txt2img", {"values": [], "descriptors": []})
        assert not forge.covers("txt2img", None)

    def test_without_forge_to_read_the_tabs_prompt_among_them_is_enough(self):
        assert forge.covers("txt2img", {"values": ["x"], "descriptors": [{"elem_id": "txt2img_prompt"}]})
        assert not forge.covers("txt2img", {"values": ["x"], "descriptors": [{"elem_id": "img2img_prompt"}]})

    def test_a_run_of_another_events_values_asks_for_the_snapshot_again(self, host, monkeypatch):
        self.frozen(monkeypatch)
        with pytest.raises(forge.Stale) as said:
            forge.prepared("txt2img", self.the_users(), prompt="a cat", size=None, loras=[])
        assert str(said.value) == forge.STALE
        assert "Retake snapshot" in forge.STALE


# -------------------------------------------------------- what PNG Info would show --


def get_sampler_from_infotext(d):
    return d.get("Sampler")


def get_scheduler_from_infotext(d):
    return d.get("Schedule type")


def sheet_tab(monkeypatch, host):
    """Txt2Img as Forge Neo wires it, with its paste fields: what Send to txt2img writes."""
    inputs, runner = txt2img_inputs(sampler=True)
    at = {name: place(TXT2IMG_NAMES, name) for name in TXT2IMG_NAMES}
    own = len(TXT2IMG_NAMES)
    steps, sampler, schedule = inputs[own + 1], inputs[own + 2], inputs[own + 3]
    seed = inputs[-1]
    cfg = inputs[at["cfg_scale"]]
    cfg.minimum, cfg.maximum, cfg.step = 1, 30, 0.5
    elsewhere = Control("img2img_steps", 20, kind="Slider")
    fields = [(inputs[at["prompt"]], "Prompt"), (inputs[at["negative_prompt"]], "Negative prompt"),
              (cfg, "CFG scale"), (inputs[at["width"]], "Size-1"), (inputs[at["height"]], "Size-2"),
              (inputs[at["batch_size"]], "Batch size"),
              (inputs[at["prompt_styles"]], lambda d: d.get("Styles array")),
              (inputs[at["denoising_strength"]], "Denoising strength"),
              (inputs[at["enable_hr"]], lambda d: "Denoising strength" in d),
              (steps, "Steps"), (sampler, get_sampler_from_infotext),
              (schedule, get_scheduler_from_infotext), (seed, "Seed"),
              (seed, "Variation seed"), (elsewhere, "Steps"), ("not a field",)]
    monkeypatch.setattr(host.modules.infotext_utils, "paste_fields", {"txt2img": {"fields": fields}},
                        raising=False)
    wire_tab(monkeypatch, "txt2img", inputs, runner)
    values = [None] * len(inputs)
    values[at["prompt"]] = "a cat"
    values[at["negative_prompt"]] = "blurry"
    values[at["cfg_scale"]] = 7
    values[at["width"]], values[at["height"]] = 1024, 768
    values[at["batch_size"]] = 4
    values[at["prompt_styles"]] = []
    values[at["denoising_strength"]] = 0.7
    values[at["enable_hr"]] = False
    values[at["override_settings_texts"]] = ["Clip skip: 3", "Model: old.st", "Eta: 0.5"]
    values[own + 1:own + 4] = [30, "Euler", "Simple"]
    values[-1] = 1234
    frozen = {"values": values, "descriptors": forge.describe("txt2img")}
    return types.SimpleNamespace(inputs=inputs, at=at, own=own, frozen=frozen)


class TestWhatPngInfoWouldShow:
    def test_generates_inputs_are_named_as_forges_paste_fields_name_them(self, host, monkeypatch):
        tab = sheet_tab(monkeypatch, host)
        names = forge.paste_names("txt2img", tab.inputs)
        at, own = tab.at, tab.own
        assert names == {at["prompt"]: "Prompt", at["negative_prompt"]: "Negative prompt",
                         at["cfg_scale"]: "CFG scale", at["width"]: "Size-1", at["height"]: "Size-2",
                         at["batch_size"]: "Batch size", at["denoising_strength"]: "Denoising strength",
                         at["enable_hr"]: "Hires. fix", own + 1: "Steps", own + 2: "Sampler",
                         own + 3: "Schedule type", len(tab.inputs) - 1: "Seed"}

    def test_without_forges_paste_fields_nothing_is_named(self):
        assert forge.paste_names("txt2img", [Control("txt2img_prompt")]) == {}

    def test_wiring_keeps_the_names(self, host, monkeypatch):
        import gradio as gr

        tab = sheet_tab(monkeypatch, host)
        generate_with(event(tab.inputs, forges_own_txt2img()))
        forge.wire(gr)
        assert forge._wired["txt2img"]["names"] == forge.paste_names("txt2img", tab.inputs)

    def test_a_snapshots_sheet(self, host, monkeypatch):
        tab = sheet_tab(monkeypatch, host)
        options = {"Clip skip": {"value": 2, "default": 1}, "RNG": {"value": "CPU", "default": "GPU"}}
        sheet = forge.sheet_of("txt2img", tab.frozen["values"], checkpoint="moss.safetensors",
                               modules=["vae.st", "te.st"], options=options)
        at, own = tab.at, tab.own
        assert sheet == [
            {"key": "size", "name": "Size", "value": "1024x768", "type": "size"},
            {"key": "negative_prompt", "name": "Negative prompt", "value": "blurry", "type": "text",
             "at": at["negative_prompt"]},
            # A whole number on a control that moves in halves is a number with a point.
            {"key": "cfg_scale", "name": "CFG scale", "value": 7, "type": "float", "at": at["cfg_scale"],
             "min": 1, "max": 30, "step": 0.5},
            {"key": "hires_fix", "name": "Hires. fix", "value": False, "type": "bool", "at": at["enable_hr"]},
            {"key": "denoising_strength", "name": "Denoising strength", "value": 0.7, "type": "float",
             "at": at["denoising_strength"]},
            {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": own + 1,
             "min": 1, "max": 150, "step": 1},
            {"key": "sampler", "name": "Sampler", "value": "Euler", "type": "choice", "at": own + 2,
             "choices": ["Euler", "DPM++ 2M"]},
            {"key": "schedule_type", "name": "Schedule type", "value": "Simple", "type": "choice",
             "at": own + 3, "choices": ["Automatic", "Simple", "Karras"]},
            {"key": "seed", "name": "Seed", "value": 1234, "type": "int", "at": len(tab.inputs) - 1},
            {"key": "model", "name": "Model", "value": "moss.safetensors", "type": "fixed"},
            {"key": "vae_te", "name": "VAE/TE", "value": "vae.st, te.st", "type": "fixed"},
            # What Generate's override box held is what ran, over the Settings page.
            {"key": "clip_skip", "name": "Clip skip", "value": 3, "type": "int", "option": True, "default": 1},
            {"key": "rng", "name": "RNG", "value": "CPU", "type": "text", "option": True, "default": "GPU"},
            {"key": "eta", "name": "Eta", "value": "0.5", "type": "text", "option": True}]

    def test_a_setting_is_one_row_under_the_first_name_it_has(self, host, monkeypatch):
        tab = sheet_tab(monkeypatch, host)
        sheet = forge.sheet_of("txt2img", tab.frozen["values"],
                               options={"Steps": {"value": 9, "default": 9}})
        assert [row["value"] for row in sheet if row["key"] == "steps"] == [30]

    def test_a_key_never_collides_with_a_calls_own_words(self):
        assert forge.slug("CFG scale") == "cfg_scale" and forge.slug("Hires. fix") == "hires_fix"
        assert forge.slug("Prompt") == "setting_prompt" and forge.slug("Picture") == "setting_picture"
        assert forge.slug("2nd pass") == "s_2nd_pass" and forge.slug("x" * 60) == "x" * 40

    def test_the_settings_pages_infotext_settings_as_they_are_now(self, host, monkeypatch):
        opts = host.modules.shared.opts
        labels = {
            "CLIP_stop_at_last_layers": types.SimpleNamespace(infotext="Clip skip", default=1),
            "randn_source": types.SimpleNamespace(infotext="RNG", default="GPU"),
            "sd_model_checkpoint": types.SimpleNamespace(infotext="Model", default=""),
            "forge_additional_modules": types.SimpleNamespace(infotext="VAE/TE", default="x"),
            "odd": types.SimpleNamespace(infotext="A: B", default=1),
            "plain": types.SimpleNamespace(infotext=None, default=1),
            "listed": types.SimpleNamespace(infotext="Listed", default=[]),
            "lines": types.SimpleNamespace(infotext="Lines", default="a"),
            "spaced": types.SimpleNamespace(infotext="  Eta  ", default=0.0),
            "unset": types.SimpleNamespace(infotext="Unset", default=None),
        }
        monkeypatch.setattr(opts, "data_labels", labels, raising=False)
        monkeypatch.setitem(opts.data, "CLIP_stop_at_last_layers", 2)
        monkeypatch.setitem(opts.data, "lines", "a\nb")
        monkeypatch.setitem(opts.data, "spaced", 0.5)
        assert forge.options_now() == {"Clip skip": {"value": 2, "default": 1},
                                       "RNG": {"value": "GPU", "default": "GPU"},
                                       "Eta": {"value": 0.5, "default": 0.0}}
        monkeypatch.setattr(forge, "MAX_OPTIONS", 1)
        assert list(forge.options_now()) == ["Clip skip"]

    def test_without_forges_settings_there_are_none(self, monkeypatch):
        import modules

        monkeypatch.setattr(modules.shared, "opts", types.SimpleNamespace(), raising=False)
        assert forge.options_now() == {}


class TestARunAtTheMacrosSettings:
    def sheet(self, monkeypatch, host):
        tab = sheet_tab(monkeypatch, host)
        options = {"Clip skip": {"value": 2, "default": 1}, "RNG": {"value": "CPU", "default": "GPU"}}
        tab.sheet = forge.sheet_of("txt2img", tab.frozen["values"], checkpoint="moss.st",
                                   modules=["vae.st"], options=options)
        tab.options = {name: held["value"] for name, held in options.items()}
        return tab

    def test_the_settings_pages_settings_run_as_they_were_and_the_box_over_them(self, host, monkeypatch):
        tab = self.sheet(monkeypatch, host)
        args = forge.prepared("txt2img", tab.frozen, prompt="a cat", size=None, loras=[],
                              checkpoint="moss.st", modules=["vae.st"], options=tab.options, sheet=tab.sheet)
        assert args[tab.at["override_settings_texts"]] == [
            "Clip skip: 3", "RNG: CPU", "Eta: 0.5", "Model: moss.st", "VAE/TE: ['vae.st']"]

    def test_a_calls_changes_go_where_their_controls_are(self, host, monkeypatch):
        tab = self.sheet(monkeypatch, host)
        changes = {"cfg_scale": 5.0, "steps": 40, "sampler": "DPM++ 2M", "clip_skip": 1, "seed": 99,
                   "negative_prompt": "", "model": "other.st", "size": "512x512", "unknown": 3}
        args = forge.prepared("txt2img", tab.frozen, prompt="a cat", size={"width": 640, "height": 960},
                              loras=[], checkpoint="moss.st", modules=["vae.st"], options=tab.options,
                              changes=changes, sheet=tab.sheet)
        own = tab.own
        assert args[tab.at["cfg_scale"]] == 5.0 and args[tab.at["negative_prompt"]] == ""
        assert args[own + 1:own + 4] == [40, "DPM++ 2M", "Simple"]
        assert args[-1] == 99
        # The size is the run's own; the model is the macro's whatever a call says.
        assert (args[tab.at["width"]], args[tab.at["height"]]) == (640, 960)
        assert args[tab.at["override_settings_texts"]] == [
            "Clip skip: 1", "RNG: CPU", "Eta: 0.5", "Model: moss.st", "VAE/TE: ['vae.st']"]

    def test_a_change_follows_its_control_when_a_script_has_come_before_it(self, host, monkeypatch):
        tab = self.sheet(monkeypatch, host)
        inputs, runner = txt2img_inputs(sampler=True, extra_script="Inserted")
        wire_tab(monkeypatch, "txt2img", inputs, runner)
        args = forge.prepared("txt2img", tab.frozen, prompt="a cat", size=None, loras=[],
                              changes={"steps": 40, "sampler": "DPM++ 2M"}, sheet=tab.sheet)
        own = tab.own
        assert args[own + 1] == ("pre", "extra default")
        assert args[own + 2:own + 5] == [40, "DPM++ 2M", "Simple"]

    def test_without_a_change_the_seed_is_new_each_run(self, host, monkeypatch):
        tab = self.sheet(monkeypatch, host)
        args = forge.prepared("txt2img", tab.frozen, prompt="a cat", size=None, loras=[], sheet=tab.sheet,
                              changes={"steps": 41})
        assert args[-1] == -1 and args[tab.own + 1] == 41

    def test_the_seed_conversation_plus_chose_is_the_runs(self, host, monkeypatch):
        # 2026-12-12: every run's seed chosen and recorded (mc_plus_jobs._seed_for), over a
        # seed among the changes, which the job runner hands apart.
        tab = self.sheet(monkeypatch, host)
        args = forge.prepared("txt2img", tab.frozen, prompt="a cat", size=None, loras=[], sheet=tab.sheet,
                              changes={"seed": 99}, seed=2210483)
        assert args[-1] == 2210483
        args = forge.prepared("txt2img", tab.frozen, prompt="a cat", size=None, loras=[], sheet=tab.sheet,
                              seed=0)
        assert args[-1] == 0



# -- a picture's settings run as Generate's button would hand them over ------------- #
# 2026-12-12, the user's first runs of macros made of a pasted picture's settings
# (@object.info.attach): Krea 2's failed in Forge with "TypeError: 'float' object cannot
# be interpreted as an integer", MOSS-Image's with "TypeError: linspace() received an
# invalid combination of arguments - got (Tensor, Tensor, float)". Forge's paste gives an
# int control a float for the browser to send back whole; the macro handed it to Forge as
# it was, and Forge counts the steps with range() and linspace().


def forges_parse_info(output, key, params):
    """Forge Neo's own ``infotext_utils._parse_info`` (``modules/infotext_utils.py``), line
    for line but for ``gr.skip()``, which is ``{"__type__": "update"}``: what Send to
    txt2img puts in a control."""
    if not callable(key):
        v = params.get(key, None)
    else:
        try:
            v = key(params)
        except Exception:
            v = None
    if v is None:
        return {"__type__": "update"}
    elif isinstance(v, dict):
        return v
    else:
        try:
            valtype = type(output.value)
            if valtype == bool and v == "False":
                val = False
            elif valtype == int:
                val = float(v)
            else:
                val = valtype(v)
            return {"__type__": "update", "value": val}
        except Exception:
            return {"__type__": "update"}


def gradio_slider_preprocess(payload):
    """Gradio 4.40's ``Slider.preprocess``: the value as it came."""
    return payload


def gradio_number_preprocess(precision):
    """Gradio 4.40's ``Number.preprocess`` through its ``_round_to_precision``."""
    def preprocess(payload):
        if payload is None:
            return None
        if precision is None:
            return payload
        if precision == 0:
            return int(round(payload, precision))
        return round(payload, precision)
    return preprocess


def forge_counts_its_steps(steps_at, made):
    """Forge's txt2img as far as its schedulers: Forge Neo's ``simple_scheduler`` steps
    through ``range(n)``, its ``beta_scheduler`` through ``numpy.linspace(0, 1, n)``."""
    import numpy as np

    def txt2img(id_task, request, *args):
        steps = args[steps_at - 1]
        list(range(steps))
        np.linspace(0, 1, steps, endpoint=False)
        return ({"value": list(made), "__type__": "update"}, None, "{}", "", "")
    return txt2img


def pasted_tab(monkeypatch, host, parse=True):
    """Txt2Img as Forge Neo wires it, its controls holding Forge's kinds of value and
    handing them on as Gradio 4.40's do, with Forge's own paste -- or, ``parse`` false,
    a Forge without ``_parse_info``, which :mod:`mc_plus_forge` reads the same way."""
    inputs, runner = txt2img_inputs(sampler=True)
    at = {name: place(TXT2IMG_NAMES, name) for name in TXT2IMG_NAMES}
    own = len(TXT2IMG_NAMES)
    steps, seed = inputs[own + 1], inputs[-1]
    width, height = inputs[at["width"]], inputs[at["height"]]
    cfg, denoise = inputs[at["cfg_scale"]], inputs[at["denoising_strength"]]
    width.value, height.value, cfg.value, denoise.value = 512, 512, 7.0, 0.7
    for control in (steps, width, height, cfg, denoise):
        control.preprocess = gradio_slider_preprocess
    seed.preprocess = gradio_number_preprocess(0)
    fields = [(cfg, "CFG scale"), (width, "Size-1"), (height, "Size-2"),
              (denoise, "Denoising strength"), (steps, "Steps"), (seed, "Seed")]
    monkeypatch.setattr(host.modules.infotext_utils, "paste_fields",
                        {"txt2img": {"fields": fields}}, raising=False)
    if parse:
        monkeypatch.setattr(host.modules.infotext_utils, "_parse_info", forges_parse_info,
                            raising=False)
    else:
        monkeypatch.delattr(host.modules.infotext_utils, "_parse_info", raising=False)
    wire_tab(monkeypatch, "txt2img", inputs, runner)
    return types.SimpleNamespace(inputs=inputs, at=at, own=own, steps_at=own + 1)


PASTED = {"Steps": "8", "Size-1": "704", "Size-2": "960", "CFG scale": "1",
          "Denoising strength": "0.35", "Seed": "296418350"}


class TestAPicturesSettingsGoAsTheButtonSendsThem:
    def test_a_whole_number_goes_as_an_int_as_a_page_sends_it(self):
        for given, sent in ((8.0, 8), (-1.0, -1), (0.0, 0), (0.35, 0.35), (1e20, 10 ** 20)):
            assert forge.as_sent(given) == sent and type(forge.as_sent(given)) is type(sent)
        for kept in (True, False, None, "8.0", 8, b"8"):
            assert forge.as_sent(kept) is kept
        nan = forge.as_sent(float("nan"))
        assert nan != nan
        assert forge.as_sent(float("inf")) == float("inf")
        found = forge.as_sent([1.0, (2.0, "a"), {"x": 3.0, "y": [4.5, 5.0]}])
        assert found == [1, (2, "a"), {"x": 3, "y": [4.5, 5]}]
        assert [type(each) for each in (found[0], found[1][0], found[2]["x"], found[2]["y"][1])] == [int] * 4
        assert type(found[1]) is tuple

    def test_anything_else_is_handed_on_as_it_is(self):
        from PIL import Image

        picture = Image.new("RGB", (8, 8))
        assert forge.as_sent([picture])[0] is picture

        class Mine(list):
            pass

        kept = Mine([1.0])
        assert forge.as_sent(kept) is kept

    def test_it_reads_no_deeper_than_its_bound(self):
        deep = [8.0]
        for _ in range(forge.AS_SENT_DEPTH):
            deep = [deep]
        found = forge.as_sent(deep)
        for _ in range(forge.AS_SENT_DEPTH):
            found = found[0]
        assert found == [8.0] and type(found[0]) is float

    @pytest.mark.parametrize("parse", [True, False], ids=["forges paste", "an older forge"])
    def test_a_pictures_settings_are_kept_as_a_page_sends_them(self, host, monkeypatch, parse):
        tab = pasted_tab(monkeypatch, host, parse)
        values = forge.frozen_from("txt2img", PASTED)["values"]
        found = {name: values[place] for name, place in (
            ("steps", tab.steps_at), ("width", tab.at["width"]), ("height", tab.at["height"]),
            ("cfg", tab.at["cfg_scale"]), ("denoise", tab.at["denoising_strength"]),
            ("seed", len(tab.inputs) - 1))}
        assert found == {"steps": 8, "width": 704, "height": 960, "cfg": 1, "denoise": 0.35,
                         "seed": 296418350}
        assert {name: type(value) for name, value in found.items()} == {
            "steps": int, "width": int, "height": int, "cfg": int, "denoise": float, "seed": int}

    def test_a_control_left_at_its_default_is_kept_as_a_page_sends_it(self, host, monkeypatch):
        tab = pasted_tab(monkeypatch, host)
        values = forge.frozen_from("txt2img", {"Steps": "8"})["values"]
        # Forge's CFG Scale starts at 7.0; a page sends it as 7.
        assert values[tab.at["cfg_scale"]] == 7 and type(values[tab.at["cfg_scale"]]) is int

    def test_a_macro_of_a_pictures_settings_runs_where_forge_counts_its_steps(self, host, monkeypatch):
        from PIL import Image

        tab = pasted_tab(monkeypatch, host)
        made = [Image.new("RGB", (8, 8))]
        host.txt2img.txt2img = forge_counts_its_steps(tab.steps_at, made)
        frozen = forge.frozen_from("txt2img", PASTED)
        args = forge.prepared("txt2img", frozen, prompt="a cat", size=None, loras=[])
        assert forge.run("txt2img", args, "task(plus-10)") == made

    def test_one_kept_with_its_steps_a_float_runs_too(self, host, monkeypatch):
        from PIL import Image

        tab = pasted_tab(monkeypatch, host)
        made = [Image.new("RGB", (8, 8))]
        host.txt2img.txt2img = forge_counts_its_steps(tab.steps_at, made)
        frozen = forge.frozen_from("txt2img", PASTED)
        # As a macro made before this was kept: the paste's own float.
        frozen["values"][tab.steps_at] = 8.0
        args = forge.prepared("txt2img", frozen, prompt="a cat", size=None, loras=[])
        assert forge.run("txt2img", args, "task(plus-11)") == made

    def test_forge_is_handed_whole_numbers_as_ints_and_the_rest_as_it_is(self, host):
        from PIL import Image

        picture = Image.new("RGB", (8, 8))
        host.pictures["made"] = [picture]
        forge.run("txt2img", ["ignored", "a", 8.0, 0.35, [1.0, {"x": 2.0}], True, picture],
                  "task(plus-12)")
        (call,) = host.calls
        assert call["args"] == ("a", 8, 0.35, [1, {"x": 2}], True, picture)
        assert [type(each) for each in call["args"][:4]] == [str, int, float, list]
        assert call["args"][4] is True and call["args"][5] is picture

    def test_a_run_forges_own_thread_did_not_finish_says_so_by_its_kind(self, host):
        host.txt2img.txt2img = lambda *args: None
        host.main_thread.last_exception = "TypeError: 'float' object cannot be interpreted as an integer"
        with pytest.raises(forge.Failed, match="^TypeError: 'float' object cannot"):
            forge.run("txt2img", ["x"], "task(plus-13)")
        host.main_thread.last_exception = None
        with pytest.raises(forge.Failed, match="did not finish"):
            forge.run("txt2img", ["x"], "task(plus-14)")
