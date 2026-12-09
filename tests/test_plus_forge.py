"""Conversation+ in Forge: a snapshot of Generate's values, and a macro run as Generate runs.

The parameter lists below are Forge Neo's own (``modules/txt2img.py``'s
``txt2img_create_processing``, ``modules/img2img.py``'s ``img2img_function``), cut
after ``override_settings_texts`` -- what :func:`mc_plus_forge.positions` reads --
because the run puts the prompt, the size, the overrides and the picture in by name.
"""

from __future__ import annotations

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


def txt2img_inputs(stitch=True, extra_script=None):
    """Forge's own inputs in its order, then the script selector and the scripts'."""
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
        inputs = [Control("a"), Control("b")]
        root = types.SimpleNamespace(fns={
            1: types.SimpleNamespace(targets=[(7, "change")], inputs=[Control("wrong")]),
            2: types.SimpleNamespace(targets=[(8, "click")], inputs=[Control("other")]),
            3: types.SimpleNamespace(targets=[(7, "click")], inputs=inputs)})
        forge._seen["txt2img"] = {"button": button, "root": root}
        assert forge.generate_inputs("txt2img") == inputs
        assert forge.generate_inputs("img2img") is None

    def test_each_tab_gets_a_hidden_button_bound_to_generates_inputs_and_nothing_else(self):
        import gradio as gr

        button = Control("txt2img_generate")
        button._id = 7
        inputs = [Control("a"), Control("b")]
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
                         "stitch": True}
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
