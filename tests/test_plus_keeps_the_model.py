"""A macro's run keeps the model it finds loaded when nothing about it changed (docs/28 §61).

2026-12-12, from the user's log: three pictures of one ``@object.info`` macro on an
unchanged checkpoint, and before every pass after the first::

    Stage 1 has 13.1 GB of weights in system RAM and 26.8 GB free above the 2.0 GB floor

-- about three and a half seconds of weights moved off the card and back, and the
macro's five LoRAs merged again. "If the model that is currently loaded is the same, and
the lora are the same values and strength, there should be no reload!" The same
settings generated from the tab took none.

A macro runs on its own checkpoint and VAE/TE through Forge's override settings, and
Forge puts the page's own back after the run. Whenever they differ, each of the two
raises Forge's ``need_global_unload``, and Forge's ``manage_model_and_prompt_cache``
obeys it even when its loader finds the run's model already loaded:
``unload_all_models`` moves every weight off the card and takes its LoRAs out.

:class:`Forge` below is Forge Neo's selection and model manager as far as a run's
override settings reach them -- which decision each of ``process_images``,
``set_config``, ``refresh_model_loading_parameters``, ``forge_model_reload`` and
``manage_model_and_prompt_cache`` makes (Forge Neo ``8ab9917``), not their code -- and
:meth:`TestForgeAlone.test_every_run_after_the_first_unloads_the_model_it_asks_for`
shows it doing what the user's log shows.
"""

from __future__ import annotations

import logging
import types

import pytest

import mc_plus_forge as forge

TASK = "task(plus-1)"
KREA = "kroma-v0.3.1-turbo-opd-W8A8.safetensors [00ff]"
MOSS = "moss-image.safetensors [11ee]"
PAGE_MODULES = ["ae.safetensors", "qwen3-4b-fp8.safetensors"]
PICTURE_MODULES = ["ae.safetensors", "qwen3-4b-bf16.safetensors"]


class Model:
    """A loaded model: a plain object, as Forge's are, so it takes a weak reference."""

    def __init__(self, checkpoint):
        name = checkpoint.split(" [")[0].rsplit(".", 1)[0]
        self.sd_checkpoint_info = types.SimpleNamespace(model_name=name)


class Unreferenceable:
    """A model that takes no weak reference."""

    __slots__ = ("sd_checkpoint_info",)

    def __init__(self, checkpoint):
        self.sd_checkpoint_info = types.SimpleNamespace(model_name=checkpoint)


class Forge:
    """Forge Neo's checkpoint and VAE/TE selection and its model manager, as a run's
    override settings reach them."""

    def __init__(self, host, monkeypatch, checkpoint=KREA, modules=PAGE_MODULES):
        from backend.args import dynamic_args
        from modules.sd_models import model_data

        self.processing = host.processing
        self.model_data = model_data
        self.dynamic_args = dynamic_args
        self.opts = {"sd_model_checkpoint": checkpoint,
                     "forge_additional_modules": sorted(modules)}
        self.fp16_lora = False
        self.loads, self.unloads, self.cleared = [], [], []
        self.model_class = Model
        for name, value in (("sd_model", None), ("forge_loading_parameters", {}),
                            ("forge_hash", "")):
            monkeypatch.setattr(model_data, name, value, raising=False)
        monkeypatch.setattr(dynamic_args, "online_lora", False, raising=False)
        self.own = self.manage
        monkeypatch.setattr(self.processing, "manage_model_and_prompt_cache", self.own,
                            raising=False)
        self.refresh()
        self.processing.need_global_unload = False

    # modules_forge/main_entry.py
    def refresh(self):
        checkpoint = self.opts["sd_model_checkpoint"]
        self.model_data.forge_loading_parameters = {
            "checkpoint": checkpoint, "modules": list(self.opts["forge_additional_modules"]),
            "dtype": None}
        self.dynamic_args.online_lora = self.fp16_lora or checkpoint.endswith(".gguf")
        self.processing.need_global_unload = True

    # modules/sysinfo.py: a change of either, then one refresh
    def set_config(self, settings):
        changed = False
        for key, value in settings.items():
            if key == "forge_additional_modules":
                value = sorted(value)
            if key in self.opts and value != self.opts[key]:
                self.opts[key] = value
                changed = True
        if changed:
            self.refresh()

    def choose(self, checkpoint=None, modules=None):
        """The page's dropdowns, as a user changes them."""
        self.set_config({key: value for key, value in (
            ("sd_model_checkpoint", checkpoint), ("forge_additional_modules", modules))
            if value is not None})

    # modules/sd_models.py
    def forge_model_reload(self):
        wanted = str(self.model_data.forge_loading_parameters)
        if self.model_data.forge_hash == wanted:
            return self.model_data.sd_model, False
        if self.model_data.sd_model is not None:
            self.unload_all_models()
        self.model_data.sd_model = self.model_class(self.opts["sd_model_checkpoint"])
        self.model_data.forge_hash = wanted
        self.loads.append(self.opts["sd_model_checkpoint"])
        return self.model_data.sd_model, True

    # backend/memory_management.py
    def unload_all_models(self):
        self.unloads.append(self.model_data.forge_hash)

    # modules/processing.py
    def manage(self, p):
        p.sd_model, just_reloaded = self.forge_model_reload()
        if self.processing.need_global_unload and not just_reloaded:
            self.unload_all_models()
            self.cleared.append(True)
        self.processing.need_global_unload = False

    def process_images(self, overrides):
        p = types.SimpleNamespace(override_settings=dict(overrides))
        stored = {key: self.opts[key] for key in p.override_settings if key in self.opts}
        try:
            self.set_config(p.override_settings)
            # Looked up on the module at the call, as Forge's process_images does.
            self.processing.manage_model_and_prompt_cache(p)
        finally:
            self.set_config(stored)
        return p

    def macro(self, checkpoint=KREA, modules=PICTURE_MODULES, task=TASK):
        """One run of a macro: :func:`mc_plus_forge.run` names its task, Forge runs it."""
        import modules as host

        forge._for_run.update(task=task, settings={})
        host.shared.state.job = task
        try:
            return self.process_images({"sd_model_checkpoint": checkpoint,
                                        "forge_additional_modules": modules})
        finally:
            forge._for_run.update(task="", settings={})
            host.shared.state.job = ""

    def generate(self):
        """Generate from the page: no override settings."""
        return self.process_images({})


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(forge, "_for_run", {"task": "", "settings": {}})
    monkeypatch.setattr(forge, "_last_ran", {"model": None, "hash": "", "online": None})
    monkeypatch.setattr(forge, "_said", {"model": None})


@pytest.fixture
def forge_neo(host, monkeypatch):
    return Forge(host, monkeypatch)


@pytest.fixture
def kept(forge_neo):
    """Forge with the wrapper in place, as the app's start puts it."""
    assert forge.install(forge_neo.processing)
    return forge_neo


class TestForgeAlone:
    def test_every_run_after_the_first_unloads_the_model_it_asks_for(self, forge_neo):
        for _ in range(3):
            forge_neo.macro()

        # One load of the macro's checkpoint and VAE/TE, then for each later run the very
        # model it asks for unloaded -- the "13.1 GB of weights in system RAM" of the log.
        assert forge_neo.loads == [KREA]
        assert len(forge_neo.unloads) == 2

    def test_the_same_settings_from_the_page_unload_nothing(self, forge_neo):
        forge_neo.choose(modules=PICTURE_MODULES)
        for _ in range(3):
            forge_neo.generate()

        assert forge_neo.loads == [KREA]
        assert forge_neo.unloads == []


class TestAMacrosRunKeepsTheModel:
    def test_back_to_back_runs_keep_the_model_and_its_loras_on_the_card(self, kept):
        first = kept.macro().sd_model
        second = kept.macro().sd_model
        third = kept.macro().sd_model

        assert kept.loads == [KREA]
        assert kept.unloads == []
        assert kept.cleared == []
        assert first is second is third

    def test_the_page_keeps_its_own_selection(self, kept):
        kept.macro()
        kept.macro()

        assert kept.opts == {"sd_model_checkpoint": KREA,
                             "forge_additional_modules": sorted(PAGE_MODULES)}

    def test_a_macro_on_another_checkpoint_than_the_pages_keeps_it_too(self, host, monkeypatch):
        forge_neo = Forge(host, monkeypatch, checkpoint=MOSS)
        forge.install(forge_neo.processing)
        for _ in range(3):
            forge_neo.macro(modules=PAGE_MODULES)

        assert forge_neo.loads == [KREA]
        assert forge_neo.unloads == []

    def test_the_log_says_so_once_a_model(self, kept, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            for _ in range(3):
                kept.macro()
        # After the timestamp the log puts behind "Model Chain".
        said = [record.getMessage().split("]: ", 1)[-1] for record in caplog.records
                if "kept" in record.getMessage()]

        assert said == ["Conversation+ kept kroma-v0.3.1-turbo-opd-W8A8 on the card "
                        "with its LoRAs — Forge would have unloaded it only because the run's "
                        "checkpoint or VAE/TE is not the one selected on the page, which Forge "
                        "puts back after each run"]


def asked(kept, *, flag=True):
    """Ask :func:`mc_plus_forge.keep_loaded_model` as Forge's model manager would during
    a macro's run: its task named, Forge on it, the flag raised (or not)."""
    import modules as host

    forge._for_run.update(task=TASK)
    host.shared.state.job = TASK
    kept.processing.need_global_unload = flag
    return forge.keep_loaded_model()


class TestWhatIsLeftToForge:
    def test_another_checkpoint_or_vae_te_loads_as_forge_decides(self, kept, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            kept.macro()
            kept.macro(checkpoint=MOSS)
            kept.macro(checkpoint=MOSS, modules=PAGE_MODULES)

        assert kept.loads == [KREA, MOSS, MOSS]
        # Each load unloads what was there, as Forge's reload does.
        assert len(kept.unloads) == 2
        # And nothing claims to have kept a model Forge loaded afresh.
        assert not [record for record in caplog.records if "kept" in record.getMessage()]

    def test_a_generation_from_the_page_is_never_touched(self, kept):
        kept.generate()
        # The user's own round trip on the page, then Generate: Forge's flag, Forge's call.
        kept.choose(modules=PICTURE_MODULES)
        kept.choose(modules=PAGE_MODULES)
        kept.generate()

        assert kept.unloads == [str(kept.model_data.forge_loading_parameters)]

    def test_somebody_elses_generation_while_the_macros_task_is_named(self, kept):
        import modules as host

        kept.macro()
        forge._for_run.update(task=TASK)
        host.shared.state.job = "task(somebody)"
        kept.process_images({"sd_model_checkpoint": KREA,
                             "forge_additional_modules": PICTURE_MODULES})

        assert len(kept.unloads) == 1

    def test_a_changed_on_the_fly_lora_flag(self, kept):
        kept.macro()
        kept.fp16_lora = True
        kept.macro()

        assert len(kept.unloads) == 1

    def test_a_model_loaded_or_dropped_in_between(self, kept):
        kept.macro()
        # Another object under the same loading parameters, as a warm swap installs one.
        kept.model_data.sd_model = Model(KREA)
        kept.macro()
        assert len(kept.unloads) == 1

        kept.macro()
        assert len(kept.unloads) == 1

    def test_a_generation_that_ended_with_nothing_loaded_is_never_taken_for_a_model(
            self, kept, monkeypatch):
        from modules import sd_models

        kept.macro()
        # A generation that ended with Forge's placeholder loaded, its hash still standing.
        placeholder = sd_models.FakeInitialModel()
        monkeypatch.setattr(kept.model_data, "sd_model", placeholder)
        forge._note_ran()
        kept.choose(modules=PICTURE_MODULES)  # the next run's own, as set_config puts them

        assert asked(kept) is False
        assert kept.processing.need_global_unload is True

    def test_nothing_loaded_is_never_kept_whatever_the_hash_says(self, kept):
        import gc

        kept.macro()
        # The model it last ran with is gone, nothing is loaded, and the hash still names it:
        # the state that wedges every generation if the flag is lowered. (Assigned, not
        # monkeypatched: monkeypatch would hold the model to put it back.)
        kept.model_data.sd_model = None
        gc.collect()
        kept.choose(modules=PICTURE_MODULES)

        assert forge._last_ran["model"]() is None
        assert asked(kept) is False

    def test_a_model_whose_loading_parameters_were_rewritten_since_it_ran(self, kept):
        kept.macro()
        rewritten = {"checkpoint": KREA, "modules": ["other.safetensors"], "dtype": None}
        kept.model_data.forge_loading_parameters = rewritten
        kept.model_data.forge_hash = str(rewritten)

        assert asked(kept) is False

    def test_an_unread_on_the_fly_flag(self, kept, monkeypatch):
        kept.macro()
        monkeypatch.setattr(forge, "_online_lora", lambda: None)
        forge._last_ran["online"] = None
        kept.choose(modules=PICTURE_MODULES)

        assert asked(kept) is False

    def test_the_one_case_it_keeps_is_said_in_its_answer(self, kept):
        kept.macro()
        kept.choose(modules=PICTURE_MODULES)

        assert asked(kept) is True
        assert kept.processing.need_global_unload is False

    def test_a_model_that_takes_no_weak_reference(self, host, monkeypatch):
        forge_neo = Forge(host, monkeypatch)
        forge_neo.model_class = Unreferenceable
        forge.install(forge_neo.processing)
        for _ in range(3):
            forge_neo.macro()

        assert len(forge_neo.unloads) == 2

    def test_with_the_flag_down_nothing_is_said_or_done(self, kept, caplog):
        kept.macro()
        kept.choose(modules=PICTURE_MODULES)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert asked(kept, flag=False) is False
        assert not caplog.records


class TestTheWrapper:
    def test_installed_once_and_put_back(self, forge_neo):
        own = forge_neo.processing.manage_model_and_prompt_cache

        assert forge.install(forge_neo.processing) is True
        wrapped = forge_neo.processing.manage_model_and_prompt_cache
        assert wrapped is not own and wrapped.__wrapped__ is own
        assert forge.install(forge_neo.processing) is True
        assert forge_neo.processing.manage_model_and_prompt_cache is wrapped

        forge_neo.macro()
        forge_neo.macro()
        assert forge._last_ran["model"] is not None and forge._said["model"] is not None

        assert forge.uninstall(forge_neo.processing) is True
        assert forge_neo.processing.manage_model_and_prompt_cache is own
        # Nothing it saw is left for a later install to trust.
        assert forge._last_ran == {"model": None, "hash": "", "online": None}
        assert forge._said == {"model": None}
        assert forge.uninstall(forge_neo.processing) is False

    def test_a_forge_without_the_function_is_left_alone(self, host, monkeypatch):
        monkeypatch.delattr(host.processing, "manage_model_and_prompt_cache", raising=False)

        assert forge.install(host.processing) is False
        assert forge.uninstall(host.processing) is False

    def test_it_never_stops_a_generation(self, kept, monkeypatch):
        monkeypatch.setattr(forge, "keep_loaded_model",
                            lambda: (_ for _ in ()).throw(RuntimeError("x")))
        kept.macro()
        kept.macro()

        assert kept.loads == [KREA]

    def test_forges_own_failure_is_forges_and_forgets_the_model(self, kept, monkeypatch):
        kept.macro()

        def fails():
            kept.model_data.sd_model = None
            raise RuntimeError("load failed")

        monkeypatch.setattr(kept, "forge_model_reload", fails)
        with pytest.raises(RuntimeError, match="load failed"):
            kept.macro(checkpoint=MOSS)
        assert forge._last_ran["model"] is None

    def test_it_is_installed_at_app_start_and_taken_off_at_unload(self, kept, monkeypatch):
        import model_chain
        from modules import script_callbacks

        assert forge.on_app_started in script_callbacks.registered["app_started"]
        monkeypatch.setattr(model_chain.mc_memory, "release_all", lambda: None)
        monkeypatch.setattr(model_chain.mc_llm_runtime, "shutdown", lambda: None)
        monkeypatch.setattr(model_chain.mc_broker, "clear", lambda: None)

        model_chain._on_script_unloaded()

        assert kept.processing.manage_model_and_prompt_cache is kept.own

    def test_app_start_installs_it(self, forge_neo):
        forge.on_app_started()

        assert forge_neo.processing.manage_model_and_prompt_cache.__wrapped__ is forge_neo.own
        forge.uninstall()
