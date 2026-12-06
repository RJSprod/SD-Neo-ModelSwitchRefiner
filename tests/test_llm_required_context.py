"""A required context: kept per model, never shrunk, refused in a sentence.

The user's words for Qwen4 35B-A3B (2026-12-06): "this model is supposed to
have a 1m token context. I really need that ... please protect for it." So a
context is no longer one installation-wide setting that the placement ladder
shrinks first whenever a card is short. Each model keeps its own
(:mod:`mc_llm_model_settings`): a *required* number of tokens, or Automatic.
A required context is never started with less. Room comes from the experts
(and, for a short context, whole blocks); when there is still none, the start
is refused before anything is stopped, and the refusal names the longest
context that would fit, which the Setup offers as a one-time start.

The numbers are a real Qwen4 header and tensor table over a hole the size of
the UD-Q5_K_XL file, priced by the real estimator: what these tests hold is
what a start on the user's 5090 would decide.
"""

from __future__ import annotations

import json
import threading
import types

import pytest

import mc_broker
import mc_gguf
import mc_llm_context as ctx
import mc_llm_model_settings as settings
import mc_llm_runtime as runtime
from test_llm_context import build_model
from test_llm_qwen4_memory import MILLION, PAIRS, qwen4_metadata, write_with_tensors
from test_llm_runtime import FakeProcess, placed, server, set_free  # noqa: F401

_GB = 1024**3

QWEN4_PAIRS = PAIRS
"""The key/value pairs :func:`qwen4_metadata` writes."""

RTX_5090 = "NVIDIA GeForce RTX 5090"


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Each model's settings in a throwaway data folder, and no one-time start."""
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm")
    settings.forget()
    yield tmp_path / "llm" / "data" / settings.STORE_NAME
    settings.forget()


def qwen4_file(folder, name="Qwen4-35B-A3B-UD-Q5_K_XL.gguf", *, experts_gb=24.80,
               rest_gb=3.03):
    """Qwen4 at UD-Q5_K_XL's size: its experts 24.8 GB of 27.8, as the real
    file's tensor table says, the weights themselves a hole on disk."""
    folder.mkdir(parents=True, exist_ok=True)
    path, _data = write_with_tensors(folder / name, [
        ("blk.0.ffn_up_exps.weight", (int(experts_gb * _GB) // 4,), 0),
        ("token_embd.weight", (int(rest_gb * _GB) // 4,), 0),
    ], qwen4_metadata(), QWEN4_PAIRS)
    return path


def qwen4_config(monkeypatch, tmp_path, *, context=MILLION, mode="fixed", cache="q8_0",
                 model=None):
    model = model or qwen4_file(tmp_path / "models")
    executable = tmp_path / "llama-server"
    executable.write_bytes(b"")
    configuration = runtime.Config(
        runtime=executable, model=model, mmproj=None, gpu_index=0, device="CUDA0",
        gpu_layers="all", context_size=context, context_mode=mode, context_buffer_gb=4.0,
        kv_type_k=cache, kv_type_v=cache, mode="gpu", device_name=RTX_5090)
    monkeypatch.setattr(runtime, "config", lambda *_a, **_k: configuration)
    return configuration


@pytest.fixture
def flags(monkeypatch):
    """A b13007 build: it takes every flag these placements are spelled in."""
    taken = set()

    def supports(flag, configuration=None):
        return flag not in taken

    monkeypatch.setattr(runtime, "runtime_supports", supports)
    return taken


def needs(configuration, **changes) -> int:
    """What a placement of ``configuration`` costs the card, every expert in
    system RAM unless ``changes`` say otherwise."""
    gguf = mc_gguf.describe(configuration.model)
    placement = ctx.Placement(context=configuration.context_size,
                              kv_type_k=configuration.kv_type_k,
                              kv_type_v=configuration.kv_type_v).with_cpu_experts()
    for name, value in changes.items():
        placement = getattr(placement, f"with_{name}")(value)
    return ctx.estimate(configuration.model, placement, gguf).total_bytes


# --------------------------------------------------------------------------- #
# Each model keeps its own
# --------------------------------------------------------------------------- #


class TestEachModelKeepsItsOwn:
    def test_qwen4_starts_at_its_native_length_in_q8_0(self, store, tmp_path):
        found = settings.settings_for(qwen4_file(tmp_path / "models"))

        assert found.context == MILLION and found.required
        assert found.context_mode == "fixed"
        assert (found.cache_type_k, found.cache_type_v) == ("q8_0", "q8_0")
        assert not found.chosen

    def test_a_catalogue_model_keeps_what_its_profile_ran_it_with(self, store, tmp_path):
        profile = types.SimpleNamespace(context=8192, kv_type_k="q8_0", kv_type_v="f16")

        found = settings.settings_for(build_model(tmp_path), profile=profile)

        assert (found.context, found.cache_type_k, found.cache_type_v) == (8192, "q8_0", "f16")
        assert found.required

    def test_a_file_of_the_users_own_keeps_the_settings_page_and_f16(self, store, tmp_path):
        """f16 rather than the Settings page's cache types, because those were
        never passed to llama-server: f16 is what the file really ran with."""
        mine = build_model(tmp_path, "mine.gguf")

        automatic = settings.settings_for(mine, prefs={"context_mode": "auto"})
        fixed = settings.settings_for(mine, prefs={"context_mode": "fixed",
                                                   "context_size": 16384,
                                                   "kv_type_k": "q8_0"})

        assert automatic.context is None and not automatic.required
        assert fixed.context == 16384 and fixed.required
        assert (fixed.cache_type_k, fixed.cache_type_v) == ("f16", "f16")

    def test_a_setting_follows_the_model_to_another_drive(self, store, tmp_path):
        """Kept by what the model is, so a move between folders keeps it."""
        settings.set_context(qwen4_file(tmp_path / "C"), 262_144)

        found = settings.settings_for(qwen4_file(tmp_path / "D", name="elsewhere.gguf"))

        assert found.context == 262_144 and found.chosen

    def test_every_size_and_shard_of_one_model_shares_one_setting(self, store, tmp_path):
        names = ("Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS.gguf",
                 "Qwen4-35B-A3B-Q8_0.gguf", "Qwen4-35B-A3B-BF16.gguf")

        assert {settings.key_of(tmp_path / name) for name in names} == {"file:qwen4-35b-a3b"}

    def test_a_catalogue_bundle_is_named_by_its_folder(self, store, tmp_path):
        """Every catalogue file is called model.gguf; its folder is its name."""
        assert settings.key_of(tmp_path / "gemma-4-26b" / "model.gguf") == "file:gemma-4-26b"

    def test_a_required_context_is_never_longer_than_the_model_reads(self, store, tmp_path):
        model = build_model(tmp_path, "short.gguf", context=131_072)

        with pytest.raises(ValueError, match="131,072"):
            settings.set_context(model, 262_144)
        with pytest.raises(ValueError, match="1,024"):
            settings.set_context(model, 512)
        assert settings.set_context(model, 65_536).context == 65_536

    def test_automatic_is_a_choice_too(self, store, tmp_path):
        found = settings.set_context(qwen4_file(tmp_path), None)

        assert found.context is None and found.chosen and found.context_mode == "auto"
        assert json.loads(store.read_text())["models"][found.key]["context"] == "auto"

    def test_one_cache_type_for_the_keys_and_the_values(self, store, tmp_path):
        found = settings.set_cache_type(qwen4_file(tmp_path), "f16")

        assert (found.cache_type_k, found.cache_type_v) == ("f16", "f16")
        assert found.context == MILLION

    def test_the_offered_lengths_stop_at_the_models_own(self, store, tmp_path):
        assert settings.choices_for(qwen4_file(tmp_path))[0] == MILLION
        assert settings.choices_for(build_model(tmp_path, "s.gguf", context=131_072)) == [
            131_072, 65_536, 32_768, 16_384, 8_192]
        assert settings.choices_for(build_model(tmp_path, "o.gguf", context=200_000))[:2] == [
            200_000, 131_072]

    def test_a_store_that_cannot_be_read_is_every_default(self, store, tmp_path):
        model = qwen4_file(tmp_path)
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text("{not json", encoding="utf-8")
        assert settings.settings_for(model).context == MILLION

        store.write_text(json.dumps({"models": {settings.key_of(model): {"context": "lots"}}}),
                         encoding="utf-8")
        assert settings.settings_for(model).context == MILLION

    def test_a_one_time_start_is_for_the_next_start_only(self, store, tmp_path):
        model = qwen4_file(tmp_path)
        settings.start_once(model, 690_176)
        assert settings.once(model) == 690_176

        settings.clear_once(model)
        assert settings.once(model) == 0

        settings.start_once(model, 690_176)
        settings.set_context(model, 524_288)  # a new requirement forgets it
        assert settings.once(model) == 0


class TestTheRuntimeReadsThem:
    def _state(self, root, model):
        path = root / "data" / "setup-state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"runtime": "runtime/llama-server", "model": str(model)}),
                        encoding="utf-8")

    def test_qwen4_of_the_users_own_runs_at_a_million_in_q8_0(self, store, host, tmp_path):
        self._state(tmp_path / "llm", qwen4_file(tmp_path / "models"))

        configuration = runtime.config()

        assert configuration.context_mode == "fixed" and configuration.context_size == MILLION
        assert (configuration.kv_type_k, configuration.kv_type_v) == ("q8_0", "q8_0")
        assert runtime.required(configuration)

    def test_what_is_set_for_the_model_is_what_starts(self, store, host, tmp_path):
        model = qwen4_file(tmp_path / "models")
        self._state(tmp_path / "llm", model)
        settings.set_context(model, 262_144)
        settings.set_cache_type(model, "f16")

        configuration = runtime.config()

        assert configuration.context_size == 262_144
        assert runtime._profile_arguments(configuration, ctx.Placement(
            kv_type_k=configuration.kv_type_k, kv_type_v=configuration.kv_type_v)) == {
            "cache_type_k": "f16", "cache_type_v": "f16"}

    def test_automatic_set_for_the_model_is_not_required(self, store, host, tmp_path):
        model = qwen4_file(tmp_path / "models")
        self._state(tmp_path / "llm", model)
        settings.set_context(model, None)

        assert not runtime.required(runtime.config())


# --------------------------------------------------------------------------- #
# Never shrunk: room from the experts, then a refusal
# --------------------------------------------------------------------------- #


class TestARequiredContextIsKept:
    def test_room_comes_from_the_experts_and_the_context_stays(self, placed, store, flags,
                                                               tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 26)

        negotiated = runtime.negotiate(configuration)

        assert negotiated.fits and negotiated.refusal is None
        assert negotiated.placement.context == MILLION
        assert negotiated.placement.gpu_layers == ctx.ALL_LAYERS  # no whole block moved
        assert negotiated.placement.cpu_expert_layers != ctx.NO_EXPERTS
        assert negotiated.placement.unified_extra == settings.SIDE_CACHE_TOKENS

    def test_the_writers_room_is_given_up_before_the_conversation_is(self, placed, store, flags,
                                                                     tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        alone = needs(configuration)
        pooled = needs(configuration, unified_extra=settings.SIDE_CACHE_TOKENS)
        assert pooled > alone
        set_free(monkeypatch, (alone + pooled) / 2 / _GB)

        negotiated = runtime.negotiate(configuration)

        assert negotiated.fits and negotiated.placement.context == MILLION
        assert negotiated.placement.unified_extra == 0
        assert any("writers' room" in note for note in negotiated.notes)

    def test_a_long_context_never_sends_whole_blocks_to_system_ram(self, placed, store, flags,
                                                                   tmp_path, monkeypatch):
        """A million tokens read by the processor is hours: refused instead."""
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 12)

        negotiated = runtime.negotiate(configuration)

        assert not negotiated.fits
        assert negotiated.placement.context == MILLION
        assert negotiated.placement.gpu_layers == ctx.ALL_LAYERS
        refusal = negotiated.refusal
        assert isinstance(refusal, runtime.ContextRefused) and refusal.kind == "card"
        assert str(refusal).startswith("1,048,576 tokens need at least ")
        assert f"on the {RTX_5090} even with every expert in system RAM" in str(refusal)
        assert "12.0 GB is free there" in str(refusal)

    def test_the_refusal_offers_the_longest_context_that_fits(self, placed, store, flags,
                                                              tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 12)

        fits_at = runtime.negotiate(configuration).refusal.fits_at

        assert 0 < fits_at < MILLION and fits_at % ctx.CONTEXT_GRANULARITY == 0
        assert runtime.negotiate(configuration, context=fits_at).fits
        assert not runtime.negotiate(configuration, context=fits_at + 256).fits

    def test_the_longest_that_fits_keeps_the_placement_of_the_required_one(
            self, placed, store, flags, tmp_path, monkeypatch):
        """Searched on the long ladder at every length -- otherwise anything
        under 131,072 tokens 'fits' with every block in system RAM."""
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 5)

        refusal = runtime.negotiate(configuration).refusal

        assert 0 < refusal.fits_at < settings.SIDE_CACHE_FROM - 256
        once = runtime.negotiate(configuration, context=refusal.fits_at)
        assert once.fits and once.placement.gpu_layers == ctx.ALL_LAYERS
        assert not runtime.negotiate(configuration, context=refusal.fits_at + 256).fits

    def test_a_short_required_context_still_finds_room_and_is_not_shrunk(
            self, placed, store, tmp_path, monkeypatch):
        from test_llm_runtime import configure

        configuration = configure(monkeypatch, tmp_path, context=65_536, size_mb=64)
        set_free(monkeypatch, 2)

        negotiated = runtime.negotiate(configuration)

        assert negotiated.fits and negotiated.refusal is None
        assert negotiated.placement.context == 65_536
        assert (negotiated.placement.gpu_layers != ctx.ALL_LAYERS
                or not negotiated.placement.on_gpu)

    def test_a_short_required_context_has_no_writers_room(self, placed, store, flags, tmp_path,
                                                         monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path, context=65_536)
        set_free(monkeypatch, 26)

        assert runtime.negotiate(configuration).placement.unified_extra == 0

    def test_no_writers_room_on_a_build_that_would_clear_it(self, placed, store, flags, tmp_path,
                                                           monkeypatch):
        """Without ``--no-cache-idle-slots`` llama.cpp clears every idle slot of a
        shared pool at each new request: the conversation would be thrown out
        whenever a writer wrote."""
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 26)
        flags.add(runtime.IDLE_SLOTS_FLAG)

        assert runtime.negotiate(configuration).placement.unified_extra == 0


class TestTheWritersRoomOnTheCommandLine:
    def test_both_flags_and_half_the_pool_per_slot(self):
        placement = ctx.Placement(context=MILLION).with_unified_extra(settings.SIDE_CACHE_TOKENS)

        assert runtime._pool_flags(placement) == [runtime.UNIFIED_FLAG, runtime.IDLE_SLOTS_FLAG]
        assert placement.slots == 2
        assert runtime._context_argument(placement) * 2 == MILLION + settings.SIDE_CACHE_TOKENS

    def test_an_odd_pool_rounds_up_so_nothing_is_lost(self):
        placement = ctx.Placement(context=MILLION + 1).with_unified_extra(
            settings.SIDE_CACHE_TOKENS)

        assert runtime._context_argument(placement) * 2 >= placement.total_context

    def test_no_pool_no_flags_and_the_context_as_it_was(self):
        placement = ctx.Placement(context=8192)

        assert runtime._pool_flags(placement) == []
        assert runtime._context_argument(placement) == 8192


# --------------------------------------------------------------------------- #
# The start: refused before anything stops, and the one-time start
# --------------------------------------------------------------------------- #


class TestTheStart:
    def test_a_refusal_stops_nothing_that_is_running(self, placed, server, store, flags,
                                                     tmp_path, monkeypatch):
        from test_llm_runtime import configure

        managed, started = server
        configure(monkeypatch, tmp_path, context=8192)  # a small model, running
        set_free(monkeypatch, 4)
        managed.client()
        running = managed._process
        assert running.running and len(started) == 1

        qwen4_config(monkeypatch, tmp_path)  # switched to a million that will not fit
        with pytest.raises(runtime.ContextRefused) as refused:
            managed.client()

        assert refused.value.kind == "card"
        assert managed._process is running and running.running
        assert len(started) == 1

    def test_the_pool_reaches_the_server(self, placed, server, store, flags, tmp_path,
                                         monkeypatch):
        managed, started = server
        qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 26)

        managed.client()

        (args, keywords), = started
        assert keywords["slots"] == 2
        assert args[5] * 2 == MILLION + settings.SIDE_CACHE_TOKENS
        assert keywords["cache_type_k"] == keywords["cache_type_v"] == "q8_0"

    def test_a_one_time_start_is_used_once(self, placed, server, store, flags, tmp_path,
                                           monkeypatch):
        managed, started = server
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 12)
        fits_at = runtime.negotiate(configuration).refusal.fits_at
        settings.start_once(configuration.model, fits_at)

        managed.client()

        (args, keywords), = started
        assert runtime.negotiate(configuration, context=fits_at).placement.context == fits_at
        assert managed.placement().context == fits_at
        assert settings.once(configuration.model) == 0
        assert runtime.negotiate(configuration).refusal is not None  # the next asks a million


# --------------------------------------------------------------------------- #
# System RAM: where the experts went
# --------------------------------------------------------------------------- #


class TestTheExpertsInSystemRam:
    def test_they_are_the_experts_share_of_the_file_that_moved(self, placed, store, tmp_path,
                                                                monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        gguf = mc_gguf.describe(configuration.model)
        every = ctx.Placement(context=MILLION).with_cpu_experts()

        assert runtime.experts_in_ram_bytes(configuration, every, gguf) == pytest.approx(
            24.80 * _GB, rel=0.01)
        assert runtime.experts_in_ram_bytes(configuration, ctx.Placement(), gguf) == 0

    def _ram(self, monkeypatch, *, free_gb, floor_gb=2.0):
        monkeypatch.setattr(mc_broker, "free_ram_bytes", lambda *a, **k: int(free_gb * _GB))
        monkeypatch.setattr(mc_broker, "ram_reserve_bytes", lambda *a, **k: int(floor_gb * _GB))

    def test_more_than_is_free_above_the_floor_is_refused(self, placed, store, flags, tmp_path,
                                                          monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 26)
        negotiated = runtime.negotiate(configuration)
        moved = runtime.experts_in_ram_bytes(configuration, negotiated.placement)
        self._ram(monkeypatch, free_gb=moved / _GB)

        refusal = runtime.ram_refusal(configuration, negotiated)

        assert refusal is not None and refusal.kind == "ram"
        assert f"1,048,576 tokens on the {RTX_5090} put {moved / _GB:.1f} GB of experts" in str(
            refusal)
        assert "above the 2.0 GB always kept free" in str(refusal)
        assert 0 < refusal.fits_at < MILLION and refusal.fits_at % 256 == 0
        trial = runtime.negotiate(configuration, context=refusal.fits_at)
        assert (runtime.experts_in_ram_bytes(configuration, trial.placement)
                <= moved - 2 * _GB)

    def test_enough_room_is_no_refusal(self, placed, store, flags, tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 26)
        negotiated = runtime.negotiate(configuration)
        moved = runtime.experts_in_ram_bytes(configuration, negotiated.placement)
        self._ram(monkeypatch, free_gb=moved / _GB + 2.5)

        assert runtime.ram_refusal(configuration, negotiated) is None

    def test_a_running_server_s_ram_counts_as_given_back(self, placed, store, flags, tmp_path,
                                                         monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 26)
        negotiated = runtime.negotiate(configuration)
        moved = runtime.experts_in_ram_bytes(configuration, negotiated.placement)
        self._ram(monkeypatch, free_gb=1.0)

        assert runtime.ram_refusal(configuration, negotiated, held=moved + 2 * _GB) is None

    def test_only_a_long_required_context_is_asked(self, placed, store, flags, tmp_path,
                                                   monkeypatch):
        self._ram(monkeypatch, free_gb=0.5)
        set_free(monkeypatch, 26)
        short = qwen4_config(monkeypatch, tmp_path, context=65_536)
        assert runtime.ram_refusal(short, runtime.negotiate(short)) is None
        automatic = qwen4_config(monkeypatch, tmp_path, mode="auto")
        assert runtime.ram_refusal(automatic, runtime.negotiate(automatic)) is None

    def test_the_start_is_refused_before_anything_stops(self, placed, server, store, flags,
                                                        tmp_path, monkeypatch):
        managed, started = server
        qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 26)
        self._ram(monkeypatch, free_gb=3.0)

        with pytest.raises(runtime.ContextRefused) as refused:
            managed.client()

        assert refused.value.kind == "ram"
        assert started == []


# --------------------------------------------------------------------------- #
# Waiting for WanGP
# --------------------------------------------------------------------------- #


class Clock:
    """``time.monotonic`` and ``time.sleep`` for a wait that takes no time."""

    def __init__(self):
        self.now = 1000.0
        self.slept = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept += 1
        self.now += seconds


@pytest.fixture
def waiting(placed, store, tmp_path, monkeypatch):
    """A runtime asked for Qwen4's million on WanGP's card, and a script of
    what each look at the card finds."""
    import mc_wangp

    configuration = qwen4_config(monkeypatch, tmp_path)
    clock = Clock()
    monkeypatch.setattr(runtime.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(runtime.time, "sleep", clock.sleep)
    monkeypatch.setattr(mc_wangp, "steps_aside", lambda configuration: True)
    monkeypatch.setattr(mc_wangp, "room_at_rest", lambda card, configuration=None: 30 * _GB)
    script: list = []
    looks: list = []

    def negotiate(configuration, **keywords):
        found = script.pop(0) if len(script) > 1 else script[0]
        looks.append((clock.now, found))
        placement = ctx.Placement(context=MILLION)
        if found == "fits":
            return runtime.Negotiation(placement, None, (), True)
        refusal = runtime.ContextRefused("WanGP is generating", kind=found, required=MILLION)
        return runtime.Negotiation(placement, None, (str(refusal),), False, refusal=refusal)

    monkeypatch.setattr(runtime, "negotiate", negotiate)
    return runtime.Runtime(), script, looks, clock


class TestWaitingForWanGP:
    def test_a_start_waits_while_wangp_holds_the_card_and_goes_on_once_it_is_back(
            self, waiting):
        managed, script, looks, clock = waiting
        script.extend(["wangp", "wangp", "fits"])
        seen = []
        original = runtime.time.sleep

        def sleep(seconds):
            seen.append(managed.waiting)
            original(seconds)

        runtime.time.sleep = sleep
        try:
            managed._wait_out_wangp()
        finally:
            runtime.time.sleep = original

        assert seen[0].startswith("Waiting for WanGP to give back ")
        assert managed.waiting == ""
        settled = [at for at, found in looks if found == "fits"]
        assert settled[-1] - settled[0] >= runtime.WANGP_SETTLE_SECONDS

    def test_a_room_that_comes_back_for_a_moment_is_not_enough(self, waiting):
        """Between two of WanGP's queued tasks the card is free for a moment."""
        managed, script, looks, clock = waiting
        script.extend(["wangp", "fits", "wangp", "fits"])

        managed._wait_out_wangp()

        last_wait = max(at for at, found in looks if found == "wangp")
        assert clock.now - last_wait >= runtime.WANGP_SETTLE_SECONDS

    def test_nothing_waits_when_the_room_was_there_from_the_start(self, waiting):
        managed, script, looks, clock = waiting
        script.append("fits")

        managed._wait_out_wangp()

        assert len(looks) == 1 and clock.slept == 0

    def test_a_refusal_waiting_cannot_cure_is_not_waited_for(self, waiting):
        managed, script, looks, clock = waiting
        script.append("card")

        managed._wait_out_wangp()

        assert len(looks) == 1 and clock.slept == 0

    def test_cancel_ends_the_wait(self, waiting):
        managed, script, looks, clock = waiting
        script.append("wangp")
        cancel = threading.Event()
        cancel.set()

        managed._wait_out_wangp(cancel)

        assert looks == [] and managed.waiting == ""

    def test_the_wait_gives_up_in_the_end(self, waiting):
        managed, script, looks, clock = waiting
        script.append("wangp")

        managed._wait_out_wangp()

        assert clock.now - looks[0][0] >= runtime.WANGP_WAIT_SECONDS - runtime.WANGP_POLL_SECONDS
        assert managed.waiting == ""

    def test_an_automatic_context_never_waits(self, waiting, tmp_path, monkeypatch):
        managed, script, looks, clock = waiting
        script.append("wangp")
        qwen4_config(monkeypatch, tmp_path, mode="auto")

        managed._wait_out_wangp()

        assert looks == []

    def test_each_poll_of_the_wait_is_a_sentence_for_the_status_line(self, waiting):
        """What a conversation's request shows while it waits (mc_llm_sessions)."""
        managed, script, looks, clock = waiting
        script.extend(["wangp", "wangp", "fits"])

        said = list(managed.wangp_waits())

        polls = clock.slept
        assert len(said) == polls and polls >= 2
        assert all(line.startswith("Waiting for WanGP to give back ") for line in said)
        assert managed.waiting == ""

    def test_no_wait_says_nothing(self, waiting):
        managed, script, looks, clock = waiting
        script.append("fits")

        assert list(managed.wangp_waits()) == []

    def test_a_caller_that_stops_listening_leaves_nothing_said(self, waiting):
        managed, script, looks, clock = waiting
        script.append("wangp")

        waits = managed.wangp_waits()
        assert next(waits).startswith("Waiting for WanGP")
        assert managed.waiting
        waits.close()

        assert managed.waiting == ""

    def test_nothing_waits_without_wangp_on_the_card(self, waiting, monkeypatch):
        import mc_wangp

        managed, script, looks, clock = waiting
        script.append("wangp")
        monkeypatch.setattr(mc_wangp, "room_at_rest", lambda card, configuration=None: -1)

        managed._wait_out_wangp()

        assert looks == []


class TestAMessageWaitingForWanGPSaysSo:
    """The wait, as LLM Studio and the panel see it (mc_llm_sessions._Gpu.acquire).

    The runtime's wait used to run inside the start, under "Starting
    llama-server…": a message that waited the length of a WanGP generation said
    nothing of why, and held the card's lock every other request takes.
    """

    @staticmethod
    def _acquire(gpu):
        """Every status a request's acquisition says, the card it held as each
        was said, and whether it was let through."""
        said, held = [], []
        steps = gpu.acquire()
        while True:
            try:
                event = next(steps)
            except StopIteration as done:
                return said, held, done.value
            said.append(event.text)
            held.append(mc_broker.active())

    @staticmethod
    def _serving(monkeypatch, managed, asked=None):
        import mc_llm_sessions as sessions

        def runtime_for(role=""):
            if asked is not None:
                asked.append(role)
            return types.SimpleNamespace(runtime=managed)

        monkeypatch.setattr(sessions, "_runtime_for", runtime_for)
        return sessions

    def test_a_message_says_what_it_waits_for_and_holds_no_card_meanwhile(
            self, waiting, monkeypatch):
        managed, script, looks, clock = waiting
        script.extend(["wangp", "wangp", "fits"])
        sessions = self._serving(monkeypatch, managed)
        gpu = sessions._Gpu("a conversation reply", sessions.Cancellation())
        try:
            said, held, acquired = self._acquire(gpu)

            assert acquired is True and mc_broker.active() is not None
            assert len(said) == 1, "the sentence is said once, not once a poll"
            assert said[0].startswith("Waiting for WanGP to give back ")
            assert said[0].endswith("…")
            assert held == [None], "the wait held the lock every other request takes"
            settled = [at for at, found in looks if found == "fits"]
            assert settled[-1] - settled[0] >= runtime.WANGP_SETTLE_SECONDS
        finally:
            gpu.release()

    def test_a_message_stopped_while_it_waits_takes_nothing(self, waiting, monkeypatch):
        managed, script, looks, clock = waiting
        script.append("wangp")
        sessions = self._serving(monkeypatch, managed)
        cancel = sessions.Cancellation()
        gpu = sessions._Gpu("a conversation reply", cancel)
        steps = gpu.acquire()

        assert next(steps).text.startswith("Waiting for WanGP")
        cancel.cancel()
        with pytest.raises(StopIteration) as done:
            next(steps)

        assert done.value.value is False
        assert mc_broker.active() is None and managed.waiting == ""
        assert len(looks) == 1, "the Stop did not reach the wait, which went on looking"

    def test_each_request_asks_the_server_its_own_role_resolves_to(self, waiting,
                                                                   monkeypatch):
        import mc_llm_roles

        managed, script, looks, clock = waiting
        script.append("fits")
        asked = []
        sessions = self._serving(monkeypatch, managed, asked)
        gpu = sessions._Gpu("a Krea prompt", sessions.Cancellation(), mc_llm_roles.CREATIVE)
        try:
            said, held, acquired = self._acquire(gpu)
        finally:
            gpu.release()

        assert acquired is True and said == []
        assert asked and asked[0] == mc_llm_roles.CREATIVE

    def test_a_server_that_cannot_be_asked_does_not_stop_a_request(self, monkeypatch):
        import mc_llm_sessions as sessions

        def runtime_for(role=""):
            raise RuntimeError("no runtime")

        monkeypatch.setattr(sessions, "_runtime_for", runtime_for)
        gpu = sessions._Gpu("a conversation reply", sessions.Cancellation())
        try:
            said, held, acquired = self._acquire(gpu)

            assert acquired is True and said == [] and mc_broker.active() is not None
        finally:
            gpu.release()
