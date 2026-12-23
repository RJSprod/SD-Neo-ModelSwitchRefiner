"""A million tokens on the 5090: the start that did not fit, and what is done about it.

The user's llama-server.log (2026-12-06): Qwen4 35B-A3B at 1,048,576 tokens on
an RTX 5090 with 30.3 GB free, and llama.cpp b13007's own fit saying, a second
in, "projected to use 32650 MiB of device memory vs. 30991 MiB of free device
memory". With ``--n-gpu-layers`` given it went on regardless, and on Windows the
driver put what did not fit in shared system memory: the server came up, the
card read nothing free, the start was filed at the whole card, and the WanGP
watch -- reading a full card as WanGP grown into its room -- stopped the server
in the middle of the first reply.

What this file holds:

- llama.cpp's report read as it is written. A draft (MTP) context reserves a
  compute buffer of its own under the conversation's name, and was read as
  replacing it; the recurrent state, the rotation and the draft's hidden
  states are on the card too, and were not read at all.
- The guard that stops such a start before the weights load, short by what
  llama.cpp itself measured, so the next attempt leaves that much more room.
- The draft given up, on a long required context, before the writers' room,
  and the start that follows leaving MTP's flags off and staying warm.
- What a start is filed at when the card filled, and the warnings it gets.

The report below is that start's, its numbers as written and its paths left
out. The price of the same placement is held against these buffers in
``tests/test_llm_qwen4_memory.py``.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest

import mc_llm_accel as accel
import mc_llm_context as ctx
import mc_llm_model_settings as settings
import mc_llm_runtime as runtime
from test_llm_qwen4_memory import MILLION
from test_llm_required_context import flags, needs, qwen4_config, store  # noqa: F401
from test_llm_runtime import FakeProcess, configure, placed, server, set_free  # noqa: F401

_GB = 1024**3
_MB = 1024**2

PROJECTION = ("0.01.347.411 I common_params_fit_impl: projected to use 32650 MiB of device "
              "memory vs. 30991 MiB of free device memory\n")

MILLION_START = """\
0.00.272.827 I srv    load_model: [mtmd] estimated worst-case memory usage of mmproj is 1134.00 MiB (took 29.25 ms)
0.00.272.857 I cmn  common_fit_a: fitting params to device memory ...
0.00.740.501 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |
0.00.740.508 I common_memory_breakdown_print: |   - CUDA0 (RTX 5090)   | 32606 = 30991 + (27020 =  7526 +   14169 +    5324) +      -25405 |
0.00.815.235 I operator(): getting device memory data for the extra model at a context size of 1081344:
0.01.275.273 I common_memory_breakdown_print: |   - CUDA0 (RTX 5090)   | 32606 = 30991 + (13156 =  7526 +    2640 +    2989) +      -11540 |
""" + PROJECTION + """\
0.01.347.419 I common_params_fit_impl: cannot meet free memory target of 2133 MiB, need to reduce device memory by 3792 MiB
0.01.347.420 I common_params_fit_impl: context size set by user to 1081344 -> no change
0.01.347.482 W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 42, abort
0.01.410.954 I llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 5090) (0000:01:00.0) - 30991 MiB free
0.01.673.583 I load_tensors: loading model tensors, this can take a while... (load_mode = none)
0.04.818.942 I load_tensors: offloading output layer to GPU
0.04.818.952 I load_tensors: offloading 40 repeating layers to GPU
0.04.818.952 I load_tensors: offloaded 42/42 layers to GPU
0.04.818.959 I load_tensors:        CUDA0 model buffer size =  7526.67 MiB
0.04.818.964 I load_tensors:    CUDA_Host model buffer size = 19011.85 MiB
0.04.818.965 I load_tensors:   CPU_Mapped model buffer size = 14648.77 MiB
0.13.737.550 I llama_context: constructing llama_context
0.13.737.563 I llama_context: n_seq_max             = 2
0.13.737.563 I llama_context: n_ctx                 = 1081344
0.13.737.563 I llama_context: n_ctx_seq             = 1081344
0.13.737.566 I llama_context: kv_unified            = true
0.13.737.573 W llama_context: n_ctx_seq (1081344) > n_ctx_train (1048576) -- possible training context overflow
0.13.738.663 I llama_context:  CUDA_Host  output buffer size =     1.89 MiB
0.14.126.067 I llama_kv_cache:      CUDA0 KV buffer size = 11220.00 MiB
0.14.126.882 I init_rotation:      CUDA0 rotation buffer size =     2.66 MiB
0.14.130.112 I llama_memory_recurrent:      CUDA0 RS buffer size =   139.62 MiB
0.14.130.151 I operator(): creating indexer KV cache, size = 1081344 cells
0.14.182.088 I llama_kv_cache:      CUDA0 KV buffer size =  2805.00 MiB
0.14.183.392 I init_rotation:      CUDA0 rotation buffer size =     2.50 MiB
0.14.309.372 I sched_reserve:      CUDA0 compute buffer size =  5324.24 MiB
0.14.309.387 I sched_reserve:  CUDA_Host compute buffer size =   579.07 MiB
0.14.647.439 I common_speculative_init_result: creating MTP draft context against the target model
0.14.647.478 I llama_context: constructing llama_context
0.14.647.489 I llama_context: n_seq_max             = 2
0.14.647.490 I llama_context: n_ctx                 = 1081344
0.14.647.501 W llama_context: n_ctx_seq (1081344) > n_ctx_train (1048576) -- possible training context overflow
0.14.648.378 I llama_context:  CUDA_Host  output buffer size =     1.89 MiB
0.14.689.833 I llama_kv_cache:      CUDA0 KV buffer size =  2112.00 MiB
0.14.689.877 I llama_memory_recurrent: size =    0.00 MiB (     2 cells,  40 layers,  2 seqs  0 rs_seq), R (f32):    0.00 MiB, S (f32):    0.00 MiB, P (f32):    0.00 MiB
0.14.715.524 I llama_kv_cache:      CUDA0 KV buffer size =   528.00 MiB
0.15.172.153 I sched_reserve:      CUDA0 compute buffer size =  2989.50 MiB
0.15.172.163 I sched_reserve:  CUDA_Host compute buffer size =   579.03 MiB
0.15.174.738 I load_hparams: model size:         860.98 MiB
0.16.227.641 I mtmd_context:      CUDA0 compute buffer size =   248.10 MiB
0.16.227.645 I mtmd_context:        CPU compute buffer size =    24.93 MiB
0.16.227.672 I srv    load_model: initializing, n_slots = 2, n_ctx_slot = 1048576, kv_unified = 'true'
0.16.235.986 I h_nextn_dev_alloc:      CUDA0 h_nextn buffer size =    64.06 MiB
0.16.587.144 I sched_reserve:      CUDA0 compute buffer size =  2989.50 MiB
0.16.587.155 I sched_reserve:  CUDA_Host compute buffer size =   579.03 MiB
0.16.817.672 I srv  server_run_i: model loaded
"""

FOOTPRINT_MIB = 32714.25
"""Every buffer the report puts on the card: 7,526.67 of weights, 16,665 of
caches (the conversation's, its indexer's, the draft's and its indexer's),
5,324.24 + 2,989.50 of compute, and 139.62 + 5.16 + 64.06 of state."""

H_NEXTN = int(64.06 * _MB)

FITTING_START = """\
0.00.272.827 I srv    load_model: [mtmd] estimated worst-case memory usage of mmproj is 1134.00 MiB (took 29.25 ms)
0.01.347.411 I common_params_fit_impl: projected to use 24650 MiB of device memory vs. 30991 MiB of free device memory
0.01.347.419 I common_params_fit_impl: will leave 6341 >= 2133 MiB of free device memory, no changes needed
"""

SHORT_START = ("0.01.347.411 I common_params_fit_impl: projected to use 24000 MiB of device "
               "memory vs. 20480 MiB of free device memory\n")
"""A small model's start on a 20 GB card, projected 3.4 GB past it."""

ROOMY_START = ("0.01.347.411 I common_params_fit_impl: projected to use 1200 MiB of device "
               "memory vs. 20480 MiB of free device memory\n")

MTP_FLAGS = (accel.SPEC_TYPE_FLAG, accel.SPEC_TYPE_MTP)


def short_by(text: str, *, kept: int = 0, extra: int = 0, projector: int = 0) -> int:
    """What :class:`runtime._ProjectionGuard` should find ``text`` short by."""
    guard = runtime._ProjectionGuard(None, None, 0, kept, extra, projector)
    return guard.verdict(text)[1]


# --------------------------------------------------------------------------- #
# llama.cpp's report, read as it is written
# --------------------------------------------------------------------------- #


class TestTheReportOfAMillionTokenStart:
    def test_each_context_keeps_its_own_compute_buffer(self):
        """The draft's reserve has the conversation's name and was read as
        replacing it: 2,989.50 MiB of compute where there were 8,313.74. Its
        second reserve, made again within its own context, is the same buffer."""
        scratch = dict(runtime.read_offload(MILLION_START).scratch)

        assert scratch["CUDA0 compute"] == pytest.approx(5324.24 + 2989.50)
        assert scratch["CUDA_Host compute"] == pytest.approx(579.07 + 579.03)
        assert scratch["CUDA_Host output"] == pytest.approx(1.89 * 2)

    def test_the_buffers_beside_the_cache_are_read(self):
        scratch = dict(runtime.read_offload(MILLION_START).scratch)

        assert scratch["CUDA0 RS"] == pytest.approx(139.62)
        assert scratch["CUDA0 rotation"] == pytest.approx(2.66 + 2.50)
        assert scratch["CUDA0 h_nextn"] == pytest.approx(64.06)

    def test_the_projectors_own_buffers_are_not_the_models(self):
        """Priced apart (:func:`runtime.projector_bytes`), by the worst case
        llama.cpp says for it at the start."""
        offload = runtime.read_offload(MILLION_START)

        assert "CPU compute" not in dict(offload.scratch)
        assert offload.projector_worst == pytest.approx(1134.0)

    def test_its_footprint_on_the_card_is_every_buffer_it_put_there(self):
        offload = runtime.read_offload(MILLION_START)

        assert offload.device_footprint_bytes == pytest.approx(FOOTPRINT_MIB * _MB, abs=_MB)
        assert offload.device_footprint_bytes < offload.footprint_bytes

    def test_what_the_card_had_free_is_llama_cpps_own_reading(self):
        offload = runtime.read_offload(MILLION_START)

        assert offload.projected == (32650, 30991)
        assert offload.free_at_start_bytes == 30991 * _MB

    def test_the_free_memory_it_projected_against_is_the_one_believed(self):
        """Read as it fitted the start, a moment before the device line."""
        offload = runtime.read_offload(MILLION_START.replace("- 30991 MiB free",
                                                             "- 31010 MiB free"))

        assert offload.free_at_start_bytes == 30991 * _MB

    def test_a_build_that_projects_nothing_is_read_from_its_device_line(self):
        offload = runtime.read_offload(MILLION_START.replace(PROJECTION, ""))

        assert offload.projected == ()
        assert offload.free_at_start_bytes == 30991 * _MB

    def test_what_did_not_fit_is_the_overflow(self):
        offload = runtime.read_offload(MILLION_START)

        assert offload.overflow_bytes == pytest.approx((FOOTPRINT_MIB + 1134 - 30991) * _MB,
                                                       abs=_MB)

    def test_a_start_that_fit_did_not_overflow(self):
        from test_llm_runtime import FULL_LOAD

        offload = runtime.read_offload(
            FULL_LOAD + "llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce "
                        "RTX 3090) (0000:01:00.0) - 22700 MiB free\n")

        assert offload.free_at_start_bytes == 22700 * _MB
        assert offload.device_footprint_bytes == (17000 + 896) * _MB
        assert offload.overflow_bytes == 0

    def test_a_report_that_does_not_itemise_the_cache_says_no_footprint(self):
        """Half a report is not a footprint, and an overflow claimed from it
        would be a warning about a card that may have been fine."""
        from test_llm_runtime import SPILLED_LOAD

        offload = runtime.read_offload(
            SPILLED_LOAD + "llama_prepare_model_devices: using device CUDA0 (x) - 9000 MiB free\n")

        assert offload.device_footprint_bytes == 0
        assert offload.overflow_bytes == 0


# --------------------------------------------------------------------------- #
# The guard: stopped before the weights load, short by what was measured
# --------------------------------------------------------------------------- #


class Child:
    """A llama-server process: running until it is ended."""

    def __init__(self):
        self.ended = threading.Event()

    def poll(self):
        return 0 if self.ended.is_set() else None

    def terminate(self):
        self.ended.set()


class Wrapper:
    """``prompt_master``'s process wrapper, as far as the guard touches it."""

    def __init__(self, child=None):
        self.process = child
        self.stopped = False

    def stop(self):
        self.stopped = True


class TestTheGuard:
    def test_the_5090s_start_is_short_by_what_llama_cpp_measured(self):
        """The projection, the projector's worst case and the draft's hidden
        states -- the two things the fit leaves out -- and a little room for
        what the card allocates as it runs, against the free memory llama.cpp
        read."""
        guard = runtime._ProjectionGuard(None, None, 0, 0, H_NEXTN, int(2 * _GB))

        sentence, deficit = guard.verdict(MILLION_START)

        needed = (32650 + 1134) * _MB + H_NEXTN + runtime.GUARD_HEADROOM
        assert deficit == needed - 30991 * _MB
        assert sentence == ("llama.cpp projected 31.9 GB on the card, 1.2 GB more beside it, "
                            "against 30.3 GB free: 3.0 GB short, so the start was stopped "
                            "before the weights loaded")

    def test_a_projection_that_fits_is_let_go(self):
        assert runtime._ProjectionGuard(None, None, 0, 0, H_NEXTN, 0).verdict(
            FITTING_START) == ("", 0)

    def test_nothing_is_decided_before_llama_cpp_has_projected(self):
        guard = runtime._ProjectionGuard(None, None, 0, 0, 0, 0)

        assert guard.verdict("") is None
        assert guard.verdict(MILLION_START.split("0.00.740.501")[0]) is None

    def test_room_kept_for_others_is_not_the_starts_to_take(self):
        """WanGP's room and an image plan's: free on the card, and not this
        start's. A projection that fits the card but not what it may spend is
        stopped as short as one that fits neither."""
        kept = 8 * _GB
        guard = runtime._ProjectionGuard(None, None, 0, kept, H_NEXTN, 0)

        sentence, deficit = guard.verdict(FITTING_START)

        assert short_by(FITTING_START, extra=H_NEXTN) == 0
        assert deficit == (24650 + 1134) * _MB + H_NEXTN + runtime.GUARD_HEADROOM \
            - (30991 * _MB - kept)
        assert ", less 8.0 GB kept on it for others: " in sentence

    def test_without_llama_cpps_word_for_the_projector_the_estimate_stands_in(self):
        without = MILLION_START.replace(MILLION_START.splitlines()[0] + "\n", "")

        assert short_by(without, projector=2 * _GB) - short_by(MILLION_START, projector=2 * _GB) \
            == 2 * _GB - 1134 * _MB

    def test_the_watch_ends_the_server_when_the_projection_arrives(self, tmp_path, monkeypatch):
        """Written a second into the start, while the guard is watching: the
        child is ended there, and the start fails as it would have."""
        monkeypatch.setattr(runtime, "PROJECTION_POLL_SECONDS", 0.01)
        log = tmp_path / "llama-server.log"
        log.write_text("an earlier run's lines\n", encoding="utf-8")
        offset = log.stat().st_size
        child = Child()
        guard = runtime._ProjectionGuard(Wrapper(child), log, offset, 0, H_NEXTN, 0)
        guard.start()
        try:
            with log.open("a", encoding="utf-8") as handle:
                handle.write(MILLION_START)
            assert child.ended.wait(5)
        finally:
            guard.stop()

        assert guard.tripped.startswith("llama.cpp projected 31.9 GB on the card")
        assert guard.deficit == short_by(MILLION_START, extra=H_NEXTN)

    def test_only_this_starts_projection_is_read(self, tmp_path, monkeypatch):
        """The log is appended to across runs: a start that overflowed an hour
        ago must not stop the one that fits."""
        monkeypatch.setattr(runtime, "PROJECTION_POLL_SECONDS", 0.01)
        log = tmp_path / "llama-server.log"
        log.write_text(MILLION_START, encoding="utf-8")
        offset = log.stat().st_size
        with log.open("a", encoding="utf-8") as handle:
            handle.write(FITTING_START)
        child = Child()
        guard = runtime._ProjectionGuard(Wrapper(child), log, offset, 0, H_NEXTN, 0)
        guard.start()
        guard._thread.join(5)

        assert not guard._thread.is_alive()
        assert not guard.tripped and not child.ended.is_set()

    def test_a_build_that_never_projects_is_left_alone(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runtime, "PROJECTION_POLL_SECONDS", 0.01)
        monkeypatch.setattr(runtime, "PROJECTION_WAIT_SECONDS", 0.1)
        log = tmp_path / "llama-server.log"
        log.write_text("llama_model_loader: loaded meta data\n", encoding="utf-8")
        child = Child()
        guard = runtime._ProjectionGuard(Wrapper(child), log, 0, 0, 0, 0)
        guard.start()
        guard._thread.join(5)

        assert not guard._thread.is_alive()
        assert not guard.tripped and not child.ended.is_set()

    def test_a_wrapper_with_no_child_to_end_is_stopped(self):
        wrapper = Wrapper(None)

        runtime._end_process(wrapper)

        assert wrapper.stopped

    def test_a_child_that_has_already_ended_is_left_to_the_wrapper(self):
        child = Child()
        child.ended.set()
        wrapper = Wrapper(child)

        runtime._end_process(wrapper)

        assert wrapper.stopped

    def test_nothing_is_guarded_off_the_card_or_on_a_card_that_cannot_be_read(
            self, placed, tmp_path, monkeypatch):
        configuration = configure(monkeypatch, tmp_path)
        on_card = ctx.Placement(context=8192)

        def guard(placement, kept=0):
            found = runtime._guard_the_projection(configuration, placement, None, Wrapper(),
                                                  tmp_path / "none.log", 0, kept, None)
            if found is not None:
                found.stop()
            return found

        assert guard(on_card) is not None
        assert guard(on_card, kept=None) is None
        assert guard(ctx.Placement(context=8192, on_gpu=False)) is None
        assert guard(ctx.Placement(context=8192, gpu_layers=ctx.NO_LAYERS)) is None


class TestWhatIsKeptForOthers:
    def test_it_is_the_cards_free_memory_less_what_the_start_may_spend(
            self, placed, tmp_path, monkeypatch):
        configuration = configure(monkeypatch, tmp_path)
        set_free(monkeypatch, 20)
        monkeypatch.setattr(runtime, "_spendable", lambda *_a, **_k: 14 * _GB)

        assert runtime._kept_for_others(configuration, 20 * _GB) == 6 * _GB

    def test_a_card_that_reads_nothing_free_has_nothing_to_guard(self, placed, tmp_path,
                                                                 monkeypatch):
        configuration = configure(monkeypatch, tmp_path)

        assert runtime._kept_for_others(configuration, 0) is None

    def test_it_is_read_before_the_server_exists(self, placed, server, tmp_path, monkeypatch):
        """llama.cpp's projection is compared with a free figure that has
        already lost the server's own CUDA context. Read after the start, that
        context would be kept from the start a second time."""
        managed, started = server
        configure(monkeypatch, tmp_path)
        set_free(monkeypatch, 20)
        read = []
        real = runtime._kept_for_others

        def kept_for_others(configuration, free_before):
            read.append(len(started))
            return real(configuration, free_before)

        monkeypatch.setattr(runtime, "_kept_for_others", kept_for_others)

        managed.client()

        assert read == [0] and len(started) == 1


class Reporting(FakeProcess):
    """A llama-server that writes ``report`` into its log as it starts.

    It ends when the guard ends it, and its ``wait_ready`` then fails as the
    real one does. ``ready_anyway`` answers ready whatever happened: a server
    that came up as the guard read its projection."""

    def __init__(self, started, report, *, ready_anyway=False):
        super().__init__(started)
        self.report = report
        self.process = Child()
        self.ready_anyway = ready_anyway

    def start(self, *args, **kwargs):
        super().start(*args, **kwargs)
        with open(args[6], "a", encoding="utf-8") as handle:
            handle.write(self.report)

    def wait_ready(self, timeout=0):
        if self.process.ended.wait(0.5) and not self.ready_anyway:
            raise RuntimeError("llama-server exited before becoming ready")


@pytest.fixture
def guarded(placed, server, tmp_path, monkeypatch):
    """A small model on a card with 20 GB free, whose starts write ``reports``
    in turn, and every negotiation's extra reserve."""
    managed, started = server
    configure(monkeypatch, tmp_path, gpu_layers="all")
    set_free(monkeypatch, 20)
    monkeypatch.setattr(runtime, "PROJECTION_POLL_SECONDS", 0.01)
    reserves: list[int] = []
    real = runtime.negotiate

    def negotiate(*args, **kwargs):
        reserves.append(int(kwargs.get("extra_reserve", 0)))
        return real(*args, **kwargs)

    monkeypatch.setattr(runtime, "negotiate", negotiate)
    processes: list[Reporting] = []

    def reports(*texts, ready_anyway=False):
        made = iter([Reporting(started, text, ready_anyway=ready_anyway) for text in texts])

        def new_process():
            process = next(made)
            processes.append(process)
            return process

        monkeypatch.setattr(managed, "_new_process", new_process)

    return managed, started, reports, reserves, processes


class TestAStartLlamaCppProjectedShort:
    def test_it_is_stopped_and_tried_again_with_the_room_it_was_short(self, guarded, caplog):
        managed, started, reports, reserves, processes = guarded
        reports(SHORT_START, ROOMY_START)
        deficit = short_by(SHORT_START)
        assert deficit > runtime.RETRY_HEADROOM

        with caplog.at_level(logging.WARNING, logger="model_chain"):
            managed.client()

        assert len(started) == 2
        assert processes[0].process.ended.is_set()
        assert not processes[1].process.ended.is_set()
        assert managed._process is processes[1]
        assert reserves[-1] - reserves[0] == deficit
        assert any("so the start was stopped before the weights loaded. Trying again with "
                   f"{deficit / _GB:.1f} GB more headroom" in record.getMessage()
                   for record in caplog.records)

    def test_a_projection_that_fits_starts_once(self, guarded):
        managed, started, reports, reserves, processes = guarded
        reports(ROOMY_START)

        managed.client()

        assert len(started) == 1 and not processes[0].process.ended.is_set()
        assert managed._process is processes[0]

    def test_a_server_that_answered_ready_as_it_was_stopped_is_still_short(self, guarded):
        managed, started, reports, reserves, processes = guarded
        reports(SHORT_START, ROOMY_START, ready_anyway=True)

        managed.client()

        assert len(started) == 2
        assert processes[0].process.ended.is_set()
        assert managed._process is processes[1]

    def test_every_attempt_short_ends_in_the_guards_own_words(self, guarded):
        managed, started, reports, reserves, processes = guarded
        reports(*[SHORT_START] * runtime.START_ATTEMPTS)

        with pytest.raises(RuntimeError, match="so the start was stopped before the weights "
                                               "loaded"):
            managed.client()

        assert len(started) == runtime.START_ATTEMPTS


# --------------------------------------------------------------------------- #
# The draft goes before the writers' room
# --------------------------------------------------------------------------- #


class TestTheDraftIsGivenUpFirst:
    def _thresholds(self, configuration):
        side = settings.SIDE_CACHE_TOKENS
        full = needs(configuration, unified_extra=side, draft=True)
        without = needs(configuration, unified_extra=side)
        neither = needs(configuration)
        assert full > without > neither
        return full, without, neither

    def test_a_draft_that_does_not_fit_is_left_off_and_the_writers_room_kept(
            self, placed, store, flags, tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        full, without, _neither = self._thresholds(configuration)
        set_free(monkeypatch, (full + without) / 2 / _GB)

        negotiated = runtime.negotiate(configuration, draft=True)

        assert negotiated.fits and negotiated.placement.context == MILLION
        assert not negotiated.placement.draft and negotiated.draft_given_up
        assert negotiated.placement.unified_extra == settings.SIDE_CACHE_TOKENS
        assert any(note.startswith("MTP was left off for this start: its draft context (")
                   for note in negotiated.notes)
        assert not any("writers' room" in note for note in negotiated.notes)

    def test_both_go_when_only_the_conversation_fits_and_the_draft_first(
            self, placed, store, flags, tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        _full, without, neither = self._thresholds(configuration)
        set_free(monkeypatch, (without + neither) / 2 / _GB)

        negotiated = runtime.negotiate(configuration, draft=True)

        assert negotiated.fits and negotiated.placement.context == MILLION
        assert not negotiated.placement.draft and negotiated.placement.unified_extra == 0
        assert negotiated.draft_given_up
        said = [note for note in negotiated.notes
                if note.startswith("MTP was left off") or "writers' room" in note]
        assert len(said) == 2 and said[0].startswith("MTP was left off")

    def test_a_draft_that_fits_is_kept(self, placed, store, flags, tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        full, _without, _neither = self._thresholds(configuration)
        set_free(monkeypatch, full / _GB + 1)

        negotiated = runtime.negotiate(configuration, draft=True)

        assert negotiated.fits and negotiated.placement.draft
        assert not negotiated.draft_given_up
        assert not any(note.startswith("MTP was left off") for note in negotiated.notes)

    def test_a_start_without_mtp_gives_nothing_up_for_it(self, placed, store, flags, tmp_path,
                                                         monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        full, without, _neither = self._thresholds(configuration)
        set_free(monkeypatch, (full + without) / 2 / _GB)

        negotiated = runtime.negotiate(configuration, draft=False)

        assert negotiated.fits and not negotiated.placement.draft
        assert not negotiated.draft_given_up
        assert negotiated.placement.unified_extra == settings.SIDE_CACHE_TOKENS
        assert not any(note.startswith("MTP was left off") for note in negotiated.notes)

    def test_a_short_context_keeps_its_draft(self, placed, store, flags, tmp_path, monkeypatch):
        """Under 131,072 tokens the draft is small and blocks can move: only
        the long ladder, which moves nothing but experts, gives it up."""
        configuration = qwen4_config(monkeypatch, tmp_path, context=65_536)
        set_free(monkeypatch, 6)

        negotiated = runtime.negotiate(configuration, draft=True)

        assert negotiated.fits and negotiated.placement.draft
        assert not any(note.startswith("MTP was left off") for note in negotiated.notes)

    def test_the_longest_that_fits_is_offered_without_the_draft(
            self, placed, store, flags, tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 12)

        refusal = runtime.negotiate(configuration, draft=True).refusal

        assert refusal.fits_at == runtime.negotiate(configuration, draft=False).refusal.fits_at
        once = runtime.negotiate(configuration, context=refusal.fits_at, draft=True)
        assert once.fits and not once.placement.draft


def negotiation(placement, given_up=False):
    return runtime.Negotiation(placement, None, (), True, draft_given_up=given_up)


class TestThePlanFollowsThePlacement:
    def test_a_placement_that_gave_its_draft_up_starts_without_mtp(self):
        plan = accel.Plan(accelerator=accel.ACCEL_MTP, flags=MTP_FLAGS)

        launched = runtime._plan_for(plan, negotiation(ctx.Placement(context=MILLION), True))

        assert launched.accelerator == accel.ACCEL_NONE and launched.flags == ()
        drafted = negotiation(ctx.Placement(context=MILLION).with_draft())
        assert runtime._plan_for(plan, drafted) is plan

    def test_a_model_with_no_draft_blocks_keeps_the_mtp_it_was_given(self):
        """No draft in the placement because the model has none is not a draft
        given up: the plan is started as chosen, and a build that refuses the
        flags is answered by the accelerator's own retry, as before."""
        plan = accel.Plan(accelerator=accel.ACCEL_MTP, flags=MTP_FLAGS)

        assert runtime._plan_for(plan, negotiation(ctx.Placement(context=MILLION))) is plan

    def test_a_plan_without_mtp_is_left_as_it_is(self):
        plan = accel.Plan(accelerator=accel.ACCEL_NONE)

        assert runtime._plan_for(plan, negotiation(ctx.Placement(), True)) is plan

    def test_only_a_plan_that_carries_mtps_flags_builds_a_draft(self):
        assert runtime._decodes_with_a_draft(accel.Plan(accelerator=accel.ACCEL_MTP,
                                                    flags=MTP_FLAGS))
        assert not runtime._decodes_with_a_draft(accel.Plan(accelerator=accel.ACCEL_MTP))
        assert not runtime._decodes_with_a_draft(accel.Plan(accelerator=accel.ACCEL_NONE))


@pytest.fixture
def mtp(monkeypatch):
    """Qwen4 from the catalogue: MTP chosen, and a build that takes its flags.

    Answers how many starts asked for the plan: a warm server is found before
    it is asked, so a request that asks again went the cold way -- emptying the
    image allocator's cache and making room on the card for a start it then
    did not make."""
    chosen = accel.Plan(accelerator=accel.ACCEL_MTP)
    asked = []

    def accelerator_plan(*_a, **_k):
        asked.append(1)
        return accel.Plan(accelerator=accel.ACCEL_MTP, flags=MTP_FLAGS)

    monkeypatch.setattr(runtime, "accelerator_choice", lambda *_a, **_k: chosen)
    monkeypatch.setattr(runtime, "accelerator_plan", accelerator_plan)
    return asked


class TestAStartThatGaveTheDraftUp:
    def _free_between_with_and_without(self, configuration):
        side = settings.SIDE_CACHE_TOKENS
        return (needs(configuration, unified_extra=side, draft=True)
                + needs(configuration, unified_extra=side)) / 2

    def test_it_starts_without_mtps_flags(self, placed, server, store, flags, mtp, tmp_path,
                                          monkeypatch):
        managed, started = server
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, self._free_between_with_and_without(configuration) / _GB)

        managed.client()

        assert len(started) == 1 and not managed._placement.draft
        assert accel.SPEC_TYPE_FLAG not in runtime._pending_flags

    def test_with_room_for_the_draft_it_starts_with_them(self, placed, server, store, flags, mtp,
                                                         tmp_path, monkeypatch):
        managed, started = server
        configuration = qwen4_config(monkeypatch, tmp_path)
        side = settings.SIDE_CACHE_TOKENS
        set_free(monkeypatch, needs(configuration, unified_extra=side, draft=True) / _GB + 1)

        managed.client()

        assert managed._placement.draft
        assert runtime._pending_flags[-2:] == list(MTP_FLAGS)

    def test_the_next_request_finds_it_warm(self, placed, server, store, flags, mtp, tmp_path,
                                            monkeypatch):
        """Leaving the draft off was a placement decision, like an expert
        split: the next request must not restart a server over it."""
        managed, started = server
        configuration = qwen4_config(monkeypatch, tmp_path)
        free = self._free_between_with_and_without(configuration)
        set_free(monkeypatch, free / _GB)
        managed.client()
        assert len(started) == 1 and not managed._placement.draft and len(mtp) == 1

        # The card as it is with the server on it.
        set_free(monkeypatch, (free - managed.resident_bytes()) / _GB)
        managed.client()

        assert len(started) == 1
        assert len(mtp) == 1


# --------------------------------------------------------------------------- #
# What a start is filed at, and what is said about it
# --------------------------------------------------------------------------- #


ORDINARY_START = """\
llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 5090) (0000:01:00.0) - 23500 MiB free
load_tensors:        CUDA0 model buffer size =  8000.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =  1500.00 MiB
sched_reserve:      CUDA0 compute buffer size =   500.00 MiB
"""
"""10,000 MiB of buffers on a card that had 23,500 free when llama.cpp looked."""


class TestWhatAStartIsFiledAt:
    def test_a_start_that_overflowed_is_filed_at_llama_cpps_account(self):
        """The card read 0.1 GB free after it: what it lost (30.9 GB) is the
        card, not the server. Filed at the buffers llama.cpp put there, and
        the part of the card its CUDA context took before llama.cpp read 30.3
        GB free -- what the card lost beyond that."""
        offload = runtime.read_offload(MILLION_START)
        observed = int(30.9 * _GB)

        filed = runtime._calibration_reading(observed, offload, int(1.1 * _GB))

        assert filed == offload.device_footprint_bytes + observed - 30991 * _MB

    def test_an_ordinary_start_is_filed_at_what_the_card_lost_less_the_projector(self):
        """The card's figure holds the server's CUDA context, which no buffer
        names; and the projector is priced apart -- left in the measurement it
        was priced twice on every later start of the placement."""
        offload = runtime.read_offload(ORDINARY_START)
        observed = (10_000 + 700 + 1024) * _MB  # buffers, its context, the projector

        assert runtime._calibration_reading(observed, offload, 1024 * _MB) == 10_700 * _MB

    def test_a_card_reading_that_lags_is_not_believed_over_the_report(self):
        offload = runtime.read_offload(ORDINARY_START)

        assert runtime._calibration_reading(_GB, offload, 0) == 10_000 * _MB

    def test_without_a_report_the_card_is_what_there_is(self):
        assert runtime._calibration_reading(5 * _GB, None, _GB) == 4 * _GB
        assert runtime._calibration_reading(5 * _GB, runtime.Offload(), _GB) == 4 * _GB
        assert runtime._calibration_reading(_GB // 2, None, _GB) == 0

    def test_a_report_with_no_free_memory_named_leaves_the_card(self):
        from test_llm_runtime import FULL_LOAD

        assert runtime._calibration_reading(19 * _GB, runtime.read_offload(FULL_LOAD),
                                            _GB) == 18 * _GB

    def test_a_start_is_recorded_through_it(self, placed, server, tmp_path, monkeypatch):
        """The wiring: a start whose report overflowed -- a build that wrote no
        projection for the guard to read -- is filed at the report's account,
        not at the card it emptied."""
        managed, started = server
        configure(monkeypatch, tmp_path, gpu_layers="all")
        set_free(monkeypatch, 31.0)
        report = MILLION_START.replace(PROJECTION, "")

        class Filling(Reporting):
            def start(self, *args, **kwargs):
                super().start(*args, **kwargs)
                set_free(monkeypatch, 0.1)

        monkeypatch.setattr(managed, "_new_process", lambda: Filling(started, report))
        filed = []
        monkeypatch.setattr(ctx, "record_observation",
                            lambda model, placement, observed: filed.append(observed) or True)

        managed.client()

        footprint = runtime.read_offload(report).device_footprint_bytes
        observed = int(31.0 * _GB) - int(0.1 * _GB)  # the card, all but what it left
        assert filed == [footprint + observed - 30991 * _MB]


def _negotiation(placement, *, weights_gb=7.0):
    """A negotiation that planned ``weights_gb`` of weights for the card."""
    estimate = ctx.Estimate(model=Path("model.gguf"), context=placement.context,
                            ceiling=MILLION, weights_bytes=int(weights_gb * _GB), kv_bytes=0,
                            compute_bytes=0, kv_bytes_per_token=0.0, calibrated=False,
                            placement=placement)
    return runtime.Negotiation(placement, estimate)


class TestWhatIsSaidAboutIt:
    def _said(self, monkeypatch, caplog, report, placement, *, weights_gb=7.0):
        managed = runtime.Runtime()
        negotiated = _negotiation(placement, weights_gb=weights_gb)
        managed.report = runtime.Report(placement=placement, estimate=negotiated.estimate,
                                        offload=runtime.read_offload(report),
                                        observed_bytes=negotiated.estimate.total_bytes)
        monkeypatch.setattr(managed, "_report_residency", lambda *_a, **_k: None)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            managed._report_offload(negotiated)
        return [record.getMessage() for record in caplog.records]

    def _million(self):
        return (ctx.Placement(context=MILLION, kv_type_k="q8_0", kv_type_v="q8_0")
                .with_unified_extra(settings.SIDE_CACHE_TOKENS).with_draft()
                .with_cpu_experts())

    def test_an_overflow_is_said_in_numbers(self, monkeypatch, caplog):
        said = self._said(monkeypatch, caplog, MILLION_START, self._million())

        assert any("llama.cpp put 31.9 GB of buffers on a card that had 30.3 GB free "
                   "(1.1 GB more with the vision projector): 2.8 GB did not fit" in line
                   for line in said)
        assert not any("of the weights" in line and "are in system RAM" in line
                       for line in said)

    def test_experts_moved_to_system_ram_on_purpose_are_no_spill(self, monkeypatch, caplog):
        """The million start holds 33.7 GB of host weights by design -- the
        experts it sent there and Qwen4's n-gram table -- and was warned that
        "82% of the weights are in system RAM". An expert split is never called
        a spill, whatever its plan said: the residency check (the card's own
        figure against the plan) is what catches a short one."""
        report = MILLION_START.replace(PROJECTION, "").replace(
            "- 30991 MiB free", "- 40000 MiB free")

        said = self._said(monkeypatch, caplog, report, self._million(), weights_gb=20)

        assert not any("are in system RAM" in line for line in said)
        assert not any("did not fit" in line for line in said)

    def test_every_planned_weight_on_the_card_is_no_spill_either(self, monkeypatch, caplog):
        report = MILLION_START.replace(PROJECTION, "").replace(
            "- 30991 MiB free", "- 40000 MiB free")
        placement = ctx.Placement(context=MILLION)

        said = self._said(monkeypatch, caplog, report, placement, weights_gb=7.3)

        assert not any("are in system RAM" in line for line in said)

    def test_weights_meant_for_the_card_and_not_on_it_are_still_a_spill(self, monkeypatch,
                                                                        caplog):
        from test_llm_runtime import SPILLED_LOAD

        said = self._said(monkeypatch, caplog, SPILLED_LOAD, ctx.Placement(context=8192),
                          weights_gb=16.6)

        assert any("are in system RAM, not on the card" in line for line in said)

    def test_a_shared_pool_is_not_a_context_llama_cpp_settled_on(self, monkeypatch, caplog):
        """llama.cpp reports the pool's whole as each sequence's: 1,081,344 for
        a million beside the writers' 32,768. That is what was asked for."""
        said = self._said(monkeypatch, caplog, MILLION_START, self._million())

        assert not any("settled on" in line for line in said)

    def test_a_context_it_did_cut_is_still_said(self, monkeypatch, caplog):
        report = MILLION_START.replace("n_ctx_seq (1081344)", "n_ctx_seq (524288)")

        said = self._said(monkeypatch, caplog, report, self._million())

        assert any("llama.cpp settled on a 524,288 token context, not the 1,048,576 "
                   "asked for" in line for line in said)

