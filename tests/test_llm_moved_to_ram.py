"""A server moved into system RAM is reused by the next request (docs/07 §77, round 113).

The user, 2026-12-12: "For the next round, I want the RAM fix". With Setup's *When the image
side takes the VRAM back* on *Keep it running in system RAM* (the default stops llama-server),
a server on the card is moved off it when an image job needs the card
(``Runtime._restart_in_system_ram``). Until this round the next request never reused it: the
move cleared the accelerator a request compares with and never put it back, and recorded a
signature in the seven parts of an older one -- so every next request stopped the moved server
and started the model again. It was also started bare: none of the cache types, the template,
the control vector, the saved prompt caches or the accelerator a start of it is given.

Now the move starts the server as a start of that placement is (``Runtime._launch``) and
records it as one is. A request under the plan that took the card reuses it; the next plan is
when going back onto the card is asked about, and it goes back only for a real share of the
model at no less context (``_worth_restarting``). The runtime is driven here with a fake
llama-server, as ``tests/test_llm_runtime.py`` drives it.
"""
from __future__ import annotations

import pytest

import mc_broker
import mc_llm_context as ctx
import mc_llm_runtime as runtime
import mc_plan
from test_llm_runtime import FakeProcess, configure, placed, publish_plan, server, set_free  # noqa: F401

_GB = 1024**3
OWN = 16_384
"""The model's own context here: not the 8,192 a placement starts at by default, so a move
that read its placement from nothing would show."""
LEARN = 32_768


@pytest.fixture
def moving(placed, server, monkeypatch):
    """A runtime set to *Keep it running in system RAM*, with room in system RAM for it."""
    from modules import shared

    mc_plan.clear()
    monkeypatch.setattr(shared.opts, "model_chain_llm_release", runtime.RELEASE_SYSTEM_RAM,
                        raising=False)
    monkeypatch.setattr(mc_broker, "host_ram_fits", lambda wanted: True)
    yield server
    mc_plan.clear()


def start_then_move(managed, monkeypatch, tmp_path, *, context=OWN, asked=0):
    """A server started on the card, then the image side's plan and its reclaim."""
    configuration = configure(monkeypatch, tmp_path, context=context)
    set_free(monkeypatch, 20)
    managed.client(context=asked)
    publish_plan(stage_1_gb=20.0, monkeypatch=monkeypatch)
    managed.release(2 * _GB, "an image pass")
    return configuration


def layers_of(start) -> str:
    _args, keywords = start
    return str(keywords.get("gpu_layers"))


def context_of(start) -> int:
    args, _keywords = start
    return args[5]


# ------------------------------------------------------------ reused, not restarted --


class TestTheNextRequestReusesIt:
    def test_while_the_image_side_holds_the_card(self, moving, tmp_path, monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        moved = managed._process
        set_free(monkeypatch, 0.5)

        managed.client()

        assert len(started) == 2, "the moved server was stopped and the model started again"
        assert managed._process is moved
        assert layers_of(started[1]) == "0"

    def test_while_the_plan_that_took_the_card_is_in_force_even_with_room(
            self, moving, tmp_path, monkeypatch):
        """Room in the middle of a generation is not an offer: the plan says what the image
        side needs, and it is the plan this placement answers."""
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        set_free(monkeypatch, 20)

        managed.client()
        managed.client()

        assert len(started) == 2

    def test_while_an_image_job_runs_and_no_plan_is_in_force(self, moving, tmp_path,
                                                             monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        mc_plan.clear()
        monkeypatch.setattr(mc_broker, "host_busy", lambda: True)
        set_free(monkeypatch, 20)

        managed.client()

        assert len(started) == 2

    def test_learn_s_start_moved_answers_learn_s_next_question(self, moving, tmp_path,
                                                               monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path, asked=LEARN)
        set_free(monkeypatch, 0.5)

        managed.client(context=LEARN)

        assert len(started) == 2
        assert [context_of(start) for start in started] == [LEARN, LEARN]
        assert managed.serves(LEARN)

    def test_a_background_job_of_the_model_s_own_is_served_by_it(self, moving, tmp_path,
                                                                 monkeypatch):
        """The cache update after a reply reads on the server that wrote it."""
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)

        assert managed.warm_client() is not None


# --------------------------------------------------------------- back onto the card --


class TestItGoesBackOntoTheCard:
    def test_at_the_next_plan_that_leaves_room_for_it(self, moving, tmp_path, monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        publish_plan(stage_1_gb=2.0, monkeypatch=monkeypatch)
        set_free(monkeypatch, 20)

        managed.client()

        assert len(started) == 3
        assert layers_of(started[2]) != "0"
        assert context_of(started[2]) == OWN
        assert managed._placement.on_gpu

    def test_not_at_a_plan_that_leaves_it_no_room(self, moving, tmp_path, monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        publish_plan(stage_1_gb=24.0, monkeypatch=monkeypatch)
        set_free(monkeypatch, 0.0)

        managed.client()

        assert len(started) == 2
        # Considered, and recorded as considered: the next request does not ask again.
        assert managed._placed_for == mc_plan.current().identity()

    def test_a_move_back_that_runs_out_of_memory_goes_back_to_system_ram(
            self, moving, tmp_path, monkeypatch):
        """The moved server is the working placement an upgrade falls back to: the reply
        still comes, from system RAM, and the card is not asked again until it has the
        room it was short of (``_RefusedUpgrade``)."""
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        moved = managed._placement
        publish_plan(stage_1_gb=2.0, monkeypatch=monkeypatch)
        set_free(monkeypatch, 20)
        attempts: list = []
        real = managed._launch

        def launch(configuration, placement, projector=None, plan=None, **keywords):
            attempts.append(placement)
            if placement.on_gpu:
                raise runtime._StartFailed("out of memory", True, deficit=2 * _GB)
            return real(configuration, placement, projector, plan, **keywords)

        monkeypatch.setattr(managed, "_launch", launch)

        assert managed.client() is not None

        assert [placement.on_gpu for placement in attempts] == [True, False]
        assert managed._placement == moved and managed.running()
        assert managed._refused is not None

    def test_with_no_plan_and_no_image_job_when_the_card_has_room(self, moving, tmp_path,
                                                                  monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        mc_plan.clear()
        monkeypatch.setattr(mc_broker, "host_busy", lambda: False)
        set_free(monkeypatch, 20)

        managed.client()

        assert len(started) == 3
        assert layers_of(started[2]) != "0"


class TestWhatIsWorthGoingBackFor:
    MOVED = runtime._moved_to_system_ram(
        ctx.Placement(gpu_layers=ctx.ALL_LAYERS, context=OWN, kv_type_k="q8_0",
                      kv_type_v="q8_0", on_gpu=True))

    @staticmethod
    def on_card(layers, context=OWN):
        return ctx.Placement(gpu_layers=layers, context=context, kv_type_k="q8_0",
                             kv_type_v="q8_0", on_gpu=True)

    def test_the_whole_model_at_its_context(self):
        assert runtime._worth_restarting(self.MOVED, self.on_card(ctx.ALL_LAYERS), 32)

    def test_a_quarter_of_it(self):
        assert runtime._worth_restarting(self.MOVED, self.on_card(8), 32)

    def test_less_than_a_quarter_is_not_worth_a_restart(self):
        assert not runtime._worth_restarting(self.MOVED, self.on_card(7), 32)

    def test_no_layers_on_the_card_is_not(self):
        assert not runtime._worth_restarting(self.MOVED, self.on_card(ctx.NO_LAYERS), 32)

    def test_a_shorter_context_is_not(self):
        """The front of the conversation is worth more than the speed."""
        assert not runtime._worth_restarting(self.MOVED, self.on_card(ctx.ALL_LAYERS, 8_192),
                                             32)

    def test_staying_in_system_ram_is_no_restart(self):
        assert not runtime._worth_restarting(self.MOVED, self.MOVED, 32)

    def test_a_server_on_the_card_is_never_moved_off_it_by_a_preview(self):
        assert not runtime._worth_restarting(self.on_card(ctx.ALL_LAYERS), self.MOVED, 32)


# ----------------------------------------------------- started as the server it was --


class TestItIsStartedAsTheServerItWas:
    def test_the_moved_placement_keeps_the_running_one_and_holds_nothing_on_the_card(self):
        running = ctx.Placement(gpu_layers=20, context=OWN, kv_type_k="q8_0",
                                kv_type_v="q4_0", on_gpu=True, cpu_expert_layers=6,
                                slots=2).with_draft()

        moved = runtime._moved_to_system_ram(running)

        assert (moved.gpu_layers, moved.on_gpu, moved.cpu_expert_layers) == (
            ctx.NO_LAYERS, False, ctx.NO_EXPERTS)
        assert (moved.context, moved.kv_type_k, moved.kv_type_v, moved.slots, moved.draft) == (
            OWN, "q8_0", "q4_0", 2, True)

    def test_through_the_flags_a_start_is_given(self, moving, tmp_path, monkeypatch):
        """The template, the control vector, the saved prompt caches, the RAM copies, the
        video folder and the accelerator: each is a flag a start of the placement gets
        (``_launch_flags``), and the bare start the move made got none of them."""
        managed, _started = moving
        asked: list = []
        real = runtime._launch_flags

        def flags(configuration, placement, plan):
            asked.append((placement, plan))
            return real(configuration, placement, plan)

        monkeypatch.setattr(runtime, "_launch_flags", flags)
        start_then_move(managed, monkeypatch, tmp_path)

        assert len(asked) == 2
        (first, first_plan), (second, second_plan) = asked
        assert second == runtime._moved_to_system_ram(first)
        assert second_plan is first_plan

    def test_with_the_same_cache_types_slots_and_card(self, moving, tmp_path, monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)

        (gpu_args, gpu_keywords), (ram_args, ram_keywords) = started
        for name in ("cache_type_k", "cache_type_v", "slots"):
            assert ram_keywords.get(name) == gpu_keywords.get(name), name
        assert ram_args[3:5] == gpu_args[3:5]  # the card stays named on --device
        assert context_of(started[1]) == context_of(started[0]) == OWN

    def test_a_vision_loaded_server_keeps_its_projector(self, moving, tmp_path, monkeypatch):
        """A relocation of the server that is running: a conversation in the middle of a
        picture keeps its eyes, and a text request after it is answered by the same
        process (vision is sticky, docs/07 §33)."""
        from dataclasses import replace

        managed, started = moving
        projector = tmp_path / "mmproj.gguf"
        projector.write_bytes(b"projector")
        configuration = replace(configure(monkeypatch, tmp_path, context=OWN),
                                mmproj=projector)
        monkeypatch.setattr(runtime, "config", lambda: configuration)
        monkeypatch.setattr(runtime.mc_llm_vision, "loaded_from_the_start", lambda: True)
        set_free(monkeypatch, 20)
        managed.client()
        assert started[0][0][2] == projector
        publish_plan(stage_1_gb=20.0, monkeypatch=monkeypatch)
        managed.release(2 * _GB, "an image pass")
        # Room on the card, under the plan that took it: only the warm path reuses the
        # server here -- a fresh placement would be the whole model on the card.
        set_free(monkeypatch, 20)

        managed.client()

        assert len(started) == 2
        assert started[1][0][2] == projector
        assert managed.vision_loaded() and managed.loaded_projector() == projector

    def test_it_says_nothing_about_an_idle_card(self, moving, tmp_path, monkeypatch, caplog):
        """That line is advice for a placement nothing was free for, not for one the
        image side asked for."""
        managed, _started = moving
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        managed.client()
        publish_plan(stage_1_gb=20.0, monkeypatch=monkeypatch)

        with caplog.at_level("INFO", logger="model_chain"):
            managed.release(2 * _GB, "an image pass")

        assert managed._placement is not None and not managed._placement.on_gpu
        assert not any("will do no work in this placement" in line
                       for line in caplog.messages)
        assert any("moved to system RAM for an image pass" in line for line in caplog.messages)


# -------------------------------------------------------- recorded as what it is --


class TestItIsRecordedAsWhatItIs:
    def test_the_identity_accelerator_and_signature_a_request_compares(self, moving,
                                                                       tmp_path, monkeypatch):
        managed, _started = moving
        configuration = start_then_move(managed, monkeypatch, tmp_path)

        assert managed._identity == runtime._identity(configuration, None)
        assert managed._accelerator == runtime.accelerator_choice(configuration).identity
        assert managed._signature == runtime._signature_of(
            configuration, None, managed._placement, managed._working.plan)
        assert managed._working.signature == managed._signature

    def test_it_holds_no_vram_and_its_weights_are_counted_in_system_ram(
            self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        configuration = start_then_move(managed, monkeypatch, tmp_path)

        assert managed.resident_bytes() == 0
        assert managed.counted_bytes() == 0
        assert mc_broker.held_bytes(mc_broker.FAMILY_LLM) == 0
        assert managed.host_ram_bytes() == configuration.model.stat().st_size
        assert managed.status()["placement"].on_gpu is False

    def test_the_report_says_why_it_is_there(self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)

        assert any("moved to system RAM for an image pass" in note
                   for note in managed.report.notes)
        assert managed.report.placement == managed._placement

    def test_a_reclaim_that_finds_it_there_stops_nothing_and_starts_nothing(
            self, moving, tmp_path, monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        moved = managed._process

        assert managed.release(2 * _GB, "another image pass") == 0

        assert len(started) == 2
        assert managed._process is moved and managed.running()

    def test_a_move_reports_what_the_card_was_given_back(self, moving, tmp_path,
                                                         monkeypatch):
        """What the server held on the card, when the card's reading has not moved yet --
        never the moved server's own, which is nothing there."""
        managed, _started = moving
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        managed.client()
        held = managed.resident_bytes()
        assert held > 0

        freed = managed.release(2 * _GB, "an image pass")

        assert freed == held

    def test_a_move_whose_reading_has_not_caught_up_is_not_stopped(self, moving, tmp_path,
                                                                   monkeypatch):
        """The card's reading may not have moved yet, and nothing it held may have been
        measured: the server answering from system RAM is still kept."""
        managed, started = moving
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        managed.client()
        managed.report.observed_bytes = 0
        managed.report.estimate = None

        managed.release(2 * _GB, "an image pass")

        assert len(started) == 2
        assert managed.running() and not managed._placement.on_gpu


# ---------------------------------------------------- what it keeps on the card --


AWAY = int(2.4 * _GB)
"""What a server in system RAM still held on the user's 5090: its CUDA context and the buffers
llama.cpp keeps for the work it hands the card (2026-12-12, docs/07 §78)."""


class TestWhatItKeepsOnTheCard:
    """None of it is ``resident_bytes`` -- a reclaim gives none of it back -- and it is nobody
    else's: the WanGP watch filed it as WanGP's, and every "room without this server" left
    it out, so the server came back onto the card smaller than it had been."""

    def test_is_off_card_bytes_on_its_own_card_alone(self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY

        assert managed.resident_bytes() == managed.resident_bytes(card=0) == 0
        assert managed.off_card_bytes(card=0) == managed.off_card_bytes() == AWAY
        assert managed.off_card_bytes(card=1) == 0

    def test_is_counted_as_room_its_stop_gives_back(self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY

        assert managed.counted_bytes(card=0) == managed.counted_bytes() == AWAY
        assert managed.counted_bytes(card=1) == 0

    def test_unless_the_cards_reading_never_saw_it(self, moving, tmp_path, monkeypatch):
        """The 3090's reading, which never moved for a start (docs/07 §63): nothing to add
        back that the reading still holds."""
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY
        managed.report.seen_bytes = 0

        assert managed.counted_bytes(card=0) == 0

    def test_a_server_on_the_card_keeps_nothing_off_it(self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        managed.client()
        managed.report.observed_bytes = 10 * _GB  # what its start measured on the card

        assert managed.resident_bytes() > 0
        assert managed.off_card_bytes() == managed.off_card_bytes(card=0) == 0
        assert managed.counted_bytes() == managed.resident_bytes()

    def test_a_stopped_server_keeps_nothing(self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY
        managed.stop()

        assert managed.off_card_bytes() == 0

    def test_nor_one_whose_process_has_died(self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY
        managed._process.alive = False

        assert managed.off_card_bytes() == managed.counted_bytes() == 0

    def test_nor_a_server_on_the_processor_alone(self, moving, tmp_path, monkeypatch):
        """A CPU installation names no card: nothing it holds is on one."""
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY
        configuration = configure(monkeypatch, tmp_path, context=OWN, device_mode="cpu")
        monkeypatch.setattr(managed, "configuration", lambda: configuration)

        assert managed.off_card_bytes() == 0

    def test_nor_one_whose_settings_cannot_be_read(self, moving, tmp_path, monkeypatch):
        managed, _started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY

        def unreadable():
            raise RuntimeError("settings unreadable")

        monkeypatch.setattr(managed, "configuration", unreadable)

        assert managed.off_card_bytes() == 0

    def test_it_comes_back_onto_the_card_as_big_as_the_card_allows(self, moving, tmp_path,
                                                                   monkeypatch):
        """2 GB read free beside it is 4.4 GB once it stops: room for the whole model, which
        2 GB alone is not."""
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY
        mc_plan.clear()
        monkeypatch.setattr(mc_broker, "host_busy", lambda: False)
        set_free(monkeypatch, 2)

        managed.client()

        assert len(started) == 3
        assert layers_of(started[2]) == layers_of(started[0])
        assert layers_of(started[0]) != "0"

    def test_a_reclaim_still_gives_back_nothing(self, moving, tmp_path, monkeypatch):
        managed, started = moving
        start_then_move(managed, monkeypatch, tmp_path)
        managed.report.observed_bytes = AWAY

        assert managed.release(2 * _GB, "another image pass") == 0

        assert len(started) == 2 and managed.running()


# ------------------------------------------------------------- nothing left behind --


class TestAFailedStartLeavesNothingRunning:
    def test_a_start_that_cannot_be_read_after_it_answered_is_stopped(self, placed,
                                                                      server, tmp_path,
                                                                      monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        processes: list = []

        def made():
            processes.append(FakeProcess(started))
            return processes[-1]

        monkeypatch.setattr(managed, "_new_process", made)

        def unreadable(*_args, **_kwargs):
            raise RuntimeError("the card could not be read")

        monkeypatch.setattr(runtime.Runtime, "_observed_residency", staticmethod(unreadable))

        with pytest.raises(RuntimeError, match="could not be read"):
            managed.client()

        assert processes and not processes[-1].running

    def test_a_move_that_fails_stops_what_it_started(self, moving, tmp_path, monkeypatch):
        managed, started = moving
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        managed.client()
        processes: list = []

        class Refusing(FakeProcess):
            def wait_ready(self, timeout=0):
                raise TimeoutError("llama-server did not become ready")

        def made():
            processes.append(Refusing(started))
            return processes[-1]

        monkeypatch.setattr(managed, "_new_process", made)

        assert managed._restart_in_system_ram(0, "an image pass") == 0

        assert processes and not processes[-1].running
        assert not managed.running()
