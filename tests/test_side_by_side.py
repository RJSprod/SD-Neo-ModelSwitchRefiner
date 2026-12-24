"""Side by side: the language model and pictures at work on one card at once (2026-12-24).

After two runs on their 3090 the user wrote: "could both the 3090 for images and 3090 for LLM
run at the same time? seems like it if you made the LLM shed layers ... Slower without
interrupt is better than fast with many!", then "fix the 15 second reload, and build side by
side as an option in the conversation+ settings". docs/07 §96.

The numbers are that card's: 22.7 GB to be had of 24, a picture that needs 17.0, and a
Qwen4 file of 19.1 GB, 17.1 of them experts.
"""
import json
import logging
import sys
import threading
import time
import types

import pytest

import mc_broker
import mc_card_queue as queue
import mc_gguf
import mc_llm_context as ctx
import mc_llm_runtime as runtime
import mc_llm_sessions as sessions
import mc_memory
import mc_plan
from test_card_queue import CUDA, hooked, job, on_the_card, one_card  # noqa: F401
from test_llm_required_context import qwen4_config, qwen4_file
from test_llm_runtime import FakeProcess, placed, server, set_free  # noqa: F401

_GB = 1024 ** 3
pytestmark = pytest.mark.card_turns


@pytest.fixture
def side(one_card, monkeypatch):
    monkeypatch.setattr(queue, "mode", lambda: queue.SIDE)


@pytest.fixture
def card(side, monkeypatch, tmp_path):
    """The user's 3090 with their picture model on it, and their language model's file."""
    model = qwen4_file(tmp_path / "models", name="Qwen4-UD-IQ4_XS.gguf", experts_gb=17.1,
                       rest_gb=2.0)
    configuration = qwen4_config(monkeypatch, tmp_path, context=16384, model=model)
    monkeypatch.setattr(runtime, "runtime_supports", lambda flag, configuration=None: True)
    monkeypatch.setattr(mc_broker, "safety_margin_bytes", lambda: _GB)
    state = {"image": 15.5, "usable": 22.7, "cached": 1.6}

    def free(index=None):
        held = state["image"] + (state["cached"] if state["image"] else 0)
        return int((state["usable"] - held) * _GB)

    monkeypatch.setattr(mc_broker, "device_free_vram_bytes", free)
    monkeypatch.setattr(mc_broker, "held_bytes",
                        lambda family, card=None, **_: int(state["image"] * _GB)
                        if family == mc_broker.FAMILY_IMAGE else 0)
    monkeypatch.setattr(mc_memory, "image_held_bytes",
                        lambda: int((state["image"] + state["cached"]) * _GB)
                        if state["image"] else 0)
    state["configuration"] = configuration
    return state


def taken(negotiated) -> float:
    return negotiated.estimate.total_bytes / _GB


class TestTheRoomPicturesLeave:
    def test_the_users_card_holds_both(self, card):
        queue.remember(int(17.0 * _GB))
        found = runtime.negotiate(card["configuration"])
        placement = found.placement
        assert found.refusal is None and placement.on_gpu
        assert placement.gpu_layers == ctx.ALL_LAYERS and placement.context == 16384
        assert placement.cpu_expert_layers, "its experts are what gives the room"
        assert taken(found) + 17.0 + queue.SPARE / _GB <= 22.7
        # And all of that room but less than one more block's experts, its margin once, with
        # what reading a prompt in longer steps takes.
        steps = dict(runtime.READ_STEPS)[placement.read_step] / _GB
        assert taken(found) + steps + 17.0 + queue.SPARE / _GB > 22.7 - 0.5

    def test_it_is_the_same_whether_a_picture_is_loaded_or_not(self, card):
        """"Slower without interrupt": a placement that followed the reading would be
        another one at every message."""
        queue.remember(int(17.0 * _GB))
        beside = runtime.negotiate(card["configuration"]).placement
        card["image"] = 0
        assert runtime.negotiate(card["configuration"]).placement == beside

    def test_no_plan_of_a_picture_changes_it(self, card, monkeypatch):
        queue.remember(int(17.0 * _GB))
        before = runtime.negotiate(card["configuration"]).placement
        monkeypatch.setattr(mc_plan, "current", lambda: object())
        monkeypatch.setattr(mc_plan, "persistent_llm_budget", lambda *_: 0)
        assert runtime.negotiate(card["configuration"]).placement == before

    def test_a_smaller_picture_model_leaves_more(self, card):
        card["image"] = 7.0
        queue.remember(int(8.0 * _GB))
        small = runtime.negotiate(card["configuration"]).placement
        assert 0 < int(small.cpu_expert_layers) < 30

    def test_a_ceiling_typed_in_setup_holds(self, card, monkeypatch):
        queue.remember(int(8.0 * _GB))
        card["image"] = 7.0
        wide = taken(runtime.negotiate(card["configuration"]))
        monkeypatch.setattr(mc_plan, "custom_cap_bytes", lambda: 6 * _GB)
        assert taken(runtime.negotiate(card["configuration"])) < min(wide, 6.0)

    def test_on_switch_it_has_the_card_to_itself(self, card, monkeypatch):
        queue.remember(int(17.0 * _GB))
        monkeypatch.setattr(queue, "mode", lambda: queue.TURNS)
        assert taken(runtime.negotiate(card["configuration"])) > 18

    def test_another_card_is_none_of_it(self, card, monkeypatch):
        monkeypatch.setattr(mc_broker, "image_device_index", lambda: 1)
        assert not queue.beside() and not runtime.beside_image(card["configuration"])


class TestWhatPicturesNeed:
    def test_the_most_one_of_the_last_ones_needed(self, side):
        for size in (9, 17, 8):
            queue.remember(size * _GB)
        assert queue.picture_room() == 17 * _GB

    def test_a_large_one_long_ago_is_forgotten(self, side):
        queue.remember(17 * _GB)
        for _ in range(queue.PICTURES_KEPT):
            queue.remember(9 * _GB)
        assert queue.picture_room() == 9 * _GB

    def test_it_is_known_after_forge_starts_again(self, side):
        """The model is often started before the first picture."""
        queue.remember(17 * _GB)
        assert json.loads(open(queue._store_path()).read()) == {"pictures": [17 * _GB]}
        queue.reset()
        assert queue.picture_room() == 17 * _GB

    @pytest.mark.parametrize("content", ["", "[]", '{"pictures": "x"}', '{"pictures": [-1, 0]}'])
    def test_a_damaged_file_is_no_picture(self, side, monkeypatch, content):
        with open(queue._store_path(), "w") as file:
            file.write(content)
        monkeypatch.setattr(mc_plan, "measured_weights", lambda *a: 0)
        monkeypatch.setattr(mc_memory, "vram_required_bytes", lambda *a, **k: 12 * _GB)
        assert queue.picture_room() == 12 * _GB

    def test_before_any_the_chosen_checkpoint_is_priced(self, side, monkeypatch):
        monkeypatch.setattr(mc_plan, "measured_weights", lambda *a: 15 * _GB)
        monkeypatch.setattr(mc_memory, "pass_bytes_from_weights",
                            lambda weights, *size: weights + 2 * _GB)
        assert queue.picture_room() == 17 * _GB


@pytest.fixture
def starting(side, monkeypatch):
    """A picture about to start beside a 5 GB language model."""
    import mc_turns

    state = {"job": ("task", "a"), "held": 5 * _GB, "needs": 17 * _GB, "free": int(5.6 * _GB),
             "image": int(12.1 * _GB), "gave": []}

    def give(short, reason=""):
        state["gave"].append(short)
        state["held"] = 0
        return 5 * _GB

    monkeypatch.setattr(mc_turns, "_job_key", lambda p=None: state["job"])
    monkeypatch.setattr(mc_memory, "join_preload", lambda *a, **k: None)
    monkeypatch.setattr(mc_memory, "picture_bytes", lambda *a, **k: state["needs"])
    monkeypatch.setattr(mc_memory, "free_vram_bytes", lambda: state["free"])
    monkeypatch.setattr(mc_memory, "image_held_bytes", lambda: state["image"])
    monkeypatch.setattr(mc_plan, "build_for", lambda p: None)
    monkeypatch.setattr(queue, "llm_bytes", lambda: state["held"])
    monkeypatch.setattr(mc_broker, "_reclaim_for_image", give)
    return state


class replying:
    """A reply being written on the image card."""

    def __enter__(self):
        self.held = mc_broker.workload(mc_broker.FAMILY_LLM, "a reply",
                                       domain=mc_broker.cuda_execution(0))
        self.held.__enter__()

    def __exit__(self, *_):
        self.held.__exit__(None, None, None)


def in_background(call):
    done = threading.Event()
    threading.Thread(target=lambda: (call(), done.set()), daemon=True).start()
    return done


class TestAPictureStarts:
    def test_beside_a_reply_being_written_it_waits_for_nothing(self, starting, caplog):
        with replying(), caplog.at_level(logging.INFO, logger="model_chain"):
            assert in_background(lambda: queue.image_starts(job()[0])).wait(3)
        assert starting["gave"] == [] and "both go on" in caplog.text

    def test_one_too_large_waits_for_the_reply_and_takes_the_room(self, starting):
        starting["needs"] = 20 * _GB
        with replying():
            done = in_background(lambda: queue.image_starts(job()[0]))
            assert not done.wait(0.2) and starting["gave"] == []
        assert done.wait(3) and len(starting["gave"]) == 1

    def test_the_model_comes_back_in_the_room_that_one_leaves(self, starting):
        starting["needs"] = 20 * _GB
        queue.image_starts(job()[0])
        assert queue.picture_room() == 20 * _GB

    def test_a_reading_ahead_is_stopped_for_it_not_waited_out(self, starting, monkeypatch):
        import mc_llm_cache_update

        stopped = []
        monkeypatch.setattr(mc_llm_cache_update, "give_way",
                            lambda key, why="": stopped.append(key) or [])
        queue.image_starts(job()[0])
        assert stopped == []
        starting.update(needs=20 * _GB, job=("task", "b"))
        queue.image_starts(job()[0])
        assert stopped == [""]

    def test_a_little_inside_its_headroom_is_no_reason(self, starting):
        starting["free"] -= int(0.9 * _GB)       # 17.7 - 0.9 is 0.2 GB short of 17
        queue.image_starts(job()[0])
        assert starting["gave"] == []

    def test_a_later_stage_counts(self, starting, monkeypatch):
        plan = types.SimpleNamespace(image_phases=lambda: (1, 2),
                                     image_working_peak=lambda: 21 * _GB)
        monkeypatch.setattr(mc_plan, "build_for", lambda p: plan)
        queue.image_starts(job()[0])
        assert starting["gave"] and queue.picture_room() == 21 * _GB

    def test_with_no_model_there_its_need_is_still_learnt(self, starting):
        starting["held"] = 0
        assert queue.image_starts(job()[0]) == 0
        assert queue.picture_room() == 17 * _GB and starting["gave"] == []

    def test_once_a_job(self, starting):
        queue.image_starts(job()[0])
        queue.image_starts(job()[0])
        assert list(queue._known()) == [17 * _GB]


class TestALaterShortfall:
    @pytest.fixture
    def short(self, side, monkeypatch):
        state = {"free": 1 * _GB, "cache": 0, "asked": []}

        def release():
            state["free"] += state["cache"]
            return state["cache"]

        monkeypatch.setattr(queue, "llm_bytes", lambda: 5 * _GB)
        monkeypatch.setattr(mc_memory, "device_free_vram_bytes", lambda: state["free"])
        monkeypatch.setattr(mc_memory, "release_cached_vram", release)
        monkeypatch.setattr(mc_broker, "request_vram",
                            lambda *a, **k: state["asked"].append(1)
                            or types.SimpleNamespace(freed=5 * _GB))
        queue.remember(17 * _GB)
        return state

    def test_blocks_forge_has_finished_with_are_given_back_first(self, short):
        short["cache"] = 2 * _GB
        assert mc_broker._reclaim_for_image(2 * _GB, "a pass") == 0
        assert short["asked"] == [] and queue.picture_room() == 17 * _GB

    def test_a_real_one_takes_the_room_and_is_remembered(self, short):
        assert mc_broker._reclaim_for_image(2 * _GB, "a pass") == 5 * _GB
        assert queue.picture_room() == 19 * _GB and queue.was_put_aside()

    def test_it_finishes_the_reply_first(self, short):
        with replying():
            done = in_background(lambda: mc_broker._reclaim_for_image(2 * _GB, "a pass"))
            assert not done.wait(0.2) and short["asked"] == []
        assert done.wait(3) and short["asked"]

    def test_on_switch_nothing_of_it(self, short, monkeypatch):
        monkeypatch.setattr(queue, "mode", lambda: queue.TURNS)
        short["cache"] = 2 * _GB
        assert mc_broker._reclaim_for_image(2 * _GB, "a pass") == 5 * _GB


class TestInsideForgesLoader:
    @pytest.fixture
    def leaving(self, hooked, side, monkeypatch):
        state = {"resident": 0, "asked": []}     # and 8 GB free, as the stand-in card has
        monkeypatch.setattr(queue, "llm_bytes", lambda: 5 * _GB)
        monkeypatch.setattr(mc_broker, "host_busy", lambda: True)
        monkeypatch.setattr(mc_memory, "resident_vram_bytes", lambda: state["resident"])
        monkeypatch.setattr(mc_broker, "_reclaim_for_image",
                            lambda short, reason="": state["asked"].append(short) or 0)
        return state

    def test_a_model_that_is_there_already_is_not_wanted_again(self, hooked, leaving):
        """Forge asks for the whole of a model whose copy was never itself loaded: on the
        user's card 15.9 GB beside the 13.2 already there."""
        leaving["resident"] = int(13.2 * _GB)
        hooked.free_memory(int(15.9 * _GB), CUDA)
        assert leaving["asked"] == []

    def test_one_that_is_not_takes_the_room(self, hooked, leaving):
        leaving["resident"] = 4 * _GB
        hooked.free_memory(int(15.9 * _GB), CUDA)
        assert len(leaving["asked"]) == 1

    def test_nor_is_one_beside_others_that_stay(self, hooked, leaving):
        """10 GB asked for with 8 free and 4 of something else resident is 2 short."""
        leaving["resident"] = 4 * _GB
        hooked.free_memory(10 * _GB, CUDA)
        assert leaving["asked"] == [2 * _GB]


# ------------------------------------------------------------- loading beside a picture --


@pytest.fixture
def request_(side, monkeypatch):
    """A request's own turn, and whether its server is up."""
    state = {"up": True, "busy": True}
    server_ = types.SimpleNamespace(runtime=types.SimpleNamespace(
        settled=lambda context=0: state["up"], wangp_waits=lambda *a: ()))
    monkeypatch.setattr(sessions, "_runtime_for", lambda role="": server_)
    monkeypatch.setattr(runtime, "config", lambda role="": types.SimpleNamespace())
    monkeypatch.setattr(queue, "on_image_card", lambda configuration: True)
    monkeypatch.setattr(sessions._Gpu, "_domain", lambda self: mc_broker.cuda_execution(0))
    monkeypatch.setattr(sessions, "WAIT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(mc_broker, "host_busy", lambda: state["busy"])
    return state


def turn_of(gpu):
    return in_background(lambda: list(gpu.acquire()))


class TestTheRequestsOwnTurn:
    def test_a_message_is_answered_while_a_picture_is_drawn(self, request_):
        gpu = sessions._Gpu("a reply", sessions.Cancellation())
        assert turn_of(gpu).wait(3) and gpu._workload is not None
        assert queue._loads, "a picture starting now waits to hear there is nothing to load"
        queue.nothing_to_load()         # which is what the runtime says as it is reused
        assert not queue._loads
        gpu.release()

    def test_on_switch_it_waits_for_the_picture(self, request_, monkeypatch):
        monkeypatch.setattr(queue, "mode", lambda: queue.TURNS)
        cancel = sessions.Cancellation()
        done = turn_of(sessions._Gpu("a reply", cancel))
        assert not done.wait(0.2)
        cancel.event.set()
        assert done.wait(3)

    def test_a_model_to_load_waits_for_the_picture_being_made(self, request_):
        request_["up"] = False
        gpu = sessions._Gpu("a reply", sessions.Cancellation())
        done = turn_of(gpu)
        assert not done.wait(0.2) and queue._loads, "the next picture knows"
        request_["busy"] = False
        assert done.wait(3) and queue._loads
        gpu.release()
        assert not queue._loads

    def test_stopped_while_it_waits_it_holds_no_picture_back(self, request_):
        request_["up"] = False
        cancel = sessions.Cancellation()
        done = turn_of(sessions._Gpu("a reply", cancel))
        assert not done.wait(0.1)
        cancel.event.set()
        assert done.wait(3) and not queue._loads

    def test_the_next_picture_waits_for_the_load_and_the_load_not_for_it(self, request_,
                                                                         monkeypatch):
        """Both at once: the picture is held at the start of its job, with nothing loaded,
        so the model may load though Forge says it is busy. Neither waits for the other."""
        monkeypatch.setattr(mc_memory, "join_preload", lambda *a, **k: None)
        monkeypatch.setattr(queue, "_picture_needs", lambda p: 0)
        request_["up"] = False
        gpu = sessions._Gpu("a reply", sessions.Cancellation())
        taken_ = turn_of(gpu)
        assert not taken_.wait(0.1)
        picture = in_background(lambda: queue.image_starts(job()[0]))
        assert taken_.wait(3) and not picture.is_set()
        queue.llm_is_up()
        assert picture.wait(3)
        gpu.release()

    def test_interrupt_lets_a_held_picture_go(self, request_, host, monkeypatch):
        queue.loads("somebody")
        monkeypatch.setattr(host.shared.state, "interrupted", True, raising=False)
        assert in_background(queue._wait_for_a_load).wait(3)
        assert queue._gate["held"] == 0

    def test_pictures_start_as_the_reply_is_written(self, request_, monkeypatch):
        assert sessions.apart_from_images()
        monkeypatch.setattr(queue, "mode", lambda: queue.TURNS)
        assert not sessions.apart_from_images()


# --------------------------------------------------------------------------- the server --


class TestTheServer:
    @pytest.fixture
    def up(self, side, placed, server, monkeypatch, tmp_path):
        managed, started = server
        configuration = on_the_card(monkeypatch, tmp_path, size_mb=64)
        room = {"gb": 20.0}
        monkeypatch.setattr(runtime, "_beside_room", lambda ours, card: int(room["gb"] * _GB))
        monkeypatch.setattr(mc_memory, "image_gives_way", lambda *a, **k: 0)
        set_free(monkeypatch, 20.0)
        managed.client()
        return managed, started, configuration, room

    def test_it_is_settled_once_it_is_up(self, up):
        managed, _, _, _ = up
        assert managed.settled() and not managed.settled(4096)
        managed.stop()
        assert not managed.settled()

    def test_reused_it_lets_the_pictures_go_on(self, up):
        managed, started, _, _ = up
        queue.loads("a request")
        managed.client()
        assert len(started) == 1 and not queue._loads

    def test_another_model_chosen_is_not(self, up, monkeypatch, tmp_path):
        managed, _, _, _ = up
        (tmp_path / "other").mkdir()
        on_the_card(monkeypatch, tmp_path / "other", size_mb=64)
        assert not managed.settled()

    def test_nor_is_one_moved_to_system_ram(self, up):
        managed, _, _, _ = up
        managed._placement = managed._placement.with_layers(ctx.NO_LAYERS)
        object.__setattr__(managed._placement, "on_gpu", False)
        assert not managed.settled()

    def test_holding_more_than_pictures_leave_it_comes_down(self, up, monkeypatch):
        """Switched over while it had the card to itself."""
        managed, _, configuration, room = up
        room["gb"] = 5.0
        assert managed._outgrown(configuration, 18 * _GB)
        assert managed._why_outgrown == runtime.OUTGROWN_OVERSPEND
        assert not managed._outgrown(configuration, 5 * _GB)

    def test_never_beside_a_picture_being_made(self, up, monkeypatch):
        managed, _, configuration, room = up
        room["gb"] = 5.0
        monkeypatch.setattr(mc_broker, "host_busy", lambda: True)
        assert not managed._outgrown(configuration, 18 * _GB)
        queue._gate["held"] = 1
        assert managed._outgrown(configuration, 18 * _GB)

    def test_a_reserve_for_the_next_picture_is_not_taken_twice(self, up, monkeypatch):
        managed, _, _, _ = up
        managed.stop()
        asked = []
        original = runtime.negotiate
        monkeypatch.setattr(runtime, "negotiate", lambda *a, **k: asked.append(
            k.get("extra_reserve", 0)) or original(*a, **k))
        managed.client(reserve=9 * _GB)
        assert asked and set(asked) == {0}

    def test_more_than_a_picture_in_forge_is_moved_for_it_but_never_mid_picture(
            self, side, monkeypatch):
        needed = []
        monkeypatch.setattr(mc_memory, "image_gives_way",
                            lambda room, reason="": needed.append(room) or 0)
        found = types.SimpleNamespace(estimate=types.SimpleNamespace(total_bytes=4 * _GB),
                                      placement=types.SimpleNamespace(on_gpu=True))
        configuration = types.SimpleNamespace(mmproj=None)
        runtime._clear_the_image_card(configuration, found, False, 0, True)
        assert needed == [4 * _GB + queue.SPARE]
        monkeypatch.setattr(mc_broker, "host_busy", lambda: True)
        runtime._clear_the_image_card(configuration, found, False, 0, True)
        assert len(needed) == 1


class TestWhatForgeIsToldIsThere:
    def test_the_projector_and_the_context_are_too(self, one_card, placed, server, tmp_path,
                                                   monkeypatch):
        """A reading that never saw the server, and a report of its weights and cache."""
        from test_llm_unseen_residency import _log, _writing_the_report

        managed, _ = server
        on_the_card(monkeypatch, tmp_path, size_mb=64)
        monkeypatch.setattr(runtime, "projector_bytes", lambda configuration, vision: _GB)
        set_free(monkeypatch, 22.7)
        _writing_the_report(managed, monkeypatch, _log(tmp_path))
        managed.client()
        named = max(managed.report.observed_bytes,
                    managed.report.offload.device_footprint_bytes)
        assert mc_broker.unseen_vram_bytes() == named + _GB + runtime.CUDA_CONTEXT_BYTES

    def test_unused_blocks_are_room_before_anything_is_moved(self, side, monkeypatch):
        state = {"free": 1 * _GB}
        monkeypatch.setattr(queue, "llm_bytes", lambda: 5 * _GB)
        monkeypatch.setattr(mc_memory, "free_vram_bytes", lambda: state["free"])
        monkeypatch.setattr(mc_memory, "release_cached_vram",
                            lambda: state.update(free=3 * _GB))
        monkeypatch.setattr(mc_memory, "_loaded_target_patchers", lambda name: [])
        monkeypatch.setattr(mc_memory, "_pass_requirement", lambda *a, **k: 2 * _GB)
        monkeypatch.setattr(mc_memory, "_host_free_memory",
                            lambda mm: pytest.fail("Forge was asked to move something"))
        assert mc_memory.make_vram_room("m", None, 1024, 1024) == 0


# ------------------------------------------------------------- the fifteen-second reload --


class TestTheReloadAfterTheSwitch:
    """2026-12-24, on Switch: back from the pictures with the experts of 7 of 41 blocks in
    system RAM, and before that 5, then stopped by the next message for 1."""

    def test_the_image_models_unused_blocks_come_back_with_it(self, one_card, monkeypatch):
        cuda = types.SimpleNamespace(memory_reserved=lambda device=None: int(17.1 * _GB))
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
        monkeypatch.setattr(mc_memory, "resident_vram_bytes", lambda: int(15.5 * _GB))
        assert mc_memory.image_held_bytes() == int(17.1 * _GB)
        monkeypatch.setattr(mc_memory, "resident_vram_bytes", lambda: 0)
        assert mc_memory.image_held_bytes() == 0

    def test_it_is_placed_on_the_card_as_it_is_once_the_picture_model_left(
            self, one_card, placed, server, monkeypatch, tmp_path):
        """The reckoning said 16 GB, the card has 40: the second is what it starts at, and
        the next message finds nothing to do."""
        managed, started = server
        model = qwen4_file(tmp_path / "models", experts_gb=17.1, rest_gb=2.0)
        configuration = qwen4_config(monkeypatch, tmp_path, context=16384, model=model)
        monkeypatch.setattr(runtime, "runtime_supports", lambda flag, configuration=None: True)
        monkeypatch.setattr(mc_broker, "safety_margin_bytes", lambda: _GB)
        free = {"gb": 1.0}
        monkeypatch.setattr(mc_broker, "device_free_vram_bytes",
                            lambda index=None: int(free["gb"] * _GB))
        held = {"gb": 17.0}
        monkeypatch.setattr(mc_broker, "held_bytes",
                            lambda family, card=None, **_: int(held["gb"] * _GB)
                            if family == mc_broker.FAMILY_IMAGE else 0)

        def leave(needed, reason=""):
            before, free["gb"], held["gb"] = free["gb"], 22.7, 0
            return int((22.7 - before) * _GB)

        monkeypatch.setattr(mc_memory, "image_gives_way", leave)
        assert runtime.negotiate(configuration).placement.cpu_expert_layers
        managed.client()
        assert not managed._placement.cpu_expert_layers
        managed.client()
        assert len(started) == 1

    @pytest.mark.parametrize("spilled, stops", [(2, True), (1, False), (0, False)])
    def test_one_blocks_experts_are_no_reason_to_load_it_again(self, spilled, stops):
        base = ctx.Placement(context=16384)
        assert runtime._worth_restarting(base.with_cpu_expert_layers(spilled),
                                         base.with_cpu_expert_layers(0), 41) is stops


class TestAGenerate:
    """The chain's own hook, which waits for the card and claims it as well."""

    @pytest.fixture
    def pressed(self, chain, side, host, monkeypatch):
        from test_hires import DEFAULTS, UI_ORDER, make_hires_p

        did = {"waited": 0, "swept": []}
        monkeypatch.setattr(mc_broker, "await_idle",
                            lambda *a, **k: did.update(waited=did["waited"] + 1) or True)
        monkeypatch.setattr(mc_broker, "request_vram",
                            lambda *a, exclusive_sweep=True, **k: did["swept"].append(
                                exclusive_sweep) or types.SimpleNamespace(freed=0))

        def press():
            chain.script.before_process(make_hires_p(host, batch_size=1),
                                        *[DEFAULTS[name] for name in UI_ORDER])
            return did

        return press

    def test_side_by_side_it_neither_waits_nor_sends_the_model_away(self, pressed):
        did = pressed()
        assert did["waited"] == 0 and did["swept"][0] is False

    def test_on_switch_it_does_both(self, pressed, monkeypatch):
        monkeypatch.setattr(queue, "mode", lambda: queue.TURNS)
        did = pressed()
        assert did["waited"] == 1 and did["swept"][0] is True


class TestTheChoiceInSetup:
    def test_it_is_read_again_whenever_the_setup_is_drawn(self, host, monkeypatch):
        """Conversation+'s Settings may have changed it."""
        import mc_llm_setup_panel as panel

        monkeypatch.setattr(mc_broker, "option", lambda name, default=None: queue.SIDE
                            if name == queue.OPT_MODE else default)
        assert "image_card" in panel.FULL_PARTS
        assert queue.SIDE in str(panel.full_view()["image_card"])


class TestTheChoiceInConversationPlus:
    def test_it_is_read_and_kept(self, host, monkeypatch):
        import mc_llm_setup_panel
        import mc_plus_api as api

        kept = {}
        monkeypatch.setattr(mc_llm_setup_panel, "write_option",
                            lambda name, value: kept.update({name: value}) or "")
        monkeypatch.setattr(mc_broker, "option", lambda name, default=None: kept.get(name, default))
        monkeypatch.setattr(queue, "_on_one_card", lambda role: True)
        status, found = api.card()
        assert status == 200 and found["mode"] == queue.TURNS and found["shared"]
        assert [one["label"] for one in found["choices"]] == ["Switch", "Side by side"]
        status, found = api.card_set({"mode": queue.SIDE})
        assert (status, found["mode"]) == (200, queue.SIDE) and kept == {queue.OPT_MODE: queue.SIDE}

    @pytest.mark.parametrize("body", [{}, None, {"mode": "share"}, {"mode": 3}])
    def test_anything_else_is_refused(self, host, monkeypatch, body):
        import mc_llm_setup_panel
        import mc_plus_api as api

        monkeypatch.setattr(mc_llm_setup_panel, "write_option",
                            lambda *a: pytest.fail("kept a choice there is not"))
        assert api.card_set(body)[0] == 400

    def test_a_model_elsewhere_is_named(self, host, monkeypatch):
        import mc_plus_api as api

        monkeypatch.setattr(queue, "_on_one_card", lambda role: False)
        monkeypatch.setattr(runtime, "config", lambda role="": types.SimpleNamespace(
            configured=True, card_name="", device_name="Intel(R) Arc(TM) Graphics"))
        _, found = api.card()
        assert not found["shared"] and found["where"] == "Intel(R) Arc(TM) Graphics"
