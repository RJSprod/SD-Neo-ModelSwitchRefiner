"""One card, two models, one queue (2026-12-24; docs/07 §95).

"I was running LLM on my 3090 and i noticed that if i try to run an image, it is not smartly
leaving memory! ... it is never acceptable to spill over into system ram for image generation!
and i want full speed or fastest LLM", then "The goal is for our extension to manage the queue,
and load / unload vram to allow for my request in best order till queue is empty".
"""
import logging
import threading
import time
import types

import pytest

import mc_broker
import mc_card_queue as queue
import mc_llm_context as ctx
import mc_llm_runtime as runtime
import mc_memory
import mc_plan
import mc_plus_jobs as jobs
from test_llm_runtime import FakeProcess, configure, placed, server, set_free  # noqa: F401

_GB = 1024 ** 3
CUDA = types.SimpleNamespace(type="cuda", index=0)


@pytest.fixture
def one_card(host, monkeypatch):
    """Forge and the language model on physical card 0."""
    mc_broker.clear()
    monkeypatch.setattr(mc_broker, "image_device_index", lambda: 0)
    monkeypatch.setattr(mc_broker, "image_device_uuid", lambda: "", raising=False)
    monkeypatch.setattr(mc_broker, "image_device_name", lambda: "", raising=False)
    monkeypatch.setattr(mc_memory, "image_torch_ordinal", lambda: 0)
    monkeypatch.setattr(queue, "SHARES_SECONDS", 0.0)
    monkeypatch.setattr(queue, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(queue, "SETTLE_SECONDS", 0.3)
    yield
    mc_broker.clear()


def on_the_card(monkeypatch, tmp_path, **kwargs):
    found = configure(monkeypatch, tmp_path, **kwargs)
    monkeypatch.setattr(runtime, "config", lambda role="": found)
    return found


# ------------------------------------------------------------------- the reading --


class TestWhatTheCardReallyHasFree:
    """The user's Windows 3090: 22.7 GB "free" with 18.5 GB of a model there."""

    def test_what_the_reading_never_saw_is_taken_off_it(self, one_card, host):
        assert mc_memory.free_vram_bytes() == 8 * _GB
        mc_broker.note_unseen("llm", 5 * _GB, 0)
        assert mc_memory.free_vram_bytes() == 3 * _GB
        mc_broker.note_unseen("llm", 0)
        assert mc_memory.free_vram_bytes() == 8 * _GB

    def test_a_full_card_is_never_said_as_one_that_could_not_be_asked(self, one_card):
        mc_broker.note_unseen("llm", 30 * _GB, 0)
        assert mc_memory.free_vram_bytes() == 1

    def test_another_cards_server_costs_this_card_nothing(self, one_card):
        mc_broker.note_unseen("llm", 5 * _GB, 1)
        assert mc_memory.free_vram_bytes() == 8 * _GB

    def test_forges_own_count_of_other_processes_is_not_added_to(self, one_card, monkeypatch):
        """``--pynvml`` takes them off already, twice on a card whose reading saw them."""
        from backend import memory_management

        monkeypatch.setattr(memory_management, "PYNVML_IS_AVAILABLE", True, raising=False)
        monkeypatch.setattr(memory_management, "get_free_memory", lambda dev=None: -4 * _GB)
        monkeypatch.setattr(mc_memory, "_torch_free_bytes", lambda device: 20 * _GB)
        mc_broker.note_unseen("llm", 5 * _GB, 0)
        assert mc_memory.free_vram_bytes() == 15 * _GB

    def test_a_start_the_reading_never_saw_is_recorded_and_said(
            self, one_card, placed, server, tmp_path, monkeypatch, caplog):
        from test_llm_unseen_residency import _log, _writing_the_report

        managed, _ = server
        on_the_card(monkeypatch, tmp_path, size_mb=64)
        set_free(monkeypatch, 22.7)
        _writing_the_report(managed, monkeypatch, _log(tmp_path))
        with caplog.at_level(logging.INFO, logger="model_chain"):
            managed.client()

        named = max(managed.report.observed_bytes,
                    managed.report.offload.device_footprint_bytes)
        hidden = named + runtime.CUDA_CONTEXT_BYTES
        assert round(named / _GB, 1) == 17.5 and mc_broker.unseen_vram_bytes() == hidden
        assert f"free reading does not see {hidden / _GB:.1f} GB" in caplog.text
        managed.stop()
        assert mc_broker.unseen_vram_bytes() == 0

    def test_a_start_the_reading_saw_in_part_counts_the_rest(
            self, one_card, placed, server, tmp_path, monkeypatch):
        from test_llm_unseen_residency import Card, _holding, _log, _writing_the_report

        managed, _ = server
        on_the_card(monkeypatch, tmp_path, size_mb=64)
        _holding(managed, monkeypatch, Card(monkeypatch, 22), 0.01)
        _writing_the_report(managed, monkeypatch, _log(tmp_path))
        managed.client()
        assert managed.report.seen_bytes == int(0.01 * _GB)
        named = max(managed.report.observed_bytes,
                    managed.report.offload.device_footprint_bytes)
        assert mc_broker.unseen_vram_bytes() == (named - int(0.01 * _GB)
                                                 + runtime.CUDA_CONTEXT_BYTES)

    def test_a_start_the_reading_saw_leaves_it_alone(self, one_card, placed, server, tmp_path,
                                                     monkeypatch):
        from test_llm_unseen_residency import Card, _holding

        managed, _ = server
        on_the_card(monkeypatch, tmp_path)
        _holding(managed, monkeypatch, Card(monkeypatch, 20), 4)
        managed.client()
        assert mc_broker.unseen_vram_bytes() == 0


# ------------------------------------------------------------------ inside Forge --


@pytest.fixture
def hooked(one_card):
    from backend import memory_management as mm

    assert queue.install()
    yield mm
    queue.uninstall()


class TestInsideForgesLoader:
    def test_forge_reads_the_true_figure_on_its_card_alone(self, hooked, monkeypatch):
        monkeypatch.setattr(hooked, "get_torch_device", lambda: CUDA)
        mc_broker.note_unseen("llm", 5 * _GB, 0)
        assert hooked.get_free_memory(CUDA) == 3 * _GB
        assert hooked.get_free_memory(types.SimpleNamespace(type="cpu")) == 8 * _GB
        assert hooked.get_free_memory(types.SimpleNamespace(type="cuda", index=1)) == 8 * _GB
        # The extension's own reading takes it off once, not twice.
        assert mc_memory.free_vram_bytes() == 3 * _GB

    def test_forges_own_count_of_other_processes_is_left_alone(self, hooked, monkeypatch):
        monkeypatch.setattr(hooked, "PYNVML_IS_AVAILABLE", True, raising=False)
        mc_broker.note_unseen("llm", 5 * _GB, 0)
        assert hooked.get_free_memory(CUDA) == 8 * _GB

    def test_a_pair_keeps_its_second_figure(self, one_card, monkeypatch):
        from backend import memory_management as mm

        monkeypatch.setattr(mm, "get_free_memory",
                            lambda dev=None, torch_free_too=False: (8 * _GB, 1 * _GB))
        queue.install()
        try:
            mc_broker.note_unseen("llm", 5 * _GB, 0)
            assert mm.get_free_memory(CUDA, torch_free_too=True) == (3 * _GB, 1 * _GB)
        finally:
            queue.uninstall()

    def test_it_goes_in_once_and_comes_out_whole(self, one_card):
        from backend import memory_management as mm

        before = (mm.get_free_memory, mm.free_memory)
        assert queue.install() and queue.install()
        assert mm.get_free_memory._mc_original is before[0]
        queue.uninstall()
        assert (mm.get_free_memory, mm.free_memory) == before

    @pytest.fixture
    def leaving(self, monkeypatch, host):
        """A language model holding 18 GB of the card, and what it was asked for."""
        asked = []
        monkeypatch.setattr(mc_broker, "host_busy", lambda: True)
        mc_broker.declare(mc_broker.FAMILY_LLM, "llm", "the language model", 18 * _GB, card=0)
        monkeypatch.setattr(mc_broker, "_reclaim_for_image",
                            lambda short, reason="": asked.append(short) or 18 * _GB)
        return asked

    def test_what_does_not_fit_takes_the_language_models_room(self, hooked, leaving):
        hooked.free_memory(20 * _GB, CUDA)
        assert leaving == [12 * _GB]

    def test_what_fits_asks_for_nothing(self, hooked, leaving):
        hooked.free_memory(8 * _GB, CUDA)
        assert leaving == []

    def test_unloading_everything_is_no_model_wanting_room(self, hooked, leaving):
        hooked.free_memory(1e30, CUDA)
        hooked.free_memory(float("inf"), CUDA)
        assert leaving == []

    def test_with_nothing_being_made_nobody_is_asked(self, hooked, leaving, monkeypatch):
        monkeypatch.setattr(mc_broker, "host_busy", lambda: False)
        hooked.free_memory(20 * _GB, CUDA)
        assert leaving == []

    def test_another_device_is_not_its_card(self, hooked, leaving):
        hooked.free_memory(20 * _GB, types.SimpleNamespace(type="cpu"))
        hooked.free_memory(20 * _GB, types.SimpleNamespace(type="cuda", index=1))
        assert leaving == []

    def test_a_move_of_the_extensions_own_asks_for_itself(self, hooked, leaving):
        with queue.by_itself():
            hooked.free_memory(20 * _GB, CUDA)
        assert leaving == []


# ------------------------------------------------------------ the picture's start --


def job(name="job-1", **fields):
    return types.SimpleNamespace(width=1024, height=1024, batch_size=2, override_settings={},
                                 **fields), name


@pytest.fixture
def starting(one_card, monkeypatch):
    """``image_starts``, with the room it asks for recorded and a language model there."""
    import mc_turns

    state = {"job": ("task", "a"), "room": [], "held": 18 * _GB}

    def room(name, modules, width, height, stage="", batch=1, **_):
        state["room"].append((name, modules, batch))
        state["held"] = 0
        return 18 * _GB

    monkeypatch.setattr(mc_turns, "_job_key", lambda p=None: state["job"])
    monkeypatch.setattr(mc_memory, "make_vram_room", room)
    monkeypatch.setattr(mc_memory, "join_preload", lambda *a, **k: None)
    monkeypatch.setattr(queue, "llm_bytes", lambda: state["held"])
    monkeypatch.setattr(queue, "writer_first", lambda p: False)
    return state


class TestAPictureStarts:
    def test_the_language_model_gives_the_whole_job_its_room(self, starting):
        p, _ = job()
        assert queue.image_starts(p) == 18 * _GB
        assert len(starting["room"]) == 1 and starting["room"][0][2] == 2
        assert queue.side() == queue.IMAGE

    def test_once_a_job(self, starting):
        p, _ = job()
        queue.image_starts(p)
        starting["held"] = 18 * _GB
        assert queue.image_starts(p) == 0 and len(starting["room"]) == 1
        starting["job"] = ("task", "b")
        queue.image_starts(p)
        assert len(starting["room"]) == 2

    def test_again_once_the_language_model_has_been_back(self, starting):
        p, _ = job()
        queue.image_starts(p)
        starting["held"] = 18 * _GB
        queue.llm_has_card()
        queue.image_starts(p)
        assert len(starting["room"]) == 2

    def test_nothing_there_asks_for_nothing(self, starting):
        starting["held"] = 0
        assert queue.image_starts(job()[0]) == 0 and starting["room"] == []

    def test_a_prompt_this_picture_waits_for_keeps_it_there(self, starting, monkeypatch):
        monkeypatch.setattr(queue, "writer_first", lambda p: True)
        assert queue.image_starts(job()[0]) == 0 and starting["room"] == []

    def test_a_macros_own_checkpoint_is_the_one_priced(self, starting):
        p, _ = job()
        p.override_settings = {"sd_model_checkpoint": "other.safetensors",
                               "forge_additional_modules": ["ae.safetensors"]}
        queue.image_starts(p)
        assert starting["room"][0][:2] == ("other.safetensors", ["ae.safetensors"])

    def test_it_waits_for_the_reply_being_written(self, starting):
        done = threading.Event()
        domain = mc_broker.cuda_execution(0)
        with mc_broker.workload(mc_broker.FAMILY_LLM, "a reply", domain=domain):
            thread = threading.Thread(target=lambda: (queue.image_starts(job()[0]), done.set()),
                                      daemon=True)
            thread.start()
            assert not done.wait(0.3) and starting["room"] == []
        assert done.wait(3) and starting["room"]

    def test_a_reply_on_another_card_is_not_waited_for(self, starting):
        with mc_broker.workload(mc_broker.FAMILY_LLM, "a reply",
                                domain=mc_broker.cuda_execution(1)):
            queue.image_starts(job()[0])
        assert starting["room"]

    def test_both_generation_tabs_ask(self, starting, host, monkeypatch):
        import scripts.model_chain_turns as turns_script

        monkeypatch.setattr(turns_script.mc_turns, "image_gate", lambda *a, **k: None)
        p, _ = job()
        script = turns_script.ScriptModelChainTurns()
        script.is_img2img = True
        script.before_process(p)
        assert starting["room"]


# ----------------------------------------------------------- the language model's turn --


@pytest.fixture
def turn(one_card, placed, monkeypatch, tmp_path):
    """8 GB free beside a 14 GB image model, and a language model that would like 12."""
    configuration = on_the_card(monkeypatch, tmp_path, size_mb=64)
    set_free(monkeypatch, 1.0)
    held = {"image": 14 * _GB}
    monkeypatch.setattr(mc_broker, "held_bytes",
                        lambda family, card=None, **_: held["image"]
                        if family == mc_broker.FAMILY_IMAGE else 0)
    return configuration, held


@pytest.mark.card_turns
class TestTheLanguageModelsTurn:
    def test_it_is_placed_with_the_card_to_itself(self, turn):
        configuration, _ = turn
        found = runtime.negotiate(configuration)
        assert found.placement.gpu_layers == ctx.ALL_LAYERS and found.refusal is None

    def test_it_moves_nothing_where_both_fit_whole(self, turn, monkeypatch):
        configuration, _ = turn
        set_free(monkeypatch, 20.0)
        asked = runtime.negotiate(configuration)
        with runtime._seen_as("beside"):
            beside = runtime.negotiate(configuration)
        assert asked.placement == beside.placement

    def test_a_longer_automatic_context_is_no_reason_to_move_it(self, turn, monkeypatch,
                                                               tmp_path):
        configuration = on_the_card(monkeypatch, tmp_path, mode="auto", ceiling=1 << 20)
        set_free(monkeypatch, 12.0)
        with runtime._seen_as("beside"):
            beside = runtime.negotiate(configuration).placement
        with runtime._seen_as("turn"):
            alone = runtime.negotiate(configuration).placement
        assert alone.context > beside.context >= runtime.BESIDE_CONTEXT
        assert runtime.negotiate(configuration).placement == beside

    def test_a_short_one_is(self, turn, monkeypatch, tmp_path):
        configuration = on_the_card(monkeypatch, tmp_path, mode="auto", ceiling=1 << 20)
        set_free(monkeypatch, 4.0)
        with runtime._seen_as("beside"):
            assert runtime.negotiate(configuration).placement.context < runtime.BESIDE_CONTEXT
        assert runtime.negotiate(configuration).placement.context > runtime.BESIDE_CONTEXT

    def test_without_turns_it_fits_around_the_image_model(self, turn, monkeypatch):
        configuration, _ = turn
        monkeypatch.setattr(queue, "enabled", lambda: False)
        assert runtime.negotiate(configuration).placement.gpu_layers != ctx.ALL_LAYERS

    def test_a_prompt_the_running_picture_waits_for_fits_around_it(self, turn, monkeypatch):
        configuration, _ = turn
        monkeypatch.setattr(mc_broker, "inside_host_job", lambda: True)
        assert runtime.negotiate(configuration).placement.gpu_layers != ctx.ALL_LAYERS

    def test_the_image_model_leaves_before_the_server_starts(self, turn, server, monkeypatch):
        managed, started = server
        order = []
        monkeypatch.setattr(mc_memory, "image_gives_way",
                            lambda needed, reason="": order.append(("image", needed)) or 0)
        original = managed._new_process

        def process():
            order.append(("server", None))
            return original()

        monkeypatch.setattr(managed, "_new_process", process)
        managed.client()
        assert [name for name, _ in order[:2]] == ["image", "server"]
        assert order[0][1] >= managed.report.estimate.total_bytes

    def test_the_server_is_kept_from_one_message_to_the_next(self, turn, server, monkeypatch):
        managed, started = server
        monkeypatch.setattr(mc_memory, "image_gives_way", lambda *a, **k: 0)
        managed.client()
        managed.client()
        assert len(started) == 1

    def test_a_prompt_inside_a_picture_never_starts_it_smaller(self, turn, server, monkeypatch):
        managed, started = server
        configuration, _ = turn
        monkeypatch.setattr(mc_memory, "image_gives_way", lambda *a, **k: 0)
        managed.client()
        monkeypatch.setattr(mc_broker, "inside_host_job", lambda: True)
        # The picture's own plan leaves it less than it holds, which is what restarts one.
        monkeypatch.setattr(mc_plan, "current", lambda: object())
        monkeypatch.setattr(managed, "_plan_applies", lambda configuration: True)
        monkeypatch.setattr(managed, "_overspending", lambda *a, **k: True)
        assert not managed._outgrown(configuration, managed.resident_bytes())
        managed._placed_for_a_turn = False
        assert managed._outgrown(configuration, managed.resident_bytes())

    def test_a_card_of_its_own_is_untouched_by_any_of_it(self, turn, monkeypatch):
        configuration, _ = turn
        monkeypatch.setattr(mc_broker, "image_device_index", lambda: 1)
        assert not runtime.image_yields(configuration)
        assert not queue.shares()


class TestTheImageModelGivesWay:
    @pytest.fixture
    def image(self, monkeypatch):
        state = {"free": 2 * _GB, "held": 14 * _GB, "ram": 40 * _GB, "did": [], "drop": True}

        def leaves(what):
            def gone(reason=""):
                state["did"].append(what)
                state["free"] += state["held"]
                state["held"] = 0
            return gone

        monkeypatch.setattr(mc_memory, "device_free_vram_bytes", lambda index=None: state["free"])
        monkeypatch.setattr(mc_memory, "resident_vram_bytes", lambda: state["held"])
        monkeypatch.setattr(mc_memory, "free_ram_bytes", lambda: state["ram"])
        state["cached"] = 0

        def release(*_a, **_k):
            state["did"].append("cache")
            state["free"] += state["cached"]

        monkeypatch.setattr(mc_memory, "release_cached_vram", release)
        monkeypatch.setattr(mc_memory, "can_drop_image_model", lambda: state["drop"])
        monkeypatch.setattr(mc_memory, "park_image_model", leaves("parked"))
        monkeypatch.setattr(mc_memory, "drop_image_model", leaves("dropped"))
        return state

    def test_all_of_it_goes_to_system_ram(self, image):
        assert mc_memory.image_gives_way(10 * _GB) == 14 * _GB
        assert image["did"] == ["cache", "parked"]

    def test_it_stays_where_there_is_room(self, image):
        assert mc_memory.image_gives_way(2 * _GB) == 0 and image["did"] == []

    def test_torchs_unused_blocks_are_given_back_before_it_is_moved(self, image):
        image["cached"] = 9 * _GB
        assert mc_memory.image_gives_way(10 * _GB) == 9 * _GB
        assert image["did"] == ["cache"] and image["held"]

    def test_short_of_system_ram_it_is_dropped_never_paged(self, image):
        image["ram"] = 16 * _GB
        mc_memory.image_gives_way(10 * _GB)
        assert image["did"] == ["cache", "dropped"]

    def test_one_that_cannot_be_read_again_is_kept(self, image):
        image.update(ram=16 * _GB, drop=False)
        mc_memory.image_gives_way(10 * _GB)
        assert image["did"] == ["cache", "parked"]


# -------------------------------------------------------------------- whose turn --


@pytest.fixture
def order(one_card, monkeypatch):
    """The two sides' work, as numbers."""
    import mc_llm_cache_update
    import mc_llm_conversation_ops as ops

    state = {"pictures": 0, "announced": False, "busy": False, "stopped": 0}
    monkeypatch.setattr(queue, "shares", lambda role="": True)
    monkeypatch.setattr(queue, "pictures_ready", lambda: state["pictures"])
    monkeypatch.setattr(ops, "at_work", lambda: state["announced"])
    monkeypatch.setattr(jobs, "prompts_to_write", lambda: False)
    monkeypatch.setattr(mc_broker, "host_busy", lambda: state["busy"])
    monkeypatch.setattr(mc_llm_cache_update, "give_way",
                        lambda *a, **k: state.update(stopped=state["stopped"] + 1))
    return state


class TestWhoseTurnItIs:
    def test_every_picture_ready_is_made_before_a_reply(self, order):
        queue._take(queue.IMAGE)
        order.update(pictures=3, busy=True)
        assert queue.llm_waits_for() == "3 pictures queued before it"
        order["pictures"] = 1
        assert queue.llm_waits_for() == "1 picture queued before it"
        order["pictures"] = 0
        assert queue.llm_waits_for() == ""

    def test_a_reply_asked_for_on_its_own_turn_does_not_wait_for_pictures(self, order):
        queue.llm_has_card()
        order.update(pictures=3, busy=True)
        assert queue.llm_waits_for() == ""

    def test_reading_ahead_waits_for_every_picture(self, order):
        queue.llm_has_card()
        order.update(pictures=1, busy=True)
        assert queue.llm_waits_for(background=True)

    def test_a_prompt_of_the_running_picture_never_waits_for_itself(self, order, monkeypatch):
        queue._take(queue.IMAGE)
        order.update(pictures=2, busy=True)
        with queue.lane_thread():
            assert queue.llm_waits_for() == ""
        monkeypatch.setattr(mc_broker, "inside_host_job", lambda: True)
        assert queue.llm_waits_for() == ""

    def test_pictures_that_never_start_hold_nobody_for_long(self, order, monkeypatch):
        monkeypatch.setattr(queue, "SOFT_SECONDS", 0.1)
        queue._take(queue.IMAGE)
        order["pictures"] = 1
        assert queue.llm_waits_for()
        time.sleep(0.15)
        assert queue.llm_waits_for() == ""

    def test_every_waiting_message_is_answered_before_a_picture(self, order):
        queue.llm_has_card()
        waiter = object()
        queue.llm_waiting(waiter)
        assert queue.image_waits()
        queue.llm_waiting(waiter, False)
        assert not queue.image_waits()

    def test_a_reply_being_written_or_about_to_be_holds_the_next_picture(self, order):
        queue.llm_has_card()
        with mc_broker.workload(mc_broker.FAMILY_LLM, "a reply",
                                domain=mc_broker.cuda_execution(0)):
            assert queue.image_waits()
        assert not queue.image_waits()
        order["announced"] = True
        assert queue.image_waits()

    def test_work_only_announced_holds_it_for_a_while(self, order, monkeypatch):
        monkeypatch.setattr(queue, "SOFT_SECONDS", 0.1)
        queue.llm_has_card()
        order["announced"] = True
        assert queue.image_waits()
        time.sleep(0.15)
        assert not queue.image_waits()

    def test_the_pictures_keep_the_card_while_they_have_it(self, order):
        queue._take(queue.IMAGE)
        queue.llm_waiting(object())
        assert not queue.image_waits()

    def test_a_reading_ahead_is_stopped_for_a_picture(self, order):
        queue.llm_has_card()
        queue.image_waits()
        assert order["stopped"] == 1

    def test_neither_side_can_wait_for_the_other_at_once(self, order):
        """The queue always moves: whoever's turn it is, one of them does not wait."""
        order.update(pictures=2, busy=True)
        waiter = object()
        queue.llm_waiting(waiter)
        for side in (queue.IMAGE, queue.LLM):
            queue._take(side)
            assert not (queue.image_waits() and queue.llm_waits_for())

    def test_cards_of_their_own_wait_for_nothing(self, order, monkeypatch):
        monkeypatch.setattr(queue, "shares", lambda role="": False)
        queue._take(queue.IMAGE)
        order.update(pictures=2, busy=True)
        assert queue.llm_waits_for() == ""
        queue._take(queue.LLM)
        queue.llm_waiting(object())
        assert not queue.image_waits()


class TestTheRequestsOwnTurn:
    def test_a_message_waits_says_why_and_then_has_the_card(self, order):
        import mc_llm_sessions as sessions

        queue._take(queue.IMAGE)
        order.update(pictures=2, busy=False)
        gpu = sessions._Gpu("a reply", sessions.Cancellation())
        said = []
        steps = gpu.acquire()
        said.append(next(steps).text)
        assert "2 pictures queued before it" in said[0]
        assert queue._waiting
        order["pictures"] = 0
        try:
            while True:
                next(steps)
        except StopIteration as over:
            assert over.value is True
        assert queue.side() == queue.LLM and not queue._waiting
        gpu.release()


# ------------------------------------------------------------------ Conversation+ --


def queued(name, step=1, **fields):
    found = {"id": name, "state": jobs.QUEUED, "created": 1.0, "run": 1, "step": step,
             "siblings": ["one", "two", "three"], "conversation": "Ada/t1",
             "macro": {"target": "txt2img"}, "target": "txt2img", "thread": "t1"}
    found.update(fields)
    return found


@pytest.fixture
def lane(one_card, monkeypatch, tmp_path):
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_lane_of", lambda one: jobs.FORGE)
    monkeypatch.setattr(jobs, "_thread_of", lambda one: "t1")
    jobs.reset()
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    monkeypatch.setattr(jobs, "_load", lambda: None)
    yield jobs._jobs
    jobs.reset()


class TestThePicturesThatCouldBeMade:
    def test_one_after_another_counts_them_all(self, lane):
        lane.update({name: queued(name, step) for step, name in
                     enumerate(("one", "two", "three"), 1)})
        assert jobs.pictures_ready() == 3 and not jobs.prompts_to_write()

    def test_one_that_needs_a_prompt_stops_the_count_there(self, lane):
        lane.update(one=queued("one"), two=queued("two", 2, refine="why"),
                    three=queued("three", 3))
        assert jobs.pictures_ready() == 1 and jobs.prompts_to_write()

    def test_the_one_being_made_is_counted(self, lane):
        lane.update(one=queued("one", state=jobs.RUNNING), two=queued("two", 2))
        assert jobs.pictures_ready() == 2 and jobs.pictures_running() == 1

    def test_a_held_conversations_are_not(self, lane, monkeypatch):
        lane["one"] = queued("one")
        monkeypatch.setattr(jobs, "_held", {"t1"})
        assert jobs.pictures_ready() == 0

    def test_every_prompt_is_written_before_the_first_picture(self, lane, monkeypatch):
        asked = []
        monkeypatch.setattr(jobs, "_ensure_ahead_locked", lambda one: asked.append(one["id"]))
        found = [queued("one", refine="x"), queued("two", 2),
                 queued("three", 3, refine="x", reroll=True)]
        jobs._write_first_locked(found)
        assert asked == ["one"] and found[0][jobs.AHEAD]

    def test_the_wait_is_said_on_the_card(self, lane, monkeypatch):
        lane["one"] = queued("one")
        monkeypatch.setattr(queue, "image_waits", lambda: True)
        assert jobs._waits_for_the_llm(jobs.FORGE)
        assert jobs._behind_the_llm["now"]
        assert not jobs._waits_for_the_llm(jobs.WANGP)
        monkeypatch.setattr(queue, "image_waits", lambda: False)
        assert not jobs._waits_for_the_llm(jobs.FORGE) and not jobs._behind_the_llm["now"]

    def test_with_nothing_queued_nobody_is_asked(self, lane, monkeypatch):
        monkeypatch.setattr(queue, "image_waits", lambda: pytest.fail("asked"))
        assert not jobs._waits_for_the_llm(jobs.FORGE)


class TestTheLanguageModelComesBack:
    @pytest.fixture
    def back(self, monkeypatch):
        import mc_llm_conversation_ops as ops

        did = []
        monkeypatch.setattr(ops, "bring_back", lambda key: did.append("back") or True)
        monkeypatch.setattr(ops, "rewarm", lambda key, **_: did.append("read") or True)
        monkeypatch.setattr(jobs, "pictures_ready", lambda: 0)
        return did

    def test_once_the_pictures_are_done(self, back):
        queue.put_aside()
        jobs._read_ahead(("Ada", "t1"))
        assert back == ["back"]

    def test_not_while_one_is_left(self, back, monkeypatch):
        queue.put_aside()
        monkeypatch.setattr(jobs, "pictures_ready", lambda: 1)
        jobs._read_ahead(("Ada", "t1"))
        assert back == []

    def test_one_that_never_left_is_only_read_ahead(self, back):
        jobs._read_ahead(("Ada", "t1"))
        assert back == ["read"]

    def test_a_start_says_it_is_back(self, one_card, placed, server, tmp_path, monkeypatch):
        managed, _ = server
        on_the_card(monkeypatch, tmp_path)
        set_free(monkeypatch, 20)
        queue.put_aside()
        managed.client()
        assert not queue.was_put_aside()


class TestTheChoice:
    @pytest.mark.card_turns
    def test_taking_turns_is_what_it_ships_with(self, host):
        assert queue.enabled()

    @pytest.mark.card_turns
    @pytest.mark.parametrize("stored", ["Share — the LLM fits around the image model", "share",
                                        "Take turns — each has the card to itself when both "
                                        "do not fit", ""])
    def test_what_an_older_build_stored_is_switch(self, host, monkeypatch, stored):
        """"share was no good": there is none, and nobody is left on it."""
        monkeypatch.setattr(mc_broker, "option",
                            lambda name, default=None: stored
                            if name == queue.OPT_MODE else default)
        assert queue.enabled() and not queue.side_by_side()

    @pytest.mark.parametrize("half", [0, 1])
    def test_side_by_side_by_its_value_or_its_label(self, host, monkeypatch, half):
        monkeypatch.setattr(mc_broker, "option",
                            lambda name, default=None: queue.MODES[1][half]
                            if name == queue.OPT_MODE else default)
        assert queue.side_by_side() and not queue.enabled()
