"""Side by side after the user's first run of it (2026-12-24): "The side by side mode was very
slow." Seven pictures took 230 s on Switch, six 609 s side by side. docs/07 §98.

What was wrong beside the slower model: no picture started before the whole reply was written,
because the message had asked ``@deepvision``; a picture waited 55 s for "the load" of a model
that was up; the language model was moved away for room that was there; and a prompt was read at
78 tokens a second. And "the last image didnt even render!", with the reason out of sight.
"""
import types

import pytest

import mc_broker
import mc_card_queue as queue
import mc_llm_cache_update
import mc_llm_context as ctx
import mc_llm_conversation_ops as ops
import mc_llm_deep_vision as deep
import mc_llm_runtime as runtime
import mc_llm_sessions as sessions
import mc_memory
from test_card_queue import job, on_the_card, one_card  # noqa: F401
from test_side_by_side import card, request_, side, taken, turn_of  # noqa: F401

_GB = 1024 ** 3
pytestmark = pytest.mark.card_turns


class TestAPictureStartsAsItsCallIsWritten:
    def allowed(self, monkeypatch, record):
        monkeypatch.setattr(sessions, "apart_from_images", lambda role="": True)
        operation = types.SimpleNamespace(deep_vision=record, opening="", early=None)
        return ops._EarlyCalls(operation, {"plus": {"plus": True}})._allowed()

    def test_after_a_deep_look_too(self, monkeypatch):
        assert self.allowed(monkeypatch, deep.Record())
        assert self.allowed(monkeypatch, deep.Record(recipe=deep.CHECK))

    def test_not_where_deep_vision_writes_the_layout(self, monkeypatch):
        assert not self.allowed(monkeypatch, deep.Record(recipe=deep.LAYOUT))


class TestReadingAheadIsNoLoad:
    def test_a_picture_does_not_wait_for_it(self, request_):
        gpu = sessions._Gpu(mc_llm_cache_update.LABEL, sessions.Cancellation())
        assert turn_of(gpu).wait(3) and gpu._workload is not None
        assert not queue._loads
        gpu.release()

    def test_one_that_has_the_model_to_load_is_waited_for(self, request_):
        request_.update(up=False, busy=False)
        gpu = sessions._Gpu(mc_llm_cache_update.LABEL, sessions.Cancellation())
        assert turn_of(gpu).wait(3) and queue._loads
        gpu.release()


class TestAReadingThatBeginsToSee:
    """At its start the card's reading saw nothing of llama-server's 4.7 GB; with a picture on
    the card, 2.8 of them."""

    @pytest.fixture
    def others(self, one_card, monkeypatch):
        held = {"gb": 1.3}
        monkeypatch.setattr(mc_memory, "vram_others_bytes", lambda: int(held["gb"] * _GB))
        mc_broker.note_unseen("llm", int(4.7 * _GB), 0)
        return held

    def unseen(self):
        return mc_broker.unseen_vram_bytes() / _GB

    def test_what_it_sees_now_is_not_taken_off_twice(self, others):
        assert self.unseen() == pytest.approx(4.7, abs=0.01)
        others["gb"] = 1.3 + 2.8
        assert self.unseen() == pytest.approx(1.9, abs=0.01)
        assert mc_broker.seen_since("llm") == pytest.approx(2.8 * _GB, abs=0.01 * _GB)

    def test_never_more_than_was_unseen(self, others):
        others["gb"] = 1.3 + 9
        assert self.unseen() == 0

    def test_a_browser_that_grew_is_no_such_thing(self, others):
        others["gb"] = 1.3 + 1.2
        assert self.unseen() == pytest.approx(4.7, abs=0.01)

    def test_a_card_that_cannot_be_read_is_as_before(self, others, monkeypatch):
        monkeypatch.setattr(mc_memory, "vram_others_bytes", lambda: -1)
        assert self.unseen() == pytest.approx(4.7, abs=0.01)
        mc_broker.note_unseen("llm", int(4.7 * _GB), 0)
        monkeypatch.setattr(mc_memory, "vram_others_bytes", lambda: 9 * _GB)
        assert self.unseen() == pytest.approx(4.7, abs=0.01)

    def test_another_card_is_never_asked(self, others):
        mc_broker.note_unseen("other", 5 * _GB, 1)
        others["gb"] = 20
        assert mc_broker.unseen_vram_bytes(1) == 5 * _GB

    def test_the_runtime_counts_it_as_its_own_again(self, others, monkeypatch):
        """Or the room it is placed in would shrink by it and the model be started again."""
        server = runtime.Runtime()
        monkeypatch.setattr(server, "residency_key", "llm", raising=False)
        monkeypatch.setattr(server, "report", types.SimpleNamespace(seen_bytes=0))
        assert server._counted(int(4 * _GB)) == 0
        others["gb"] = 1.3 + 2.8
        assert server._counted(int(4 * _GB)) == pytest.approx(2.8 * _GB, abs=0.01 * _GB)

    def test_what_others_hold_is_all_but_free_and_ours(self, monkeypatch):
        import sys

        from backend import memory_management

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace()
        monkeypatch.setitem(sys.modules, "torch", torch)

        monkeypatch.setattr(memory_management, "get_torch_device",
                            lambda: types.SimpleNamespace(type="cuda", index=0))
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (6 * _GB, 24 * _GB),
                            raising=False)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 13 * _GB,
                            raising=False)
        assert mc_memory.vram_others_bytes() == 5 * _GB
        monkeypatch.setattr(memory_management, "get_torch_device",
                            lambda: types.SimpleNamespace(type="cpu"))
        assert mc_memory.vram_others_bytes() == -1


class TestLongerSteps:
    def test_the_users_card_reads_in_the_longest_there_is_room_for(self, card):
        queue.remember(int(17.0 * _GB))
        found = runtime.negotiate(card["configuration"])
        step = found.placement.read_step
        assert step in (1024, 2048)
        kept = dict(runtime.READ_STEPS)[step] / _GB
        assert taken(found) + 17.0 + queue.SPARE / _GB + kept <= 22.7

    def test_the_next_step_down_where_the_longest_costs_a_layer(self, card, monkeypatch):
        queue.remember(int(17.0 * _GB))
        for steps, chosen in ((((2048, 3 * _GB), (1024, 0), (512, 0)), 1024),
                              (((2048, 3 * _GB), (512, 0)), 512)):
            monkeypatch.setattr(runtime, "READ_STEPS", steps)
            found = runtime.negotiate(card["configuration"]).placement
            assert found.gpu_layers == ctx.ALL_LAYERS and found.context == 16384
            assert found.read_step == chosen

    def test_not_with_most_experts_on_the_card(self, card):
        card["image"] = 7.0
        queue.remember(int(8.0 * _GB))
        assert runtime.negotiate(card["configuration"]).placement.read_step == 0

    def test_not_on_switch(self, card, monkeypatch):
        queue.remember(int(17.0 * _GB))
        monkeypatch.setattr(queue, "mode", lambda: queue.TURNS)
        assert runtime.negotiate(card["configuration"]).placement.read_step == 0

    def test_not_on_a_build_without_the_option(self, card, monkeypatch):
        queue.remember(int(17.0 * _GB))
        monkeypatch.setattr(runtime, "runtime_supports",
                            lambda flag, configuration=None: flag != runtime.UBATCH_FLAG)
        assert runtime.negotiate(card["configuration"]).placement.read_step == 0

    def test_a_request_that_may_not_move_pictures_is_placed_the_same(self, card):
        """Else it would start the model again for a block or two of experts."""
        queue.remember(int(17.0 * _GB))
        found = runtime.negotiate(card["configuration"]).placement
        with runtime._seen_as("beside"):
            assert runtime.negotiate(card["configuration"]).placement == found

    def test_the_start_says_it(self, card):
        placement = runtime.negotiate(card["configuration"]).placement.with_read_step(2048)
        flags = runtime.accelerator_flags(card["configuration"], placement)
        assert flags[flags.index("--ubatch-size") + 1] == "2048"
        assert "--ubatch-size" not in runtime.accelerator_flags(card["configuration"],
                                                                placement.with_read_step(0))

    def test_and_short_steps_stay_off_the_card(self):
        env = {"PATH": "x"}
        found = runtime.with_short_steps_off_the_card(["s", "--ubatch-size", "512"], env)
        assert found == {"PATH": "x", "GGML_OP_OFFLOAD_MIN_BATCH": "256"} and len(env) == 1
        assert runtime.with_short_steps_off_the_card(["s"], env) == env
        own = {"GGML_OP_OFFLOAD_MIN_BATCH": "64"}
        assert runtime.with_short_steps_off_the_card(["--ubatch-size"], own) == own

    def test_the_process_is_given_it(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(runtime.subprocess, "Popen",
                            lambda command, *a, **k: seen.update(k) or "process")
        monkeypatch.setattr(runtime, "_die_with_us", lambda started: None)
        runtime._Launcher.Popen(["llama-server", "--ubatch-size", "2048"], env={"A": "1"})
        assert seen["env"]["GGML_OP_OFFLOAD_MIN_BATCH"] == "256"

    def test_what_it_took_is_filed_apart(self):
        plain = ctx.Placement()
        assert plain.with_read_step(2048).key != plain.with_read_step(1024).key != plain.key
        assert plain.with_read_step(0).key == plain.key
