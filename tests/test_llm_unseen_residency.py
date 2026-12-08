"""A server the card's free reading never saw, and the placements decided around it.

From the user's log on 2026-12-08: Qwen4 35B-A3B on a Windows RTX 3090, every
start saying "the card's free VRAM moved by 0.0 GB after llama-server started,
but llama.cpp reports 18.5 GB" -- and, thirteen minutes later, the card still
reading 22.7 GB free. Before every message the runtime asked whether the card
could now hold more of the model, added the server's 18.5 GB back to that
reading, found 41 GB on a 24 GB card, stopped the working server for a
placement llama.cpp projected 5.3 GB larger than the card, retried it twice
with "more headroom" taken out of the same double-counted bytes, and failed the
reply with no server left. The next message started fresh and worked. Every
second message, all evening.

Four things are held here: what the reading saw is what is added back to it
(``Report.seen_bytes``, ``Runtime._counted``); a stopped server is not counted
again by the retries (``_unreturned``); an upgrade that will not start goes
back to the placement it came from; and it is not proposed again until the
card has the room it was missing (``_RefusedUpgrade``, ``_covers``).
"""

from __future__ import annotations

import pytest

import mc_broker
import mc_llm_context as ctx
import mc_llm_runtime as runtime
from test_llm_runtime import (FULL_LOAD, FakeProcess, configure, placed,  # noqa: F401
                              placed_under_the_current_plan, publish_plan, server,
                              set_free)

_GB = 1024**3


def _log(tmp_path):
    import mc_llm_paths

    log = mc_llm_paths.app_paths().logs / "llama-server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("")
    return log


def _writing_the_report(managed, monkeypatch, log, report=FULL_LOAD):
    """Every start writes llama.cpp's load report, as a real one does: 17.5 GB."""
    original = managed._new_process

    def writing():
        process = original()
        start = process.start

        def start_and_report(*args, **kwargs):
            start(*args, **kwargs)
            with log.open("a") as handle:
                handle.write(report)

        process.start = start_and_report
        return process

    monkeypatch.setattr(managed, "_new_process", writing)


class Card:
    """A card whose free reading follows the servers on it -- or does not."""

    def __init__(self, monkeypatch, gigabytes: float):
        self.free = int(gigabytes * _GB)
        monkeypatch.setattr(mc_broker, "free_vram_bytes", lambda: self.free)
        monkeypatch.setattr(mc_broker, "device_free_vram_bytes",
                            lambda index=None: self.free)


def _holding(managed, monkeypatch, card: Card, gigabytes: float):
    """Servers that take ``gigabytes`` off the card's reading while they run."""
    started: list = []
    held = int(gigabytes * _GB)

    class Holding(FakeProcess):
        def start(self, *args, **kwargs):
            super().start(*args, **kwargs)
            card.free -= held

        def stop(self):
            if self.alive:
                card.free += held
            super().stop()

    monkeypatch.setattr(managed, "_new_process", lambda: Holding(started))
    return started


# --------------------------------------------------------------------------- #
# What the reading saw is what is added back to it
# --------------------------------------------------------------------------- #


class TestTheUsersThreeNinety:
    def test_a_reading_that_never_moved_is_recorded_as_such(self, placed, server, tmp_path,
                                                             monkeypatch):
        managed, _ = server
        configure(monkeypatch, tmp_path, size_mb=64, gpu_layers="all")
        set_free(monkeypatch, 1.0)
        _writing_the_report(managed, monkeypatch, _log(tmp_path))

        managed.client()

        assert round(managed.report.observed_bytes / _GB, 1) == 17.5   # the report
        assert managed.report.seen_bytes == 0                           # the reading
        assert managed.resident_bytes() > 17 * _GB
        assert managed.counted_bytes() == 0

    def test_the_next_message_keeps_the_server_that_is_working(self, placed, server, tmp_path,
                                                               monkeypatch):
        """The whole bug. The reading never moved, so a placement priced at the
        reading plus the server's 17.5 GB was a placement for a card that does
        not exist -- and the working server was stopped to reach it."""
        managed, started = server
        configuration = configure(monkeypatch, tmp_path, size_mb=64, gpu_layers="all")
        set_free(monkeypatch, 1.0)
        _writing_the_report(managed, monkeypatch, _log(tmp_path))
        managed.client()
        first = managed._placement
        assert first.gpu_layers not in (ctx.ALL_LAYERS, 0)   # 16 of 32 blocks on 1 GB

        # The question asked before every message, and its answer.
        assert not managed._outgrown(configuration, managed.resident_bytes())
        managed.client()
        managed.client()

        assert len(started) == 1
        assert managed._placement == first

    def test_a_reading_that_saw_the_server_still_counts_all_of_it(self, placed, server,
                                                                  tmp_path, monkeypatch):
        """The other card, unchanged: the 5090's reading moved by what the server
        took, so it is all added back and a re-placement sees the whole card."""
        managed, _ = server
        configure(monkeypatch, tmp_path, gpu_layers="all")
        card = Card(monkeypatch, 20)
        _holding(managed, monkeypatch, card, 4)

        managed.client()

        assert managed.report.seen_bytes == -1
        assert managed.counted_bytes() == managed.resident_bytes() == 4 * _GB

    def test_counted_is_never_more_than_held(self, placed):
        found = runtime.Runtime()
        found.report = runtime.Report(observed_bytes=18 * _GB, seen_bytes=25 * _GB)

        assert found._counted(18 * _GB) == 18 * _GB
        assert found._counted(5 * _GB) == 5 * _GB

    def test_a_partial_reading_counts_what_it_saw(self, placed):
        found = runtime.Runtime()
        found.report = runtime.Report(observed_bytes=18 * _GB, seen_bytes=3 * _GB)

        assert found._counted(18 * _GB) == 3 * _GB


# --------------------------------------------------------------------------- #
# A stopped server is not counted again
# --------------------------------------------------------------------------- #


class TestWhatTheReadingHasNotGivenBack:
    @pytest.fixture
    def card(self, monkeypatch):
        reading = {"free": 0}
        monkeypatch.setattr(mc_broker, "device_free_vram_bytes",
                            lambda index=None: reading["free"])
        return reading

    def test_a_reading_that_caught_up_is_owed_nothing(self, card):
        card["free"] = 20 * _GB
        assert runtime._unreturned(4 * _GB, 16 * _GB, 0) == 0

    def test_a_reading_that_lags_is_owed_the_rest(self, card):
        card["free"] = 17 * _GB
        assert runtime._unreturned(4 * _GB, 16 * _GB, 0) == 3 * _GB

    def test_a_reading_that_has_not_moved_is_owed_all_of_it(self, card):
        card["free"] = 16 * _GB
        assert runtime._unreturned(4 * _GB, 16 * _GB, 0) == 4 * _GB

    def test_a_reading_that_never_saw_the_server_is_owed_nothing(self, card):
        card["free"] = 22 * _GB
        assert runtime._unreturned(0, 22 * _GB, 0) == 0

    def test_a_card_that_could_not_be_read_keeps_the_old_answer(self, card):
        card["free"] = 0
        assert runtime._unreturned(4 * _GB, 16 * _GB, 0) == 4 * _GB
        card["free"] = 20 * _GB
        assert runtime._unreturned(4 * _GB, 0, 0) == 4 * _GB


class TestARetryCountsTheStoppedServerOnce:
    def test_the_retry_after_a_restart_asks_for_less(self, placed, server, tmp_path,
                                                     monkeypatch):
        """A setting change stops a server the reading saw, the next start runs
        out of memory, and the retry is placed against the card as it now
        reads -- with the stopped server's bytes already back in it. Counted
        again, as every retry did, they cancelled the retry's headroom and the
        same placement was asked for twice."""
        managed, _ = server
        configure(monkeypatch, tmp_path, mode="auto", blocks=30)
        card = Card(monkeypatch, 17)
        _holding(managed, monkeypatch, card, 4)
        managed.client()
        assert card.free == 13 * _GB

        # Thirty named blocks rather than "all": another command line, so the
        # server is replaced whatever the card says.
        configure(monkeypatch, tmp_path, mode="auto", blocks=30, gpu_layers="30")
        attempts: list = []
        real = managed._launch

        def launch(configuration, placement, projector=None, plan=None):
            attempts.append(placement)
            if len(attempts) == 1:
                raise runtime._StartFailed("out of memory", out_of_memory=True)
            return real(configuration, placement, projector, plan)

        monkeypatch.setattr(managed, "_launch", launch)
        managed.client()

        assert len(attempts) == 2
        first, second = attempts
        assert (second.context < first.context
                or runtime._offloaded_layers(second, 30) < runtime._offloaded_layers(first, 30))


# --------------------------------------------------------------------------- #
# An upgrade that will not start
# --------------------------------------------------------------------------- #


def _refusing_the_whole_card(managed, monkeypatch, deficit: float = 2.0, once=False):
    """Starts that run out of memory whenever every block is asked for, while ``on``
    -- or only the first time, ``once``."""
    attempts: list = []
    state = {"on": True}
    real = managed._launch

    def launch(configuration, placement, projector=None, plan=None):
        attempts.append(placement)
        if once and len(attempts) > 1:
            state["on"] = False
        if state["on"] and placement.gpu_layers == ctx.ALL_LAYERS:
            raise runtime._StartFailed(
                "llama.cpp projected 26.7 GB on the card, 1.2 GB more beside it, against "
                "22.8 GB free: 5.3 GB short, so the start was stopped before the weights "
                "loaded", True, deficit=int(deficit * _GB))
        return real(configuration, placement, projector, plan)

    monkeypatch.setattr(managed, "_launch", launch)
    return attempts, state


class TestAnUpgradeThatWillNotStart:
    def _degraded(self, server, tmp_path, monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, size_mb=64, gpu_layers="all")
        set_free(monkeypatch, 1.0)
        managed.client()
        assert managed._placement.gpu_layers != ctx.ALL_LAYERS
        return managed, started

    def test_the_placement_that_was_running_is_started_again(self, placed, server, tmp_path,
                                                             monkeypatch, caplog):
        """The reply still comes, on the server that was answering a moment ago --
        not on a smaller one the ladder would have walked down to, and not on
        nothing at all -- and the log says so, with what it waits for."""
        managed, started = self._degraded(server, tmp_path, monkeypatch)
        working, signature = managed._placement, managed._signature
        set_free(monkeypatch, 20)
        attempts, _ = _refusing_the_whole_card(managed, monkeypatch)

        with caplog.at_level("INFO", logger="model_chain"):
            client = managed.client()

        assert client is not None
        assert [placement.gpu_layers == ctx.ALL_LAYERS for placement in attempts] == [True,
                                                                                    False]
        assert attempts[1] == working
        assert managed._placement == working and managed._signature == signature
        assert managed.running()
        said = [record.getMessage() for record in caplog.records
                if "is started again" in record.getMessage()]
        assert len(said) == 1, said
        assert "5.3 GB short" in said[0]
        assert "the larger one (all layers on the GPU" in said[0]
        assert said[0].endswith("is not tried again until the card has 2.0 GB more room")
        assert "Trying again with" not in caplog.text

    def test_it_is_not_tried_again_until_the_card_has_the_room(self, placed, server, tmp_path,
                                                               monkeypatch):
        managed, started = self._degraded(server, tmp_path, monkeypatch)
        set_free(monkeypatch, 20)
        attempts, refusing = _refusing_the_whole_card(managed, monkeypatch, deficit=2.0)
        managed.client()
        assert managed._refused is not None
        tried = len(attempts)

        managed.client()
        managed.client()
        assert len(attempts) == tried, "the refused upgrade was tried again"

        # A gigabyte more is not the two it was short.
        set_free(monkeypatch, 21)
        managed.client()
        assert len(attempts) == tried

        # Two more is: the card now has the room llama.cpp said was missing.
        refusing["on"] = False
        set_free(monkeypatch, 22.5)
        managed.client()
        assert len(attempts) == tried + 1
        assert managed._placement.gpu_layers == ctx.ALL_LAYERS
        assert managed._refused is None

    def test_other_settings_are_another_question(self, placed, server, tmp_path, monkeypatch):
        """The refusal belongs to the server it was refused for. A server started
        from other settings starts what its own negotiation finds, and the
        refusal is forgotten with the settings it was made under."""
        managed, _ = self._degraded(server, tmp_path, monkeypatch)
        set_free(monkeypatch, 20)
        attempts, refusing = _refusing_the_whole_card(managed, monkeypatch)
        managed.client()
        assert managed._refused is not None
        refusing["on"] = False

        configure(monkeypatch, tmp_path, size_mb=64, gpu_layers="all", context=4096)
        managed.client()

        assert managed._placement.gpu_layers == ctx.ALL_LAYERS
        assert managed._refused is None

    def test_a_settings_change_does_not_go_back(self, placed, server, tmp_path, monkeypatch):
        """Only an upgrade has a placement to go back to. A start for other
        settings that runs out of memory walks down the ladder as it always did,
        because the placement that was running answers settings nobody wants."""
        managed, _ = self._degraded(server, tmp_path, monkeypatch)
        working = managed._placement
        configure(monkeypatch, tmp_path, size_mb=64, gpu_layers="all", context=4096)
        set_free(monkeypatch, 20)
        attempts, _ = _refusing_the_whole_card(managed, monkeypatch, once=True)

        managed.client()

        assert len(attempts) == 2
        assert attempts[1] != working
        assert managed._refused is None

    def test_a_server_giving_back_what_the_plan_wants_does_not_go_back(
            self, placed, server, tmp_path, monkeypatch):
        """The other reason a running server is replaced: it holds more than the
        active plan leaves it. Going back to it would take back what the plan
        asked for, so only a larger placement found roomier counts as an
        upgrade, and this start walks down the ladder as it always did."""
        managed, _ = server
        # Automatic, so the context can give ground: a required one would be
        # refused rather than shrunk, which is another test's subject.
        configure(monkeypatch, tmp_path, mode="auto")
        set_free(monkeypatch, 3)
        publish_plan(stage_1_gb=19.3, total_gb=22.1, monkeypatch=monkeypatch)
        managed.client()
        holding = managed._placement

        # 0.5 GB left for a server holding 1.0: over, past the tolerance.
        publish_plan(stage_1_gb=21.6, total_gb=22.1, monkeypatch=monkeypatch)
        attempts: list = []
        real = managed._launch

        def launch(configuration, placement, projector=None, plan=None):
            attempts.append(placement)
            if len(attempts) == 1:
                raise runtime._StartFailed("out of memory", out_of_memory=True)
            return real(configuration, placement, projector, plan)

        monkeypatch.setattr(managed, "_launch", launch)
        managed.client()

        assert managed._why_outgrown == runtime.OUTGROWN_OVERSPEND
        assert len(attempts) == 2 and holding not in attempts
        assert managed._refused is None

    def test_why_a_server_was_outgrown_is_said(self, placed, tmp_path, monkeypatch):
        configuration = configure(monkeypatch, tmp_path)
        publish_plan(stage_1_gb=10.0, stage_2_gb=18.0, monkeypatch=monkeypatch)
        found = runtime.Runtime()
        placed_under_the_current_plan(found)
        found._placement = ctx.Placement(gpu_layers=4, context=8192, kv_type_k="f16",
                                         kv_type_v="f16", on_gpu=True)
        publish_plan(stage_1_gb=10.0, monkeypatch=monkeypatch)
        set_free(monkeypatch, 23)

        assert found._outgrown(configuration, 0)
        assert found._why_outgrown == runtime.OUTGROWN_ROOM


# --------------------------------------------------------------------------- #
# Which placements a refused one stands for
# --------------------------------------------------------------------------- #


class TestCovers:
    REFUSED = ctx.Placement(gpu_layers=ctx.ALL_LAYERS, cpu_expert_layers=ctx.NO_EXPERTS,
                            slots=6, context=65_536, on_gpu=True, draft=True)

    def test_the_same_placement(self):
        assert runtime._covers(self.REFUSED, self.REFUSED, 41)

    def test_fewer_caches_is_another_question(self):
        assert not runtime._covers(self.REFUSED.with_slots(1), self.REFUSED, 41)

    def test_experts_in_system_ram_is_another_question(self):
        wanted = ctx.Placement(gpu_layers=ctx.ALL_LAYERS, cpu_expert_layers=3, slots=6,
                               context=65_536, on_gpu=True, draft=True)
        assert not runtime._covers(wanted, self.REFUSED, 41)

    def test_a_shorter_context_is_another_question(self):
        assert not runtime._covers(self.REFUSED.with_context(32_768), self.REFUSED, 41)

    def test_without_the_draft_is_another_question(self):
        assert not runtime._covers(self.REFUSED.with_draft(False), self.REFUSED, 41)

    def test_fewer_blocks_is_another_question(self):
        wanted = ctx.Placement(gpu_layers=30, slots=6, context=65_536, on_gpu=True,
                               draft=True)
        assert not runtime._covers(wanted, self.REFUSED, 41)

    def test_off_the_card_is_another_question(self):
        assert not runtime._covers(ctx.Placement(on_gpu=False), self.REFUSED, 41)

    def test_more_of_everything_covers_it(self):
        refused = ctx.Placement(gpu_layers=ctx.ALL_LAYERS, cpu_expert_layers=3, slots=1,
                                context=32_768, on_gpu=True)
        assert runtime._covers(self.REFUSED, refused, 41)


# --------------------------------------------------------------------------- #
# Everything else that adds the running server back to a reading
# --------------------------------------------------------------------------- #


def _spying_on_negotiate(monkeypatch):
    asked: list = []
    real = runtime.negotiate

    def negotiate(*args, **kwargs):
        asked.append(kwargs.get("already_ours", 0))
        return real(*args, **kwargs)

    monkeypatch.setattr(runtime, "negotiate", negotiate)
    return asked


class TestEverythingElseCountsWhatTheReadingSaw:
    def test_a_server_on_another_card_is_no_room_on_this_one(self, placed, server, tmp_path,
                                                             monkeypatch):
        """Its bytes come back on its own card when it stops. Added to this
        card's reading they are room that is not here."""
        import dataclasses

        managed, _ = server
        on_one = dataclasses.replace(configure(monkeypatch, tmp_path, gpu_layers="all"),
                                     gpu_index=1)
        monkeypatch.setattr(runtime, "config", lambda: on_one)
        card = Card(monkeypatch, 20)
        _holding(managed, monkeypatch, card, 4)
        managed.client()
        assert managed.resident_bytes() == 4 * _GB

        configure(monkeypatch, tmp_path, gpu_layers="all")       # GPU 0
        asked = _spying_on_negotiate(monkeypatch)
        managed.client()

        assert asked and asked[0] == 0

    def test_the_plans_allowance_is_added_to_what_the_reading_saw(self, placed, monkeypatch):
        """A server the reading never saw is still on the card the plan divides
        up. Its allowance is the card as the reading has it, and nothing added
        for a server the reading already counted as free."""
        import mc_plan

        monkeypatch.setattr(mc_broker, "total_vram_bytes", lambda: 24 * _GB)
        monkeypatch.setattr(mc_broker, "device_free_vram_bytes",
                            lambda index=None: int(22.7 * _GB))
        publish_plan(stage_1_gb=20.0)
        found = runtime.Runtime()
        found._placement = ctx.Placement(gpu_layers=20, context=8192, on_gpu=True)
        monkeypatch.setattr(found, "_plan_applies", lambda configuration=None: True)
        found.report = runtime.Report(observed_bytes=3 * _GB, seen_bytes=0)
        unseen, seen = mc_plan.persistent_llm_budget(0), mc_plan.persistent_llm_budget(3 * _GB)
        assert unseen + runtime.OVERSPEND_TOLERANCE < 3 * _GB < seen   # the case that differs

        assert found._overspending(3 * _GB)

    def test_llm_studios_table_adds_back_what_the_reading_saw(self, placed, tmp_path,
                                                              monkeypatch):
        import types

        import mc_llm_studio

        configure(monkeypatch, tmp_path, gpu_layers="all")
        set_free(monkeypatch, 22)
        monkeypatch.setattr(runtime, "runtime", types.SimpleNamespace(
            resident_bytes=lambda **_: 18 * _GB, counted_bytes=lambda **_: 0,
            host_ram_bytes=lambda: 0))
        asked = _spying_on_negotiate(monkeypatch)

        mc_llm_studio._estimate_html()

        assert asked == [0]

    def test_the_wait_for_wangps_room_adds_back_what_the_reading_saw(self, placed, tmp_path,
                                                                     monkeypatch):
        import mc_wangp

        configure(monkeypatch, tmp_path, gpu_layers="all")
        monkeypatch.setattr(mc_wangp, "steps_aside", lambda configuration: True)
        monkeypatch.setattr(mc_wangp, "room_at_rest", lambda card, configuration=None: 0)
        found = runtime.Runtime()
        monkeypatch.setattr(found, "resident_bytes", lambda **_: 18 * _GB)
        found.report = runtime.Report(observed_bytes=18 * _GB, seen_bytes=0)
        asked: list = []

        def negotiate(configuration, **keywords):
            asked.append(keywords.get("already_ours"))
            return runtime.Negotiation(ctx.Placement(), None, (), True)

        monkeypatch.setattr(runtime, "negotiate", negotiate)
        found._wait_out_wangp()

        assert asked == [0]
