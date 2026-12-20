"""Full speed: the longest context a card runs a model at with nothing given up.

The user's words (2026-12-20): "tell me what context window I need to set in
order to ensure that I get full 5090 speed ... give me a recommendation as well
if it's not on the card." A required context that does not fit with every
expert on the card moves experts to system RAM, and a long one may leave MTP
off (docs/07 §54.10): it starts, and every reply is slower. The Setup now says
the longest length that keeps every expert and MTP on the card, offers it with
a button, and says what a file's weights would have to come under for the
required length -- naming a smaller file of the model that does. A start that
gave something up says so in the log, in counts alone.

The numbers are the real Qwen4 header and tensor table over a hole the size of
the UD-Q5_K_XL file, priced by the real estimator, as in
``test_llm_required_context.py``.
"""

from __future__ import annotations

import logging
import types
from pathlib import Path

import pytest

import mc_gguf
import mc_llm_context as ctx
import mc_llm_model_settings as settings
import mc_llm_runtime as runtime
import mc_llm_setup_panel as panel
from test_llm_qwen4_memory import MILLION
from test_llm_required_context import qwen4_config, store  # noqa: F401
from test_llm_required_context import flags  # noqa: F401
from test_llm_runtime import placed, server, set_free  # noqa: F401

_GB = 1024**3


def full_cost(configuration, tokens, *, draft=True):
    """What ``tokens`` of ``configuration`` cost the card with nothing moved:
    every expert on it, the draft and, from 131,072, the writers' room."""
    gguf = mc_gguf.describe(configuration.model)
    placement = ctx.Placement(context=tokens, kv_type_k=configuration.kv_type_k,
                              kv_type_v=configuration.kv_type_v)
    if tokens >= settings.SIDE_CACHE_FROM:
        placement = placement.with_unified_extra(settings.SIDE_CACHE_TOKENS)
    if draft:
        placement = placement.with_draft()
    return ctx.estimate(configuration.model, placement, gguf)


@pytest.fixture
def qwen4(placed, store, flags, tmp_path, monkeypatch):
    return qwen4_config(monkeypatch, tmp_path)


class TestTheLongestFullSpeedLength:
    def test_a_card_between_two_lengths_runs_the_shorter_at_full_speed(self, qwen4,
                                                                       monkeypatch):
        short = full_cost(qwen4, 131_072).total_bytes
        longer = full_cost(qwen4, 262_144).total_bytes
        assert short < longer
        set_free(monkeypatch, (short + longer) / 2 / _GB)

        found = runtime.full_speed(qwen4, draft=True)

        assert found.context == 131_072
        assert found.required == MILLION and found.target == MILLION
        assert found.short and not found.required_fits and found.draft

    def test_a_card_with_room_runs_the_required_length_at_full_speed(self, qwen4,
                                                                     monkeypatch):
        set_free(monkeypatch, full_cost(qwen4, MILLION).total_bytes / _GB + 1)

        found = runtime.full_speed(qwen4, draft=True)

        assert found.context == MILLION and found.required_fits and not found.short

    def test_no_length_at_all_when_the_weights_alone_do_not_fit(self, qwen4, monkeypatch):
        set_free(monkeypatch, 20)

        found = runtime.full_speed(qwen4, draft=True)

        assert found.context == 0 and found.short

    def test_the_draft_is_part_of_full_speed_only_where_the_start_would_build_it(
            self, qwen4, monkeypatch):
        with_draft = full_cost(qwen4, 131_072).total_bytes
        without = full_cost(qwen4, 131_072, draft=False).total_bytes
        set_free(monkeypatch, (with_draft + without) / 2 / _GB)

        assert runtime.full_speed(qwen4, draft=False).context == 131_072
        assert runtime.full_speed(qwen4, draft=True).context < 131_072

    def test_the_weights_room_is_what_is_left_after_everything_else_at_the_target(
            self, qwen4, monkeypatch):
        set_free(monkeypatch, 31.0)
        estimate = full_cost(qwen4, MILLION)
        others = estimate.total_bytes - estimate.weights_bytes

        found = runtime.full_speed(qwen4, draft=True)

        assert found.weights_bytes == estimate.weights_bytes
        assert found.weights_room == max(int(31.0 * _GB) - others, 0)

    def test_automatic_asks_about_the_longest_length_offered(self, placed, store, flags,
                                                             tmp_path, monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path, mode="auto")
        set_free(monkeypatch, 31.0)

        found = runtime.full_speed(configuration, draft=True)

        assert found.required == 0 and found.target == MILLION
        assert not found.required_fits

    def test_off_a_cuda_card_there_is_no_answer(self, placed, store, flags, tmp_path,
                                               monkeypatch):
        configuration = qwen4_config(monkeypatch, tmp_path)
        processor = runtime._replaced(configuration, device="none", gpu_layers="0",
                                      mode="cpu", compute_backend="cpu")
        set_free(monkeypatch, 31.0)

        assert runtime.full_speed(processor) is None


class TestWhatAStartGaveUp:
    def _negotiated(self, **changes):
        placement = ctx.Placement(context=MILLION)
        for name, value in changes.items():
            placement = getattr(placement, f"with_{name}")(value)
        return types.SimpleNamespace(placement=placement, draft_given_up=False)

    def test_nothing_at_full_speed(self):
        assert runtime.speed_given_up(self._negotiated()) == ""

    def test_the_experts_of_some_blocks(self):
        negotiated = self._negotiated(cpu_expert_layers=12)

        assert runtime.speed_given_up(negotiated, 41) == ("the experts of 12 of 41 blocks "
                                                          "in system RAM")

    def test_every_expert_and_mtp(self):
        negotiated = self._negotiated(cpu_expert_layers=ctx.ALL_EXPERTS)
        negotiated.draft_given_up = True

        assert runtime.speed_given_up(negotiated) == "every expert in system RAM, MTP off"

    def test_the_log_line_is_counts_alone(self, qwen4, caplog):
        negotiated = self._negotiated(cpu_expert_layers=12)
        negotiated.draft_given_up = True
        fastest = runtime.FullSpeed(context=131_072, required=MILLION, target=MILLION,
                                    draft=True, weights_bytes=int(25.9 * _GB),
                                    weights_room=int(19.4 * _GB))

        with caplog.at_level(logging.INFO, logger=runtime.logger.name):
            runtime._say_speed("", qwen4, negotiated, fastest)

        line = caplog.records[-1].getMessage().split("]: ", 1)[-1]
        assert line.startswith("not at full speed at 1,048,576 tokens -- the "
                               "experts of 12 of ")
        assert "MTP off; full speed on this card runs up to 131,072 tokens" in line
        assert "the weights would have to come under 19.4 GB (this file's are 25.9 GB)" in line
        assert Path(qwen4.model).name not in line and "Qwen4" not in line

    def test_a_start_at_full_speed_says_nothing(self, qwen4, caplog):
        with caplog.at_level(logging.INFO, logger=runtime.logger.name):
            runtime._say_speed("", qwen4, self._negotiated(), None)

        assert not caplog.records


class TestAStartSaysIt:
    def test_a_start_that_moved_experts_says_so_and_the_full_speed_length(
            self, placed, server, store, flags, tmp_path, monkeypatch, caplog):
        managed, started = server
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 31.0)

        with caplog.at_level(logging.INFO, logger=runtime.logger.name):
            managed.client()

        assert len(started) == 1 and managed.placement().context == MILLION
        lines = [record.getMessage() for record in caplog.records
                 if "not at full speed" in record.getMessage()]
        assert len(lines) == 1
        line = lines[0]
        assert "not at full speed at 1,048,576 tokens -- the experts of " in line
        assert "blocks in system RAM" in line
        assert "full speed on this card runs up to 65,536 tokens" in line
        assert "the weights would have to come under" in line
        assert Path(configuration.model).name not in line and "Qwen4" not in line

    def test_a_start_at_full_speed_says_nothing_of_it(self, placed, server, store, flags,
                                                      tmp_path, monkeypatch, caplog):
        managed, _started = server
        configuration = qwen4_config(monkeypatch, tmp_path, context=32_768)
        set_free(monkeypatch, full_cost(configuration, 32_768).total_bytes / _GB + 2)

        with caplog.at_level(logging.INFO, logger=runtime.logger.name):
            managed.client()

        assert not any("not at full speed" in record.getMessage()
                       for record in caplog.records)


class TestTheSetupSaysIt:
    def _speed(self, **fields):
        base = dict(context=131_072, required=MILLION, target=MILLION, draft=True,
                    weights_bytes=int(25.9 * _GB), weights_room=int(22.0 * _GB))
        base.update(fields)
        return runtime.FullSpeed(**base)

    def test_a_required_length_too_long_for_full_speed_is_said_with_its_cost(self):
        notes = panel._speed_notes(self._speed(), None)

        assert notes[0] == ("Full speed: every expert and MTP on the card up to 131,072 tokens. "
                            "At the required 1,048,576, experts move to system RAM or MTP is "
                            "left off, and replies are slower.")
        assert notes[1] == ("For 1,048,576 tokens at full speed the weights must come under "
                            "22.0 GB; this file's are 25.9 GB.")

    def test_a_required_length_that_runs_at_full_speed_says_so(self):
        notes = panel._speed_notes(self._speed(context=MILLION), None)

        assert notes == ["Full speed: every expert and MTP on the card up to 1,048,576 "
                         "tokens, so the required 1,048,576 runs at full speed."]

    def test_no_length_at_all(self):
        notes = panel._speed_notes(self._speed(context=0, draft=False), None)

        assert notes[0] == "Full speed (every expert on the card) fits at no length with this file."

    def test_a_cache_with_no_room_left_for_any_weights(self):
        notes = panel._speed_notes(self._speed(weights_room=0), None)

        assert notes[1] == ("At 1,048,576 tokens the cache alone leaves no room on this card "
                            "for the weights at full speed, whatever the file.")

    ROOMS = ((MILLION, int(6.0 * _GB)), (524_288, int(12.0 * _GB)),
             (262_144, int(17.0 * _GB)), (131_072, int(19.5 * _GB)),
             (65_536, int(21.0 * _GB)), (32_768, int(22.0 * _GB)))

    def _group(self, tmp_path, monkeypatch, *sizes):
        model = tmp_path / "Qwen4-UD-Q5_K_XL.gguf"
        tiers = (panel.FileChoice("q5", "UD-Q5_K_XL", int(25.9 * _GB), path=model),
                 *(panel.FileChoice(name.lower(), name, int(size * _GB))
                   for name, size in sizes))
        group = panel.Group("qwen4", "Qwen4 35B-A3B", False, tiers)
        monkeypatch.setattr(panel, "group_named", lambda name: group if name == "qwen4" else None)
        return types.SimpleNamespace(model=model, mmproj=None)

    def test_the_largest_smaller_file_that_runs_longer_is_named(self, tmp_path, monkeypatch):
        """The user's 5090: the Q5 file runs nothing at full speed beside a
        million tokens' cache, and IQ4_XS runs 131,072 -- the least given up
        in quality for the gain, ahead of a Q3 that would run 262,144."""
        configuration = self._group(tmp_path, monkeypatch, ("UD-Q4_K_XL", 23.0),
                                    ("UD-IQ4_XS", 18.6), ("UD-Q3_K_XL", 15.0))
        speed = self._speed(context=0, rooms=self.ROOMS, weights_room=int(6.0 * _GB))

        notes = panel._speed_notes(speed, configuration, "qwen4")

        assert notes[2:] == ["UD-IQ4_XS, a smaller file of this model, runs up to 131,072 "
                             "tokens at full speed here."]

    def test_a_file_that_runs_the_required_length_is_named_too(self, tmp_path, monkeypatch):
        configuration = self._group(tmp_path, monkeypatch, ("UD-IQ4_XS", 18.6),
                                    ("UD-IQ1_S", 5.5))
        speed = self._speed(context=65_536, rooms=self.ROOMS, weights_room=int(6.0 * _GB))

        notes = panel._speed_notes(speed, configuration, "qwen4")

        assert notes[2:] == [
            "UD-IQ4_XS, a smaller file of this model, runs up to 131,072 tokens at full speed "
            "here.",
            "UD-IQ1_S, a smaller file of this model, runs the required 1,048,576 tokens at full "
            "speed here."]

    def test_no_file_is_named_that_runs_no_longer(self, tmp_path, monkeypatch):
        configuration = self._group(tmp_path, monkeypatch, ("UD-Q4_K_XL", 23.0))
        speed = self._speed(context=65_536, rooms=self.ROOMS)

        assert len(panel._speed_notes(speed, configuration, "qwen4")) == 2

    def test_a_file_of_the_users_own_names_none(self, tmp_path):
        configuration = types.SimpleNamespace(model=tmp_path / "mine.gguf", mmproj=None)
        speed = self._speed(context=0, rooms=self.ROOMS)

        assert len(panel._speed_notes(speed, configuration, panel.OWN)) == 2

    def test_reach_is_the_longest_length_whose_room_holds_the_weights(self):
        speed = self._speed(rooms=self.ROOMS)

        assert speed.reach(int(18.6 * _GB)) == 131_072
        assert speed.reach(int(5.0 * _GB)) == MILLION
        assert speed.reach(int(30.0 * _GB)) == 0

    def test_use_is_offered_only_when_the_required_length_gives_something_up(self):
        place = panel.Place("card:0", "RTX 5090", "32 GB", panel.CARD, 0, 32 * _GB)

        def offered(speed):
            return panel.Plan(place, None, None, speed=speed).speed_offered

        assert offered(self._speed()) == 131_072
        assert offered(self._speed(context=MILLION)) == 0
        assert offered(self._speed(context=0)) == 0
        assert offered(self._speed(required=0)) == 0
        assert offered(None) == 0

    def test_use_requires_the_full_speed_length(self, tmp_path, monkeypatch, caplog):
        place = panel.Place("card:0", "RTX 5090", "32 GB", panel.CARD, 0, 32 * _GB)
        found = panel.Plan(place, None, None, speed=self._speed())
        chosen = []
        monkeypatch.setattr(panel, "plan", lambda *_a, **_k: found)
        monkeypatch.setattr(panel, "context_model", lambda *_a, **_k: tmp_path / "m.gguf")
        monkeypatch.setattr(settings, "set_context",
                            lambda model, tokens: chosen.append((model.name, tokens)))
        monkeypatch.setattr(panel, "full_view",
                            lambda token, group, notice="", status=None: {"notice": notice})

        with caplog.at_level(logging.INFO, logger=panel.logger.name):
            answer = panel.on_speed("cuda:0", "qwen4")

        assert chosen == [("m.gguf", 131_072)]
        notice = answer[panel.FULL_PARTS.index("notice")]
        assert "This model now requires 131,072 tokens, with every expert and MTP" in notice
        assert any("set to the full-speed length, 131,072 tokens (was 1,048,576)"
                   in record.getMessage() for record in caplog.records)
