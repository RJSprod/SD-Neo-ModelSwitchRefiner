"""Full and Shared: the language model's two sizes on WanGP's card (docs/07 §80, round 137).

The user (2026-12-17): "as soon as wan2gp needs vram that's not available, LLM should jump
into shared mode, so wan2gp only generates with vram"; "It should abandon the current
response ... a real retry at that point" with "the same cache and seed it was going to use
with full vram, just now with shared mode"; and "for return to full, i want it immediate when
there is no queue pending in wan2gp".

Mini Paint NEO's bridge 1.25.0 announces a run before it takes the card
(``minipaint_neo.wangp.starts``); a stand-in of that module stands in here, with ``pending``
saying whether WanGP has work. The card is ``tests/test_wangp.py``'s: 32 GB on GPU 1, the
reserve at 2 GB.
"""

from __future__ import annotations

import time

import pytest

import mc_broker
import mc_llm_paths
import mc_llm_sessions as sessions
import mc_wangp
from test_resource_scope import OTHER_CARD, Server
from test_wangp import WANGP_UUID, move, on_wangps_card, scene  # noqa: F401

_GB = 1024**3
RESERVE_GB = 2


class Starts:
    """Mini Paint's starts module, as ModelSwitchRefiner reads it."""

    STARTS_VERSION = 1

    def __init__(self):
        self.listeners = []
        self.busy = False
        self.known = True

    def subscribe(self, listener):
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener)

    def pending(self):
        return {"busy": self.busy, "worker": self.busy, "task_running": self.busy,
                "queue_length": 0, "forge_waiting": 0, "known": self.known}

    def start(self, model="ltx2_25"):
        self.busy = True
        for listener in list(self.listeners):
            listener({"kind": "start", "model": model, "pending": self.pending()})

    def idle(self):
        self.busy = False
        for listener in list(self.listeners):
            listener({"kind": "idle", "model": "", "pending": self.pending()})


@pytest.fixture
def starts(scene, host, monkeypatch, tmp_path):  # noqa: F811
    host.shared.opts.set(mc_wangp.OPT_RESERVE_GB, RESERVE_GB)
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(mc_wangp, "_plus_videos_waiting", lambda: 0)
    found = Starts()
    mc_wangp.use_starts(found)
    assert mc_wangp.listen()
    yield found
    mc_wangp.use_starts(None)


def full_server(scene):
    """WanGP idle at 1 GB, ours at what Full leaves: 32 - 1 - 2 = 29 GB."""
    ours = scene.hold(Server(card=OTHER_CARD, holds=29 * _GB), "wangp-card")
    move(scene.readings, OTHER_CARD, free=2)
    return ours


class TestFull:
    def test_idle_wangp_leaves_the_whole_card_less_what_it_holds(self, scene, starts, tmp_path):
        move(scene.readings, OTHER_CARD, free=31)  # WanGP at rest: 1 GB
        mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        move(scene.readings, OTHER_CARD, free=20)  # a past generation at 12 GB, now idle
        mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        move(scene.readings, OTHER_CARD, free=31)

        assert mc_wangp.cap_bytes(OTHER_CARD, on_wangps_card(tmp_path)) == 29 * _GB

    def test_an_unknown_wangp_is_the_peak_as_before(self, scene, starts, tmp_path):
        starts.known = False
        move(scene.readings, OTHER_CARD, free=20)
        mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        move(scene.readings, OTHER_CARD, free=31)

        assert mc_wangp.busy() is None
        assert mc_wangp.cap_bytes(OTHER_CARD, on_wangps_card(tmp_path)) == 18 * _GB

    def test_a_conversation_plus_video_waiting_is_wangps_work(self, scene, starts, monkeypatch):
        monkeypatch.setattr(mc_wangp, "_plus_videos_waiting", lambda: 1)
        assert mc_wangp.busy() is True


class TestAStartMovesToShared:
    def test_a_run_of_an_unknown_model_gets_the_whole_card_before_it_starts(self, scene, starts):
        ours = full_server(scene)
        starts.start("ltx2_25")
        assert ours.stopped
        assert any("about to start a run of ltx2_25" in decision.text
                   for decision in mc_broker.decisions())

    def test_a_known_models_peak_is_kept_and_a_server_under_it_stays(self, scene, starts,
                                                                    tmp_path):
        mc_wangp._note_model_peak(WANGP_UUID, "ltx2_25", 10 * _GB)
        ours = scene.hold(Server(card=OTHER_CARD, holds=19 * _GB), "wangp-card")
        move(scene.readings, OTHER_CARD, free=12)  # 32 - 19 ours - 1 WanGP

        starts.start("ltx2_25")

        assert not ours.stopped
        assert (tmp_path / mc_wangp.PEAKS_FILE).exists()

    def test_a_server_over_the_models_peak_is_stopped_at_once(self, scene, starts):
        mc_wangp._note_model_peak(WANGP_UUID, "ltx2_25", 10 * _GB)
        ours = full_server(scene)
        starts.start("ltx2_25")
        assert ours.stopped

    def test_a_reply_being_written_does_not_keep_it(self, scene, starts):
        from test_wangp_ours_at_rest import reply_on

        ours = full_server(scene)
        with reply_on(OTHER_CARD):
            starts.start("ltx2_25")
        assert ours.stopped
        assert mc_wangp.stepped_aside_since(time.monotonic() - 5)

    def test_while_busy_a_start_is_sized_to_the_models_peak(self, scene, starts, tmp_path):
        mc_wangp._note_model_peak(WANGP_UUID, "ltx2_25", 12 * _GB)
        starts.start("ltx2_25")
        move(scene.readings, OTHER_CARD, free=26)  # WanGP 6 GB so far
        assert mc_wangp.cap_bytes(OTHER_CARD, on_wangps_card(tmp_path)) == 18 * _GB

    def test_growth_under_the_peak_moves_nothing(self, scene, starts, tmp_path):
        mc_wangp._note_model_peak(WANGP_UUID, "ltx2_25", 12 * _GB)
        starts.start("ltx2_25")
        ours = scene.hold(Server(card=OTHER_CARD, holds=18 * _GB), "wangp-card")
        watch = mc_wangp.Watch()
        for wangp in (4, 8, 11, 12):
            move(scene.readings, OTHER_CARD, free=32 - 18 - wangp)
            assert watch.tick() == mc_wangp.KEPT
        assert not ours.stopped

    def test_the_peak_a_run_reaches_is_kept_for_its_model(self, scene, starts, tmp_path):
        starts.start("ltx2_25")
        move(scene.readings, OTHER_CARD, free=18)  # WanGP 14 GB
        mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        assert mc_wangp.model_peak(WANGP_UUID, "ltx2_25") == 14 * _GB
        mc_wangp.forget()
        assert mc_wangp.model_peak(WANGP_UUID, "ltx2_25") == 14 * _GB


class TestIdleGivesTheCardBack:
    def test_idle_stops_a_shared_server_and_reads_the_conversation_again(self, scene, starts,
                                                                         monkeypatch, tmp_path):
        import mc_llm_conversation_ops as ops

        grown = []
        monkeypatch.setattr(ops, "regrow", lambda: grown.append(1) or True)
        mc_wangp._note_model_peak(WANGP_UUID, "ltx2_25", 12 * _GB)
        starts.start("ltx2_25")
        assert mc_wangp.cap_bytes(OTHER_CARD, on_wangps_card(tmp_path)) == 18 * _GB
        ours = scene.hold(Server(card=OTHER_CARD, holds=18 * _GB), "wangp-card")
        move(scene.readings, OTHER_CARD, free=13)  # WanGP back at 1 GB

        starts.idle()

        assert ours.stopped and grown == [1]

    def test_a_reply_being_written_is_left_to_end_first(self, scene, starts, monkeypatch,
                                                        tmp_path):
        import mc_llm_conversation_ops as ops
        from test_wangp_ours_at_rest import reply_on

        grown = []
        monkeypatch.setattr(ops, "regrow", lambda: grown.append(1) or True)
        mc_wangp._note_model_peak(WANGP_UUID, "ltx2_25", 12 * _GB)
        starts.start("ltx2_25")
        mc_wangp.cap_bytes(OTHER_CARD, on_wangps_card(tmp_path))
        ours = scene.hold(Server(card=OTHER_CARD, holds=18 * _GB), "wangp-card")
        move(scene.readings, OTHER_CARD, free=13)

        with reply_on(OTHER_CARD):
            starts.idle()
            assert not ours.stopped
        mc_wangp.Watch().tick()
        assert ours.stopped and grown == [1]

    def test_a_server_placed_while_idle_is_not_grown(self, scene, starts, monkeypatch):
        import mc_llm_conversation_ops as ops

        grown = []
        monkeypatch.setattr(ops, "regrow", lambda: grown.append(1) or True)
        ours = full_server(scene)
        starts.idle()
        assert not ours.stopped and not grown


class TestTheReplyIsWrittenAgain:
    """The reply is written once more, from nothing, with the same request and seed."""

    def run(self, monkeypatch, attempts):
        calls = []

        def fake_client(*_args, **_kwargs):
            class Client:
                def stream_chat(self, messages, max_tokens, seed, on_text, cancel, **_rest):
                    calls.append(seed)
                    return attempts[len(calls) - 1](on_text)
            return Client()

        monkeypatch.setattr(sessions, "_client", fake_client)
        monkeypatch.setattr(sessions, "_placement_notes", lambda: [])

        class Gpu:
            def __init__(self, *a, **k):
                pass

            def acquire(self):
                return True
                yield  # noqa: unreachable - a generator

            def release(self):
                pass

        monkeypatch.setattr(sessions, "_Gpu", Gpu)
        request = sessions.ChatRequest(messages=[{"role": "user", "content": "hi"}], seed=-1)
        events = list(sessions.conversation(request, sessions.Cancellation()))
        return calls, events

    def test_a_reply_cut_for_wangp_is_written_again_with_the_same_seed(self, monkeypatch):
        def cut(on_text):
            on_text("Hal")
            mc_wangp._starts["aside_at"] = time.monotonic()
            raise ConnectionError("the server went away")

        def whole(on_text):
            on_text("Hello there")
            return "Hello there"

        mc_wangp._starts["aside_at"] = 0.0
        calls, events = self.run(monkeypatch, [cut, whole])

        kinds = [event.kind for event in events]
        assert sessions.RESTART in kinds and kinds[-1] == sessions.DONE
        assert events[-1].text == "Hello there"
        assert len(calls) == 2 and calls[0] == calls[1] and calls[0] >= 0

    def test_only_once(self, monkeypatch):
        def cut(on_text):
            mc_wangp._starts["aside_at"] = time.monotonic()
            raise ConnectionError("gone")

        mc_wangp._starts["aside_at"] = 0.0
        calls, events = self.run(monkeypatch, [cut, cut])
        assert len(calls) == 2 and events[-1].kind == sessions.FAILED

    def test_a_failure_wangp_had_no_part_in_is_not_retried(self, monkeypatch):
        def broken(on_text):
            raise ConnectionError("gone")

        mc_wangp._starts["aside_at"] = 0.0
        calls, events = self.run(monkeypatch, [broken])
        assert len(calls) == 1 and events[-1].kind == sessions.FAILED
