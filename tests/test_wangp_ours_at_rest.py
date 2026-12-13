"""The language model is not stopped for its own small overfill, and a server in system RAM is
not WanGP (docs/07 §78, round 115).

From the user's log, 2026-12-12. On their RTX 5090, WanGP sat idle at 1.0 GB with no model
loaded, and the language model was placed at the ceiling WanGP left: 28.7 of 28.8 GB. Its
first picture took a buffer the start had not measured. That left WanGP 1.9 GB of the 2.0 GB
kept for it, and the watch stopped the server in the middle of the reply and moved it to
system RAM. There its CUDA context and buffers, 2.4 GB on the card, were filed as WanGP's
("WanGP holds 3.2 GB" for the rest of the session), and the next start put seven layers'
experts in system RAM to leave room for a WanGP that did not exist. The user: "If the model
does not change, and the LLM is running on my 5090, there should have been no reloading."

Each test drives the watch (``mc_wangp.Watch.tick``) with the card's readings, as
``tests/test_wangp.py`` does: 32 GB on WanGP's card, the reserve at the user's 2 GB.
"""

from __future__ import annotations

import logging

import pytest

import mc_broker
import mc_llm_runtime as runtime
import mc_wangp
from test_resource_scope import IMAGE_CARD, OTHER_CARD, Server
from test_wangp import WANGP_UUID, move, on_wangps_card, scene  # noqa: F401

_GB = 1024**3
RESERVE_GB = 2


@pytest.fixture(params=[False, True], ids=["placed-under-the-peak", "steps-aside"])
def at_rest(request, scene, host, monkeypatch):  # noqa: F811
    """WanGP idle at 1 GB, and ours placed at the ceiling it leaves: 32 - 1 - 2 = 29 GB.

    Twice: a server placed under WanGP's peak, and one that steps aside for WanGP (a long
    required context, ``mc_wangp.steps_aside``), which the watch reads on a path of its own.
    """
    monkeypatch.setattr(mc_wangp, "steps_aside", lambda _configuration: request.param)
    host.shared.opts.set(mc_wangp.OPT_RESERVE_GB, RESERVE_GB)
    ours = scene.hold(Server(card=OTHER_CARD, holds=29 * _GB), "wangp-card")
    move(scene.readings, OTHER_CARD, free=2)  # 32 - 29 ours - 1 WanGP
    watch = mc_wangp.Watch()
    assert watch.tick() == mc_wangp.KEPT  # WanGP seen at rest: 1 GB
    return scene, ours, watch


def reply_on(card):
    """A reply being written on ``card``: the language model's turn holds its processor,
    as ``mc_llm_sessions._Gpu.acquire`` holds it for a whole request."""
    return mc_broker.workload(mc_broker.FAMILY_LLM, "a reply",
                              domain=mc_broker.cuda_execution(card))


def said(caplog, words: str) -> list:
    return [record.getMessage() for record in caplog.records if words in record.getMessage()]


KEPT_WORDS = "WanGP is at rest, so the server stays where it is"
REPLY_WORDS = "a reply is being written, so the server is looked at again when the reply ends"


class TestItsOwnBufferStopsNothing:
    def test_the_users_case_keeps_the_server_and_says_so_once(self, at_rest, caplog):
        """A message's first picture: 0.2 GB more than the start measured, with WanGP idle.
        1.8 of the 2.0 GB kept for WanGP is still free, and nothing of WanGP's wants it."""
        scene, ours, watch = at_rest
        move(scene.readings, OTHER_CARD, free=1.8)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert watch.tick() == mc_wangp.KEPT
            assert watch.tick() == mc_wangp.KEPT

        assert ours.up and not ours.stopped and not ours.calls
        assert not mc_broker.decisions()
        lines = said(caplog, KEPT_WORDS)
        assert len(lines) == 1
        assert "holds more of GPU 1 than it was placed to" in lines[0]
        assert "leaves WanGP 1.8 GB of the 2.0 GB kept for it" in lines[0]

    def test_it_is_said_again_after_the_watch_forgets(self, at_rest, caplog):
        scene, ours, watch = at_rest
        move(scene.readings, OTHER_CARD, free=1.8)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            watch.tick()
            mc_wangp.forget()
            move(scene.readings, OTHER_CARD, free=2)
            watch.tick()  # at rest again: 1 GB
            move(scene.readings, OTHER_CARD, free=1.8)
            watch.tick()

        assert len(said(caplog, KEPT_WORDS)) == 2

    def test_it_is_counted_as_ours_and_never_as_wangps_peak(self, at_rest, tmp_path):
        """Filed as WanGP's, the buffer raised WanGP's peak for the whole session, and the
        ceiling of every later start with it. Counted as ours, the next start is placed
        against the WanGP there is: the ceiling is 29 GB again once the buffer is gone."""
        scene, ours, watch = at_rest
        move(scene.readings, OTHER_CARD, free=1.8)

        seen = mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))

        assert seen.others == seen.peak == seen.rested == 1 * _GB
        assert seen.grown == 32 * _GB - int(1.8 * _GB) - 29 * _GB - 1 * _GB
        assert seen.ours == 29 * _GB + seen.grown
        assert seen.cap == 29 * _GB
        move(scene.readings, OTHER_CARD, free=2)
        assert watch.tick() == mc_wangp.KEPT
        assert mc_wangp.cap_bytes(OTHER_CARD, on_wangps_card(tmp_path)) == 29 * _GB

    def test_with_nothing_of_ours_on_the_card_every_byte_is_wangps(self, scene, host):  # noqa: F811
        host.shared.opts.set(mc_wangp.OPT_RESERVE_GB, RESERVE_GB)
        move(scene.readings, OTHER_CARD, free=31)  # WanGP at rest: 1 GB
        mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        move(scene.readings, OTHER_CARD, free=30.8)

        seen = mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))

        assert seen.ours == seen.grown == 0
        assert seen.peak == seen.others == 32 * _GB - int(30.8 * _GB)

    def test_half_the_reserve_still_free_is_enough(self, at_rest):
        scene, ours, watch = at_rest
        ours.holds = 30 * _GB
        move(scene.readings, OTHER_CARD, free=1)  # 32 - 30 ours - 1 WanGP

        assert watch.tick() == mc_wangp.KEPT
        assert ours.up and not ours.calls

    def test_more_than_an_idle_wangp_moves_is_still_wangps(self, at_rest):
        """Past :data:`mc_wangp.GROWTH_TOLERANCE` it is WanGP loading, as it always was."""
        scene, ours, watch = at_rest
        move(scene.readings, OTHER_CARD, free=1.4)  # 1.6 GB: 0.6 above its rest

        assert watch.tick() == mc_wangp.RELEASED
        assert ours.stopped
        assert any("grown into the 2.0 GB kept for it" in decision.text
                   for decision in mc_broker.decisions())


class TestAReplyIsNotCutOff:
    def test_an_overfill_that_takes_most_of_the_reserve_waits_for_the_reply(self, at_rest,
                                                                           caplog):
        """Ours holds 30.7 GB where it was placed to 29, and WanGP has 0.3 GB of its 2.0: it
        steps off -- but at the reply's end, not in the middle of it."""
        scene, ours, watch = at_rest
        ours.holds = int(30.7 * _GB)
        move(scene.readings, OTHER_CARD, free=0.3)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            with reply_on(OTHER_CARD):
                assert watch.tick() == mc_wangp.KEPT
                assert watch.tick() == mc_wangp.KEPT
                assert ours.up and not ours.calls
            assert watch.tick() == mc_wangp.RELEASED

        assert ours.stopped
        assert len(said(caplog, REPLY_WORDS)) == 1
        texts = [decision.text for decision in mc_broker.decisions()]
        assert any("holds more of GPU 1 than it was placed to" in text for text in texts)
        assert not any("grown into" in text for text in texts)

    def test_wangp_growing_into_the_reserve_does_not_wait_for_the_reply(self, at_rest):
        scene, ours, watch = at_rest
        move(scene.readings, OTHER_CARD, free=0.5)  # 2.5 GB: WanGP loading a model

        with reply_on(OTHER_CARD):
            assert watch.tick() == mc_wangp.RELEASED

        assert ours.stopped
        assert any("grown into the 2.0 GB kept for it" in decision.text
                   for decision in mc_broker.decisions())

    def test_a_reply_on_the_other_card_does_not_hold_it_there(self, at_rest):
        scene, ours, watch = at_rest
        ours.holds = int(30.7 * _GB)
        move(scene.readings, OTHER_CARD, free=0.3)

        with reply_on(IMAGE_CARD):
            assert watch.tick() == mc_wangp.RELEASED

        assert ours.stopped

    def test_a_reply_is_found_by_its_card_when_the_server_cannot_name_its_processor(
            self, scene, monkeypatch):  # noqa: F811
        def unknown(_settings):
            raise RuntimeError("no device")

        monkeypatch.setattr(runtime, "execution_domain", unknown)
        settings = Server(card=OTHER_CARD).configuration()

        with reply_on(OTHER_CARD):
            assert mc_wangp._answering_on(OTHER_CARD, settings)
        with reply_on(IMAGE_CARD):
            assert not mc_wangp._answering_on(OTHER_CARD, settings)
        assert not mc_wangp._answering_on(OTHER_CARD, settings)


class TestWhileWanGPGenerates:
    def test_the_growth_is_wangps_and_an_overfill_steps_off_reply_or_not(self, at_rest):
        """While WanGP generates, the reserve is its working room: the old rule, unchanged."""
        scene, ours, watch = at_rest
        mc_wangp._learn(WANGP_UUID)
        scene.wangp(generating=True)
        move(scene.readings, OTHER_CARD, free=1.8)
        seen = mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        assert seen.grown == 0 and seen.ours == 29 * _GB
        assert seen.others == seen.peak == 32 * _GB - int(1.8 * _GB) - 29 * _GB  # WanGP's

        with reply_on(OTHER_CARD):
            assert watch.tick() == mc_wangp.RELEASED

        assert ours.stopped
        assert any("holds more of GPU 1 than it was placed to" in decision.text
                   for decision in mc_broker.decisions())


class TestUnderWanGPsRememberedPeak:
    """WanGP generated earlier, up to 5 GB, and rests at 1 GB now; ours was placed at the
    ceiling that peak leaves: 32 - 5 - 2 = 25 GB."""

    @staticmethod
    def placed(scene, host, holds_gb):  # noqa: F811
        host.shared.opts.set(mc_wangp.OPT_RESERVE_GB, RESERVE_GB)
        ours = scene.hold(Server(card=OTHER_CARD, holds=0), "wangp-card")
        move(scene.readings, OTHER_CARD, free=27)  # WanGP at its peak: 5 GB
        mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        move(scene.readings, OTHER_CARD, free=31)  # and at rest: 1 GB
        mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))
        ours.holds = int(holds_gb * _GB)
        return ours

    def test_a_server_over_the_ceiling_only_by_its_own_buffer_stays(self, scene, host):  # noqa: F811
        ours = self.placed(scene, host, 25)
        watch = mc_wangp.Watch()
        move(scene.readings, OTHER_CARD, free=6)  # 32 - 25 ours - 1 WanGP
        assert watch.tick() == mc_wangp.KEPT
        move(scene.readings, OTHER_CARD, free=5.7)  # a picture's buffer: 0.3 GB

        assert watch.tick() == mc_wangp.KEPT

        assert ours.up and not ours.calls
        assert not mc_broker.decisions()

    def test_one_placed_above_the_ceiling_is_still_stopped(self, scene, host):  # noqa: F811
        ours = self.placed(scene, host, 25.5)
        move(scene.readings, OTHER_CARD, free=5.2)  # 25.5 ours, 1 WanGP, 0.3 grown

        assert mc_wangp.Watch().tick() == mc_wangp.RELEASED

        assert ours.stopped
        assert any("peak on GPU 1 (5.0 GB)" in decision.text
                   for decision in mc_broker.decisions())


class Away(Server):
    """A server moved to system RAM: nothing of it is ours to give back from the card (its
    ``resident_bytes`` is 0, as ``Runtime.resident_bytes`` answers for an off-card
    placement), and it still holds ``keeps`` there."""

    def __init__(self, card=OTHER_CARD, keeps=0):
        super().__init__(card=card, holds=0)
        self.keeps = keeps

    def off_card_bytes(self, *, card=mc_broker.ANY_CARD):
        return self.keeps if self.up and self.on_card(card) else 0


class TestAServerInSystemRAMIsNotWanGP:
    def test_what_it_keeps_on_the_card_is_not_filed_as_wangps(self, scene, host, tmp_path):  # noqa: F811
        """The user's 2.4 GB: WanGP held 1.0 GB and was read as 3.2 for the session."""
        host.shared.opts.set(mc_wangp.OPT_RESERVE_GB, RESERVE_GB)
        scene.hold(Away(keeps=int(2.4 * _GB)), "moved")
        move(scene.readings, OTHER_CARD, free=28.6)  # 32 - 1 WanGP - 2.4 ours, off the card

        seen = mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))

        assert seen.ours == 0
        assert abs(seen.others - 1 * _GB) <= 1 and abs(seen.peak - 1 * _GB) <= 1
        assert abs(mc_wangp.cap_bytes(OTHER_CARD, on_wangps_card(tmp_path)) - 29 * _GB) <= 1

    def test_the_watch_has_nothing_there_to_stop(self, scene, host):  # noqa: F811
        host.shared.opts.set(mc_wangp.OPT_RESERVE_GB, RESERVE_GB)
        away = scene.hold(Away(keeps=int(2.4 * _GB)), "moved")
        move(scene.readings, OTHER_CARD, free=28.6)

        assert mc_wangp.Watch().tick() == mc_wangp.STOP
        assert not away.calls and away.up

    def test_another_cards_server_is_not_taken_off_this_one(self, scene, host):  # noqa: F811
        host.shared.opts.set(mc_wangp.OPT_RESERVE_GB, RESERVE_GB)
        scene.hold(Away(card=IMAGE_CARD, keeps=int(2.4 * _GB)), "moved")
        move(scene.readings, OTHER_CARD, free=31)

        seen = mc_wangp.observe(OTHER_CARD, mc_wangp.presence(fresh=True))

        assert seen.others == 1 * _GB
