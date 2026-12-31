"""SeedVR2's line, its cards and its process (:mod:`mc_seedvr2_queue`, :mod:`mc_seedvr2_runtime`).

2026-12-29: "make seedVR2 nvidia gpu only, no fall back to intel arc or cpu ... if processors are busy,
than we wait! It should simply delay what ever we are doing and complete when a GPU frees up", and
"Build with unloading". Forge is on the 3090 and WanGP's card is the 5090, as in :mod:`test_turns`,
whose machine this is; here the cards' own drivers run, so what is checked is what happens.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import types

import numpy
import pytest
from PIL import Image

import mc_broker
import mc_moss_ref_upscale as upscale
import mc_seedvr2_queue as queue
import mc_seedvr2_runtime as runtime
import mc_turns
import mc_wangp
import test_turns
from test_turns import IMAGE_CARD, IMAGE_UUID, OTHER_CARD, WANGP_UUID, machine, wangp  # noqa: F401 - fixtures

GB = queue.GB
BIG, SMALL = "NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 3090"
PICTURE = Image.effect_noise((64, 48), 60).convert("RGB")
SIZE = (256, 192)
HELD = 4 * GB


@pytest.fixture
def here(machine, host, monkeypatch):  # noqa: F811
    """The two cards with SeedVR2's process made up: what it ran on, and what it is told to do."""
    found = types.SimpleNamespace(machine=machine, ran=[], percent={}, wanted="Automatic", gate=None, broken={},
                                  answer=None, on=None, network="", wants={}, state=host.shared.state, said=[], stops=[], order=[],
                                  progress=host.progress)
    monkeypatch.setattr(mc_turns, "_ensure_driver", test_turns._DRIVER)
    monkeypatch.setattr(mc_turns, "_sleep", time.sleep)
    for name in ("TICK_SECONDS", "WARM_WATCH_SECONDS"):
        monkeypatch.setattr(mc_turns, name, 0.01)
    for name, seconds in (("WAIT_SECONDS", 0.02), ("LOOK_SECONDS", 0.03), ("STEP_SECONDS", 0.005),
                          ("LOOK_AGAIN_SECONDS", 0)):
        monkeypatch.setattr(queue, name, seconds)

    def cards():
        return [queue.Place(BIG, OTHER_CARD, WANGP_UUID, 32 * GB, machine.free[OTHER_CARD]),
                queue.Place(SMALL, IMAGE_CARD, IMAGE_UUID, 24 * GB, machine.free[IMAGE_CARD])]

    def start(uuid, *files, network=runtime.UPSCALER):
        if uuid in found.broken:
            raise found.broken[uuid]
        if (found.on, found.network) != (uuid, network):
            stop()
            found.on, found.network = uuid, network
            machine.take(uuid, HELD)
            machine.log.append("load")

    def stop(why=""):
        if found.on is not None:
            machine.give(found.on, HELD)
            found.on = None
            found.stops.append(why)
            machine.log.append("gone")

    def picture(given, size, tick=None):
        found.ran.append(found.on)
        if found.gate is not None:
            found.gate(found.on)
        for done in (1, 2):
            if tick is not None and tick(done, 2):
                raise runtime.Stopped()
        if found.answer is not None:
            return found.answer(size)
        return numpy.asarray(Image.fromarray(given).resize(size, Image.NEAREST))

    monkeypatch.setattr(queue, "cards", cards)
    monkeypatch.setattr(queue, "chosen", lambda work=queue.UPSCALE: found.wants.get(work.network, found.wanted))
    monkeypatch.setattr(queue, "_working", lambda place: found.percent.get(place.uuid, 0))
    monkeypatch.setattr(upscale, "path", lambda weights: weights.file)
    monkeypatch.setattr(runtime, "start", start)
    monkeypatch.setattr(runtime, "stop", stop)
    monkeypatch.setattr(runtime, "picture", picture)

    def outline(given, boxes, tick=None):
        found.ran.append(found.on)
        found.boxes = boxes
        if tick is not None and tick(1, 2):
            raise runtime.Stopped()
        return numpy.full((256, 256), 9, numpy.float32)

    monkeypatch.setattr(runtime, "outline", outline)
    monkeypatch.setattr(runtime, "held_bytes", lambda uuid: HELD if found.on and queue._same(found.on, uuid) else 0)
    monkeypatch.setattr(runtime, "working", lambda uuid="": False)
    yield found
    assert queue._waiting == [] and queue._running is None and not queue._firsts and queue._now_on is None


class Asked(threading.Thread):
    """One request on a thread of its own."""

    def __init__(self, here, name="", **said):
        super().__init__(daemon=True)
        self.here, self.called, self.asked = here, name, said
        self.words, self.made, self.error, self.stop = [], None, None, False
        waiting = len(queue._waiting)
        self.start()
        until(lambda: len(queue._waiting) != waiting or not self.is_alive() or self.words)

    def run(self):
        try:
            self.made = queue.run(PICTURE, SIZE, lambda done, steps: self.stop, say=self.words.append, **self.asked)
            self.here.order.append(self.called)
        except BaseException as error:  # noqa: BLE001 - looked at by the test
            self.error = error

    def done(self):
        self.join(10)
        assert not self.is_alive(), self.words
        if self.error is not None:
            raise self.error
        return self.made


def until(what, seconds=5):
    limit = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < limit, "it never came"
        time.sleep(0.002)


def writing(monkeypatch, uuid=None, index=None):
    """A language model writing on the card ``uuid``, or nowhere."""
    entries = () if uuid is None else (
        mc_broker.Active(mc_broker.FAMILY_LLM, "Prompt writing", 0.0, mc_broker.cuda_execution(index, uuid=uuid)),)
    monkeypatch.setattr(mc_broker, "active_workloads", lambda: entries)


class TestWhichCard:
    def test_the_one_with_the_most_memory_and_nothing_is_moved_for_it(self, here, caplog):
        said = []
        with caplog.at_level(logging.INFO, logger="model_chain"):
            made = queue.run(PICTURE, SIZE, say=said.append)
        assert made.size == SIZE and here.ran == [WANGP_UUID]
        assert said[-1] == f"Upscaling on the {BIG}" and f"64x48 into 256x192 in" in caplog.text
        assert here.machine.moved == [] and here.on is None  # and it has left

    def test_a_working_one_is_passed_over_for_one_that_is_not(self, here, monkeypatch):
        writing(monkeypatch, WANGP_UUID, OTHER_CARD)
        here.machine.free[IMAGE_CARD] = 9 * GB
        queue.run(PICTURE, SIZE)
        assert here.ran == [IMAGE_UUID] and here.machine.moved == []

    def test_one_with_room_goes_before_one_that_would_have_to_be_cleared(self, here):
        here.machine.free = {OTHER_CARD: 2 * GB, IMAGE_CARD: 9 * GB}
        queue.run(PICTURE, SIZE)
        assert here.ran == [IMAGE_UUID] and here.machine.moved == []

    def test_a_llama_server_the_driver_never_counted_is_no_room(self, here, monkeypatch):
        monkeypatch.setattr(mc_broker, "unseen_vram_bytes", lambda card=None: 28 * GB if card == OTHER_CARD else 0)
        here.machine.free[IMAGE_CARD] = 9 * GB
        queue.run(PICTURE, SIZE)
        assert here.ran == [IMAGE_UUID]

    def test_one_chosen_by_name_is_waited_for_and_never_one_above_it(self, here, monkeypatch):
        here.wanted = SMALL
        here.machine.free[IMAGE_CARD] = 9 * GB
        here.state.job = "txt2img"  # Forge is at work there, and the 5090 is free
        asked = Asked(here)
        until(lambda: asked.words)
        time.sleep(0.1)
        assert asked.words == [f"Waiting for the {SMALL} (Forge is making a picture)"] and here.ran == []
        here.state.job = ""
        asked.done()
        assert here.ran == [IMAGE_UUID]

    def test_one_chosen_by_name_may_go_down(self, here, monkeypatch):
        here.wanted = BIG
        here.machine.free[IMAGE_CARD] = 9 * GB
        writing(monkeypatch, WANGP_UUID, OTHER_CARD)
        queue.run(PICTURE, SIZE)
        assert here.ran == [IMAGE_UUID]

    @pytest.mark.parametrize("cards, wanted, words", [
        ([], "Automatic", "needs an NVIDIA graphics card"), (None, "A card taken out", "was not found")])
    def test_with_no_card_to_wait_for_it_says_so(self, here, monkeypatch, cards, wanted, words):
        here.wanted = wanted
        if cards is not None:
            monkeypatch.setattr(queue, "cards", lambda: cards)
        with pytest.raises(runtime.Failed, match=words):
            queue.run(PICTURE, SIZE)


class TestItWaits:
    def test_for_both_and_takes_the_first_that_comes_free(self, here, monkeypatch):
        here.state.job = "txt2img"
        writing(monkeypatch, WANGP_UUID, OTHER_CARD)
        asked = Asked(here)
        until(lambda: asked.words)
        time.sleep(0.1)
        assert here.ran == [] and asked.words == [
            f"Waiting for the {BIG} (the language model is writing) or the {SMALL} (Forge is making a picture)"]
        writing(monkeypatch)
        assert asked.done().size == SIZE and here.ran == [WANGP_UUID]
        # Its place in the other card's line went with it: no picture waits for nobody.
        until(lambda: not mc_turns.snapshot())

    def test_what_comes_after_waits_for_it(self, here, monkeypatch):
        """Without a place in line, one picture after another would hold it up for good."""
        here.wanted, here.state.job = SMALL, "txt2img"
        asked = Asked(here)
        until(lambda: any(each["active"] for each in mc_turns.snapshot()))
        assert mc_turns.llm_wait_reason(mc_broker.cuda_execution(IMAGE_CARD, uuid=IMAGE_UUID)).startswith("SeedVR2")
        here.state.job = ""
        asked.done()

    def test_another_programs_work_is_waited_out_and_one_look_is_not_enough(self, here):
        here.wanted = BIG
        here.percent = {WANGP_UUID: 95, IMAGE_UUID: 95}
        asked = Asked(here)
        until(lambda: asked.words)
        assert asked.words[0].count("another program is working there") == 2 and mc_turns.snapshot() == []
        here.percent = {IMAGE_UUID: 95}
        asked.done()
        assert here.ran == [WANGP_UUID]

    def test_a_driver_that_does_not_answer_once_ends_no_wait(self, here, monkeypatch):
        here.percent = {WANGP_UUID: 95, IMAGE_UUID: 95}
        asked = Asked(here)
        until(lambda: asked.words)
        monkeypatch.setattr(queue, "cards", lambda: [])
        time.sleep(0.1)
        assert asked.is_alive()
        here.percent = {}
        asked.done()

    def test_what_has_just_ended_is_looked_at_again(self, here, monkeypatch):
        seen = iter([95, 3])
        monkeypatch.setattr(queue, "_working", lambda place: next(seen, 0))
        queue.run(PICTURE, SIZE)
        assert here.ran == [WANGP_UUID]

    def test_wangp_with_no_lease_to_ask_for_is_waited_for_too(self, here, wangp, monkeypatch):  # noqa: F811
        here.wanted = BIG
        monkeypatch.setattr(mc_wangp, "lease_request", lambda **said: None)
        monkeypatch.setattr(mc_wangp, "busy", lambda: True)
        here.state.job = "txt2img"
        asked = Asked(here)
        until(lambda: asked.words)
        time.sleep(0.1)
        assert here.ran == [] and "WanGP is working" in asked.words[0]
        monkeypatch.setattr(mc_wangp, "busy", lambda: False)
        asked.done()
        assert here.ran == [WANGP_UUID]  # it runs beside a WanGP that is idle, where there is room

    def test_it_can_be_stopped_and_leaves_no_place_in_line(self, here):
        here.wanted, here.state.job = SMALL, "txt2img"
        asked = Asked(here)
        until(lambda: asked.words)
        asked.stop = True
        with pytest.raises(runtime.Stopped):
            asked.done()
        until(lambda: not mc_turns.snapshot())
        assert here.ran == []


class TestItMakesRoom:
    def test_an_idle_image_model_is_moved_and_comes_back(self, here):
        here.wanted = SMALL
        asked = Asked(here)
        asked.done()
        assert here.ran == [IMAGE_UUID] and f"Making room on the {SMALL}" in asked.words
        assert len(here.machine.moved) == 1 and len(here.machine.armed) == 1
        assert here.machine.log == ["park", "load", "gone", "arm"] and test_turns.lock_is_free()

    def test_an_idle_language_model_goes_first_and_the_image_model_stays_where_that_is_enough(self, here, monkeypatch):
        here.wanted = SMALL

        def stopped(target, guest):
            here.machine.log.append("llm")
            here.machine.free[IMAGE_CARD] = 9 * GB

        monkeypatch.setattr(mc_turns, "_stop_idle_llm", stopped)
        queue.run(PICTURE, SIZE)
        assert here.machine.log == ["llm", "load", "gone"] and here.machine.moved == []

    def test_what_the_driver_never_counted_is_counted(self, here, monkeypatch):
        here.wanted = SMALL
        here.machine.free[IMAGE_CARD] = 9 * GB
        monkeypatch.setattr(mc_broker, "unseen_vram_bytes", lambda card=None: 5 * GB if card == IMAGE_CARD else 0)
        queue.run(PICTURE, SIZE)
        assert len(here.machine.moved) == 1

    def test_a_card_that_cannot_be_cleared_hands_it_on_and_then_says_why(self, here, monkeypatch):
        monkeypatch.setattr(mc_turns, "_stop_idle_llm", lambda target, guest: None)
        here.machine.free[OTHER_CARD] = 2 * GB
        here.machine.ram = 3 * GB
        here.machine.can_drop = False
        with pytest.raises(runtime.Failed, match="GB"):
            queue.run(PICTURE, SIZE)
        assert here.ran == [] and here.machine.moved == []
        here.machine.ram = 60 * GB
        queue.run(PICTURE, SIZE)
        assert here.ran == [IMAGE_UUID]


class TestAReference:
    """MOSS Ref Fast asks from inside Forge's own generation."""

    @pytest.fixture
    def generating(self, here, monkeypatch):
        here.state.job = "txt2img"
        here.percent[IMAGE_UUID] = 100
        monkeypatch.setattr(here.progress, "current_task", "task(1)")
        here.wanted = SMALL
        return here

    def test_forges_own_card_is_not_busy_with_the_picture_that_waits_for_this(self, generating):
        asked = Asked(generating, first=True)
        asked.done()
        assert generating.ran == [IMAGE_UUID]
        # Its model is kept in system RAM, never dropped under it, and is not warmed beside it.
        assert [how for how, _why in generating.machine.moved] == ["ram"] and generating.machine.armed == []
        assert generating.on is None

    def test_without_that_it_waits(self, generating):
        asked = Asked(generating)
        until(lambda: asked.words)
        time.sleep(0.05)
        assert generating.ran == []
        asked.stop = True
        with pytest.raises(runtime.Stopped):
            asked.done()

    def test_its_process_never_stays_under_the_generation_even_for_another(self, generating):
        gate = threading.Event()
        generating.gate = lambda uuid: gate.wait(5)
        first = Asked(generating, first=True)
        until(lambda: generating.ran)
        second = Asked(generating)
        gate.set()
        first.done()
        assert generating.on is None
        second.stop = True
        with pytest.raises(runtime.Stopped):
            second.done()

    def test_it_goes_before_one_that_waits_for_the_generation(self, generating):
        guest = test_turns.speaker(generating.machine)
        speech = test_turns.ask()
        until(lambda: speech.phase == mc_turns.CLEARING)
        Asked(generating, first=True).done()
        assert generating.ran == [IMAGE_UUID] and speech.phase in (mc_turns.QUEUED, mc_turns.CLEARING)
        assert guest.held == {} and generating.on is None  # nor does it stay for the one after it
        speech.cancel()

    def test_its_image_model_is_never_dropped_under_it(self, generating, monkeypatch):
        """Settings may say that a model comes back from its recipe: this one has no way back."""
        monkeypatch.setattr(mc_turns, "image_return_mode", lambda: mc_turns.RETURN_RECIPE)
        Asked(generating, first=True).done()
        assert [how for how, _why in generating.machine.moved] == ["ram"]

    def test_the_other_card_is_busy_with_what_works_there(self, generating):
        generating.wanted = "Automatic"
        generating.percent[WANGP_UUID] = 95
        Asked(generating, first=True).done()
        assert generating.ran == [IMAGE_UUID]

    def test_nor_does_it_wait_for_an_upscale_that_waits_for_the_generation(self, generating):
        waiting = Asked(generating, "upscale")
        until(lambda: any(each["active"] for each in mc_turns.snapshot()))
        Asked(generating, "reference", first=True).done()
        assert generating.order == ["reference"]
        generating.state.job, generating.progress.current_task = "", None
        generating.percent.clear()
        waiting.done()
        assert generating.order == ["reference", "upscale"]


class TestThePicture:
    def test_a_card_that_fails_hands_it_on(self, here, caplog):
        here.broken[WANGP_UUID] = runtime.Failed("It did not start.")
        here.machine.free[IMAGE_CARD] = 9 * GB
        with caplog.at_level(logging.INFO, logger="model_chain"):
            queue.run(PICTURE, SIZE)
        assert here.ran == [IMAGE_UUID] and "It did not start." in caplog.text
        here.broken.clear()
        queue.run(PICTURE, SIZE)
        assert here.ran[-1] == WANGP_UUID  # it is asked again next time

    def test_when_every_card_failed_it_says_so_and_waits_no_more(self, here):
        here.machine.free[IMAGE_CARD] = 9 * GB
        here.answer = lambda size: numpy.zeros((size[1], size[0], 3), numpy.uint8)
        with pytest.raises(runtime.Failed, match="not the picture"):
            queue.run(PICTURE, SIZE)
        assert here.ran == [WANGP_UUID, IMAGE_UUID]

    def test_one_at_a_time_in_order_a_waiting_generation_first_and_loaded_once(self, here):
        gate = threading.Event()
        here.gate = lambda uuid: gate.wait(5)
        asked = [Asked(here, "one")]
        until(lambda: here.ran)
        asked += [Asked(here, "two"), Asked(here, "three"), Asked(here, "reference", first=True)]
        time.sleep(0.05)
        assert len(here.ran) == 1 and asked[1].words == ["Waiting for the picture before this one"]
        gate.set()
        for each in asked:
            each.done()
        assert here.order == ["one", "reference", "two", "three"]
        assert here.machine.log.count("load") == 1 and here.on is None

    def test_kept_for_one_that_is_called_off_it_leaves_all_the_same(self, here):
        gate = threading.Event()
        here.gate = lambda uuid: gate.wait(5)
        first = Asked(here)
        until(lambda: here.ran)
        second = Asked(here)
        second.stop = True
        first.stop = False
        gate.set()
        first.done()
        with pytest.raises(runtime.Stopped):
            second.done()
        until(lambda: here.on is None)

    def test_stopped_under_way(self, here):
        gate = threading.Event()
        here.gate = lambda uuid: gate.wait(5)
        asked = Asked(here)
        until(lambda: here.ran)
        asked.stop = True
        gate.set()
        with pytest.raises(runtime.Stopped):
            asked.done()
        assert here.on is None

    def test_wangps_watch_knows_whose_it_is(self, here):
        seen = []
        here.gate = lambda uuid: seen.append((mc_wangp._upscaling_on(OTHER_CARD), mc_wangp._upscaling_on(IMAGE_CARD)))
        queue.run(PICTURE, SIZE)
        assert seen == [(True, False)] and mc_wangp._upscaling_on(OTHER_CARD) is False

    def test_the_watch_does_not_read_a_card_while_a_picture_is_upscaled_on_it(self, monkeypatch):
        read = []
        found = mc_wangp.Presence(available=True, running=True, uuid="GPU-0a")
        for name, answer in (("enabled", True), ("presence", found), ("_our_cards", [(0, None), (1, None)]),
                             ("is_wangps_card", True), ("_grow_back", None)):
            monkeypatch.setattr(mc_wangp, name, lambda *_, answer=answer, **__: answer)
        monkeypatch.setattr(mc_wangp, "observe", lambda card, seen: read.append(card))
        monkeypatch.setattr(queue, "_now_on", 0)
        assert mc_wangp.Watch().tick() == mc_wangp.KEPT and read == [1]

    def test_a_reference_is_a_waiting_generations(self, monkeypatch):
        asked = []
        monkeypatch.setattr(upscale, "ready", lambda: True)
        monkeypatch.setattr(queue, "run", lambda picture, size, tick, **said: asked.append((size, said["first"])) or picture)
        upscale.sharpened(PICTURE, (100, 80))
        upscale.enlarged(PICTURE)
        assert asked == [((100, 80), True), ((256, 192), False)]


    def test_never_more_than_a_megapixel_goes_in(self, monkeypatch):
        """2026-12-31: "if we try to pass in a image greater that 1mp, then it would be down scaled"."""
        asked = []
        monkeypatch.setattr(upscale, "ready", lambda: True)
        monkeypatch.setattr(queue, "run", lambda picture, size, *_, **__: asked.append((picture.size, size)) or picture)
        for size in ((4000, 3000), (1025, 1024), (6000, 500)):
            upscale.enlarged(Image.new("RGB", size))
            (wide, tall), made = asked.pop()
            assert 0.99 * upscale.MOST < wide * tall <= upscale.MOST and made == (wide * 4, tall * 4)
            assert wide / tall == pytest.approx(size[0] / size[1], rel=0.01)
        # A reference read at more than that comes out at its own size all the same.
        upscale.sharpened(Image.new("RGB", (1440, 1072)), (1440, 1072))
        (wide, tall), made = asked.pop()
        assert wide * tall <= upscale.MOST and made == (1440, 1072)
        upscale.enlarged(Image.new("RGB", (1024, 1024)))
        assert asked.pop()[0] == (1024, 1024)


class TestSam2:
    """2026-12-31: "Can we run the same rules as seedvr2 where I can choose and have fall back? Follow the
    same rules". The same line and the same process, with a card of its own choosing."""

    BOXES = [(10, 10, 30, 30)]

    def outlined(self, here, **said):
        import mc_sam2

        return mc_sam2.outlined(PICTURE, self.BOXES, **said)

    @pytest.fixture(autouse=True)
    def its_folder(self, here, tmp_path, monkeypatch):
        import mc_sam2

        monkeypatch.setattr(mc_sam2, "folder", lambda: str(tmp_path))

    def test_it_takes_the_card_with_the_most_memory_and_leaves_it(self, here):
        said = []
        assert self.outlined(here, say=said.append).size == PICTURE.size
        assert here.ran == [WANGP_UUID] and here.boxes == self.BOXES and here.network == "sam2"
        assert said[-1] == f"Tracing its outline on the {BIG}" and here.on is None and here.machine.moved == []

    def test_it_has_a_choice_of_its_own_and_never_goes_above_it(self, here):
        here.wants = {"sam2": SMALL}
        here.machine.free[IMAGE_CARD] = 9 * GB
        self.outlined(here)
        queue.run(PICTURE, SIZE)
        assert here.ran == [IMAGE_UUID, WANGP_UUID]

    def test_a_working_card_is_passed_over_for_one_with_less_memory(self, here, monkeypatch):
        writing(monkeypatch, WANGP_UUID, OTHER_CARD)
        here.machine.free[IMAGE_CARD] = 9 * GB
        self.outlined(here)
        assert here.ran == [IMAGE_UUID]

    def test_it_waits_while_every_card_works(self, here, monkeypatch):
        here.wants, here.state.job, said, made = {"sam2": SMALL}, "txt2img", [], []
        asked = threading.Thread(target=lambda: made.append(self.outlined(here, say=said.append)), daemon=True)
        asked.start()
        until(lambda: said)
        time.sleep(0.05)
        assert said == [f"Waiting for the {SMALL} (Forge is making a picture)"] and here.ran == []
        assert mc_turns.llm_wait_reason(mc_broker.cuda_execution(IMAGE_CARD, uuid=IMAGE_UUID)).startswith("SAM2")
        assert mc_turns._display(queue.GUEST) == "SAM2"
        here.state.job = ""
        asked.join(10)
        assert here.ran == [IMAGE_UUID] and made

    def test_it_moves_nothing_where_its_own_few_gigabytes_are_free(self, here):
        """SeedVR2 would have the image model moved for it there."""
        here.wants = {"sam2": SMALL}
        here.machine.free[IMAGE_CARD] = 4 * GB
        self.outlined(here)
        assert here.ran == [IMAGE_UUID] and here.machine.moved == []
        here.machine.free[IMAGE_CARD] = 1 * GB
        self.outlined(here)
        assert len(here.machine.moved) == 1

    def test_it_stands_in_the_one_line_with_the_upscales(self, here):
        gate = threading.Event()
        here.gate = lambda uuid: gate.wait(5)
        first = Asked(here)
        until(lambda: here.ran)
        said = []
        asked = threading.Thread(target=lambda: self.outlined(here, say=said.append), daemon=True)
        asked.start()
        until(lambda: said)
        assert said == ["Waiting for the picture before this one"]
        gate.set()
        first.done()
        asked.join(10)
        assert here.ran == [WANGP_UUID] * 2 and here.machine.log == ["load", "gone", "load", "gone"]

    def test_a_cancel_ends_it(self, here):
        with pytest.raises(runtime.Stopped):
            self.outlined(here, tick=lambda done, steps: True)
        assert here.on is None and here.ran == []
        until(lambda: not mc_turns.snapshot())  # the card is handed back
        with pytest.raises(runtime.Stopped):  # under way too
            self.outlined(here, tick=lambda done, steps: done == 1)
        assert here.on is None and here.ran == [WANGP_UUID]


class TestTheSetting:
    @pytest.fixture
    def found(self, monkeypatch):
        from prompt_master.inference import device_detection

        def gpu(index, name, total):
            return types.SimpleNamespace(physical_index=index, uuid=f"GPU-{index}a", name=name, memory_total_mb=total,
                                         memory_free_mb=1000)

        monkeypatch.setattr(device_detection, "detect_gpus",
                            lambda timeout=0: [gpu(0, SMALL, 24576), gpu(1, BIG, 32607), gpu(2, SMALL, 24576)])
        monkeypatch.setattr(device_detection, "_query",
                            lambda fields, timeout: [["GPU-0a", "7"], ["GPU-1a", "88"], ["GPU-2a", "[N/A]"]])

    def test_it_offers_the_nvidia_cards_the_most_memory_first(self, found, monkeypatch):
        assert queue.names() == ["Automatic", BIG, SMALL, f"{SMALL} (2)"]
        monkeypatch.setattr(queue, "chosen", lambda *_: "A card taken out")
        assert queue.names()[-1] == "A card taken out"
        assert [queue._working(place) for place in queue.cards()] == [88, 7, 0]
        monkeypatch.setattr(queue, "chosen", lambda *_: SMALL)
        assert [place.name for place in queue.allowed()] == [SMALL, f"{SMALL} (2)"]

    def test_no_nvidia_card_is_no_error_on_the_page(self):
        assert queue.names() == ["Automatic"]

    def test_sam2_has_one_beside_it_and_the_processor_as_well(self, found, host, monkeypatch):
        import model_chain  # noqa: F401 - registers them

        held = host.shared.options_templates[queue.OPT_OUTLINES]
        assert held.section == queue.SECTION and held.default == "Automatic" and held.label == "Run SAM2 on"
        assert queue.names(queue.OUTLINE) == ["Automatic", BIG, SMALL, f"{SMALL} (2)", "Processor"]
        monkeypatch.setattr(host.shared.opts, queue.OPT_OUTLINES, "Processor", raising=False)
        assert queue.chosen(queue.OUTLINE) == "Processor" and queue.chosen() == "Automatic"

    def test_it_is_a_settings_section_of_its_own(self, host):
        import model_chain  # noqa: F401 - registers them

        held = host.shared.options_templates[queue.OPT_DEVICE]
        assert held.section == ("model_chain_upscale", "Model Chain: Upscale") and held.default == "Automatic"

    @pytest.mark.parametrize("saved, read", [
        ("Intel Arc", "Automatic"), ("Processor", "Automatic"), ("", "Automatic"), (SMALL, SMALL)])
    def test_what_winky_could_run_on_and_this_cannot_is_automatic(self, host, monkeypatch, saved, read):
        monkeypatch.setattr(host.shared.opts, queue.OPT_DEVICE, saved, raising=False)
        assert queue.chosen() == read
        monkeypatch.setitem(host.shared.opts.data, queue.OPT_DEVICE, saved)
        queue.settings(host.shared)
        assert host.shared.opts.data[queue.OPT_DEVICE] == (read if saved else "")


WORKER = """
import struct, sys, time
from spatial_worker.worker import read_frame, write_frame
out = sys.stdout.buffer
while True:
    frame = read_frame(sys.stdin.buffer)
    if frame is None:
        raise SystemExit(0)
    header, payload = frame
    if header["op"] == "picture":
        if header["width"] == 13:
            write_frame(out, {"ok": False, "error": "torch.OutOfMemoryError: CUDA out of memory at /home/me/x"})
            continue
        if header["width"] == 15:
            write_frame(out, {"ok": False, "error": "OSError: no such file /home/me/x"})
            continue
        if header["width"] == 14:
            time.sleep(30)
        for done in (1, 2, 3):
            write_frame(out, {"ok": True, "done": done, "steps": 3, "held": 70 + done})
            if read_frame(sys.stdin.buffer)[0]["op"] == "stop":
                write_frame(out, {"ok": True, "stopped": True})
                break
        else:
            write_frame(out, {"ok": True, "made": True, "held": 9}, bytes(header["across"] * header["down"] * 3))
    elif header["op"] == "outline":
        write_frame(out, {"ok": True, "done": 1, "steps": 1})
        read_frame(sys.stdin.buffer)
        sure = float("nan") if header["width"] == 13 else float(len(header["boxes"]))
        write_frame(out, {"ok": True, "made": True}, struct.pack("16f", *[sure] * 16))
    else:
        write_frame(out, {"ok": True, "name": "A card", "uuid": "0a", "held": 5})
"""


class TestTheProcess:
    @pytest.fixture
    def worker(self, monkeypatch):
        monkeypatch.setattr(runtime, "_command", lambda: [sys.executable, "-c", WORKER])
        yield
        runtime.stop()

    def test_it_starts_once_answers_and_leaves(self, worker):
        runtime.start("GPU-0a", "t", "a")
        first = runtime._process
        runtime.start("GPU-0a", "t", "a")
        assert runtime._process is first and runtime.held_bytes("GPU-0a") == 5 and runtime.held_bytes("GPU-1a") == 0
        seen = []
        given = numpy.full((2, 3, 3), 9, numpy.uint8)
        made = runtime.picture(given, (12, 8), lambda done, steps: seen.append((done, steps, runtime.working("GPU-0a"))))
        assert made.shape == (8, 12, 3) and seen == [(1, 3, True), (2, 3, True), (3, 3, True)]
        assert runtime.held_bytes("GPU-0a") == 9 and not runtime.working()
        runtime.stop()
        assert first.poll() is not None and not runtime.running() and runtime.held_bytes("GPU-0a") == 0

    def test_another_network_is_another_process(self, worker):
        runtime.start("GPU-0a", "t", "a")
        first = runtime._process
        runtime.start("GPU-0a", "w", network=runtime.OUTLINER)
        assert runtime._process is not first and first.poll() is not None and runtime.label() == "SAM2"
        found = runtime.outline(numpy.zeros((2, 3, 3), numpy.uint8), [(0, 0, 1, 1)] * 2)
        assert found.shape == (4, 4) and (found == 2).all()
        with pytest.raises(runtime.Failed, match="no outline"):
            runtime.outline(numpy.zeros((2, 13, 3), numpy.uint8), [(0, 0, 1, 1)])

    def test_the_largest_picture_does_not_take_long_to_come_back(self, worker):
        runtime.start("GPU-0a", "t", "a")
        began = time.monotonic()
        assert runtime.picture(numpy.zeros((2, 3, 3), numpy.uint8), (4096, 4096)).shape == (4096, 4096, 3)
        assert time.monotonic() - began < 2

    def test_a_picture_is_stopped_between_two_steps_and_the_next_is_made(self, worker):
        runtime.start("GPU-0a", "t", "a")
        given = numpy.zeros((2, 3, 3), numpy.uint8)
        with pytest.raises(runtime.Stopped):
            runtime.picture(given, (12, 8), lambda done, steps: done == 2)
        assert runtime.running() and runtime.picture(given, (4, 4)).shape == (4, 4, 3)

    def test_what_goes_wrong_is_said_with_no_path(self, worker, monkeypatch):
        runtime.start("GPU-0a", "t", "a")
        with pytest.raises(runtime.Failed, match="ran out of memory"):
            runtime.picture(numpy.zeros((2, 13, 3), numpy.uint8), (4, 4))
        with pytest.raises(runtime.Failed) as said:
            runtime.picture(numpy.zeros((2, 15, 3), numpy.uint8), (4, 4))
        assert "/home" not in str(said.value) and runtime.running()
        monkeypatch.setattr(runtime, "STEP_TIMEOUT", 0.2)
        monkeypatch.setattr(runtime, "STOP_TIMEOUT", 0.2)
        with pytest.raises(runtime.Failed, match="stopped answering"):
            runtime.picture(numpy.zeros((2, 14, 3), numpy.uint8), (4, 4))
        assert not runtime.running() and runtime.held_bytes("GPU-0a") == 0
        with pytest.raises(runtime.Failed, match="another card"):
            runtime.start("GPU-ff", "t", "a")
        assert not runtime.running()

    def test_it_sees_its_card_alone_and_no_token(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "secret")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
        held = runtime._environment("GPU-0a")
        assert held["CUDA_VISIBLE_DEVICES"] == "GPU-0a" and "HF_TOKEN" not in held
        assert runtime._command()[0] == sys.executable

    def test_the_webuis_reload_ends_it(self, worker, host):
        import model_chain

        runtime.start("GPU-0a", "t", "a")
        model_chain._on_script_unloaded()
        assert not runtime.running()

    def test_the_real_worker_with_no_card_says_so(self):
        if pytest.importorskip("torch").cuda.is_available():
            pytest.skip("there is a card")
        with pytest.raises(runtime.Failed, match="no NVIDIA card"):
            runtime.start("GPU-0a", "t", "a")


class TestTheNetwork:
    """``vendor/seedvr2/still.py``, as far as it goes without its weights (docs/31 §15)."""

    @pytest.fixture
    def still(self):
        pytest.importorskip("torch")
        from seedvr2_worker import worker

        return worker.network()

    def test_the_steps_it_says_are_counted_from_the_size(self, still):
        assert still.steps(640, 640) == 35 and still.steps(4096, 4096) > still.steps(1024, 1024)

    def test_tiles_reach_both_ends_and_share_what_is_blended(self, still):
        for length in (1, 1023, 1024, 1025, 2000, 4096):
            at = still.starts(length, 1024, 128)
            assert at[0] == 0 and at[-1] + min(1024, length) == length
            assert all(0 < b - a <= 1024 - 128 for a, b in zip(at, at[1:]))

    def test_what_is_vendored_says_where_it_is_from(self):
        from pathlib import Path

        beside = Path(__file__).parent.parent / "vendor" / "seedvr2"
        assert "f7362118d67db1045f4374428a0f5c814c7d0b7a" in (beside / "README.md").read_text(encoding="utf-8")
        assert "Apache License" in (beside / "LICENSE").read_text(encoding="utf-8")
