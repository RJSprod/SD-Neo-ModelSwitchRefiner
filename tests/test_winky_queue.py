"""WinkyUpscaler 2's line and its devices (:mod:`mc_winky_queue`, :mod:`mc_winky_runtime`).

2026-12-29: "I want model switch refiner to manage a queue of all winky upscale request, and send
them to target of my choosing ... I would like there to be a fallback logic to try to avoid running
on a device that has activity. So prefer 5090, second 3090, [then] Intel Arc, and then last CPU."
The cards are made up; the worker's process is a real one that speaks the real frames.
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
import mc_moss_ref_upscale as winky
import mc_spatial_runtime
import mc_turns
import mc_wangp
import mc_winky_queue as queue
import mc_winky_runtime as runtime

BIG, SMALL = "NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 3090"
ALL = [BIG, SMALL, "Intel Arc", "Processor"]


def card(name, index, total, free=20):
    return queue.Place(f"cuda:GPU-{index}a", "cuda", name, index, f"GPU-{index}a", total * queue.GB,
                       int(free * queue.GB))


@pytest.fixture
def machine(monkeypatch):
    """A 3090, a 5090 and an Arc, nothing working, and what each picture ran on."""
    here = types.SimpleNamespace(cards=[card(BIG, 0, 32), card(SMALL, 1, 24)], percent={}, wanted="Automatic",
                                 arc=True, ran=[], rests=[], broken={}, gate=None, answer=None)

    def start(key, kind, weights, uuid=""):
        if key in here.broken:
            raise here.broken[key]
        here.now = key
        return ""

    def tile(part):
        if here.gate is not None:
            here.gate(here.now)
        here.ran.append(here.now)
        return here.answer(part) if here.answer else part.repeat(4, 0).repeat(4, 1)

    def on_processor():
        def make(part):
            if here.gate is not None:
                here.gate("cpu")
            here.ran.append("cpu")
            return part.repeat(4, 0).repeat(4, 1)
        return make

    monkeypatch.setattr(queue, "cards", lambda: list(here.cards))
    monkeypatch.setattr(queue, "chosen", lambda: here.wanted)
    monkeypatch.setattr(queue, "_working", lambda place: here.percent.get(place.name, 0))
    monkeypatch.setattr(queue, "LOOK_AGAIN_SECONDS", 0.01)
    monkeypatch.setattr(queue, "WAIT_SECONDS", 0.01)
    monkeypatch.setattr(queue, "_resting", {})
    monkeypatch.setattr(runtime, "arc_ready", lambda: here.arc)
    monkeypatch.setattr(runtime, "start", start)
    monkeypatch.setattr(runtime, "tile", tile)
    monkeypatch.setattr(runtime, "rest", lambda *said, **more: here.rests.append((*said, more["keep"])))
    monkeypatch.setattr(winky, "on_processor", on_processor)
    monkeypatch.setattr(winky, "path", lambda: "")
    monkeypatch.setattr(mc_broker, "image_execution_domain",
                        lambda: mc_broker.cuda_execution(1, uuid="GPU-1a", name=SMALL))
    monkeypatch.setattr(mc_broker, "host_busy", lambda: False)
    monkeypatch.setattr(mc_broker, "host_ram_fits", lambda size: True)
    monkeypatch.setattr(mc_broker, "release_cached_vram", lambda: 0)
    monkeypatch.setattr(mc_wangp, "presence", lambda fresh=False: mc_wangp.Presence())
    monkeypatch.setattr(mc_wangp, "busy", lambda: None)
    monkeypatch.setattr(mc_turns, "snapshot", lambda: [])
    return here


def writing(monkeypatch, *domains):
    monkeypatch.setattr(mc_broker, "active_workloads", lambda: tuple(
        types.SimpleNamespace(domain=domain) for domain in domains))


def went(first=False):
    return queue.choose(first)[0].name


class TestWhichDevice:
    def test_nothing_working_it_is_the_card_with_the_most_memory(self, machine):
        assert went() == BIG and queue.choose() == (machine.cards[0], [])

    @pytest.mark.parametrize("wanted", ALL)
    def test_it_starts_at_the_chosen_one_and_only_goes_down(self, machine, wanted):
        machine.wanted = wanted
        for at in range(ALL.index(wanted), len(ALL)):
            assert went() == ALL[at]
            machine.percent[ALL[at]] = 90
            machine.arc = machine.arc and ALL[at] != "Intel Arc"
        assert went() == "Processor"

    def test_one_that_fails_hands_it_down_and_never_up(self, machine):
        machine.wanted = SMALL
        machine.broken["cuda:GPU-1a"] = runtime.Failed("it did not start")
        queue.run(Image.new("RGB", (64, 64), "gray"))
        assert machine.ran == ["arc"]

    def test_a_card_that_is_not_there_puts_it_on_no_other_card(self, machine):
        machine.wanted = "NVIDIA GeForce RTX 4090"
        assert queue.choose() == (queue.THE_ARC, ["NVIDIA GeForce RTX 4090: it was not found"])
        machine.arc = False
        assert went() == "Processor"

    def test_each_that_works_is_passed_over_and_the_processor_is_last(self, machine, monkeypatch):
        writing(monkeypatch, mc_broker.cuda_execution(0, uuid="GPU-0a", name=BIG))
        assert went() == SMALL
        monkeypatch.setattr(mc_broker, "host_busy", lambda: True)
        place, passed = queue.choose()
        assert place.name == "Intel Arc" and passed == [
            f"{BIG}: the language model is writing there", f"{SMALL}: Forge is making a picture there"]
        writing(monkeypatch, mc_broker.cuda_execution(0, uuid="GPU-0a"), mc_broker.sycl_execution(0))
        assert went() == "Processor"
        # Work on the processor or the Arc is no card's.
        writing(monkeypatch, mc_broker.CPU_EXECUTION, mc_broker.sycl_execution(0))
        assert went() == BIG

    def test_forges_own_card_is_not_busy_with_the_picture_that_waits_for_this(self, machine, monkeypatch):
        machine.wanted = SMALL
        machine.percent[SMALL] = 100
        monkeypatch.setattr(mc_broker, "host_busy", lambda: True)
        assert went(first=True) == SMALL and went() == "Intel Arc"
        machine.percent[BIG] = 100  # and that is said of Forge's card alone
        machine.wanted = BIG
        assert went(first=True) == SMALL

    @pytest.mark.parametrize("generating, busy, passed", [(True, None, True), (False, True, True), (False, False, False)])
    def test_wangp_and_the_voice_box(self, machine, monkeypatch, generating, busy, passed):
        monkeypatch.setattr(mc_wangp, "presence", lambda fresh=False: mc_wangp.Presence(
            available=True, running=True, generating=generating, uuid="GPU-0a"))
        monkeypatch.setattr(mc_wangp, "busy", lambda: busy)
        assert went() == (SMALL if passed else BIG)
        monkeypatch.setattr(mc_wangp, "presence", lambda fresh=False: mc_wangp.Presence())
        monkeypatch.setattr(mc_turns, "snapshot", lambda: [
            {"uuid": "GPU-0a", "active": "", "queued": []}, {"uuid": "GPU-1a", "active": "x", "queued": []}])
        assert went() == BIG
        monkeypatch.setattr(mc_turns, "snapshot", lambda: [{"uuid": "GPU-0a", "active": "", "queued": ["x"]}])
        assert went() == SMALL

    def test_what_has_just_ended_is_looked_at_again(self, machine, monkeypatch):
        seen = iter([95, 3])
        monkeypatch.setattr(queue, "_working", lambda place: next(seen))
        assert went() == BIG

    def test_one_short_of_memory_is_passed_over(self, machine, monkeypatch):
        machine.cards[0] = card(BIG, 0, 32, free=1.4)
        assert went() == SMALL
        machine.cards[0] = card(BIG, 0, 32, free=1.6)
        assert went() == BIG
        # A llama-server the driver never counted.
        monkeypatch.setattr(mc_broker, "unseen_vram_bytes", lambda card=None: queue.GB if card == 0 else 0)
        assert went() == SMALL
        # A worker that is there already needs no more.
        monkeypatch.setattr(runtime, "running", lambda key="": key == "cuda:GPU-0a")
        assert went() == BIG
        machine.wanted = "Intel Arc"
        monkeypatch.setattr(mc_broker, "host_ram_fits", lambda size: size < 2 * queue.GB)
        assert went() == "Processor"

    def test_a_waiting_generation_gives_back_what_forge_only_keeps(self, machine, monkeypatch):
        machine.wanted = SMALL
        machine.cards[1] = card(SMALL, 1, 24, free=1)

        def release():
            machine.cards[1] = card(SMALL, 1, 24, free=5)
            return 4 * queue.GB

        monkeypatch.setattr(mc_broker, "release_cached_vram", release)
        assert went() == "Intel Arc" and machine.cards[1].free == queue.GB
        assert went(first=True) == SMALL

    def test_the_arc_wants_deep_visions_openvino_and_deep_vision_idle(self, machine, monkeypatch):
        machine.cards = []
        assert went() == "Intel Arc"
        monkeypatch.setattr(mc_spatial_runtime, "working", lambda: True)
        assert went() == "Processor"
        monkeypatch.setattr(mc_spatial_runtime, "working", lambda: False)
        machine.arc = False
        assert queue.choose() == (queue.THE_PROCESSOR, [])  # nobody chose it, so nothing to say
        machine.wanted = "Intel Arc"
        assert queue.choose()[1] == ["Intel Arc: Enhanced deep vision is not set up"]

    def test_deep_vision_works_while_another_thread_has_it(self):
        assert mc_spatial_runtime.working() is False
        inside, over = threading.Event(), threading.Event()

        def look():
            with mc_spatial_runtime._lock:
                inside.set()
                over.wait(5)

        thread = threading.Thread(target=look)
        thread.start()
        inside.wait(5)
        assert mc_spatial_runtime.working() is True
        over.set()
        thread.join()
        assert mc_spatial_runtime.working() is False

    def test_one_that_cannot_be_read_is_passed_over(self, machine, monkeypatch):
        def broken(place):
            raise OSError("no driver")

        monkeypatch.setattr(queue, "_working", broken)
        assert went() == "Intel Arc"


class TestTheCards:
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

    def test_settings_offers_them_the_most_memory_first(self, found, monkeypatch):
        assert queue.names() == ["Automatic", BIG, SMALL, f"{SMALL} (2)", "Intel Arc", "Processor"]
        monkeypatch.setattr(queue, "chosen", lambda: "A card taken out")
        assert queue.names()[-1] == "A card taken out"
        assert [queue._working(place) for place in queue.cards()] == [88, 7, 0]

    def test_no_nvidia_card_is_no_error(self):
        assert queue.names() == ["Automatic", "Intel Arc", "Processor"]

    def test_it_is_a_settings_section_of_its_own(self, host):
        import model_chain  # noqa: F401 - registers them

        held = host.shared.options_templates[queue.OPT_DEVICE]
        assert held.section == ("model_chain_upscale", "Model Chain: Upscale") and held.default == "Automatic"

    def test_the_setting_is_read_each_time(self, host, monkeypatch):
        monkeypatch.setattr(host.shared.opts, queue.OPT_DEVICE, "Processor", raising=False)
        assert queue.chosen() == "Processor"
        monkeypatch.setattr(host.shared.opts, queue.OPT_DEVICE, "", raising=False)
        assert queue.chosen() == "Automatic"


PICTURE = Image.effect_noise((500, 300), 60).convert("RGB")  # two tiles
LARGE = PICTURE.resize((2000, 1200), Image.NEAREST)


class TestThePicture:
    def test_it_is_made_there_and_said(self, machine, caplog):
        named = []
        with caplog.at_level(logging.INFO, logger="model_chain"):
            made = queue.run(PICTURE, on=named.append)
        assert made.tobytes() == LARGE.tobytes() and machine.ran == ["cuda:GPU-0a"] * 2
        assert named == [BIG] and "500x300 into 2000x1200" in caplog.text and f"on the {BIG}" in caplog.text
        assert machine.rests == [(0, 0, True)]

    def test_a_card_that_fails_hands_it_on_and_is_left_alone(self, machine, caplog):
        machine.broken["cuda:GPU-0a"] = runtime.Failed("It did not start.")
        named = []
        with caplog.at_level(logging.INFO, logger="model_chain"):
            queue.run(PICTURE, on=named.append)
        assert named == [BIG, SMALL] and "It did not start." in caplog.text
        machine.broken.clear()
        assert queue.choose()[1] == [f"{BIG}: it failed there"]
        queue._resting["cuda:GPU-0a"] = time.monotonic() - 1
        assert went() == BIG

    def test_one_that_had_no_memory_left_is_asked_next_time(self, machine):
        machine.broken["cuda:GPU-0a"] = runtime.Failed("No memory.", short=True)
        named = []
        queue.run(PICTURE, on=named.append)
        assert named == [BIG, SMALL] and queue._resting == {}

    def test_nonsense_is_not_a_picture_and_that_card_is_not_asked_again(self, machine):
        bright = Image.new("RGB", (500, 300), (200, 40, 40))
        machine.answer = lambda part: numpy.zeros((part.shape[0] * 4, part.shape[1] * 4, 3), numpy.uint8)
        named = []
        made = queue.run(bright, on=named.append)
        assert named == [BIG, SMALL, "Intel Arc", "processor"]
        assert made.getpixel((900, 900)) == (200, 40, 40)
        assert set(queue._resting.values()) == {float("inf")} and [each[2] for each in machine.rests] == [False] * 3

    def test_when_the_processor_cannot_either_it_says_so(self, machine, monkeypatch):
        machine.wanted = "Processor"

        def broken():
            raise OSError("gone")

        monkeypatch.setattr(winky, "on_processor", broken)
        with pytest.raises(OSError):
            queue.run(PICTURE)
        assert queue._on == {"card": None, "cpu": None} and queue._waiting == []

    def test_a_generation_about_to_begin_on_that_card_has_its_room_back(self, machine):
        machine.wanted = SMALL
        queue.run(PICTURE, first=True)
        queue.run(PICTURE)
        machine.wanted = BIG
        queue.run(PICTURE, first=True)
        assert [each[2] for each in machine.rests] == [False, True, True]

    def test_what_a_new_worker_took_is_told_and_an_old_ones_is_kept(self, machine, monkeypatch):
        def answer(part):
            machine.cards[0] = card(BIG, 0, 32, free=19)
            return part.repeat(4, 0).repeat(4, 1)

        machine.answer = answer
        queue.run(PICTURE)
        assert machine.rests == [(0, queue.GB, True)]
        monkeypatch.setattr(runtime, "running", lambda key="": True)
        monkeypatch.setattr(runtime, "held_bytes", lambda index: 77)
        queue.run(PICTURE)
        assert machine.rests[-1] == (0, 77, True)

    def test_wangps_watch_knows_whose_it_is(self, machine, monkeypatch):
        seen = []
        machine.gate = lambda key: seen.append((mc_wangp._upscaling_on(0), mc_wangp._upscaling_on(1)))
        queue.run(PICTURE)
        assert seen == [(True, False)] * 2 and mc_wangp._upscaling_on(0) is False
        monkeypatch.setattr(runtime, "held_bytes", lambda index: 600 if index == 0 else 0)
        assert (mc_wangp._off_card(0), mc_wangp._off_card(1)) == (600, 0)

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
        monkeypatch.setattr(winky, "ready", lambda: True)
        monkeypatch.setattr(queue, "run", lambda picture, tick, **said: asked.append(said) or picture)
        winky.sharpened(PICTURE)
        winky.enlarged(PICTURE)
        assert [each["first"] for each in asked] == [True, False]


class TestTheLine:
    """Requests from several threads at once."""

    def asked(self, name, order, first=False, tick=None):
        def work():
            try:
                queue.run(PICTURE, tick, first=first, on=lambda where: order.append((name, where)))
            except winky.Stopped:
                order.append((name, "stopped"))

        waiting = len(queue._waiting)
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        until = time.monotonic() + 5
        while len(queue._waiting) == waiting and not order and time.monotonic() < until:
            time.sleep(0.002)
        return thread

    def test_one_at_a_time_in_order_and_a_waiting_generation_first(self, machine):
        gate, order = threading.Event(), []
        machine.gate = lambda key: gate.wait(5)
        threads = [self.asked("one", order)]
        while not order:
            time.sleep(0.002)
        threads += [self.asked("two", order), self.asked("three", order), self.asked("reference", order, first=True)]
        time.sleep(0.05)
        assert order == [("one", BIG)] and len(queue._waiting) == 3
        gate.set()
        for thread in threads:
            thread.join(5)
        assert [name for name, _where in order] == ["one", "reference", "two", "three"]
        assert queue._waiting == [] and not queue._firsts

    def test_one_on_the_processor_holds_nobody_from_a_card(self, machine):
        gate, order = threading.Event(), []
        machine.gate = lambda key: gate.wait(5) if key == "cpu" else None
        machine.percent = {BIG: 90, SMALL: 90}
        machine.arc = False
        slow = self.asked("slow", order)
        while not order:
            time.sleep(0.002)
        second = self.asked("second", order)
        time.sleep(0.05)
        assert order == [("slow", "processor")]  # one on the processor is enough
        machine.percent = {}
        second.join(5)
        # Whichever came free as it looked.
        assert order[1:] in ([("second", BIG)], [("second", SMALL)]) and slow.is_alive()
        gate.set()
        slow.join(5)

    def test_one_that_waits_can_be_stopped(self, machine):
        gate, order = threading.Event(), []
        machine.gate = lambda key: gate.wait(5)
        running = self.asked("one", order)
        while not order:
            time.sleep(0.002)
        told = []
        waiting = self.asked("two", order, tick=lambda done, tiles: told.append((done, tiles)) or len(told) > 2)
        waiting.join(5)
        assert order == [("one", BIG), ("two", "stopped")] and told == [(0, 2)] * 3 and queue._waiting == []
        gate.set()
        running.join(5)


WORKER = """
import sys, time
from spatial_worker.worker import read_frame, write_frame
out = sys.stdout.buffer
while True:
    frame = read_frame(sys.stdin.buffer)
    if frame is None:
        raise SystemExit(0)
    header, payload = frame
    if header["op"] == "tile":
        if header["width"] == 13:
            write_frame(out, {"ok": False, "error": "torch.OutOfMemoryError: CUDA out of memory at /home/me/x"})
        elif header["width"] == 14:
            time.sleep(30)
        else:
            write_frame(out, {"ok": True}, payload * 16)
    else:
        write_frame(out, {"ok": True, "name": "A card", "uuid": "0a", "held": 5})
"""


class TestTheWorker:
    @pytest.fixture
    def worker(self, monkeypatch):
        monkeypatch.setattr(runtime, "_command", lambda kind: [sys.executable, "-c", WORKER])
        yield
        runtime.stop()

    def test_it_starts_once_answers_and_leaves(self, worker, monkeypatch):
        assert runtime.start("cuda:GPU-0a", "cuda", "w", "GPU-0a") == "A card"
        first = runtime._process
        assert runtime.start("cuda:GPU-0a", "cuda", "w", "GPU-0a") == "A card" and runtime._process is first
        assert runtime.tile(numpy.full((2, 3, 3), 9, numpy.uint8)).shape == (8, 12, 3)
        assert runtime.running("cuda:GPU-0a") and not runtime.running("arc") and runtime.held_bytes(0) == 0
        runtime.rest(0, 700)
        assert (runtime.held_bytes(0), runtime.held_bytes(1)) == (700, 0)
        runtime.rest(0, 9 * queue.GB)
        assert runtime.held_bytes(0) == runtime.MOST_HELD
        # Another card is another process, and the first is gone before it starts.
        runtime.start("cuda:GPU-1a", "cuda", "w", "GPU-0a")
        assert first.poll() is not None and runtime.running("cuda:GPU-1a") and runtime.held_bytes(0) == 0
        last = runtime._process
        runtime.rest(1, 0, keep=False)
        assert last.poll() is not None and not runtime.running()

    def test_it_goes_by_itself_after_a_while_but_never_under_a_picture(self, worker, monkeypatch):
        monkeypatch.setattr(runtime, "KEEP_SECONDS", 0.05)
        runtime.start("a", "cuda", "w")
        runtime.rest(0, 0)
        until = time.monotonic() + 10
        while runtime.running() and time.monotonic() < until:
            time.sleep(0.01)
        assert not runtime.running()
        runtime.start("a", "cuda", "w")
        runtime.rest(0, 0)
        with runtime._lock:
            time.sleep(0.2)  # it rang, and waits for the lock
            runtime.start("a", "cuda", "w")
        time.sleep(0.2)
        assert runtime.running("a")

    def test_what_goes_wrong_is_said_with_no_path(self, worker, monkeypatch):
        runtime.start("a", "cuda", "w")
        with pytest.raises(runtime.Failed) as said:
            runtime.tile(numpy.zeros((2, 13, 3), numpy.uint8))
        assert said.value.short and "/home" not in str(said.value) and runtime.running()
        monkeypatch.setattr(runtime, "TILE_TIMEOUT", 0.2)
        with pytest.raises(runtime.Failed) as said:
            runtime.tile(numpy.zeros((2, 14, 3), numpy.uint8))
        assert not said.value.short and not runtime.running()
        with pytest.raises(runtime.Failed):
            runtime.start("b", "cuda", "w", "GPU-ff")  # it came up on another card
        assert not runtime.running()

    def test_an_nvidia_worker_sees_its_card_alone_and_the_arcs_none(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "secret")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
        held = runtime._environment("cuda", "GPU-0a")
        assert held["CUDA_VISIBLE_DEVICES"] == "GPU-0a" and "HF_TOKEN" not in held
        assert runtime._environment("arc", "")["CUDA_VISIBLE_DEVICES"] == ""
        assert runtime._command("cuda")[0] == sys.executable

    def test_the_webuis_reload_ends_it(self, worker, host):
        import model_chain

        runtime.start("a", "cuda", "w")
        model_chain._on_script_unloaded()
        assert not runtime.running()

    def test_the_real_worker_with_no_card_says_so(self):
        pytest.importorskip("torch")
        with pytest.raises(runtime.Failed) as said:
            runtime.start("a", "cuda", "w", "GPU-0a")
        assert "no NVIDIA card" in str(said.value)

    def test_the_arcs_network_is_the_authors(self, tmp_path):
        """Both at random weights, small, where OpenVINO, PyTorch and safetensors are."""
        pytest.importorskip("openvino")
        torch = pytest.importorskip("torch")
        save = pytest.importorskip("safetensors.torch").save_file
        import importlib.util
        import openvino

        from winky_worker import worker

        spec = importlib.util.spec_from_file_location("winkynet_check", winky.CODE)
        code = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(code)
        torch.manual_seed(1)
        net = code.WinkyNet(**winky.NETWORK).fuse().eval()
        torch.nn.init.normal_(net.tail.weight, std=0.05)
        save({name: each.contiguous() for name, each in net.state_dict().items()}, str(tmp_path / "w"))
        model = openvino.Core().compile_model(worker.graph(worker.tensors(str(tmp_path / "w")), 64), "CPU",
                                              {"INFERENCE_PRECISION_HINT": "f32"})
        # A smaller tile, an odd one too, is carried out to the Arc's one size and is his to its edge.
        for down, across in ((64, 64), (40, 52), (33, 27)):
            given = torch.rand(1, 3, down, across)
            with torch.inference_mode():
                wanted = net(given).clamp(0, 1).numpy()
            whole = numpy.pad(given.numpy(), ((0, 0), (0, 0), (0, 64 - down), (0, 64 - across)), mode="edge")
            made = model({0: whole, 1: worker.inside(down, across, 64)})[0]
            assert numpy.abs(made[..., :down * 4, :across * 4] - wanted).max() < 1e-3
