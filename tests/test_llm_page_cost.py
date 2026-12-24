"""What a press in LLM Studio costs the page, and what it waits for (2026-12-24: "it is
so slow, the UI chugs in this tab"; docs/07 §95.6)."""
import json
import logging
import shutil
import subprocess
import threading
import time

import pytest

import mc_llm_runtime
import mc_llm_setup
import mc_llm_setup_panel as setup_panel
import mc_llm_studio as studio
import mc_llm_ui as ui
from test_llm_panels import _built, _by_id, views_in


@pytest.fixture(autouse=True)
def _data(tmp_path, monkeypatch):
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)


def _event(**kwargs):
    return kwargs


class TestTogether:
    def test_every_part_is_drawn_by_its_own_view_from_its_own_inputs(self):
        who, thread, a, b, c = object(), object(), object(), object(), object()

        joined = ui.together(_event, (lambda x, y: [x, y], [who, thread], [a, b]),
                             (lambda y: "c" + y, [thread], [c]))

        assert joined["inputs"] == [who, thread] and joined["outputs"] == [a, b, c]
        assert joined["queue"] is False
        assert joined["fn"]("Ada", "7") == ("Ada", "7", "c7")

    def test_a_view_that_fails_costs_its_own_part_alone_and_is_in_the_log(self, caplog):
        a, b = object(), object()

        def broken():
            raise RuntimeError("no")

        joined = ui.together(_event, (broken, [], [a]), (lambda: "b", [], [b]))
        with caplog.at_level(logging.ERROR, logger="model_chain"):
            first, second = joined["fn"]()

        assert ui._changes_nothing(first) and second == "b"
        assert "broken" in caplog.text and "RuntimeError" in caplog.text

    def test_a_part_two_views_write_takes_the_later_unless_it_says_nothing(self):
        import gradio as gr

        head = object()
        assert ui.together(_event, (lambda: "x", [], [head]),
                           (lambda: "y", [], [head]))["fn"]() == "y"
        assert ui.together(_event, (lambda: "x", [], [head]),
                           (lambda: gr.update(), [], [head]))["fn"]() == "x"

    def test_a_view_that_draws_nothing_is_still_run(self):
        told, a = [], object()
        joined = ui.together(_event, (told.append, [a], []), (lambda: "a", [], [a]))

        assert joined["fn"]("chat") == "a" and told == ["chat"]

    def test_a_view_answering_the_wrong_number_of_parts_leaves_them(self):
        a, b, c = object(), object(), object()
        joined = ui.together(_event, (lambda: ["one"], [], [a, b]), (lambda: "c", [], [c]))

        first, second, third = joined["fn"]()
        assert ui._changes_nothing(first) and ui._changes_nothing(second) and third == "c"


class TestTheEventsOfAPress:
    def test_the_pop_up_opens_on_two_events(self, monkeypatch):
        clicks = [kwargs for kind, kwargs in _by_id(_built(monkeypatch), "to-conversation")._callbacks
                  if kind == "click"]

        assert len(clicks) == 2
        assert clicks[0]["fn"].__name__ == "_open_conversation"
        assert len(views_in(clicks[1])) == 10

    def test_what_follows_a_thread_or_a_character_is_one_event(self, monkeypatch):
        built = _built(monkeypatch)
        for name in ("who", "delete-thread", "thread-now", "new-thread"):
            for dependency in _by_id(built, name)._dependencies:
                assert len(dependency.chained) <= 1, name

    def test_a_change_of_workspace_is_the_pages_own_answer_and_one_event(self, monkeypatch):
        modes = _radio(monkeypatch)
        changes = [kwargs for kind, kwargs in modes._callbacks if kind == "change"]

        assert len(changes) == 2
        assert changes[0]["fn"] is None and changes[0]["js"]
        assert [fn.__name__ for fn, _, _ in views_in(changes[1])] == [
            "_switch", "_on_mode", "_publish_mode", "on_refresh"]


def _radio(monkeypatch):
    import gradio as gr

    made = []
    real = gr.Radio.__init__

    def init(self, *args, **kwargs):
        real(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(gr.Radio, "__init__", init)
    studio._build()
    return next(one for one in made if getattr(one, "elem_id", "") == ui.ident("mode"))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
class TestThePagesOwnAnswer:
    @pytest.mark.parametrize("chosen", [value for _, value in studio.MODES])
    def test_it_is_what_the_server_answers(self, chosen):
        script = f"console.log(JSON.stringify(({studio._show_workspace_js(3)})({chosen!r})))"
        said = json.loads(subprocess.run(["node", "-"], input=script, text=True,
                                         capture_output=True, check=True).stdout)
        count = len(studio.MODES)

        assert [one["visible"] for one in said[:count]] == [
            value == chosen for _, value in studio.MODES]
        assert said[count]["visible"] is (chosen != "chat")
        assert said[count + 1] == studio._mode_title(chosen)
        assert [one["visible"] for one in said[count + 2:]] == [False] * 3
        assert {one["__type__"] for one in said if isinstance(one, dict)} == {"update"}

    def test_it_writes_no_state(self, monkeypatch):
        """A State is the server's: what the page answers for one goes nowhere."""
        modes = _radio(monkeypatch)
        written = next(kwargs for kind, kwargs in modes._callbacks
                       if kind == "change" and kwargs.get("js"))["outputs"]

        assert "State" not in {type(one).__name__ for one in written}


@pytest.fixture
def loading():
    """The runtime's lock held by another thread, as a model's start holds it."""
    runtime = mc_llm_runtime.runtime
    held, done = threading.Event(), threading.Event()

    def start():
        with runtime._lock:
            held.set()
            done.wait(20)

    thread = threading.Thread(target=start, daemon=True)
    thread.start()
    assert held.wait(5)
    yield
    done.set()
    thread.join(5)


class TestAModelBeingLoaded:
    def test_the_setup_is_drawn_without_waiting_for_it_and_says_so(self, loading):
        began = time.monotonic()
        drawn = setup_panel.full_view()

        assert time.monotonic() - began < 5
        assert "being loaded or moved" in drawn["notice"]
        assert "being loaded or moved" in drawn["running"]

    def test_a_notice_of_the_press_is_kept(self, loading):
        assert setup_panel.full_view(notice="Switched.")["notice"] == "Switched."

    def test_the_chip_says_loading(self, loading):
        assert studio._chip_label() == "\u25cc Loading"

    def test_a_held_lock_is_waited_for_once_a_drawing(self, loading):
        runtime = mc_llm_runtime.runtime
        with mc_llm_runtime.glancing() as held:
            runtime.running()
            assert held()
            began = time.monotonic()
            for _ in range(50):
                runtime.status()
            assert time.monotonic() - began < mc_llm_runtime.CLIENT_NOW_SECONDS

    def test_anything_but_a_drawing_still_waits(self, loading):
        answered = threading.Event()
        threading.Thread(target=lambda: (mc_llm_runtime.runtime.running(), answered.set()),
                         daemon=True).start()

        assert not answered.wait(0.6)


class TestTheLock:
    def test_nothing_held_says_nothing(self):
        with mc_llm_runtime.glancing() as held:
            mc_llm_runtime.runtime.status()
        assert not held()
        assert "being loaded" not in str(setup_panel.full_view()["notice"])

    def test_it_is_let_go_after_a_drawing_and_after_a_failure(self):
        lock = mc_llm_runtime._RuntimeLock()
        with mc_llm_runtime.glancing():
            with lock:
                with lock:
                    pass
        with pytest.raises(ValueError):
            with lock:
                raise ValueError
        free = []
        thread = threading.Thread(target=lambda: free.append(lock.acquire(blocking=False)))
        thread.start()
        thread.join()
        assert free == [True]

    def test_a_lock_not_taken_is_not_let_go(self, loading):
        runtime = mc_llm_runtime.runtime
        with mc_llm_runtime.glancing():
            with runtime._lock:
                pass
        assert not runtime._lock.acquire(blocking=False)


class TestTheDeviceList:
    @pytest.fixture
    def asked(self, monkeypatch):
        import prompt_master.inference.device_detection as detection

        calls = []
        gate = threading.Event()

        def detect(*_args):
            calls.append(1)
            if len(calls) > 1:
                gate.wait(10)
            return [detection.detect_cpu()]

        monkeypatch.setattr(detection, "detect_devices", detect)
        monkeypatch.setattr(mc_llm_setup, "_with_sycl", lambda found: found)
        mc_llm_setup.forget_devices()
        yield calls, gate
        gate.set()
        for _ in range(100):
            if not mc_llm_setup._devices_asking.locked():
                break
            time.sleep(0.02)
        mc_llm_setup.forget_devices()

    def test_an_old_list_is_the_answer_and_is_asked_for_again_behind_it(self, asked,
                                                                        monkeypatch):
        calls, gate = asked
        first = mc_llm_setup.devices()
        assert len(calls) == 1
        mc_llm_setup.devices()
        assert len(calls) == 1  # young: asked nothing

        monkeypatch.setattr(mc_llm_setup, "DEVICE_CACHE_SECONDS", 0.0)
        began = time.monotonic()
        again = [mc_llm_setup.devices() for _ in range(5)]
        assert time.monotonic() - began < 1
        assert all(one == first for one in again)
        for _ in range(100):
            if len(calls) > 1:
                break
            time.sleep(0.02)
        assert len(calls) == 2  # one at a time, however often it is wanted

    def test_a_rescan_still_waits_for_the_answer(self, asked):
        calls, gate = asked
        mc_llm_setup.devices()
        gate.set()
        mc_llm_setup.devices(refresh=True)
        assert len(calls) == 2


class TestASlowSetup:
    def test_it_says_in_the_log_where_the_time_went(self, monkeypatch, caplog):
        monkeypatch.setattr(setup_panel, "SLOW_VIEW_SECONDS", 0.05)
        real = setup_panel.plan
        monkeypatch.setattr(setup_panel, "plan",
                            lambda *a: (time.sleep(0.2), real(*a))[1])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            setup_panel.full_view()

        assert "Setup took" in caplog.text and "price 0.2 s" in caplog.text

    def test_a_quick_one_says_nothing(self, monkeypatch, caplog):
        monkeypatch.setattr(setup_panel, "SLOW_VIEW_SECONDS", 60)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            setup_panel.full_view()
        assert "Setup took" not in caplog.text
