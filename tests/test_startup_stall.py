"""A RAM disk that does not answer never holds Forge's start, and a start that stalls
says where (mc_llm_slot_cache, model_chain._recover_llm_models, mc_startup_watch).

2026-12-18, from the user: "after i installed extension and rebooted, forge wont
start!" -- the console stopped while the page was being made, where this extension
asks the RAM disk about itself (the Setup's Conversation caches line, and the start's
sweep of old cache folders), and nothing said where it waited.

These tests hold that:

* a drive question that is not answered in ``DRIVE_CHECK_SECONDS`` is a sentence, not
  a wait -- for the folder's refusal, the Setup's line, the folder listing and a
  model's start -- and a drive that holds one question is not asked again until it
  lets go (``TestADriveThatDoesNotAnswer``);
* PowerShell is given no input, is ended with its children when it overruns, its
  output is not waited for after that, and an overrun is not remembered as the
  drive's kind (``TestPowerShell``);
* the start's recovery is waited for ``RECOVER_WAIT_SECONDS`` at most
  (``TestTheStartDoesNotWait``);
* the start's stall report is set when the script loads and cancelled when Forge
  has started (``TestTheStallReport``).
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

import mc_llm_paths
import mc_llm_slot_cache as cache
import mc_startup_watch
from conftest import keep_caches_on_ram_disk

QUICK = 0.2

REAL_END_TREE = cache._end_tree


@pytest.fixture(autouse=True)
def clean(host, tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm-data")
    monkeypatch.setattr(cache, "DRIVE_CHECK_SECONDS", QUICK)
    cache.forget_kinds()
    cache._said.clear()
    cache._asking.clear()
    yield
    cache.forget_kinds()
    cache._said.clear()
    cache._asking.clear()


@pytest.fixture
def held():
    """A gate a stand-in drive waits behind; opened after the test."""
    gate = threading.Event()
    yield gate
    gate.set()


@pytest.fixture
def ram_disk(tmp_path, monkeypatch, host):
    return keep_caches_on_ram_disk(host, monkeypatch, tmp_path / "ram-disk" / "llm-slots")


def quickly(work, *args):
    started = time.monotonic()
    answer = work(*args)
    return answer, time.monotonic() - started


class TestADriveThatDoesNotAnswer:
    def test_the_refusal_is_a_sentence_in_its_time_and_names_no_path(
            self, ram_disk, monkeypatch, held, tmp_path):
        monkeypatch.setattr(cache, "_drive_there", lambda path: held.wait(30) or True)

        refusal, took = quickly(cache.folder_refusal, str(ram_disk))

        assert refusal == cache.STALLED
        assert "did not answer" in refusal and str(tmp_path) not in refusal
        assert took < QUICK + 1.0

    def test_a_drive_holding_one_question_is_not_asked_again_until_it_answers(
            self, ram_disk, monkeypatch, held):
        asked = []

        def there(path):
            asked.append(path)
            held.wait(30)
            return True

        monkeypatch.setattr(cache, "_drive_there", there)

        assert cache.folder_refusal(str(ram_disk)) == cache.STALLED
        refusal, took = quickly(cache.folder_refusal, str(ram_disk))

        assert refusal == cache.STALLED and took < QUICK
        assert len(asked) == 1, "one thread held, not one a question"
        held.set()
        deadline = time.monotonic() + 5
        while cache.folder_refusal(str(ram_disk)) is not None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert cache.folder_refusal(str(ram_disk)) is None, "answered: asked afresh"

    def test_a_question_inside_its_time_is_waited_for(self, ram_disk, monkeypatch):
        monkeypatch.setattr(cache, "DRIVE_CHECK_SECONDS", 2.0)
        monkeypatch.setattr(cache, "_drive_there", lambda path: time.sleep(0.1) or True)

        assert cache.folder_refusal(str(ram_disk)) is None

    def test_a_kind_it_could_not_learn_is_said_and_not_remembered(self, ram_disk,
                                                                  monkeypatch):
        def stalls(path):
            raise cache.DriveStalled("Windows did not say what the drive is")

        monkeypatch.setattr(cache, "drive_kind", stalls)
        assert cache.folder_refusal(str(ram_disk)) == cache.STALLED
        monkeypatch.setattr(cache, "drive_kind", lambda path: "ram")
        assert cache.folder_refusal(str(ram_disk)) is None

    def test_nothing_is_kept_and_the_setup_line_says_why_at_once(
            self, ram_disk, monkeypatch, held):
        import mc_llm_setup_panel

        monkeypatch.setattr(cache, "_drive_there", lambda path: held.wait(30) or True)

        assert cache.directory() is None and cache.active() is False
        line, took = quickly(mc_llm_setup_panel.ram_disk_html)

        assert 'data-ram-disk="off"' in line and "did not answer" in line
        assert took < QUICK + 1.0

    def test_a_folder_that_does_not_list_in_time_counts_nothing(self, ram_disk, monkeypatch,
                                                                held):
        (ram_disk / f"one{cache.SUFFIX}").write_bytes(b"x" * 10)
        assert cache.usage() == (1, 10)

        monkeypatch.setattr(cache, "_count", lambda folder: held.wait(30) or (5, 5))
        answer, took = quickly(cache.usage)

        assert answer == (0, 0) and took < QUICK + 1.0

    def test_a_model_start_keeps_nothing_and_says_so_once(self, ram_disk, monkeypatch, held,
                                                          caplog, tmp_path):
        monkeypatch.setattr(cache, "_drive_there", lambda path: held.wait(30) or True)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert cache.launch_flags(types.SimpleNamespace(model=None)) == []
            assert cache.launch_flags(types.SimpleNamespace(model=None)) == []

        said = [r.getMessage() for r in caplog.records if "did not answer" in r.getMessage()]
        assert len(said) == 1
        assert all(str(tmp_path) not in r.getMessage() for r in caplog.records)

    def test_a_folder_that_cannot_be_made_in_time_keeps_nothing(self, ram_disk, monkeypatch,
                                                                held):
        import mc_llm_runtime

        monkeypatch.setattr(cache, "resumable", lambda *args, **kwargs: True)
        monkeypatch.setattr(mc_llm_runtime, "runtime_supports", lambda *args, **kwargs: True)

        def stuck(self, *args, **kwargs):
            held.wait(30)

        monkeypatch.setattr(Path, "mkdir", stuck)

        assert cache.launch_flags(types.SimpleNamespace(model=None)) == []

    def test_the_setup_saves_a_folder_on_a_ram_disk_that_did_not_answer(
            self, host, tmp_path, monkeypatch, held):
        import mc_llm_setup_panel

        monkeypatch.setattr(host.shared.opts, "save", lambda *a, **k: None, raising=False)
        monkeypatch.setattr(cache, "_drive_there", lambda path: held.wait(30) or True)
        host.shared.opts.set(cache.OPT_SAVE, True)

        said, line = mc_llm_setup_panel.use_ram_disk_folder(str(tmp_path / "slots"))

        assert cache.folder_setting() == str(tmp_path / "slots")
        assert "did not answer" in said and "Not saved" not in said


class Child:
    """A stand-in PowerShell that never answers."""

    def __init__(self, args, **kwargs):
        self.args, self.kwargs, self.pid = args, kwargs, 4242
        self.waited, self.killed = [], False
        Child.made.append(self)

    def communicate(self, timeout=None):
        self.waited.append(timeout)
        raise subprocess.TimeoutExpired(self.args, timeout)

    def kill(self):
        self.killed = True


class TestPowerShell:
    @pytest.fixture(autouse=True)
    def stand_in(self, monkeypatch):
        Child.made = []
        monkeypatch.setattr(subprocess, "Popen", Child)
        ended = []
        monkeypatch.setattr(cache, "_end_tree", ended.append)
        return ended

    def test_it_is_given_no_input_and_ended_when_it_overruns(self, stand_in):
        with pytest.raises(cache.DriveStalled):
            cache._powershell("Get-Partition")

        child = Child.made[0]
        assert child.kwargs["stdin"] is subprocess.DEVNULL
        assert child.waited == [cache.POWERSHELL_SECONDS], "its output not waited for again"
        assert stand_in == [child]

    def test_an_overrun_is_not_taken_as_a_drive_nothing_is_known_of(self, monkeypatch):
        monkeypatch.setenv("SystemDrive", "C:")
        asked = []

        def overruns(script):
            asked.append(script)
            raise cache.DriveStalled("Windows did not say what the drive is")

        monkeypatch.setattr(cache, "_powershell", overruns)
        monkeypatch.setattr(cache.os, "name", "nt")
        from pathlib import PureWindowsPath

        for _ in range(2):
            with pytest.raises(cache.DriveStalled):
                cache.drive_kind(PureWindowsPath("R:\\llm-slots"))
        assert len(asked) == 2, "asked again, not remembered"

    def test_the_tree_is_ended_with_taskkill_on_windows(self, monkeypatch):
        ran = []
        monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: ran.append((args, kwargs)))
        monkeypatch.setattr(cache, "os", types.SimpleNamespace(name="nt"))
        child = types.SimpleNamespace(pid=4242, killed=False)
        child.kill = lambda: setattr(child, "killed", True)

        REAL_END_TREE(child)

        args, kwargs = ran[0]
        assert args[:4] == ["taskkill", "/T", "/F", "/PID"] and args[4] == "4242"
        assert kwargs["stdin"] is subprocess.DEVNULL and kwargs["timeout"] > 0
        assert child.killed


class TestTheStartDoesNotWait:
    def test_the_page_waits_for_the_recovery_no_longer_than_its_time(
            self, host, monkeypatch, held, caplog):
        import mc_llm_library
        import model_chain

        monkeypatch.setattr(model_chain, "RECOVER_WAIT_SECONDS", QUICK)
        monkeypatch.setattr(mc_llm_library, "recover", lambda: held.wait(30))

        with caplog.at_level(logging.WARNING, logger="model_chain"):
            _, took = quickly(model_chain._recover_llm_models)

        assert took < QUICK + 1.0
        assert "without waiting" in caplog.text

    def test_a_recovery_in_its_time_is_waited_for(self, host, monkeypatch):
        import mc_llm_library
        import model_chain

        done = []
        monkeypatch.setattr(mc_llm_library, "recover", lambda: done.append("recovered"))
        monkeypatch.setattr(cache, "sweep", lambda current=None: done.append("swept"))

        model_chain._recover_llm_models()

        assert done == ["recovered", "swept"]


class FakeFaultHandler:
    def __init__(self):
        self.later, self.cancelled = [], 0

    def dump_traceback_later(self, timeout, repeat=False, file=None, exit=False):
        self.later.append((timeout, repeat, file))

    def cancel_dump_traceback_later(self):
        self.cancelled += 1


class TestTheStallReport:
    @pytest.fixture
    def faults(self, monkeypatch):
        fake = FakeFaultHandler()
        monkeypatch.setattr(mc_startup_watch, "faulthandler", fake)
        monkeypatch.setattr(mc_startup_watch, "_armed", False)
        return fake

    def test_it_is_set_to_the_console_and_repeats(self, faults):
        assert mc_startup_watch.arm() is True

        assert faults.later == [(mc_startup_watch.STALL_SECONDS, True, sys.__stderr__)]
        assert mc_startup_watch.armed()

    def test_forge_having_started_cancels_it_once(self, faults):
        mc_startup_watch.arm()

        mc_startup_watch.disarm(object(), object())
        mc_startup_watch.disarm()

        assert faults.cancelled == 1 and not mc_startup_watch.armed()

    def test_a_console_it_cannot_write_to_sets_nothing(self, faults, monkeypatch):
        monkeypatch.setattr(sys, "__stderr__", None)

        assert mc_startup_watch.arm() is False
        assert faults.later == [] and not mc_startup_watch.armed()

    def test_it_is_cancelled_when_forge_has_started_and_when_the_script_goes(self, host):
        import model_chain  # noqa: F401  (registers the callbacks)

        assert mc_startup_watch.disarm in host.script_callbacks.registered["app_started"]
        assert mc_startup_watch.disarm in host.script_callbacks.registered["script_unloaded"]

    def test_it_is_set_before_anything_else_of_this_extensions_loads(self):
        source = (Path(__file__).resolve().parents[1] / "scripts" / "model_chain.py").read_text(
            encoding="utf-8")
        arm = source.index("mc_startup_watch.arm()")
        others = [source.index(line) for line in ("\nimport gradio", "\nimport mc_arch\n")]
        assert all(arm < other for other in others)
