"""The RAM disk emptied of this extension's conversation caches whenever Forge starts,
reloads or ends -- killed included (mc_ram_disk_guard, mc_llm_slot_cache.empty_ram_disk).

2026-12-18, from the user: "Can we ensure that we empty our memory from RAM disk when
[Forge is] restarted or killed? I don't want it to be held if we have to do a restart
for any reason."

These tests hold that:

* the guard removes only this extension's files directly in the folder, and none a
  later start wrote, and tries again a file still held open (``TestTheGuardEmpties``);
* it waits on Forge's process, and leaves the folder alone when it cannot watch it
  (``TestTheGuardWaits``);
* it is started on its own -- no window, a group and a session of its own, out of
  Forge's job where Windows allows -- once a folder (``TestTheGuardIsStarted``);
* a Forge that is killed has its files removed by the guard, for real
  (``TestAKilledForge``, Linux);
* every start and every reload empties the folder, caches on or off, never a folder on
  a real drive, never waiting on a RAM disk that does not answer
  (``TestTheStartAndTheReload``);
* no log line names the folder.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

import mc_llm_paths
import mc_llm_slot_cache as cache
import mc_ram_disk_guard as guard

OURS = (".slot", ".reroll")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def clean(host, tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm-data")
    monkeypatch.setattr(cache, "DRIVE_CHECK_SECONDS", 0.5)
    cache.forget_kinds()
    cache._said.clear()
    cache._asking.clear()
    yield
    cache.forget_kinds()
    cache._said.clear()
    cache._asking.clear()


def fill(folder: Path) -> dict:
    """Two caches and a backup of ours, and what is not ours."""
    folder.mkdir(parents=True, exist_ok=True)
    made = {
        "ours": [folder / "a1b2.slot", folder / "c3d4.slot", folder / "e5f6.reroll"],
        "theirs": [folder / "notes.txt", folder / "game.slot.bak", folder / "sub" / "x.slot"],
    }
    for path in made["ours"] + made["theirs"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 100)
    return made


def privacy(records, *places):
    for record in records:
        for place in places:
            assert str(place) not in record.getMessage(), record.getMessage()


class TestTheGuardEmpties:
    def test_only_ours_directly_in_the_folder(self, tmp_path):
        made = fill(tmp_path / "slots")

        removed = guard.empty(str(tmp_path / "slots"), OURS, time.time())

        assert removed == 3
        assert not any(path.exists() for path in made["ours"])
        assert all(path.exists() for path in made["theirs"])

    def test_a_file_a_later_start_wrote_stays(self, tmp_path):
        made = fill(tmp_path / "slots")
        ended = time.time() - 60

        guard.empty(str(tmp_path / "slots"), OURS, ended)

        assert all(path.exists() for path in made["ours"]), "written after Forge ended"

    def test_a_file_still_held_open_is_tried_again(self, tmp_path, monkeypatch):
        made = fill(tmp_path / "slots")
        held = str(made["ours"][0])
        refusals = []
        real = os.unlink

        def unlink(path, *args, **kwargs):
            if str(path) == held and len(refusals) < 2:
                refusals.append(path)
                raise PermissionError("in use by another process")
            return real(path, *args, **kwargs)

        monkeypatch.setattr(guard.os, "unlink", unlink)

        removed = guard.empty(str(tmp_path / "slots"), OURS, time.time(), seconds=5, pause=0.01)

        assert removed == 3 and len(refusals) == 2

    def test_a_folder_that_is_gone_is_nothing(self, tmp_path):
        assert guard.empty(str(tmp_path / "gone"), OURS, time.time()) == 0

    def test_it_needs_a_suffix(self):
        assert guard.main(["--parent", "1", "--folder", "x"]) == 2


class FakeKernel:
    def __init__(self, handle, error=0):
        self.handle, self.error, self.waited = handle, error, []

    def OpenProcess(self, access, inherit, pid):
        self.opened = (access, inherit, pid)
        return self.handle

    def WaitForSingleObject(self, handle, timeout):
        self.waited.append((handle, timeout))
        return 0


class TestTheGuardWaits:
    def kernel(self, monkeypatch, handle, error=0):
        fake = FakeKernel(handle, error)
        monkeypatch.setattr(guard, "_kernel", lambda: (fake, lambda: fake.error))
        return fake

    def test_on_windows_it_waits_on_forges_process(self, monkeypatch):
        fake = self.kernel(monkeypatch, handle=1234)

        ended = guard.wait_for(4242, windows=True)

        assert ended is not None
        assert fake.opened == (guard.SYNCHRONIZE, False, 4242)
        assert fake.waited == [(1234, guard.INFINITE)]

    def test_a_forge_already_gone_is_emptied_at_once(self, monkeypatch):
        self.kernel(monkeypatch, handle=0, error=guard.ERROR_INVALID_PARAMETER)

        assert guard.wait_for(4242, windows=True) is not None

    def test_on_windows_access_denied_is_not_an_end(self, monkeypatch):
        self.kernel(monkeypatch, handle=0, error=5)

        assert guard.wait_for(4242, windows=True) is None

    def test_a_forge_it_cannot_watch_leaves_the_folder_alone(self, monkeypatch, tmp_path):
        made = fill(tmp_path / "slots")
        monkeypatch.setattr(guard, "wait_for", lambda parent: None)

        assert guard.main(["--parent", "4242", "--folder", str(tmp_path / "slots"),
                           "--suffix", ".slot", "--suffix", ".reroll"]) == 0
        assert all(path.exists() for path in made["ours"])

    def test_once_forge_has_ended_the_folder_is_emptied(self, monkeypatch, tmp_path):
        made = fill(tmp_path / "slots")
        monkeypatch.setattr(guard, "wait_for", lambda parent: time.time())

        assert guard.main(["--parent", "4242", "--folder", str(tmp_path / "slots"),
                           "--suffix", ".slot", "--suffix", ".reroll"]) == 0
        assert not any(path.exists() for path in made["ours"])
        assert all(path.exists() for path in made["theirs"])

    def test_on_linux_a_parent_that_is_no_longer_its_parent_has_ended(self):
        assert guard.wait_for(os.getpid() + 999999, windows=False, poll=0.01) is not None


class Child:
    made: list = []

    def __init__(self, command, **options):
        self.command, self.options, self.ended = command, options, None
        Child.made.append(self)

    def poll(self):
        return self.ended


@pytest.mark.ram_disk_guard
class TestTheGuardIsStarted:
    @pytest.fixture(autouse=True)
    def children(self, monkeypatch):
        Child.made = []
        monkeypatch.setattr(guard.subprocess, "Popen", Child)
        monkeypatch.setattr(guard, "_guards", {})
        monkeypatch.setattr(guard, "_said", False)
        return Child.made

    def test_it_runs_this_file_alone_watching_this_process(self, tmp_path, children):
        assert guard.watch(tmp_path / "slots", OURS) is True

        command = children[0].command
        assert command[:4] == [sys.executable, "-I", "-S", os.path.abspath(guard.__file__)]
        assert command[command.index("--parent") + 1] == str(os.getpid())
        assert command[command.index("--folder") + 1] == str(tmp_path / "slots")
        assert [command[i + 1] for i, part in enumerate(command) if part == "--suffix"] == \
            list(OURS)

    def test_on_its_own_so_that_what_ends_forge_does_not_end_it(self):
        windows = guard._options(True)
        assert windows["creationflags"] == (guard.CREATE_NO_WINDOW
                                            | guard.CREATE_NEW_PROCESS_GROUP
                                            | guard.CREATE_BREAKAWAY_FROM_JOB)
        assert all(windows[name] is subprocess.DEVNULL
                   for name in ("stdin", "stdout", "stderr"))
        assert not guard._options(True, breakaway=False)["creationflags"] & \
            guard.CREATE_BREAKAWAY_FROM_JOB
        assert guard._options(False)["start_new_session"] is True

    def test_a_job_that_will_not_let_it_go_still_gets_a_guard(self, tmp_path, monkeypatch,
                                                              children):
        def popen(command, **options):
            if options.get("creationflags", 0) & guard.CREATE_BREAKAWAY_FROM_JOB:
                raise PermissionError("access denied")
            return Child(command, **options)

        monkeypatch.setattr(guard.subprocess, "Popen", popen)
        monkeypatch.setattr(guard, "os", types.SimpleNamespace(
            name="nt", getpid=os.getpid, path=os.path))

        assert guard.watch(tmp_path / "slots", OURS) is True
        assert not children[0].options["creationflags"] & guard.CREATE_BREAKAWAY_FROM_JOB

    def test_one_a_folder_and_another_once_it_has_gone(self, tmp_path, children, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            guard.watch(tmp_path / "slots", OURS)
            guard.watch(tmp_path / "slots", OURS)
            assert len(children) == 1 and guard.guarding() == 1
            children[0].ended = 0
            guard.watch(tmp_path / "slots", OURS)

        assert len(children) == 2
        said = [r for r in caplog.records if "emptied of the conversation caches" in r.getMessage()]
        assert len(said) == 1
        privacy(caplog.records, tmp_path)

    def test_a_guard_that_cannot_start_stops_nothing(self, tmp_path, monkeypatch):
        def broken(*args, **kwargs):
            raise OSError("no python")

        monkeypatch.setattr(guard.subprocess, "Popen", broken)

        assert guard.watch(tmp_path / "slots", OURS) is False

    def test_a_model_given_the_ram_disk_starts_one(self, ram_disk, monkeypatch):
        import mc_llm_runtime

        asked = []
        monkeypatch.setattr(guard, "watch", lambda folder, suffixes: asked.append(
            (Path(folder), tuple(suffixes))) or True)
        monkeypatch.setattr(cache, "resumable", lambda *args, **kwargs: True)
        monkeypatch.setattr(mc_llm_runtime, "runtime_supports", lambda *args, **kwargs: True)

        flags = cache.launch_flags(types.SimpleNamespace(model=None))

        assert flags == [cache.SLOT_SAVE_FLAG, str(ram_disk)]
        assert asked == [(ram_disk, OURS)]

    def test_a_model_given_no_folder_starts_none(self, host, monkeypatch):
        asked = []
        monkeypatch.setattr(guard, "watch", lambda *args: asked.append(args) or True)

        assert cache.launch_flags(types.SimpleNamespace(model=None)) == []
        assert asked == []


@pytest.mark.ram_disk_guard
@pytest.mark.skipif(os.name == "nt", reason="the Linux guard; Windows' is held above")
class TestAKilledForge:
    def test_its_files_are_removed_and_the_guard_ends(self, tmp_path):
        made = fill(tmp_path / "slots")
        forge = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(f"""
                import sys, time
                sys.path.insert(0, {str(ROOT)!r})
                import mc_ram_disk_guard as guard
                guard.watch({str(tmp_path / "slots")!r}, {OURS!r})
                print(next(iter(guard._guards.values())).pid, flush=True)
                time.sleep(120)
            """)],
            stdout=subprocess.PIPE, text=True)
        try:
            watcher = int(forge.stdout.readline())
            time.sleep(0.5)
            assert all(path.exists() for path in made["ours"]), "nothing while Forge runs"
            forge.kill()
            forge.wait(10)
            deadline = time.monotonic() + 15
            while any(path.exists() for path in made["ours"]) and time.monotonic() < deadline:
                time.sleep(0.1)
        finally:
            if forge.poll() is None:
                forge.kill()
        assert not any(path.exists() for path in made["ours"])
        assert all(path.exists() for path in made["theirs"])
        deadline = time.monotonic() + 10
        while _running(watcher) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _running(watcher), "the guard ends once it has emptied the folder"


def _running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return False
    return "\nState:\tZ" not in state


class TestTheStartAndTheReload:
    def test_it_removes_ours_alone_and_names_no_folder(self, ram_disk, caplog):
        made = fill(ram_disk)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            removed, freed = cache.empty_ram_disk("left from before this start")

        assert (removed, freed) == (3, 300)
        assert not any(path.exists() for path in made["ours"])
        assert all(path.exists() for path in made["theirs"])
        assert any("emptied the RAM disk of 3" in r.getMessage() for r in caplog.records)
        privacy(caplog.records, ram_disk, ram_disk.parent)

    def test_with_caches_turned_off_the_folder_is_still_emptied(self, ram_disk, host):
        made = fill(ram_disk)
        host.shared.opts.set(cache.OPT_SAVE, False)

        assert cache.empty_ram_disk()[0] == 3
        assert not any(path.exists() for path in made["ours"])

    def test_a_folder_on_the_system_drive_is_never_touched(self, ram_disk, monkeypatch):
        made = fill(ram_disk)
        monkeypatch.setattr(cache, "drive_kind", lambda path: "system")

        assert cache.empty_ram_disk() == (0, 0)
        assert all(path.exists() for path in made["ours"])

    def test_a_ram_disk_that_does_not_answer_is_not_waited_on(self, ram_disk, monkeypatch):
        made = fill(ram_disk)
        gate = threading.Event()
        monkeypatch.setattr(cache, "_drive_there", lambda path: gate.wait(30) or True)
        try:
            started = time.monotonic()
            assert cache.empty_ram_disk() == (0, 0)
            assert time.monotonic() - started < 2.0
        finally:
            gate.set()
        assert all(path.exists() for path in made["ours"])

    def test_no_folder_chosen_is_nothing(self, host):
        assert cache.empty_ram_disk() == (0, 0)

    def test_the_start_empties_it_before_anything_loads(self, ram_disk, host):
        import model_chain

        made = fill(ram_disk)

        model_chain._recover_llm_models()

        assert not any(path.exists() for path in made["ours"])

    def test_a_reload_empties_it_once_the_model_has_stopped(self, ram_disk, host,
                                                           monkeypatch):
        import mc_llm_reroll_backup
        import mc_llm_runtime
        import model_chain

        made = fill(ram_disk)
        order = []
        monkeypatch.setattr(mc_llm_runtime, "shutdown", lambda: order.append("stopped"))
        monkeypatch.setattr(mc_llm_reroll_backup, "forget",
                            lambda conversation=None: order.append("backups let go"))
        real = cache.empty_ram_disk
        monkeypatch.setattr(cache, "empty_ram_disk",
                            lambda when="": order.append("emptied") or real(when))

        model_chain._on_script_unloaded()

        assert order == ["stopped", "backups let go", "emptied"]
        assert not any(path.exists() for path in made["ours"])
