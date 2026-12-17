"""Conversation caches kept only on a RAM disk, or nowhere (mc_llm_slot_cache).

2026-12-17, of the re-roll backup's hand-over file: "Isn't that going to introduce
SSD thrashing? ... I don't want this to touch my SSD"; then "rebuild our cache
handling so that it never writes to SSD. There should be a toggle to decide
whether or not I want to save that cache inside of my RAM folder or not at all".

These tests hold that:

* with the switch off -- the default -- or no RAM disk folder, nothing is given
  to llama-server to write into, and nothing is made on any drive
  (``TestOffMeansNowhere``);
* a folder on the drive Windows runs from, on one Windows reports as an SSD, a
  hard drive, a USB drive or a file-backed disk, a relative path or a network
  folder is refused, and a RAM disk that is not there leaves that start saving
  nothing (``TestTheFolder``, ``TestWhatWindowsSays``, ``TestOnLinux``);
* the Setup never saves a folder on a real drive, and says where caches are
  kept or why nowhere (``TestTheSetup``);
* no log line names the folder (``privacy`` in each).
"""

from __future__ import annotations

import logging
import types
from pathlib import Path, PureWindowsPath

import pytest

import mc_llm_paths
import mc_llm_runtime as runtime
import mc_llm_slot_cache as cache
from conftest import keep_caches_on_ram_disk
from test_llm_slot_cache import a_model

LISTS_IT = "  --slot-save-path PATH   path to save slot kv cache (default: disabled)\n"


@pytest.fixture(autouse=True)
def clean(host, tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm-data")
    runtime._capabilities.clear()
    cache.forget_kinds()
    cache._said.clear()
    yield
    runtime._capabilities.clear()
    cache.forget_kinds()
    cache._said.clear()


@pytest.fixture
def configuration(tmp_path, monkeypatch):
    executable = tmp_path / "llama-server"
    executable.write_text("")
    monkeypatch.setattr(runtime.subprocess, "run",
                        lambda *args, **kwargs: types.SimpleNamespace(stdout=LISTS_IT,
                                                                      stderr=""))
    return runtime.Config(
        runtime=executable, model=a_model(tmp_path), mmproj=None, gpu_index=0,
        device="CUDA0", gpu_layers="all", context_size=8192, context_mode="fixed",
        context_buffer_gb=4.0, kv_type_k="f16", kv_type_v="f16")


def privacy(records, *places):
    for record in records:
        text = record.getMessage()
        for place in places:
            assert str(place) not in text, text


def every_file(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


class TestOffMeansNowhere:
    def test_off_is_the_default_and_keeps_nothing(self, configuration, tmp_path):
        assert cache.enabled() is False
        before = every_file(tmp_path)

        assert cache.launch_flags(configuration) == []
        assert cache.directory() is None
        assert every_file(tmp_path) == before
        assert not (tmp_path / "llm-data").exists()

    def test_on_with_no_folder_keeps_nothing(self, configuration, host, tmp_path, caplog):
        host.shared.opts.set(cache.OPT_SAVE, True)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert cache.launch_flags(configuration) == []
            cache.launch_flags(configuration)

        said = [r.getMessage() for r in caplog.records if "No RAM disk folder" in r.getMessage()]
        assert len(said) == 1, "said once a session"
        assert not (tmp_path / "llm-data").exists()

    def test_on_with_a_ram_disk_folder_saves_there_and_only_there(self, configuration,
                                                                  ram_disk):
        assert cache.directory() == ram_disk
        assert cache.launch_flags(configuration) == [cache.SLOT_SAVE_FLAG, str(ram_disk)]

    def test_a_ram_disk_not_there_at_the_start_saves_nothing_and_falls_back_to_no_drive(
            self, configuration, ram_disk, monkeypatch, tmp_path, caplog):
        monkeypatch.setattr(cache, "_drive_there", lambda path: False)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert cache.launch_flags(configuration) == []

        assert cache.active() is False
        assert any("RAM disk is not there" in r.getMessage() for r in caplog.records)
        assert not (tmp_path / "llm-data").exists()
        privacy(caplog.records, tmp_path)

    def test_why_not_says_each_reason_with_no_path(self, host, ram_disk, monkeypatch):
        assert cache.why_not() is None
        host.shared.opts.set(cache.OPT_BUDGET_GB, 0)
        assert "no space" in cache.why_not()
        host.shared.opts.set(cache.OPT_BUDGET_GB, 4)
        host.shared.opts.set(cache.OPT_SAVE, False)
        assert "off" in cache.why_not() and str(ram_disk) not in cache.why_not()


class TestTheFolder:
    def test_an_empty_or_relative_or_network_folder_is_refused(self):
        assert "No RAM disk folder" in cache.folder_refusal("")
        assert "whole path" in cache.folder_refusal("llm-slots")
        assert cache.folder_refusal("\\\\server\\share\\slots") is not None

    @pytest.mark.parametrize("kind, words", [
        ("system", "drive Windows runs from"), ("ssd", "an SSD"), ("hdd", "a hard drive"),
        ("disk", "a drive")])
    def test_a_real_drive_is_refused(self, kind, words, tmp_path, monkeypatch):
        monkeypatch.setattr(cache, "drive_kind", lambda path: kind)

        refusal = cache.folder_refusal(str(tmp_path / "slots"))

        assert refusal is not None and words in refusal
        assert str(tmp_path) not in refusal

    @pytest.mark.parametrize("kind", ["ram", None])
    def test_a_ram_disk_or_a_drive_nothing_says_anything_of_is_taken(self, kind, tmp_path,
                                                                     monkeypatch):
        monkeypatch.setattr(cache, "drive_kind", lambda path: kind)

        assert cache.folder_refusal(str(tmp_path / "slots")) is None

    def test_a_drive_is_asked_once_until_forgotten(self, tmp_path, monkeypatch):
        asked = []
        monkeypatch.setattr(cache, "_posix_kind", lambda path: asked.append(path) or "ram")
        monkeypatch.setattr(cache, "_windows_kind", lambda path: asked.append(path) or "ram")

        cache.drive_kind(tmp_path / "a")
        cache.drive_kind(tmp_path / "b")
        assert len(asked) == 1
        cache.forget_kinds()
        cache.drive_kind(tmp_path / "a")
        assert len(asked) == 2


class TestWhatWindowsSays:
    @pytest.fixture(autouse=True)
    def system_drive(self, monkeypatch):
        monkeypatch.setenv("SystemDrive", "C:")

    def kind(self, monkeypatch, answer, where="R:\\llm-slots"):
        monkeypatch.setattr(cache, "_powershell", lambda script: answer)
        return cache._windows_kind(PureWindowsPath(where))

    def test_the_drive_windows_runs_from(self, monkeypatch):
        assert self.kind(monkeypatch, "Unspecified|SCSI", "c:\\slots") == "system"

    @pytest.mark.parametrize("answer, kind", [
        ("SSD|NVMe", "ssd"), ("HDD|SATA", "hdd"), ("SCM|NVMe", "ssd"),
        ("Unspecified|USB", "disk"), ("Unspecified|File Backed Virtual", "disk"),
        ("Unspecified|Spaces", "disk"), ("Unspecified|SATA", "disk"),
        ("Unspecified|SCSI", "ram"), ("Unspecified|Virtual", "ram"), ("|Unknown", "ram")])
    def test_what_it_reports(self, monkeypatch, answer, kind, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert self.kind(monkeypatch, answer + "\r\n") == kind
        privacy(caplog.records, "llm-slots", "R:")

    def test_a_drive_it_lists_no_disk_for_is_not_known(self, monkeypatch):
        assert self.kind(monkeypatch, "") is None

    def test_it_asks_for_that_drive_letter(self, monkeypatch):
        asked = []
        monkeypatch.setattr(cache, "_powershell", lambda script: asked.append(script) or "")

        cache._windows_kind(PureWindowsPath("R:\\llm-slots"))

        assert "-DriveLetter R " in asked[0]


class TestOnLinux:
    def kind(self, monkeypatch, mounts, where):
        monkeypatch.setattr(cache, "_mounts", lambda: mounts)
        return cache._posix_kind(Path(where))

    def test_a_tmpfs_is_a_ram_disk(self, monkeypatch):
        mounts = [("/", "ext4"), ("/mnt/ram", "tmpfs")]
        assert self.kind(monkeypatch, mounts, "/mnt/ram/llm-slots") == "ram"

    def test_anything_else_is_a_drive(self, monkeypatch):
        mounts = [("/", "ext4"), ("/mnt/ram", "tmpfs")]
        assert self.kind(monkeypatch, mounts, "/home/user/llm-slots") == "disk"
        assert self.kind(monkeypatch, mounts, "/mnt/ramdisk/x") == "disk"

    def test_no_mount_table_is_not_known(self, monkeypatch):
        assert self.kind(monkeypatch, [], "/anything") is None


class TestTheSetup:
    @pytest.fixture
    def setup(self):
        import mc_llm_setup_panel

        return mc_llm_setup_panel

    @pytest.fixture(autouse=True)
    def writes(self, host, monkeypatch, setup):
        monkeypatch.setattr(host.shared.opts, "save", lambda *a, **k: None, raising=False)

    def test_a_folder_on_a_real_drive_is_never_saved(self, setup, host, tmp_path, monkeypatch,
                                                     caplog):
        monkeypatch.setattr(cache, "drive_kind", lambda path: "ssd")

        with caplog.at_level(logging.INFO, logger="model_chain"):
            said, line = setup.use_ram_disk_folder(str(tmp_path / "slots"))

        assert "Not saved" in said and "an SSD" in said
        assert cache.folder_setting() == ""
        privacy(caplog.records, tmp_path)

    def test_a_ram_disk_folder_is_saved_and_the_line_says_where(self, setup, host, tmp_path,
                                                                 monkeypatch, caplog):
        monkeypatch.setattr(cache, "drive_kind", lambda path: "ram")
        host.shared.opts.set(cache.OPT_SAVE, True)
        folder = tmp_path / "slots"

        with caplog.at_level(logging.INFO, logger="model_chain"):
            said, line = setup.use_ram_disk_folder(f'"{folder}"')

        assert cache.folder_setting() == str(folder)
        assert "next time the model loads" in said
        assert 'data-ram-disk="on"' in line and str(folder) in line
        privacy(caplog.records, tmp_path)

    def test_a_ram_disk_not_made_yet_is_saved_and_said(self, setup, host, tmp_path,
                                                       monkeypatch):
        monkeypatch.setattr(cache, "_drive_there", lambda path: False)
        host.shared.opts.set(cache.OPT_SAVE, True)

        said, line = setup.use_ram_disk_folder(str(tmp_path / "slots"))

        assert cache.folder_setting() == str(tmp_path / "slots")
        assert "not there" in said and 'data-ram-disk="off"' in line

    def test_a_folder_with_caches_off_says_to_turn_them_on(self, setup, host, tmp_path,
                                                           monkeypatch):
        monkeypatch.setattr(cache, "drive_kind", lambda path: "ram")

        said, line = setup.use_ram_disk_folder(str(tmp_path / "slots"))

        assert "Turn Conversation caches to RAM disk" in said
        assert 'data-ram-disk="off"' in line

    def test_turning_them_on_with_no_folder_says_so(self, setup, host):
        said, line = setup.save_ram_disk_switch("on")

        assert cache.enabled() is True
        assert "No RAM disk folder" in said and "No RAM disk folder" in line
