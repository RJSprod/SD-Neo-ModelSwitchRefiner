"""The RAM disk check (mc_ram_disk_check, docs/07 §88).

2026-12-18: a very large error when the RAM disk is off but believed on, to be
acknowledged before going on; "Yes, lets build this." These tests hold that:

* with Conversation caches off nothing is asked and nothing is said
  (``TestOff``);
* with them on, a small write is made in the folder, read back and removed, and
  a folder that answers is ``ok`` (``TestTheWrite``);
* a drive that is not there, stops answering, is full or refuses the write is
  ``failed``, with the reason in plain words and the free memory when it is low
  (``TestWhy``);
* a failure locks Send until it is acknowledged, for that episode only: it
  lasts until the RAM disk answers again and fails again (``TestTheLock``);
* AIM is watched and never driven (``TestAim``);
* no log line names the folder (``privacy``).
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

import mc_llm_paths
import mc_llm_slot_cache as cache
import mc_ram_disk_check as check
from conftest import keep_caches_on_ram_disk

REAL_AIM_STATUS = check.aim_status
REAL_CHECK_LATER = check.check_later


@pytest.fixture(autouse=True)
def clean(host, tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm-data")
    check.forget()
    cache.forget_kinds()
    monkeypatch.setattr(check, "_memory_free", lambda: 24 * 1024 ** 3)
    monkeypatch.setattr(check, "aim_status", lambda: {"windows": False, "running": None,
                                                      "settings": False})
    yield
    check.forget()
    cache.forget_kinds()


@pytest.fixture
def folder(host, tmp_path, monkeypatch):
    return keep_caches_on_ram_disk(host, monkeypatch, tmp_path / "ram-disk" / "llm-slots")


def privacy(records, *places):
    for record in records:
        text = record.getMessage()
        for place in places:
            assert str(place) not in text, text


def gone(monkeypatch):
    """The RAM disk's drive is not there."""
    monkeypatch.setattr(cache, "_drive_there", lambda path: False)


class TestOff:
    def test_caches_off_is_off_and_asks_nothing(self, host, tmp_path, monkeypatch):
        asked = []
        monkeypatch.setattr(cache, "folder_refusal", lambda raw: asked.append(raw))
        found = check.check("start")
        assert found["state"] == check.OFF
        assert found["blocks"] is False and found["reason"] == ""
        assert check.refusal() is None
        assert asked == []

    def test_off_with_a_folder_that_is_gone_says_nothing(self, folder, host, monkeypatch):
        host.shared.opts.set(cache.OPT_SAVE, False)
        gone(monkeypatch)
        assert check.check("view")["state"] == check.OFF
        assert check.blocking() is False


class TestTheWrite:
    def test_a_folder_that_answers_is_ok_and_keeps_nothing_of_the_check(self, folder):
        found = check.check("start")
        assert found["state"] == check.OK
        assert found["blocks"] is False and found["episode"] == 0
        assert [path.name for path in folder.iterdir()] == []

    def test_the_folder_is_made_when_it_is_not_there_yet(self, folder):
        folder.rmdir()
        assert check.check("model")["state"] == check.OK
        assert folder.is_dir()

    def test_the_write_is_read_back(self, folder, monkeypatch):
        real = open

        def lying(path, mode="r", *args, **kwargs):
            handle = real(path, mode, *args, **kwargs)
            if "rb" in mode and Path(path).name.startswith(check.CHECK_PREFIX):
                data = handle.read()
                handle.close()
                import io
                return io.BytesIO(bytes(reversed(data)))
            return handle

        monkeypatch.setattr("builtins.open", lying)
        found = check.check("view")
        assert found["state"] == check.FAILED
        assert found["reason"] == "a small write did not read back the same"

    def test_a_young_reading_answers_without_asking_again(self, folder, monkeypatch):
        check.check("start")
        asked = []
        monkeypatch.setattr(check, "_try_folder", lambda path: asked.append(path) or "")
        check.check_if_old("view")
        assert asked == []
        monkeypatch.setattr(check, "FRESH_SECONDS", 0.0)
        check.check_if_old("view")
        assert len(asked) == 1

    def test_checks_at_once_ask_the_folder_once(self, folder, monkeypatch):
        entered, release, asked = threading.Event(), threading.Event(), []

        def slow(path):
            asked.append(path)
            entered.set()
            release.wait(5)
            return ""

        monkeypatch.setattr(check, "_try_folder", slow)
        answers = []
        first = threading.Thread(target=lambda: answers.append(check.check("start")))
        first.start()
        assert entered.wait(5)
        second = threading.Thread(target=lambda: answers.append(check.check("view")))
        second.start()
        time.sleep(0.1)
        release.set()
        first.join(5)
        second.join(5)
        assert len(asked) == 1
        assert [answer["state"] for answer in answers] == [check.OK, check.OK]

    def test_check_later_runs_once_for_asks_that_wait_together(self, folder, monkeypatch):
        ran, release = [], threading.Event()
        monkeypatch.setattr(check, "check_later", REAL_CHECK_LATER)
        monkeypatch.setattr(check, "check", lambda why="": (release.wait(5), ran.append(why)))
        REAL_CHECK_LATER("save")
        REAL_CHECK_LATER("save")
        time.sleep(0.05)
        release.set()
        deadline = time.monotonic() + 5
        while not ran and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        assert ran == ["save"]


class TestWhy:
    def test_a_drive_that_is_not_there(self, folder, monkeypatch, caplog):
        gone(monkeypatch)
        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            found = check.check("start")
        assert found["state"] == check.FAILED
        assert found["reason"] == f"{found['drive']} is not there"
        assert found["cause"] == "missing" and found["blocks"] is True
        assert "the RAM disk check failed (missing)" in caplog.text
        privacy(caplog.records, folder, folder.anchor if folder.anchor != "/" else folder)

    def test_a_drive_that_stopped_answering(self, folder, monkeypatch):
        monkeypatch.setattr(cache, "folder_refusal", lambda raw: cache.STALLED)
        found = check.check("view")
        assert found["reason"] == f"{found['drive']} stopped answering"
        assert found["cause"] == "stalled"

    def test_a_write_that_does_not_finish(self, folder, monkeypatch):
        def stalls(seconds, work, *args, **kwargs):
            assert seconds == check.WRITE_SECONDS
            raise cache.DriveStalled("held")

        monkeypatch.setattr(cache, "_within", stalls)
        found = check.check("save")
        assert found["reason"] == "it stopped answering: a small write did not finish in 5 seconds"
        assert found["cause"] == "write"

    def test_a_full_ram_disk(self, folder, monkeypatch):
        def full(seconds, work, *args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(cache, "_within", full)
        assert check.check("save")["reason"] == "it is full: a small write found no room"

    def test_a_refused_write(self, folder, monkeypatch):
        def refused(seconds, work, *args, **kwargs):
            raise PermissionError(13, "Access is denied")

        monkeypatch.setattr(cache, "_within", refused)
        assert check.check("save")["reason"] == "it refused a small write"

    def test_low_memory_is_said_with_the_reason(self, folder, monkeypatch):
        gone(monkeypatch)
        monkeypatch.setattr(check, "_memory_free", lambda: int(1.1 * 1024 ** 3))
        found = check.check("start")
        assert found["reason"].endswith(". Windows has only 1.1 GB of memory free")
        assert found["memory_free"] == int(1.1 * 1024 ** 3)

    def test_plenty_of_memory_is_not_said(self, folder, monkeypatch):
        gone(monkeypatch)
        assert "of memory free" not in check.check("start")["reason"]

    def test_no_folder_chosen(self, folder, host):
        host.shared.opts.set(cache.OPT_FOLDER, "")
        found = check.check("start")
        assert found["state"] == check.FAILED and found["cause"] == "unset"
        assert found["reason"] == "no RAM disk folder is chosen in LLM Studio → Setup"

    def test_the_system_drive_is_said_as_the_cache_module_says_it(self, folder, monkeypatch):
        monkeypatch.setattr(cache, "drive_kind", lambda path: "system")
        found = check.check("start")
        assert found["reason"] == ("That folder is on the drive this machine starts from, "
                                   "which is not a RAM disk, so nothing is kept")
        assert found["cause"] == "refused"


class TestTheLock:
    def test_a_failure_blocks_until_acknowledged(self, folder, monkeypatch):
        gone(monkeypatch)
        found = check.check("start")
        assert found["blocks"] is True and found["episode"] == 1
        assert check.refusal() == check.REFUSAL
        found = check.acknowledge(1)
        assert found["blocks"] is False and found["acknowledged"] is True
        assert check.refusal() is None

    def test_the_acknowledgement_holds_while_it_keeps_failing(self, folder, monkeypatch):
        gone(monkeypatch)
        check.check("start")
        check.acknowledge()
        monkeypatch.setattr(cache, "folder_refusal", lambda raw: cache.STALLED)
        found = check.check("save")
        assert found["episode"] == 1 and found["blocks"] is False

    def test_it_ends_when_the_ram_disk_comes_back_and_fails_again(self, folder, monkeypatch):
        gone(monkeypatch)
        check.check("start")
        check.acknowledge(1)
        monkeypatch.setattr(cache, "_drive_there", lambda path: True)
        assert check.check("view")["state"] == check.OK
        gone(monkeypatch)
        found = check.check("save")
        assert found["episode"] == 2 and found["blocks"] is True and found["acknowledged"] is False

    def test_an_older_episodes_acknowledgement_is_ignored(self, folder, monkeypatch):
        gone(monkeypatch)
        check.check("start")
        monkeypatch.setattr(cache, "_drive_there", lambda path: True)
        check.check("view")
        gone(monkeypatch)
        check.check("view")
        assert check.acknowledge(1)["blocks"] is True
        assert check.acknowledge("nonsense")["blocks"] is True
        assert check.acknowledge(2)["blocks"] is False

    def test_nothing_to_acknowledge_while_it_answers(self, folder):
        check.check("start")
        assert check.acknowledge()["acknowledged"] is False
        assert check.blocking() is False

    def test_the_summary_is_what_a_view_carries(self, folder, monkeypatch):
        gone(monkeypatch)
        check.check("start")
        assert sorted(check.summary()) == ["acknowledged", "blocks", "drive", "episode",
                                           "reason", "state"]

    def test_a_restart_forgets_the_acknowledgement(self, folder, monkeypatch):
        gone(monkeypatch)
        check.check("start")
        check.acknowledge()
        check.forget()
        assert check.check("start")["blocks"] is True


class TestAim:
    def test_off_windows_there_is_no_aim(self, monkeypatch):
        monkeypatch.setattr(check.os, "name", "posix")
        assert REAL_AIM_STATUS() == {"windows": False, "running": None, "settings": False}
        assert check.open_settings() == (False, "AIM's RAM disk settings are a Windows program.")

    def test_the_settings_program_is_found_beside_the_running_ram_disk_program(self, tmp_path,
                                                                              monkeypatch):
        beside = tmp_path / "anywhere"
        beside.mkdir()
        (beside / check.SETTINGS_PROGRAM).write_text("")
        for name in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
            monkeypatch.delenv(name, raising=False)
        assert check._settings_program(beside) == beside / check.SETTINGS_PROGRAM
        assert check._settings_program(tmp_path / "elsewhere") is None

    def test_or_in_program_files(self, tmp_path, monkeypatch):
        installed = tmp_path / "Program Files" / "AIM Toolkit"
        installed.mkdir(parents=True)
        (installed / check.SETTINGS_PROGRAM).write_text("")
        monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
        monkeypatch.delenv("ProgramW6432", raising=False)
        assert check._settings_program(None) == installed / check.SETTINGS_PROGRAM

    def test_the_process_list_is_read_by_name_alone(self, monkeypatch):
        import sys
        import types

        class Process:
            def __init__(self, name, exe):
                self.info = {"name": name}
                self._exe = exe

            def exe(self):
                return self._exe

        fake = types.SimpleNamespace(process_iter=lambda fields: iter([
            Process("python.exe", "C:/Python/python.exe"),
            Process("RamDyn.exe", "C:/Tools/AIM/RamDyn.exe")]))
        monkeypatch.setitem(sys.modules, "psutil", fake)
        running, place = check._program_running()
        assert running is True and place == Path("C:/Tools/AIM")
        fake.process_iter = lambda fields: iter([Process("python.exe", "x")])
        assert check._program_running() == (False, None)


class TestWhenItIsAsked:
    def test_a_model_starting_with_caches_on_asks_again(self, folder, monkeypatch):
        asked = []
        monkeypatch.setattr(check, "check_later", lambda why="": asked.append(why))
        cache.launch_flags(object())
        assert asked == ["model"]

    def test_caches_off_asks_nothing_at_a_start(self, host, monkeypatch):
        asked = []
        monkeypatch.setattr(check, "check_later", lambda why="": asked.append(why))
        cache.launch_flags(object())
        assert asked == []

    def test_a_save_refused_for_its_folder_asks_again(self, folder, monkeypatch):
        asked = []
        monkeypatch.setattr(check, "check_later", lambda why="": asked.append(why))
        gone(monkeypatch)
        server = cache.Server.__new__(cache.Server)
        server._saving = threading.Lock()
        server.identity = "model"
        assert server.save("conversation", 0) is False
        assert asked == ["save"]


class TestTheReplyIsRefused:
    def test_begin_refuses_while_a_failure_is_not_acknowledged(self, folder, monkeypatch):
        import mc_llm_conversation_ops as ops
        import mc_llm_conversation_service as service

        gone(monkeypatch)
        check.check("start")
        with pytest.raises(service.Refused) as refused:
            ops._ram_disk_refusal(service)
        assert refused.value.code == service.RAM_DISK_OFF
        assert str(refused.value) == check.REFUSAL
        assert refused.value.detail["ram_disk"]["blocks"] is True
        assert service.STATUS[service.RAM_DISK_OFF] == 409
        check.acknowledge()
        ops._ram_disk_refusal(service)

    def test_capabilities_carry_the_reading(self, folder, monkeypatch):
        import mc_llm_conversation_service as service

        gone(monkeypatch)
        check.check("start")
        found = service.capabilities()["ram_disk"]
        assert found["state"] == check.FAILED and found["blocks"] is True and found["episode"] == 1


class TestTheRoute:
    def test_get_asks_if_old_and_post_checks_acknowledges_and_opens(self, folder, monkeypatch):
        import mc_ram_disk_api as api

        gone(monkeypatch)
        status, found = api.answer("GET")
        assert status == 200 and found["ok"] is True and found["blocks"] is True
        status, found = api.answer("POST", {"action": "acknowledge", "episode": found["episode"]})
        assert status == 200 and found["blocks"] is False
        monkeypatch.setattr(cache, "_drive_there", lambda path: True)
        status, found = api.answer("POST", {"action": "check"})
        assert found["state"] == check.OK
        monkeypatch.setattr(check, "open_settings", lambda: (False, "not here"))
        status, found = api.answer("POST", {"action": "open_settings"})
        assert status == 200 and found["ok"] is False and found["message"] == "not here"
        status, found = api.answer("POST", {"action": "nothing"})
        assert status == 400 and found["ok"] is False

    def test_install_asks_once_in_the_background(self, monkeypatch):
        import mc_ram_disk_api as api

        asked = []
        monkeypatch.setattr(check, "check_later", lambda why="": asked.append(why))
        assert api.install(None, None) is False
        assert asked == ["start"]
