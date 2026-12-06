"""Saved prompt caches on the models drive, and a save made only when it fits.

A saved prompt cache is the conversation's whole key/value cache, written after
every reply: about 15 GB for Qwen4 at a million tokens. It was written into the
LLM data folder, on the drive the user said was nearly full, and the newest was
kept whatever it weighed. The approved design: the caches go to the models
drive -- a folder of their own in the default models folder -- and a save that
will not fit is skipped.

These tests hold that:

* the folder is the default models folder's :data:`MODELS_DIRNAME` once one has
  been chosen and is there, the LLM data folder's otherwise, and a start that
  saves sweeps the caches kept anywhere else (``TestTheFolder``);
* a save is weighed before it is made, from llama-server's own count of the
  slot's tokens and the model's cache per token (``TestTheWeight``);
* a save that would leave the drive less than :data:`FREE_LEFT_BYTES` is not
  made, counting as room the conversation's previous file and the caches the
  budget would remove anyway -- which go before the write, not after -- and a
  save that does not fit removes nothing (``TestASaveMadeOnlyWhenItFits``).

The library is stood in for by a module with the two functions this reads,
``default_folder()`` and ``folders()``, in the shapes ``mc_llm_library`` gives.
"""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest

import mc_llm_context as ctx
import mc_llm_paths
import mc_llm_runtime as runtime
import mc_llm_slot_cache as cache
from test_llm_slot_cache import a_model, a_server, saved_file, server  # noqa: F401

GB = 1024 ** 3
MB = 1024 ** 2
CONVERSATION = "Ada/thread-1"


def a_library(monkeypatch, default=None, others=()):
    """A stand-in :mod:`mc_llm_library`: ``default`` is the default models folder."""
    def folder(path, is_default):
        return types.SimpleNamespace(path=Path(path), label=str(path), is_default=is_default,
                                     is_today=False, exists=Path(path).is_dir(),
                                     writable=True, free_bytes=0, total_bytes=0)

    module = types.ModuleType("mc_llm_library")
    module.default_folder = lambda: folder(default, True) if default is not None else None
    module.folders = lambda: ([folder(default, True)] if default is not None else []) + [
        folder(other, False) for other in others]
    monkeypatch.setitem(sys.modules, "mc_llm_library", module)
    return module


@pytest.fixture
def data(tmp_path, monkeypatch, host):
    root = tmp_path / "llm-data"
    root.mkdir()
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: root)
    return root


@pytest.fixture
def models(tmp_path):
    made = tmp_path / "D-Models"
    made.mkdir()
    return made


def privacy(records, *places):
    """No log line names a place on the machine."""
    for record in records:
        text = record.getMessage()
        for place in places:
            assert str(place) not in text


# --------------------------------------------------------------------------- #
# The folder
# --------------------------------------------------------------------------- #


class TestTheFolder:

    def test_without_a_default_models_folder_it_is_the_llm_data_folders(self, data,
                                                                         monkeypatch):
        a_library(monkeypatch, default=None)

        assert cache.directory() == data / cache.DIRNAME

    def test_without_the_library_at_all_it_is_the_llm_data_folders(self, data, monkeypatch):
        monkeypatch.setitem(sys.modules, "mc_llm_library", None)

        assert cache.directory() == data / cache.DIRNAME

    def test_once_a_default_is_chosen_it_is_a_folder_of_its_own_in_it(self, data, models,
                                                                       monkeypatch):
        a_library(monkeypatch, default=models)

        assert cache.directory() == models / cache.MODELS_DIRNAME

    def test_a_default_that_is_not_there_leaves_them_in_the_llm_data_folder(
            self, data, tmp_path, monkeypatch):
        a_library(monkeypatch, default=tmp_path / "unplugged")

        assert cache.directory() == data / cache.DIRNAME

    def test_a_library_that_fails_leaves_them_in_the_llm_data_folder(self, data,
                                                                     monkeypatch):
        module = a_library(monkeypatch)

        def broken():
            raise OSError("library.json could not be read")

        module.default_folder = broken

        assert cache.directory() == data / cache.DIRNAME


class TestAStartSweepsTheOtherFolders:
    """A server reads files from the one folder it was started with, so a cache
    kept anywhere else is only taking room -- and the first place it was taking
    it was the drive the user asked to have it moved off."""

    LISTS_IT = "  --slot-save-path PATH   path to save slot kv cache (default: disabled)\n"

    @pytest.fixture(autouse=True)
    def forget(self, host):
        runtime._capabilities.clear()
        yield
        runtime._capabilities.clear()

    @pytest.fixture
    def configuration(self, tmp_path, monkeypatch):
        executable = tmp_path / "llama-server"
        executable.write_text("")
        monkeypatch.setattr(runtime.subprocess, "run",
                            lambda *args, **kwargs: types.SimpleNamespace(stdout=self.LISTS_IT,
                                                                          stderr=""))
        return runtime.Config(
            runtime=executable, model=a_model(tmp_path), mmproj=None, gpu_index=0,
            device="CUDA0", gpu_layers="all", context_size=8192, context_mode="fixed",
            context_buffer_gb=4.0, kv_type_k="f16", kv_type_v="f16")

    def test_the_start_saves_into_the_models_folder_and_makes_it(self, data, models,
                                                                 configuration, monkeypatch):
        a_library(monkeypatch, default=models)

        flags = cache.launch_flags(configuration)

        assert flags == [cache.SLOT_SAVE_FLAG, str(models / cache.MODELS_DIRNAME)]
        assert (models / cache.MODELS_DIRNAME).is_dir()

    def test_the_caches_kept_elsewhere_are_removed_and_nothing_else(
            self, data, models, tmp_path, configuration, monkeypatch, caplog):
        other = tmp_path / "E-Models"
        (other / cache.MODELS_DIRNAME).mkdir(parents=True)
        a_library(monkeypatch, default=models, others=[other])
        old = data / cache.DIRNAME
        old.mkdir()
        (old / "a-abc.slot").write_bytes(b"\0" * (3 * MB))
        (old / "b-abc.slot").write_bytes(b"\0" * MB)
        (old / "notes.txt").write_text("the user's")
        (other / cache.MODELS_DIRNAME / "c-abc.slot").write_bytes(b"\0" * MB)
        (other / "model.slot").write_bytes(b"not ours: outside the cache folder")
        current = models / cache.MODELS_DIRNAME
        current.mkdir()
        (current / "d-abc.slot").write_bytes(b"\0" * MB)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            cache.launch_flags(configuration)

        assert sorted(path.name for path in old.iterdir()) == ["notes.txt"]
        assert not list((other / cache.MODELS_DIRNAME).iterdir())
        assert (other / "model.slot").exists()
        assert (current / "d-abc.slot").exists()
        said = [record.getMessage() for record in caplog.records
                if "no longer kept in" in record.getMessage()]
        assert said and "removed 3 saved prompt caches, 0.0 GB" in said[0]
        privacy(caplog.records, tmp_path)

    def test_with_no_default_the_llm_data_folder_is_kept_and_the_models_ones_swept(
            self, data, tmp_path, configuration, monkeypatch):
        other = tmp_path / "E-Models"
        (other / cache.MODELS_DIRNAME).mkdir(parents=True)
        (other / cache.MODELS_DIRNAME / "c-abc.slot").write_bytes(b"\0" * MB)
        a_library(monkeypatch, default=None, others=[other])
        old = data / cache.DIRNAME
        old.mkdir()
        (old / "a-abc.slot").write_bytes(b"\0" * MB)

        assert cache.launch_flags(configuration) == [cache.SLOT_SAVE_FLAG, str(old)]

        assert (old / "a-abc.slot").exists()
        assert not (other / cache.MODELS_DIRNAME / "c-abc.slot").exists()

    def test_a_start_that_does_not_save_sweeps_nothing(self, data, models, configuration,
                                                       monkeypatch, host):
        a_library(monkeypatch, default=models)
        old = data / cache.DIRNAME
        old.mkdir()
        (old / "a-abc.slot").write_bytes(b"\0" * MB)
        host.shared.opts.set(cache.OPT_SAVE, False)

        assert cache.launch_flags(configuration) == []
        assert (old / "a-abc.slot").exists()


# --------------------------------------------------------------------------- #
# The weight
# --------------------------------------------------------------------------- #


class TestTheWeight:

    def test_qwen4_at_a_million_tokens_weighs_its_cache(self):
        # 13,600 bytes a token in q8_0 (ten attending blocks and the indexer's
        # keys), and Qwen4's recurrent state with its 32 checkpoints.
        weight = cache.expected_bytes(1_048_576, 13_600.0, fixed=60 * MB)

        assert weight == (1_048_576 * (13_600 + cache.TOKEN_OVERHEAD_BYTES)
                          + 60 * MB * (1 + cache.CHECKPOINTS_AT_MOST) + MB)
        assert 15 * GB < weight < 16 * GB

    def test_a_model_without_recurrent_state_carries_no_checkpoints(self):
        assert cache.expected_bytes(40_000, 2048.0) == 40_000 * (2048 + 16) + MB

    def test_a_short_conversation_carries_one_checkpoint_a_spacing(self):
        assert cache.expected_bytes(9_000, 0.0, fixed=10 * MB) == (
            9_000 * 16 + 10 * MB * (1 + 2) + MB)

    def test_the_start_weighs_the_whole_model_wherever_its_blocks_run(self, tmp_path):
        model = a_model(tmp_path)
        on_card = ctx.Placement(gpu_layers=ctx.ALL_LAYERS, kv_type_k="f16", kv_type_v="f16")
        on_processor = ctx.Placement(gpu_layers=0, kv_type_k="f16", kv_type_v="f16",
                                     on_gpu=False)
        configuration = types.SimpleNamespace(model=model)

        card = runtime._saved_cache_weights(configuration, on_card)
        processor = runtime._saved_cache_weights(configuration, on_processor)

        # Four blocks, two key/value heads of 64, keys and values in f16.
        assert card == (4 * 2 * (64 * 2 + 64 * 2), 0)
        assert processor == card

    def test_a_header_that_cannot_be_read_weighs_nothing(self, tmp_path):
        broken = tmp_path / "broken.gguf"
        broken.write_bytes(b"not a gguf")

        assert runtime._saved_cache_weights(types.SimpleNamespace(model=broken),
                                            ctx.Placement()) == (0.0, 0)

    def test_a_start_that_saves_hands_its_weights_to_the_server(self, tmp_path, host):
        model = a_model(tmp_path)
        executable = tmp_path / "llama-server"
        executable.write_text("")
        configuration = runtime.Config(
            runtime=executable, model=model, mmproj=None, gpu_index=0, device="CPU",
            gpu_layers="0", context_size=8192, context_mode="fixed", context_buffer_gb=4.0,
            kv_type_k="f16", kv_type_v="f16")
        placement = ctx.Placement(gpu_layers=0, kv_type_k="f16", kv_type_v="f16",
                                  on_gpu=False)
        process = types.SimpleNamespace(port=58915, api_key="secret")

        made = runtime._saved_caches_for(process, [cache.SLOT_SAVE_FLAG, str(tmp_path)],
                                         executable, configuration, placement, None)

        assert made is not None and (made.per_token, made.fixed) == (2048.0, 0)

    def test_the_server_is_handed_the_weights(self, tmp_path):
        process = types.SimpleNamespace(port=58915, api_key="secret")
        made = cache.started(process, [cache.SLOT_SAVE_FLAG, str(tmp_path)], "abc123abc123",
                             per_token=13_600.0, fixed=60 * MB)

        assert (made.per_token, made.fixed) == (13_600.0, 60 * MB)


# --------------------------------------------------------------------------- #
# A save made only when it fits
# --------------------------------------------------------------------------- #


class TestASaveMadeOnlyWhenItFits:

    @pytest.fixture
    def folder(self, tmp_path, monkeypatch, host):
        monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
        made = tmp_path / cache.DIRNAME
        made.mkdir()
        return made

    @pytest.fixture
    def free(self, monkeypatch):
        """The drive's free space, as a test sets it."""
        room = {"bytes": 100 * GB}
        monkeypatch.setattr(cache, "free_bytes", lambda folder: room["bytes"])
        return room

    def a_slot(self, server, tokens=None, slot=3, n_ctx=1_048_576):  # noqa: F811
        entry = server.slots[slot]
        entry["n_ctx"] = n_ctx
        if tokens is not None:
            entry["n_prompt_tokens"] = tokens
            entry["id_task"] = 12
        return slot

    def a_qwen4(self, folder):
        running = a_server(folder)
        running.per_token, running.fixed = 13_600.0, 60 * MB
        return running

    def test_a_save_that_would_leave_the_drive_short_is_not_made(
            self, server, folder, free, caplog, tmp_path):  # noqa: F811
        slot = self.a_slot(server, tokens=1_000_000)
        free["bytes"] = 15 * GB

        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert self.a_qwen4(folder).save(CONVERSATION, slot) is False

        assert server.posted("save") == []
        said = [record.getMessage() for record in caplog.records
                if "was not saved" in record.getMessage()]
        assert said and "about 14.6 GB" in said[0] and "15.0 GB free" in said[0]
        privacy(caplog.records, tmp_path)

    def test_a_save_that_fits_is_made(self, server, folder, free):  # noqa: F811
        slot = self.a_slot(server, tokens=1_000_000)
        free["bytes"] = 18 * GB

        assert self.a_qwen4(folder).save(CONVERSATION, slot) is True
        assert len(server.posted("save")) == 1

    def test_the_reserve_is_what_decides_and_it_is_kept_to_the_byte(
            self, server, folder, free):  # noqa: F811
        slot = self.a_slot(server, tokens=1_000_000)
        running = self.a_qwen4(folder)
        expected = cache.expected_bytes(1_000_000, running.per_token, running.fixed)

        free["bytes"] = expected + cache.FREE_LEFT_BYTES - 1
        assert running.save(CONVERSATION, slot) is False
        free["bytes"] = expected + cache.FREE_LEFT_BYTES
        assert running.save(CONVERSATION, slot) is True

    def test_the_conversations_previous_file_is_room_the_write_has(
            self, server, folder, free, host):  # noqa: F811
        host.shared.opts.set(cache.OPT_BUDGET_GB, 100)
        slot = self.a_slot(server, tokens=1_000_000)
        running = self.a_qwen4(folder)
        previous = saved_file(folder, running, CONVERSATION, size=MB)
        expected = cache.expected_bytes(1_000_000, running.per_token, running.fixed)
        free["bytes"] = expected + cache.FREE_LEFT_BYTES - MB // 2

        assert running.save(CONVERSATION, slot) is True
        assert previous.exists()

    def test_the_caches_the_budget_removes_go_before_the_write(
            self, server, folder, free, host):  # noqa: F811
        host.shared.opts.set(cache.OPT_BUDGET_GB, 4)
        slot = self.a_slot(server, tokens=1_000_000)
        running = self.a_qwen4(folder)
        other = saved_file(folder, running, "Bea/thread-2", size=3 * MB, age=60)
        expected = cache.expected_bytes(1_000_000, running.per_token, running.fixed)
        # Short by a megabyte, unless the other conversation's cache goes first.
        free["bytes"] = expected + cache.FREE_LEFT_BYTES - MB
        there_at_the_write = []
        answer = server.handle

        def handle(method, url, body, headers):
            if url.endswith("action=save"):
                there_at_the_write.append(other.exists())
            return answer(method, url, body, headers)

        server.handle = handle

        assert running.save(CONVERSATION, slot) is True
        assert there_at_the_write == [False]

    def test_a_save_that_does_not_fit_removes_nothing(self, server, folder, free,
                                                      host):  # noqa: F811
        host.shared.opts.set(cache.OPT_BUDGET_GB, 4)
        slot = self.a_slot(server, tokens=1_000_000)
        running = self.a_qwen4(folder)
        other = saved_file(folder, running, "Bea/thread-2", size=3 * MB, age=60)
        free["bytes"] = GB

        assert running.save(CONVERSATION, slot) is False
        assert other.exists()

    def test_a_build_that_does_not_count_the_slot_is_taken_at_its_whole_context(
            self, server, folder, free):  # noqa: F811
        slot = self.a_slot(server, tokens=None, n_ctx=1_048_576)
        free["bytes"] = 15 * GB

        assert self.a_qwen4(folder).save(CONVERSATION, slot) is False
        free["bytes"] = 20 * GB
        assert self.a_qwen4(folder).save(CONVERSATION, slot) is True

    def test_a_slots_list_that_fails_leaves_the_reserve_alone_to_decide(
            self, server, folder, free):  # noqa: F811
        slot = self.a_slot(server, tokens=1_000_000)
        answer = server.handle

        def handle(method, url, body, headers):
            if method == "GET" and url.endswith("/slots"):
                raise OSError("connection reset")
            return answer(method, url, body, headers)

        server.handle = handle
        free["bytes"] = cache.FREE_LEFT_BYTES - 1
        assert self.a_qwen4(folder).save(CONVERSATION, slot) is False
        free["bytes"] = cache.FREE_LEFT_BYTES
        assert self.a_qwen4(folder).save(CONVERSATION, slot) is True

    def test_a_drive_whose_free_space_cannot_be_read_is_saved_to_as_before(
            self, server, folder, free):  # noqa: F811
        slot = self.a_slot(server, tokens=1_000_000)
        free["bytes"] = None

        assert self.a_qwen4(folder).save(CONVERSATION, slot) is True

    def test_free_space_is_read_off_the_folders_own_drive(self, tmp_path, monkeypatch):
        seen = []

        def usage(path):
            seen.append(path)
            return types.SimpleNamespace(total=500 * GB, used=1, free=7 * GB)

        import shutil

        monkeypatch.setattr(shutil, "disk_usage", usage)

        assert cache.free_bytes(tmp_path) == 7 * GB
        assert seen == [str(tmp_path)]


class TestThePruneBeforeTheWrite:

    def test_the_file_about_to_be_written_counts_at_its_expected_weight(self, tmp_path):
        older = tmp_path / "a-abc.slot"
        older.write_bytes(b"\0" * (2 * MB))

        doomed = cache.beyond_budget(tmp_path, keep="new-abc.slot", budget=4 * MB,
                                     incoming=3 * MB)

        assert doomed == [(older, 2 * MB)]
        assert cache.beyond_budget(tmp_path, keep="new-abc.slot", budget=4 * MB,
                                   incoming=MB) == []

    def test_an_existing_file_counts_at_the_larger_of_the_two(self, tmp_path):
        older = tmp_path / "a-abc.slot"
        older.write_bytes(b"\0" * (2 * MB))
        kept = tmp_path / "new-abc.slot"
        kept.write_bytes(b"\0" * MB)

        assert cache.prune(tmp_path, keep=kept.name, budget=4 * MB, incoming=3 * MB) == 1
        assert kept.exists() and not older.exists()
