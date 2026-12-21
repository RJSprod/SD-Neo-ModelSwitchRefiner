"""Saved prompt caches only on a RAM disk, and a save made only when it fits.

A saved prompt cache is the conversation's whole key/value cache, written after
every reply: about 15 GB for Qwen4 at a million tokens. Builds before 2026-12-17
kept them on the models folder's drive; since then they are kept only in a
folder on a RAM disk the user chose (``tests/test_llm_ram_disk_caches.py`` holds
the folder's rules), and a save that will not fit is skipped.

These tests hold that:

* every start removes the caches earlier builds kept on a drive -- the LLM data
  folder's :data:`DIRNAME` and every models folder's :data:`MODELS_DIRNAME` --
  whether or not it saves, and nothing else (``TestAStartSweepsTheOldFolders``);
* a save is weighed before it is made, from llama-server's own count of the
  slot's tokens and the model's cache per token (``TestTheWeight``);
* a save that would leave the RAM disk less than :data:`FREE_LEFT_BYTES` is not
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
from conftest import keep_caches_on_ram_disk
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


class TestAStartSweepsTheOldFolders:
    """Builds before 2026-12-17 kept caches on a drive: the LLM data folder's,
    then the default models folder's. Every start removes them, saving or not --
    the user's word was that a cache must never be on the SSD."""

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

    def old_caches(self, data, models, tmp_path):
        other = tmp_path / "E-Models"
        (other / cache.MODELS_DIRNAME).mkdir(parents=True)
        old = data / cache.DIRNAME
        old.mkdir()
        (old / "a-abc.slot").write_bytes(b"\0" * (3 * MB))
        (old / "b-abc.reroll").write_bytes(b"\0" * MB)
        (old / "notes.txt").write_text("the user's")
        (other / cache.MODELS_DIRNAME / "c-abc.slot").write_bytes(b"\0" * MB)
        (other / "model.slot").write_bytes(b"not ours: outside the cache folder")
        (models / cache.MODELS_DIRNAME).mkdir()
        (models / cache.MODELS_DIRNAME / "d-abc.slot").write_bytes(b"\0" * MB)
        return old, other

    def test_a_start_that_saves_on_the_ram_disk_removes_them_and_nothing_else(
            self, data, models, tmp_path, configuration, monkeypatch, caplog, ram_disk):
        old, other = self.old_caches(data, models, tmp_path)
        a_library(monkeypatch, default=models, others=[other])
        (ram_disk / "e-abc.slot").write_bytes(b"\0" * MB)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            flags = cache.launch_flags(configuration)

        assert flags == [cache.SLOT_SAVE_FLAG, str(ram_disk)]
        assert sorted(path.name for path in old.iterdir()) == ["notes.txt"]
        assert not list((other / cache.MODELS_DIRNAME).iterdir())
        assert not list((models / cache.MODELS_DIRNAME).iterdir())
        assert (other / "model.slot").exists()
        assert (ram_disk / "e-abc.slot").exists(), "the RAM disk's own are kept"
        said = [record.getMessage() for record in caplog.records
                if "earlier builds kept them on" in record.getMessage()]
        assert said and "removed 4 conversation cache files, 0.0 GB" in said[0]
        privacy(caplog.records, tmp_path)

    def test_a_start_with_caches_off_removes_them_too(self, data, models, tmp_path,
                                                       configuration, monkeypatch, host):
        old, other = self.old_caches(data, models, tmp_path)
        a_library(monkeypatch, default=models, others=[other])
        host.shared.opts.set(cache.OPT_SAVE, False)

        assert cache.launch_flags(configuration) == []

        assert sorted(path.name for path in old.iterdir()) == ["notes.txt"]
        assert not list((models / cache.MODELS_DIRNAME).iterdir())

    def test_the_first_start_of_the_page_removes_them_before_any_model_loads(
            self, data, models, tmp_path, monkeypatch, host):
        import model_chain

        old, other = self.old_caches(data, models, tmp_path)
        a_library(monkeypatch, default=models, others=[other])

        model_chain._recover_llm_models()

        assert sorted(path.name for path in old.iterdir()) == ["notes.txt"]

    def test_nothing_is_kept_in_the_old_folders_whatever_the_library_says(
            self, data, models, configuration, monkeypatch, host):
        a_library(monkeypatch, default=models)
        host.shared.opts.set(cache.OPT_SAVE, True)

        assert cache.launch_flags(configuration) == [], "no RAM disk folder: nothing"
        assert not (models / cache.MODELS_DIRNAME).exists()
        assert not (data / cache.DIRNAME).exists()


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
        return keep_caches_on_ram_disk(host, monkeypatch, tmp_path / "ram-disk")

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

    def test_a_full_ram_disk_gives_up_its_oldest_copies_first(
            self, server, folder, free, host):  # noqa: F811
        """2026-12-21: "If the 16 GB RAM disk fills, the oldest copy is dropped": within
        the budget, but short of the drive's room, the conversations used longest ago
        give up their copies -- only as many as it takes -- and this one is saved."""
        host.shared.opts.set(cache.OPT_BUDGET_GB, 100)
        slot = self.a_slot(server, tokens=1_000_000)
        running = self.a_qwen4(folder)
        oldest = saved_file(folder, running, "Bea/thread-2", size=3 * MB, age=7200)
        newer = saved_file(folder, running, "Cy/thread-3", size=3 * MB, age=60)
        expected = cache.expected_bytes(1_000_000, running.per_token, running.fixed)
        free["bytes"] = expected + cache.FREE_LEFT_BYTES - 2 * MB

        assert running.save(CONVERSATION, slot) is True
        assert not oldest.exists() and newer.exists()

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
