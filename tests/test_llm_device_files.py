"""One model, and the file each device runs (mc_llm_device_files).

The user's approved Setup: Qwen4 35B-A3B is one model with a file per device --
UD-Q5_K_XL on the RTX 5090, UD-IQ4_XS on the RTX 3090, UD-Q3_K_XL on the Intel
GPU or the processor -- each chosen on the fly, and a device nobody has chosen
for runs what the library recommends for its memory.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

import mc_llm_device_files as files

MiB = 1024 * 1024
GROUP = "qwen4-35b-a3b"


@pytest.fixture
def store(tmp_path, monkeypatch):
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm")
    files.forget()
    yield tmp_path / "llm" / "data" / files.STORE_NAME
    files.forget()


@pytest.fixture
def library(monkeypatch):
    """A stand-in library whose recommendation records what it was asked."""
    asked = []

    def recommended_tier(group, *, vram_bytes=None, system=False):
        asked.append((group, vram_bytes, system))
        if system:
            return "qwen4-ud-q3-k-xl"
        return "qwen4-ud-q5-k-xl" if vram_bytes >= 30 * 1024 * MiB else "qwen4-ud-iq4-xs"

    stand_in = types.ModuleType("mc_llm_library")
    stand_in.recommended_tier = recommended_tier
    monkeypatch.setitem(sys.modules, "mc_llm_library", stand_in)
    return asked


@pytest.fixture
def cards(monkeypatch):
    """Two cards: the RTX 5090 at index 0 and the RTX 3090 at index 1."""
    import mc_llm_setup

    memory = {"0": 32607, "1": 24576}

    def device_for_token(token, offered=None):
        index = str(token).rpartition(":")[2]
        if index not in memory:
            return None
        return types.SimpleNamespace(memory_total_mb=memory[index])

    monkeypatch.setattr(mc_llm_setup, "device_for_token", device_for_token)


class TestPlaces:
    @pytest.mark.parametrize("token, place", [
        ("gpu:0", "card:0"),
        ("mixed_aggressive:0", "card:0"),
        ("mixed_conservative:1", "card:1"),
        ("minimum:0", "card:0"),
        ("mixed:0", "card:0"),
        ("0", "card:0"),
        ("-1", "cpu"),
        ("cpu:-1", "cpu"),
        ("cpu", "cpu"),
        ("sycl:0", "sycl:0"),
        ("SYCL:1", "sycl:1"),
        ("", ""),
        ("nonsense", ""),
        ("sycl:x", ""),
    ])
    def test_a_token_names_a_place_without_how_it_holds_its_weights(self, token, place):
        assert files.place_of(token) == place

    def test_the_intel_gpu_and_the_processor_use_the_machines_memory(self):
        assert files.uses_system_memory("sycl:0") and files.uses_system_memory("cpu:-1")
        assert not files.uses_system_memory("gpu:0")


class TestChoosing:
    def test_a_cards_file_holds_for_every_way_it_holds_its_weights(self, store):
        files.set_file(GROUP, "gpu:0", "qwen4-ud-q4-k-xl")

        assert files.file_for(GROUP, "mixed_aggressive:0") == "qwen4-ud-q4-k-xl"
        assert files.file_for(GROUP, "minimum:0") == "qwen4-ud-q4-k-xl"
        assert files.chosen(GROUP, "gpu:1") == ""

    def test_each_device_keeps_its_own(self, store):
        files.set_file(GROUP, "gpu:0", "qwen4-ud-q5-k-xl")
        files.set_file(GROUP, "gpu:1", "qwen4-ud-iq4-xs")
        files.set_file(GROUP, "sycl:0", "qwen4-ud-q3-k-xl")
        files.set_file(GROUP, "cpu:-1", "qwen4-ud-iq2-xs")

        assert [files.file_for(GROUP, token) for token in ("gpu:0", "gpu:1", "sycl:0", "-1")] \
            == ["qwen4-ud-q5-k-xl", "qwen4-ud-iq4-xs", "qwen4-ud-q3-k-xl", "qwen4-ud-iq2-xs"]

    def test_a_file_of_ones_own_is_kept_as_its_path(self, store, tmp_path):
        mine = tmp_path / "models" / "Qwen4-35B-A3B-Q6_K-00001-of-00002.gguf"
        files.set_file(GROUP, "gpu:0", str(mine))

        assert files.file_for(GROUP, "gpu:0") == str(mine)
        assert files.is_path(files.file_for(GROUP, "gpu:0"))
        assert not files.is_path("qwen4-ud-q5-k-xl")

    def test_the_choice_is_written_and_read_back(self, store):
        files.set_file(GROUP, "gpu:1", "qwen4-ud-iq4-xs")

        written = json.loads(store.read_text(encoding="utf-8"))
        assert written == {"version": files.SCHEMA,
                           "models": {GROUP: {"card:1": "qwen4-ud-iq4-xs"}}}
        assert files.table() == {GROUP: {"card:1": "qwen4-ud-iq4-xs"}}

    def test_an_empty_choice_puts_the_device_back_on_the_recommendation(
            self, store, library, cards):
        files.set_file(GROUP, "gpu:0", "qwen4-ud-q3-k-xl")
        files.set_file(GROUP, "gpu:0", "")

        assert files.chosen(GROUP, "gpu:0") == ""
        assert files.file_for(GROUP, "gpu:0") == "qwen4-ud-q5-k-xl"
        assert files.table() == {}

    def test_a_choice_needs_a_model_and_a_device(self, store):
        with pytest.raises(ValueError):
            files.set_file(GROUP, "nonsense", "qwen4-ud-q5-k-xl")
        with pytest.raises(ValueError):
            files.set_file("", "gpu:0", "qwen4-ud-q5-k-xl")

    def test_a_store_that_cannot_be_read_is_no_choice(self, store, library, cards):
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text("{not json", encoding="utf-8")

        assert files.table() == {}
        assert files.file_for(GROUP, "gpu:1") == "qwen4-ud-iq4-xs"


class TestTheRecommendation:
    def test_a_card_is_asked_for_by_its_own_memory(self, store, library, cards):
        assert files.file_for(GROUP, "gpu:0") == "qwen4-ud-q5-k-xl"
        assert files.file_for(GROUP, "mixed_aggressive:1") == "qwen4-ud-iq4-xs"

        assert library == [(GROUP, 32607 * MiB, False), (GROUP, 24576 * MiB, False)]

    def test_the_intel_gpu_and_the_processor_are_asked_as_the_machines_memory(
            self, store, library, cards):
        assert files.file_for(GROUP, "sycl:0") == "qwen4-ud-q3-k-xl"
        assert files.file_for(GROUP, "cpu:-1") == "qwen4-ud-q3-k-xl"

        assert library == [(GROUP, None, True), (GROUP, None, True)]

    def test_a_card_that_is_not_here_gets_nothing(self, store, library, cards):
        assert files.file_for(GROUP, "gpu:7") == ""
        assert library == []

    def test_a_library_that_cannot_answer_gets_nothing(self, store, cards, monkeypatch):
        def recommended_tier(group, **_keywords):
            raise RuntimeError("no such model")

        stand_in = types.ModuleType("mc_llm_library")
        stand_in.recommended_tier = recommended_tier
        monkeypatch.setitem(sys.modules, "mc_llm_library", stand_in)

        assert files.file_for(GROUP, "gpu:0") == ""

    def test_a_choice_wins_over_the_recommendation(self, store, library, cards):
        files.set_file(GROUP, "gpu:0", "qwen4-ud-iq4-xs")

        assert files.file_for(GROUP, "gpu:0") == "qwen4-ud-iq4-xs"
        assert library == []


class TestAfterAMove:
    def test_a_kept_path_names_the_moved_copy(self, store, tmp_path):
        old = tmp_path / "C" / "models" / "mine-00001-of-00002.gguf"
        new = tmp_path / "D" / "models" / "mine-00001-of-00002.gguf"
        files.set_file(GROUP, "gpu:0", str(old))
        files.set_file(GROUP, "gpu:1", "qwen4-ud-iq4-xs")
        files.set_file("gemma4", "sycl:0", str(tmp_path / "C" / "other.gguf"))

        assert files.repoint({old: new}) == 1

        assert files.file_for(GROUP, "gpu:0") == str(new)
        assert files.file_for(GROUP, "gpu:1") == "qwen4-ud-iq4-xs"
        assert files.chosen("gemma4", "sycl:0") == str(tmp_path / "C" / "other.gguf")

    def test_a_catalogue_id_is_never_taken_for_a_path(self, store, tmp_path, monkeypatch):
        """Even when a file of that very name, in the folder the WebUI runs from,
        was moved: an id names a catalogue entry, not a file."""
        import pathlib

        monkeypatch.chdir(tmp_path)
        files.set_file(GROUP, "gpu:0", "qwen4-ud-q5-k-xl")

        moved = {pathlib.Path("qwen4-ud-q5-k-xl").resolve(): tmp_path / "x.gguf"}
        assert files.repoint(moved) == 0
        assert files.chosen(GROUP, "gpu:0") == "qwen4-ud-q5-k-xl"

    def test_nothing_to_repoint_writes_nothing(self, store, tmp_path):
        assert files.repoint({}) == 0
        assert files.repoint({tmp_path / "a.gguf": tmp_path / "b.gguf"}) == 0
        assert not store.exists()
