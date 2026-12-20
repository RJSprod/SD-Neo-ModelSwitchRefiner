"""llama-server's copies of conversations in system RAM (mc_llm_prompt_ram, docs/07 §74).

The user, 2026-12-12: "rather than writing to disk, can we just go to system RAM? If I
understand correctly, Qwen4 cache is less than 1 GB, and I have plenty on my system
RAM." llama.cpp b13007 keeps the copies by itself; what is checked here is the room a
long context is given for them, what the server's log says they take, and where that
is said.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest

import mc_broker
import mc_gguf
import mc_llm_context
import mc_llm_model_settings
import mc_llm_prompt_ram as ram
import mc_llm_runtime

GIB = 1024 ** 3
MIB = 1024 ** 2
QWEN4_PER_TOKEN = 13_600
"""Qwen4's cache and indexer a token at q8_0, as the 5090's report has them (docs/07 §54.10)."""
MILLION = 1_081_344

STATE = ("srv        update:  - cache state: 2 prompts, 1234.500 MiB (limits: 8192.000 MiB, "
         "1081344 tokens, 5000000 est)")


# ------------------------------------------------------------------ sized --


class TestTheRoomALongContextIsGiven:
    def test_a_million_tokens_on_a_large_machine_is_one_conversation(self):
        # Learn's beside it until 2026-12-12; Learn has a start of its own since.
        wanted = QWEN4_PER_TOKEN * ram.STATE_MARGIN * MILLION / MIB

        assert ram.wanted_mib(QWEN4_PER_TOKEN, MILLION, 192 * GIB) == int(wanted)
        assert int(wanted) > ram.LLAMA_DEFAULT_MIB

    def test_never_more_than_its_share_of_the_machine(self):
        assert ram.wanted_mib(QWEN4_PER_TOKEN, MILLION, 96 * GIB) == int(96 * GIB * ram.MOST_SHARE / MIB)

    def test_never_less_than_llama_cpps_own(self):
        assert ram.wanted_mib(QWEN4_PER_TOKEN, 65_536, 96 * GIB) == ram.LLAMA_DEFAULT_MIB
        assert ram.wanted_mib(QWEN4_PER_TOKEN, MILLION, 16 * GIB) == ram.LLAMA_DEFAULT_MIB

    @pytest.mark.parametrize("per_token, context, total", [
        (0, MILLION, 96 * GIB), (QWEN4_PER_TOKEN, 0, 96 * GIB), (QWEN4_PER_TOKEN, MILLION, 0),
        ("x", MILLION, 96 * GIB), (None, MILLION, 96 * GIB)])
    def test_anything_unknown_is_llama_cpps_own(self, per_token, context, total):
        assert ram.wanted_mib(per_token, context, total) == ram.LLAMA_DEFAULT_MIB


@pytest.fixture
def build(monkeypatch):
    """A build that lists ``--cache-ram``, Qwen4's price a token and 96 GiB of RAM."""
    listed = {ram.FLAG}
    monkeypatch.setattr(mc_llm_runtime, "runtime_supports",
                        lambda flag, configuration=None: flag in listed)
    monkeypatch.setattr(mc_gguf, "describe", lambda model: SimpleNamespace(usable=True))
    monkeypatch.setattr(mc_llm_context, "kv_bytes_per_token", lambda gguf, placement: QWEN4_PER_TOKEN)
    monkeypatch.setattr(mc_broker, "total_ram_bytes", lambda: 96 * GIB)
    return listed


def placed(context):
    return SimpleNamespace(context=context, on_gpu=True)


class TestTheFlag:
    def test_a_long_context_is_given_its_room(self, build, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            flags = ram.flags(SimpleNamespace(model="m.gguf"), placed(MILLION))

        assert flags == [ram.FLAG, str(int(96 * GIB * ram.MOST_SHARE / MIB))]
        (line,) = [record.getMessage() for record in caplog.records
                   if "conversations in system RAM" in record.getMessage()]
        assert line.endswith("llama-server may keep up to 17.2 GB of conversations in system RAM "
                             "(1,081,344 tokens of context)")

    def test_from_where_a_context_is_long(self, build, monkeypatch):
        """With a cache wide enough that the shortest long context outgrows llama.cpp's
        own room: Qwen4's at that context fits in it, and is given no flag."""
        monkeypatch.setattr(mc_llm_context, "kv_bytes_per_token", lambda gguf, placement: 60_000)
        shortest = mc_llm_model_settings.SIDE_CACHE_FROM

        assert ram.flags(SimpleNamespace(model="m.gguf"), placed(shortest))[:1] == [ram.FLAG]
        assert ram.flags(SimpleNamespace(model="m.gguf"), placed(shortest - 1)) == []

    def test_learns_own_start_is_given_nothing(self, build):
        """Learn's conversation runs on a start of its own (2026-12-12) that is stopped
        when Learn closes: it keeps llama.cpp's own limit, at any context."""
        learns = SimpleNamespace(model="m.gguf", asked_context=MILLION)

        assert ram.flags(learns, placed(MILLION)) == []
        assert ram.flags(SimpleNamespace(model="m.gguf", asked_context=0),
                         placed(MILLION))[:1] == [ram.FLAG]

    def test_a_build_that_does_not_list_it_is_given_nothing(self, build):
        build.clear()

        assert ram.flags(SimpleNamespace(model="m.gguf"), placed(MILLION)) == []

    def test_room_no_larger_than_llama_cpps_own_is_not_asked_for(self, build, monkeypatch):
        monkeypatch.setattr(mc_llm_context, "kv_bytes_per_token", lambda gguf, placement: 100)

        assert ram.flags(SimpleNamespace(model="m.gguf"), placed(MILLION)) == []

    def test_a_model_that_cannot_be_read_is_given_nothing(self, build, monkeypatch):
        def broken(model):
            raise OSError("gone")

        monkeypatch.setattr(mc_gguf, "describe", broken)

        assert ram.flags(SimpleNamespace(model="m.gguf"), placed(MILLION)) == []

    def test_a_start_carries_it_among_its_optional_flags(self, monkeypatch):
        monkeypatch.setattr(mc_llm_runtime, "accelerator_flags", lambda *args: [])
        monkeypatch.setattr(mc_llm_runtime, "_wangp_thread_flags", lambda *args: [])
        monkeypatch.setattr(mc_llm_runtime, "_template_flags", lambda *args: [])
        monkeypatch.setattr(mc_llm_runtime, "_control_vector_flags", lambda *args: [])
        monkeypatch.setattr(mc_llm_runtime, "_video_flags", lambda *args: [])
        monkeypatch.setattr(mc_llm_runtime, "_saved_cache_flags", lambda *args: [])
        monkeypatch.setattr(mc_llm_runtime, "_with_runtime", lambda configuration, runtime: configuration)
        monkeypatch.setattr(ram, "flags", lambda configuration, placement: [ram.FLAG, "17000"])

        flags = mc_llm_runtime._launch_flags(SimpleNamespace(model="m.gguf"), placed(MILLION), None)

        assert flags == [ram.FLAG, "17000"]
        assert ram.FLAG in mc_llm_runtime.OPTIONAL_FLAGS


# ------------------------------------------------------------------- said --


class TestWhatTheCopiesTake:
    def test_the_last_state_the_log_says(self):
        older = STATE.replace("1234.500", "10.000").replace("2 prompts", "1 prompts")

        assert ram.held_bytes(older + "\nsome line\n" + STATE + "\n") == int(1234.5 * MIB)

    def test_one_prompt(self):
        assert ram.held_bytes(STATE.replace("2 prompts", "1 prompt")) == int(1234.5 * MIB)

    @pytest.mark.parametrize("text", ["", None, "nothing about it", "cache state: some prompts"])
    def test_a_log_that_does_not_say_is_none(self, text):
        assert ram.held_bytes(text) is None

    def test_said_in_gigabytes(self):
        assert ram.said(int(1234.5 * MIB)) == "1.3 GB of conversations in system RAM"
        assert ram.said(0) == "" and ram.said(None) == ""

    def test_the_runtime_reads_it_from_its_servers_log(self, tmp_path):
        log = tmp_path / "llama-server.log"
        log.write_text("an earlier start\n" + STATE + "\n", encoding="utf-8")
        server = SimpleNamespace(_lock=threading.Lock(), _log=(str(log), 0), _running=True)

        assert mc_llm_runtime.Runtime.prompt_cache_bytes(server) == int(1234.5 * MIB)
        server._running = False
        assert mc_llm_runtime.Runtime.prompt_cache_bytes(server) is None

    def test_only_this_starts_lines_are_read(self, tmp_path):
        log = tmp_path / "llama-server.log"
        earlier = STATE + "\n"
        log.write_text(earlier + "this start\n", encoding="utf-8")
        server = SimpleNamespace(_lock=threading.Lock(), _log=(str(log), len(earlier)), _running=True)

        assert mc_llm_runtime.Runtime.prompt_cache_bytes(server) is None


class TestTheReplysLine:
    def test_it_says_the_prompt_what_came_from_the_cache_and_what_the_copies_take(
            self, monkeypatch, caplog):
        import mc_llm_sessions as sessions

        server = SimpleNamespace(prompt_cache_bytes=lambda: int(1234.5 * MIB))
        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": SimpleNamespace(runtime=server))
        with caplog.at_level(logging.INFO, logger="model_chain"):
            sessions._say_cached({"total": 26113, "cache": 25000, "processed": 26113, "ms": 0})

        (line,) = [record.getMessage() for record in caplog.records]
        assert line.endswith("the reply's prompt was 26,113 tokens, 25,000 of them (96%) from "
                             "llama-server's cache; the other 1,113 read in 0.0s; it keeps "
                             "1.3 GB of conversations in system RAM")

    def test_without_a_word_from_the_server_the_counts_alone(self, monkeypatch, caplog):
        import mc_llm_sessions as sessions

        server = SimpleNamespace(prompt_cache_bytes=lambda: None)
        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": SimpleNamespace(runtime=server))
        with caplog.at_level(logging.INFO, logger="model_chain"):
            sessions._say_cached({"total": 400, "cache": 0, "processed": 400, "ms": 0})
            sessions._say_cached(None)

        (line,) = [record.getMessage() for record in caplog.records]
        assert line.endswith("the reply's prompt was 400 tokens, 0 of them (0%) from llama-server's "
                             "cache; the other 400 read in 0.0s")
