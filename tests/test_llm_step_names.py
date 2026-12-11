"""A reply's steps, named on the conversation's status line (docs/07 §72).

2026-12-11, approved: "Name each step on the status line", for instance "Loading Qwen4
onto the RTX 5090…", "Restoring this conversation's saved cache…", "Reading the
conversation… 45%", "Thinking…", "Writing…".

The writers', Prompt Studio's and Krea's runs keep "Starting llama-server…" and the
GPU's wait sentences: Krea's progress is read from those words
(``mc_progress``), so only a conversation's reply says the new ones.
"""
from __future__ import annotations

import types

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_sessions as sessions
from test_llm_slot_cache import a_server, cache, folder, saved_file, server  # noqa: F401
from test_llm_studio import client, drain, store, texts  # noqa: F401


def resolved(monkeypatch, running=False, managed="", model=None, mode="gpu",
             device_name="NVIDIA GeForce RTX 5090", updating=""):
    import mc_llm_setup

    configuration = types.SimpleNamespace(managed_id=managed, model=model, mode=mode,
                                          device_name=device_name, runtime=None)
    found = types.SimpleNamespace(runtime=types.SimpleNamespace(running=lambda: running),
                                  configuration=configuration)
    monkeypatch.setattr(sessions, "_runtime_for", lambda role="": found)
    monkeypatch.setattr(mc_llm_setup, "update_caption", lambda runtime: updating)
    return configuration


class TestLoading:
    def test_a_cold_start_names_the_catalogues_model_and_its_card(self, monkeypatch):
        import mc_llm_managed_models

        resolved(monkeypatch, managed="qwen4")
        monkeypatch.setattr(mc_llm_managed_models, "entry",
                            lambda identifier: types.SimpleNamespace(label="Qwen4 35B-A3B"))
        assert sessions._loading() == "Loading Qwen4 35B-A3B onto the NVIDIA GeForce RTX 5090…"

    def test_a_file_of_your_own_is_named_as_its_header_names_it(self, monkeypatch, tmp_path):
        import mc_gguf

        resolved(monkeypatch, model=tmp_path / "gemma-4.gguf")
        monkeypatch.setattr(mc_gguf, "describe", lambda path: types.SimpleNamespace(name="Gemma 4 12B"))
        assert sessions._loading() == "Loading Gemma 4 12B onto the NVIDIA GeForce RTX 5090…"

    def test_on_the_processor_it_names_no_card(self, monkeypatch, tmp_path):
        import mc_gguf

        resolved(monkeypatch, model=tmp_path / "small.gguf", mode="cpu")
        monkeypatch.setattr(mc_gguf, "describe", lambda path: types.SimpleNamespace(name="Small"))
        assert sessions._loading() == "Loading Small…"

    def test_a_warm_server_is_preparing_and_an_update_says_itself(self, monkeypatch):
        import mc_llm_managed_models

        # A model it could name: a warm server is not started, so it names none.
        monkeypatch.setattr(mc_llm_managed_models, "entry",
                            lambda identifier: types.SimpleNamespace(label="Qwen4 35B-A3B"))
        resolved(monkeypatch, running=True, managed="qwen4")
        assert sessions._loading() == "Preparing…"
        resolved(monkeypatch, updating="Updating llama.cpp…", managed="qwen4")
        assert sessions._loading() == "Updating llama.cpp…"

    def test_a_model_it_cannot_name_starts_as_before(self, monkeypatch):
        resolved(monkeypatch)
        assert sessions._loading() == "Starting llama-server…"

    def test_the_writers_runs_keep_their_words(self, monkeypatch):
        """Krea's progress reads "Starting llama-server…"; a writer's run says it still."""
        import mc_llm_managed_models

        resolved(monkeypatch, managed="qwen4")
        monkeypatch.setattr(mc_llm_managed_models, "entry",
                            lambda identifier: types.SimpleNamespace(label="Qwen4 35B-A3B"))
        assert sessions._preparing() == "Starting llama-server…"


class TestRestoring:
    def saving(self, folder):
        return cache.client("http://127.0.0.1:58915", "k", None, a_server(folder))

    def test_a_saved_cache_read_back_is_said_before_it_is(self, server, folder):
        client = self.saving(folder)
        saved_file(folder, client.saved_caches)
        heard = []
        client.stream_conversation("Ada/thread-1", [{"role": "user", "content": "hi"}], 512, 7,
                                   lambda _text: None, on_progress=heard.append)
        assert heard[0] == {"restoring": True}
        assert heard.count({"restoring": True}) == 1

    def test_nothing_to_read_back_says_nothing_of_it(self, server, folder):
        heard = []
        self.saving(folder).stream_conversation("Ada/thread-1", [{"role": "user", "content": "hi"}],
                                                512, 7, lambda _text: None, on_progress=heard.append)
        assert {"restoring": True} not in heard

    def test_a_conversation_this_process_has_answered_is_not_read_back_again(self, server, folder):
        client = self.saving(folder)
        saved_file(folder, client.saved_caches)
        client.stream_conversation("Ada/thread-1", [{"role": "user", "content": "hi"}], 512, 7,
                                   lambda _text: None)
        heard = []
        client.stream_conversation("Ada/thread-1", [{"role": "user", "content": "hi"}], 512, 7,
                                   lambda _text: None, on_progress=heard.append)
        assert {"restoring": True} not in heard


class Restoring:
    """A client whose saved cache is read back before it answers."""

    def stream_conversation(self, conversation, messages, max_tokens, seed, on_text, cancel=None,
                            temperature=0.85, top_p=0.95, on_progress=None, **rest):
        on_progress({"restoring": True})
        on_text("Hello")
        return "Hello"


class TestTheReplySaysThem:
    def test_a_reply_says_its_cache_is_restored_while_it_is(self, client, store, monkeypatch):
        monkeypatch.setattr(sessions, "_client", lambda *args, **kwargs: Restoring())
        monkeypatch.setattr(sessions, "_loading", lambda role="": "Loading Qwen4 onto the RTX 5090…")
        import mc_llm_cache_update

        monkeypatch.setattr(mc_llm_cache_update, "wait", lambda conversation, cancel: iter_true())
        events = drain(sessions.conversation(sessions.ChatRequest(messages=[{"role": "user", "content": "hi"}],
                                                                  conversation="Ada/thread-1"),
                                             sessions.Cancellation()))
        said = texts(events, sessions.STATUS)
        assert said[0] == "Loading Qwen4 onto the RTX 5090…"
        assert sessions.RESTORING in said
        assert said.index(sessions.RESTORING) > said.index("Replying…")
        assert texts(events, sessions.CHUNK) == ["Hello"]

    @pytest.mark.parametrize("phase, words", [(ops.WAITING, "Waiting for its turn…"),
                                              (ops.GENERATING, "Writing…"),
                                              (ops.ACCEPTED, "Starting…")])
    def test_each_phase_is_said_in_plain_words(self, phase, words):
        assert ops.PHASE_TEXT[phase] == words

    def test_a_reply_that_thinks_says_so(self):
        assert ops.THINKING_TEXT == "Thinking…"


def iter_true():
    return True
    yield  # pragma: no cover - a generator that waits for nothing
