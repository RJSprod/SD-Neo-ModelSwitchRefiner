"""Learn's conversation runs the model on a start of its own (docs/28 §43.6, round 112).

The user, 2026-12-12, after Learn refused its first question for want of tokens: "whenever
I start that chat, the token limit for that chat is different than the token limit for my
normal conversation and the conversation+ mode"; "I want the token limit adjusted so that I
can actually do the learn chat. but not adjusted for the normal chat. they should have
different values"; and "we can keep the history of the text (thread) that was put into the
learn conversation, but let's not keep the cache around after it closes".

So a request may ask for a context of its own (``mc_llm_runtime.sized``). Its start is never
the model's own, even at the same number of tokens; a request of the model's own after it
starts the model's own again and is fitted to the model's own context
(``Runtime.context_for``); and closing Learn stops Learn's start alone
(``Runtime.stop_asked``). The runtime is driven here with a fake llama-server.
"""
from __future__ import annotations

import types

import pytest

import mc_llm_model_settings as settings
import mc_llm_runtime as runtime
import mc_llm_sessions as sessions
from test_llm_required_context import flags, qwen4_config, store, waiting  # noqa: F401
from test_llm_runtime import FakeProcess, configure, placed, server, set_free  # noqa: F401

OWN = 8_192
"""The model's own context in these tests: the user's threads' and Conversation+'s."""
LEARN = 32_768
"""Learn's own: what ``mc_plus_learn.context_for`` chose for its guide and a question."""


def context_of(start) -> int:
    """The per-slot context a fake start was handed (``Runtime._launch``)."""
    args, _keywords = start
    return args[5]


def contexts(started) -> list:
    return [context_of(start) for start in started]


# ------------------------------------------------------------ the configuration --


class TestSized:
    def test_nothing_asked_is_the_configuration_itself(self, tmp_path, monkeypatch):
        configuration = configure(monkeypatch, tmp_path)

        assert runtime.sized(configuration, 0) is configuration
        assert runtime.sized(configuration, -5) is configuration

    def test_a_context_of_its_own_is_required_and_named(self, tmp_path, monkeypatch):
        configuration = configure(monkeypatch, tmp_path, context=OWN, mode="auto")

        asked = runtime.sized(configuration, LEARN)

        assert (asked.context_size, asked.context_mode, asked.asked_context) == (
            LEARN, "fixed", LEARN)
        assert runtime.required(asked)  # never shrunk to fit
        # The model's own is left exactly as it was.
        assert (configuration.context_size, configuration.context_mode,
                configuration.asked_context) == (OWN, "auto", 0)

    def test_its_identity_is_never_the_model_s_own_even_at_the_same_number(self, tmp_path,
                                                                           monkeypatch):
        configuration = configure(monkeypatch, tmp_path, context=LEARN)

        asked = runtime.sized(configuration, LEARN)

        assert asked.context_size == configuration.context_size
        assert runtime._identity(asked) != runtime._identity(configuration)


# ------------------------------------------------------------------ its start --


class TestLearnsOwnStart:
    def test_it_runs_at_its_own_number_and_the_model_s_own_is_kept(self, placed, server,
                                                                   tmp_path, monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client(context=LEARN)

        assert contexts(started) == [LEARN]
        assert managed.report.asked_context == LEARN
        assert managed.serves(LEARN) and not managed.serves(0)
        assert runtime.config().context_size == OWN

    def test_the_model_s_own_request_after_it_starts_the_model_s_own_again(
            self, placed, server, tmp_path, monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client(context=LEARN)
        managed.client()

        assert contexts(started) == [LEARN, OWN]
        assert managed.report.asked_context == 0
        assert managed.serves(0) and not managed.serves(LEARN)

    def test_and_learn_after_that_starts_learn_s_again(self, placed, server, tmp_path,
                                                       monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client()
        managed.client(context=LEARN)

        assert contexts(started) == [OWN, LEARN]

    def test_a_second_question_is_answered_by_the_same_start(self, placed, server, tmp_path,
                                                             monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client(context=LEARN)
        first = managed._process
        managed.client(context=LEARN)

        assert len(started) == 1
        assert managed._process is first

    def test_even_at_the_model_s_own_number_it_is_a_start_of_its_own(self, placed, server,
                                                                       tmp_path, monkeypatch):
        """Closing Learn stops its start, and with it what that start holds of Learn's
        conversation: it can do that only to a process that is Learn's alone."""
        managed, started = server
        configure(monkeypatch, tmp_path, context=LEARN)
        set_free(monkeypatch, 20)

        managed.client()
        managed.client(context=LEARN)
        managed.client()

        assert contexts(started) == [LEARN, LEARN, LEARN]

    def test_a_warm_client_is_never_learn_s_start(self, placed, server, tmp_path, monkeypatch):
        """What the background reads of a thread of the model's own ask for: the model's
        own server or nothing, never Learn's."""
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client(context=LEARN)

        assert managed.warm_client() is None
        assert len(started) == 1


# ------------------------------------------------- what a request is told it runs at --


class TestWhatARequestIsToldItRunsAt:
    def test_before_any_start_the_model_s_own_is_its_configuration(self, placed, server,
                                                                    tmp_path, monkeypatch):
        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)

        assert managed.context_for(0) == OWN
        assert managed.context_for(LEARN) == LEARN

    def test_while_learn_s_start_runs_the_model_s_own_is_its_own_last_start(
            self, placed, server, tmp_path, monkeypatch):
        """A thread of the model's own fitted to Learn's larger context would not fit the
        start it gets."""
        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client()
        managed.client(context=LEARN)

        assert managed.context_for(0) == OWN
        assert managed.context_for(LEARN) == LEARN

    def test_and_after_learn_s_start_is_stopped(self, placed, server, tmp_path, monkeypatch):
        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client()
        managed.client(context=LEARN)
        managed.stop_asked("Learn's conversation was closed")

        assert managed.context_for(0) == OWN

    def test_learn_s_start_never_answers_for_another_size(self, placed, server, tmp_path,
                                                          monkeypatch):
        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client(context=LEARN)

        assert managed.context_for(65_536) == 65_536
        assert managed.context_for(0) == OWN

    def test_what_llama_cpp_granted_is_what_is_said(self, placed, server, tmp_path,
                                                    monkeypatch):
        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client()
        managed.report.offload = types.SimpleNamespace(granted_context=7_936)
        managed.client(context=LEARN)
        managed.report.offload = types.SimpleNamespace(granted_context=32_512)

        assert managed.context_for(0) == 7_936
        assert managed.context_for(LEARN) == 32_512

    def test_the_conversations_meter_and_trimming_read_the_model_s_own(self, placed, server,
                                                                       tmp_path, monkeypatch):
        """LLM Studio's own reading of the context (``mc_llm_chat_panel._context_size``),
        which every thread of the model's own is sized by."""
        import mc_llm_chat_panel

        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        monkeypatch.setattr(runtime, "runtime", managed)

        managed.client()
        managed.client(context=LEARN)

        assert mc_llm_chat_panel._context_size() == OWN


# -------------------------------------------------------------------- closing --


class TestClosingStopsLearnsStartAlone:
    def test_learn_s_start_is_stopped(self, placed, server, tmp_path, monkeypatch):
        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        managed.client(context=LEARN)

        assert managed.stop_asked("Learn's conversation was closed") is True
        assert not managed.running()
        assert not managed.serves(LEARN)

    def test_the_model_s_own_is_never_stopped_here(self, placed, server, tmp_path, monkeypatch):
        managed, _ = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        managed.client()

        assert managed.stop_asked("Learn's conversation was closed") is False
        assert managed.running() and managed.serves(0)

    def test_with_nothing_running_nothing_is_stopped(self, placed, server, tmp_path,
                                                     monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)

        assert managed.stop_asked("Learn's conversation was closed") is False
        assert started == []

    def test_the_model_s_own_next_request_starts_it_again(self, placed, server, tmp_path,
                                                          monkeypatch):
        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)

        managed.client(context=LEARN)
        managed.stop_asked("Learn's conversation was closed")
        managed.client()

        assert contexts(started) == [LEARN, OWN]


class TestMovedToSystemRamItIsStillLearns:
    """A start is moved off the card into system RAM, still answering, when an image job
    needs the card (:meth:`Runtime._restart_in_system_ram`). Learn's start is moved as
    itself: moved as the model's own, it answered the model's own threads at Learn's size
    and outlived Learn's close, which is there to let its conversation go."""

    @staticmethod
    def moved(placed, server, tmp_path, monkeypatch):
        import mc_broker

        managed, started = server
        configure(monkeypatch, tmp_path, context=OWN)
        set_free(monkeypatch, 20)
        monkeypatch.setattr(mc_broker, "host_ram_fits", lambda wanted: True)
        managed.client(context=LEARN)
        managed._restart_in_system_ram(0, "an image pass")
        return managed, started

    def test_it_is_moved_at_its_own_size_and_is_still_learn_s(self, placed, server, tmp_path,
                                                              monkeypatch):
        managed, started = self.moved(placed, server, tmp_path, monkeypatch)

        assert contexts(started) == [LEARN, LEARN]
        assert managed.serves(LEARN) and not managed.serves(0)
        # A background job of the model's own -- the cache update after a reply -- is
        # never served by it.
        assert managed.warm_client() is None

    def test_learn_s_close_stops_it(self, placed, server, tmp_path, monkeypatch):
        managed, _ = self.moved(placed, server, tmp_path, monkeypatch)

        assert managed.stop_asked("Learn's conversation was closed") is True
        assert not managed.running()

    def test_the_model_s_own_next_request_starts_the_model_s_own(self, placed, server,
                                                                 tmp_path, monkeypatch):
        managed, started = self.moved(placed, server, tmp_path, monkeypatch)

        managed.client()

        assert contexts(started) == [LEARN, LEARN, OWN]
        assert managed.serves(0)

    def test_the_model_s_own_moved_is_the_model_s_own_at_its_own_size(
            self, placed, server, tmp_path, monkeypatch):
        """At a size a placement does not start at by default: every server moved here
        came back at 8,192 tokens, because the move read its placement after the stop had
        cleared it."""
        import mc_broker

        managed, started = server
        configure(monkeypatch, tmp_path, context=16_384)
        set_free(monkeypatch, 20)
        monkeypatch.setattr(mc_broker, "host_ram_fits", lambda wanted: True)
        managed.client()
        managed._restart_in_system_ram(0, "an image pass")

        assert contexts(started) == [16_384, 16_384]
        assert managed.serves(0)
        assert managed.stop_asked("Learn's conversation was closed") is False


class TestAWaitForWanGPAsksAboutLearnsStart:
    """A long required context on WanGP's card waits while WanGP holds the room
    (:meth:`Runtime.wangp_waits`). Learn's start is asked about at Learn's size, which can
    be long and required where the model's own is neither."""

    def test_learn_s_long_context_waits_where_the_model_s_own_would_not(
            self, waiting, tmp_path, monkeypatch):
        managed, script, looks, clock = waiting
        qwen4_config(monkeypatch, tmp_path, context=OWN, mode="auto")
        script.extend(["wangp", "wangp", "fits"])

        assert list(managed.wangp_waits()) == []
        assert looks == []

        said = list(managed.wangp_waits(None, settings.SIDE_CACHE_FROM))

        assert said and said[0].startswith("Waiting for WanGP to give back ")

    def test_a_start_waits_it_out_at_learn_s_size(self, waiting, tmp_path, monkeypatch):
        managed, script, looks, clock = waiting
        qwen4_config(monkeypatch, tmp_path, context=OWN, mode="auto")
        script.extend(["wangp", "fits"])

        managed._wait_out_wangp(None, settings.SIDE_CACHE_FROM)

        assert [found for _at, found in looks][:2] == ["wangp", "fits"]

    def test_the_client_waits_at_the_size_it_was_asked_for(self, waiting, tmp_path,
                                                          monkeypatch):
        managed, script, looks, clock = waiting
        qwen4_config(monkeypatch, tmp_path, context=OWN, mode="auto")
        asked = []

        class Asked(Exception):
            pass

        def wait_out(cancel=None, context=0):
            asked.append(context)
            raise Asked

        monkeypatch.setattr(managed, "_wait_out_wangp", wait_out)

        with pytest.raises(Asked):
            managed.client(context=settings.SIDE_CACHE_FROM)
        with pytest.raises(Asked):
            managed.client()

        assert asked == [settings.SIDE_CACHE_FROM, 0]


# ------------------------------------------- what the model's own start keeps --


class TestTheModelsOwnStartKeepsItsOwn:
    def test_a_one_time_start_is_left_for_the_model_s_own_next_start(
            self, placed, server, store, flags, tmp_path, monkeypatch):
        """"Start once at N tokens" is the model's own: Learn's start neither runs at it nor
        spends it."""
        managed, started = server
        configuration = qwen4_config(monkeypatch, tmp_path)
        set_free(monkeypatch, 12)
        fits_at = runtime.negotiate(configuration).refusal.fits_at
        assert fits_at > LEARN
        settings.start_once(configuration.model, fits_at)

        managed.client(context=LEARN)

        assert contexts(started) == [LEARN]
        assert settings.once(configuration.model) == fits_at

        managed.client()

        assert managed.placement().context == fits_at
        assert settings.once(configuration.model) == 0

    def test_no_writers_room_beside_learn_s_start(self, placed, store, flags, tmp_path,
                                                  monkeypatch):
        """A writer asks for the model's own context, and so for the model's own start: a
        room kept for one beside Learn's would be memory nothing uses."""
        own = qwen4_config(monkeypatch, tmp_path, context=settings.SIDE_CACHE_FROM)
        set_free(monkeypatch, 26)

        assert runtime.negotiate(own).placement.unified_extra == settings.SIDE_CACHE_TOKENS
        asked = runtime.sized(own, settings.SIDE_CACHE_FROM)
        assert runtime.negotiate(asked).placement.unified_extra == 0


# ----------------------------------------------------------- the reply asks it --


class TestTheReplyAsksForIt:
    def run(self, monkeypatch, context):
        asked = []

        class Client:
            def stream_conversation(self, *args, **kwargs):
                return "ok"

        def acquire(gpu):
            asked.append(("turn", gpu.context))
            return True
            yield  # pragma: no cover

        def client(*args, **kwargs):
            asked.append(("start", kwargs.get("context", 0)))
            return Client()

        monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
        monkeypatch.setattr(sessions, "_client", client)
        monkeypatch.setattr(sessions, "_loading",
                            lambda role="", context=0: f"Loading at {context}…")
        monkeypatch.setattr(sessions, "_placement_notes", lambda role="": [])
        request = sessions.ChatRequest(messages=[{"role": "user", "content": "hi"}],
                                       conversation="Ada/.learn", context=context)
        events = list(sessions._conversation(request, sessions.Cancellation()))
        return asked, [event.text for event in events if event.kind == sessions.STATUS]

    def test_learn_s_context_reaches_the_turn_the_start_and_the_status_line(self,
                                                                            monkeypatch):
        asked, said = self.run(monkeypatch, LEARN)

        assert asked == [("turn", LEARN), ("start", LEARN)]
        assert f"Loading at {LEARN}…" in said

    def test_a_request_of_the_model_s_own_asks_for_none(self, monkeypatch):
        asked, said = self.run(monkeypatch, 0)

        assert asked == [("turn", 0), ("start", 0)]
        assert "Loading at 0…" in said

    def test_the_client_passes_it_on_only_when_said(self, monkeypatch):
        calls = []
        chosen = types.SimpleNamespace(
            runtime=types.SimpleNamespace(client=lambda *a, **k: calls.append(k) or "client"),
            registry=types.SimpleNamespace(make_room_for=lambda role, configuration: None),
            configuration=None)
        monkeypatch.setattr(sessions, "_runtime_for", lambda role="": chosen)

        sessions._client(False, context=LEARN)
        sessions._client(False)

        assert calls[0]["context"] == LEARN
        assert "context" not in calls[1]

    def test_the_wait_for_wangp_asks_about_learn_s_start(self, monkeypatch):
        asked = []

        def waits(cancel, context=None):
            asked.append(context)
            return iter(())

        chosen = types.SimpleNamespace(runtime=types.SimpleNamespace(wangp_waits=waits))
        monkeypatch.setattr(sessions, "_runtime_for", lambda role="": chosen)

        list(sessions._Gpu("a reply", sessions.Cancellation(), context=LEARN)._wangp_waits())
        list(sessions._Gpu("a reply", sessions.Cancellation())._wangp_waits())

        assert asked == [LEARN, None]


class TestTheStatusLine:
    def resolved(self, monkeypatch, tmp_path, *, running=False, serves=None, mode="gpu"):
        import mc_gguf
        import mc_llm_setup

        configuration = types.SimpleNamespace(
            managed_id="", model=tmp_path / "gemma-4.gguf", mode=mode,
            device_name="NVIDIA GeForce RTX 5090", runtime=None)
        server = types.SimpleNamespace(running=lambda: running)
        if serves is not None:
            server.serves = serves
        found = types.SimpleNamespace(runtime=server, configuration=configuration)
        monkeypatch.setattr(sessions, "_runtime_for", lambda role="": found)
        monkeypatch.setattr(mc_llm_setup, "update_caption", lambda runtime: "")
        monkeypatch.setattr(mc_gguf, "describe",
                            lambda path: types.SimpleNamespace(name="Gemma 4 12B"))

    def test_learn_s_start_says_its_size(self, monkeypatch, tmp_path):
        self.resolved(monkeypatch, tmp_path)

        assert sessions._loading(context=LEARN) == (
            "Loading Gemma 4 12B onto the NVIDIA GeForce RTX 5090 at 32,768 tokens…")
        assert sessions._loading() == "Loading Gemma 4 12B onto the NVIDIA GeForce RTX 5090…"

    def test_on_the_processor_too(self, monkeypatch, tmp_path):
        self.resolved(monkeypatch, tmp_path, mode="cpu")

        assert sessions._loading(context=LEARN) == "Loading Gemma 4 12B at 32,768 tokens…"

    def test_each_start_running_is_preparing_for_its_own_and_a_load_for_the_other(
            self, monkeypatch, tmp_path):
        self.resolved(monkeypatch, tmp_path, running=True,
                      serves=lambda context=0: context == LEARN)

        assert sessions._loading(context=LEARN) == "Preparing…"
        assert sessions._loading() == "Loading Gemma 4 12B onto the NVIDIA GeForce RTX 5090…"

    def test_a_runtime_that_cannot_say_which_is_asked_whether_it_runs(self, monkeypatch,
                                                                      tmp_path):
        self.resolved(monkeypatch, tmp_path, running=True)

        assert sessions._loading() == "Preparing…"
        assert sessions._loading(context=LEARN).endswith(" at 32,768 tokens…")
