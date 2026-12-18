"""A llama-server that stops answering is ended, and the reply waiting on it fails in a
sentence (mc_llm_watchdog, 2026-12-18).

From the user's logs: a re-roll's backup asked llama-server about its slots while a
reply's cache was being saved, and its work loop never turned again. The re-roll held
the card's turn until the user gave up, and every picture and ``@deepvision`` after it
waited behind it.
"""

from __future__ import annotations

import threading
import time

import pytest

import mc_llm_sessions as sessions
import mc_llm_watchdog as watchdog


def quick(ask, on_stuck, stall=0.3):
    return watchdog.Watch("http://127.0.0.1:1", "k", on_stuck, ask=ask, stall=stall,
                          quiet=0.05, every=0.02, timeout=0.01)


class TestTheWatch:
    def test_a_server_that_does_not_answer_is_ended_once_in_a_sentence(self):
        ended = []
        watch = quick(lambda *args: False, ended.append).start()

        deadline = time.monotonic() + 3
        while not ended and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)
        watch.stop()

        assert len(ended) == 1
        assert ended[0] == watch.stuck
        assert "stopped answering" in watch.stuck
        assert "starts again with the next request" in watch.stuck

    def test_a_server_that_answers_is_left_alone(self):
        ended, asked = [], []

        def ask(*args):
            asked.append(True)
            return True

        watch = quick(ask, ended.append).start()
        time.sleep(0.6)
        watch.stop()

        assert asked, "a quiet reply is looked into"
        assert ended == []

    def test_a_reply_that_keeps_coming_is_never_asked_about(self):
        ended, asked = [], []
        watch = quick(lambda *args: asked.append(True) or False, ended.append).start()
        until = time.monotonic() + 0.5
        while time.monotonic() < until:
            watch.heard()
            time.sleep(0.01)
        watch.stop()

        assert asked == [] and ended == []

    def test_a_watch_stopped_before_its_answer_ends_nothing(self):
        ended = []
        gate = threading.Event()

        def ask(*args):
            gate.wait(1)
            return False

        watch = quick(ask, ended.append, stall=0.0).start()
        time.sleep(0.1)
        watch.stop()
        gate.set()
        time.sleep(0.1)

        assert ended == []

    def test_the_sentence_says_how_long_in_words(self):
        assert "2 minutes" in watchdog.stuck_sentence(120)
        assert "45 seconds" in watchdog.stuck_sentence(45)

    def test_an_answer_of_any_kind_is_a_server_that_turns(self, monkeypatch):
        import httpx

        class Answering:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, url):
                raise httpx.HTTPStatusError("501", request=None, response=None)

        monkeypatch.setattr(httpx, "Client", Answering)
        assert watchdog._answered("http://127.0.0.1:1", "k", 0.1) is True

        class Silent(Answering):
            def get(self, url):
                raise httpx.ReadTimeout("timed out")

        monkeypatch.setattr(httpx, "Client", Silent)
        assert watchdog._answered("http://127.0.0.1:1", "k", 0.1) is False


class TestWhatIsWatched:
    def test_only_a_runtime_that_can_end_its_server_is_watched(self):
        class Client:
            base_url, api_key = "http://127.0.0.1:1", "k"

        class Old:
            pass

        class New:
            def end_stuck(self, sentence):
                return True

        assert watchdog.for_reply(Old(), Client()) is None
        assert watchdog.for_reply(New(), object()) is None
        assert isinstance(watchdog.for_reply(New(), Client()), watchdog.Watch)


class TestTheReplyFailsInASentence:
    def test_a_streamed_run_whose_server_was_ended_fails_with_the_sentence(self):
        ended = threading.Event()

        def work(on_text):
            on_text("Hello")
            ended.wait(5)
            raise ConnectionResetError("the connection was closed")

        watch = quick(lambda *args: False, lambda sentence: ended.set())
        pieces = []
        with pytest.raises(watchdog.Stuck) as raised:
            for chunk, _result in sessions._streamed(work, watch=watch):
                pieces.append(chunk)

        assert pieces == ["Hello"]
        assert "stopped answering" in str(raised.value)

    def test_a_run_that_ends_well_is_not_touched(self):
        watch = quick(lambda *args: False, lambda sentence: None, stall=60)
        out = list(sessions._streamed(lambda on_text: on_text("a") or "a", watch=watch))
        assert out[-1] == (None, "a")
        assert watch.stuck == ""

    def test_a_reply_on_a_server_that_stopped_answering_fails_and_gives_the_card_back(
            self, monkeypatch):
        ended = threading.Event()
        released = []

        class Client:
            base_url, api_key = "http://127.0.0.1:1", "k"

            def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, **kwargs):
                ended.wait(5)
                raise ConnectionResetError("the connection was closed")

        class Runtime:
            def end_stuck(self, sentence):
                ended.set()
                return True

        def acquire(self):
            return True
            yield  # pragma: no cover

        monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
        monkeypatch.setattr(sessions._Gpu, "release",
                            lambda self: released.append(True))
        monkeypatch.setattr(sessions, "_client", lambda *args, **kwargs: Client())
        monkeypatch.setattr(sessions, "_placement_notes", lambda role="": [])
        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": sessions._Resolved(Runtime(), None, None))
        monkeypatch.setattr(watchdog, "_answered", lambda *args: False)
        monkeypatch.setattr(watchdog, "STALL_SECONDS", 0.2)
        monkeypatch.setattr(watchdog, "QUIET_SECONDS", 0.05)
        monkeypatch.setattr(watchdog, "PROBE_SECONDS", 0.02)

        request = sessions.ChatRequest(messages=[{"role": "user", "content": "hi"}])
        events = list(sessions._conversation(request, sessions.Cancellation()))

        failed = [event for event in events if event.kind == sessions.FAILED]
        assert failed and "stopped answering" in failed[-1].text
        assert released


class TestTheRuntimeEndsItsServer:
    def test_the_child_is_ended_first_and_no_save_is_made(self, monkeypatch):
        import mc_llm_runtime

        order = []

        class Child:
            def __init__(self):
                self.code = None

            def poll(self):
                return self.code

            def terminate(self):
                order.append("terminate")
                self.code = -15

            def wait(self, timeout=None):
                order.append("wait")
                return self.code

        class Process:
            def __init__(self):
                self.process = Child()

            def poll(self):
                return self.process.code

        class Saves:
            def drop_waiting(self):
                order.append("dropped")
                return 1

            def save_waiting(self):
                order.append("saved")
                return 1

        runtime = mc_llm_runtime.Runtime.__new__(mc_llm_runtime.Runtime)
        runtime._lock = threading.RLock()
        process = Process()
        runtime._process = process
        runtime._saved_caches = Saves()
        stopped = []
        monkeypatch.setattr(mc_llm_runtime.Runtime, "_stop_locked",
                            lambda self, reason: (stopped.append(reason),
                                                  setattr(self, "_process", None)))

        assert runtime.end_stuck("sentence") is True

        assert order == ["terminate", "wait", "dropped"]
        assert stopped == ["it stopped answering"]
        assert runtime.end_stuck("sentence") is False

    def test_drop_waiting_forgets_the_saves_still_settling(self, tmp_path, monkeypatch):
        import mc_llm_slot_cache as cache

        monkeypatch.setattr(cache, "SAVE_SETTLE_SECONDS", 0.3)
        server = cache.Server("http://127.0.0.1:1", "k", tmp_path, "abc")
        posted = []
        monkeypatch.setattr(server, "save", lambda *args: posted.append(args) or True)
        server.note("Ada/one", 3)
        server.save_later("Ada/one", 3)

        assert server.drop_waiting() == 1
        time.sleep(0.5)
        assert posted == []
