"""A reply's save settles before it is made, and a thread is read again once its
results are written (2026-12-18).

The user, with ``model_chain.log`` and ``llama-server.log``: "based on logs, feel like
there is still delay / latency on the chat thread, even with the ram drive". Two things
in those logs, and what holds each here:

* Every message after a Conversation+ reply read about 2,400 tokens again (5 s on the
  5090): the reply's result lines were written into it after llama-server had read
  it, and the cache update ran after the first of four pictures, before the others.
  ``mc_plus_jobs`` now reads the thread again once the last result is in.
* Every reply was saved at once (3.5 GB, about 5 s, llama-server serving nothing
  else meanwhile), and the question that notes its pictures waited behind that save
  -- then the cache update saved again. ``mc_llm_slot_cache.Server.save_later`` now
  waits a moment, and a save another request of the slot overtakes is not made.
"""

from __future__ import annotations

import threading
import time

import pytest

import mc_llm_paths
import mc_llm_runtime
import mc_llm_slot_cache as cache
import mc_plus_jobs as jobs
from mc_llm_conversation_store import Key


# ------------------------------------------------------------ a reply's save --


@pytest.fixture
def settle(monkeypatch):
    monkeypatch.setattr(cache, "SAVE_SETTLE_SECONDS", 0.3)
    return 0.3


@pytest.fixture
def running(tmp_path, monkeypatch):
    server = cache.Server("http://127.0.0.1:1", "k", tmp_path, "id")
    made = []
    done = threading.Event()

    def save(conversation, slot):
        made.append((conversation, slot))
        done.set()
        return True

    monkeypatch.setattr(server, "save", save)
    server.made, server.done = made, done
    return server


def answered(server, conversation="Ada/thread-1", slot=3):
    """A reply of ``conversation`` written in ``slot``, as stream_conversation leaves
    it: noted, then its save asked for."""
    server.note(conversation, slot)
    server.save_later(conversation, slot)


pytestmark = pytest.mark.save_settles


class TestASaveSettles:
    def test_it_is_made_once_the_slot_has_settled(self, running, settle):
        answered(running)

        time.sleep(settle / 3)
        assert running.made == []
        assert running.done.wait(5)
        assert running.made == [("Ada/thread-1", 3)]

    def test_a_request_of_the_same_slot_first_means_it_is_not_made(self, running, settle):
        answered(running)
        # The question that notes the reply's pictures, sent to the reply's slot.
        running.note("Ada/thread-1", 3, cache.STIRRED)

        time.sleep(settle * 3)
        assert running.made == []

    def test_a_request_of_another_slot_leaves_it_to_be_made(self, running, settle):
        answered(running)
        running.note("Bo/thread-2", 1)

        assert running.done.wait(5)
        assert running.made == [("Ada/thread-1", 3)]

    def test_a_later_save_of_the_conversation_is_the_one_made(self, running, settle):
        answered(running)
        # A cache update that read the same conversation again into the slot.
        answered(running)

        time.sleep(settle * 3)
        assert running.made == [("Ada/thread-1", 3)]

    def test_a_server_stopping_makes_it_now_and_never_again(self, running, settle):
        answered(running)

        assert running.save_waiting() == 1
        assert running.made == [("Ada/thread-1", 3)]
        time.sleep(settle * 3)
        assert running.made == [("Ada/thread-1", 3)]

    def test_one_overtaken_is_not_made_by_a_stop_either(self, running, settle):
        answered(running)
        running.note("Ada/thread-1", 3, cache.STIRRED)

        assert running.save_waiting() == 0
        assert running.made == []


class TestTheRuntimesStop:
    class Process:
        def __init__(self, code=None):
            self.code = code

        def poll(self):
            return self.code

    def test_a_running_server_makes_its_waiting_saves(self, running, settle):
        answered(running)

        mc_llm_runtime._save_waiting(running, self.Process())

        assert running.made == [("Ada/thread-1", 3)]

    def test_a_server_that_has_ended_is_not_asked(self, running, settle):
        answered(running)

        mc_llm_runtime._save_waiting(running, self.Process(code=1))

        assert running.made == []

    def test_nothing_there_raises_nothing(self):
        mc_llm_runtime._save_waiting(None, self.Process())
        mc_llm_runtime._save_waiting(object(), self.Process())

    def test_the_stop_asks_before_it_lets_the_process_go(self):
        import inspect

        source = inspect.getsource(mc_llm_runtime.Runtime._stop_locked)
        assert source.index("_save_waiting(") < source.index("process, self._process")


# --------------------------------------------------- a thread's results, read --


@pytest.fixture
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    jobs.reset()
    yield tmp_path
    jobs.reset()


@pytest.fixture
def read(monkeypatch, data):
    import mc_llm_conversation_ops as ops

    asked = []
    monkeypatch.setattr(ops, "rewarm", lambda key, **kwargs: asked.append(key) or True)
    return asked


def job(identifier, state=jobs.DONE, thread="t1", written=False, finished=1.0):
    record = {"id": identifier, "state": state, "character": "Ada", "thread_id": thread,
              "macro": "krea.photo", "step": 1, "finished": finished}
    if written:
        record["written"] = True
    jobs._jobs[identifier] = record
    return record


@pytest.fixture
def writes(monkeypatch):
    outcomes = {}
    monkeypatch.setattr(jobs, "_write_result", lambda found: outcomes.get(found["id"], "written"))
    return outcomes


class TestAThreadIsReadAgainOnceItsResultsAreIn:
    def test_not_while_a_job_of_it_is_still_running(self, read, writes):
        job("a")
        job("b", state=jobs.RUNNING)

        jobs.write_pending()
        assert read == []

        jobs._jobs["b"]["state"] = jobs.DONE
        jobs.write_pending()
        assert read == [Key("Ada", "t1")]

    def test_once_for_all_the_results_written_together(self, read, writes):
        job("a")
        job("b", finished=2.0)
        job("c", finished=3.0)

        jobs.write_pending()

        assert read == [Key("Ada", "t1")]

    def test_a_result_still_waiting_for_its_thread_holds_it(self, read, writes):
        job("a")
        job("b", finished=time.time())
        writes["b"] = "busy"

        jobs.write_pending()
        assert read == []

        writes["b"] = "written"
        jobs.write_pending()
        assert read == [Key("Ada", "t1")]

    def test_a_job_waiting_for_run_does_not_hold_it(self, read, writes):
        job("a")
        job("b", state=jobs.PROPOSED)

        jobs.write_pending()

        assert read == [Key("Ada", "t1")]

    def test_each_thread_its_own(self, read, writes):
        job("a", thread="t1")
        job("b", thread="t2")
        job("c", thread="t2", state=jobs.QUEUED)

        jobs.write_pending()

        assert read == [Key("Ada", "t1")]

    def test_nothing_written_reads_nothing(self, read, writes):
        job("a")
        writes["a"] = "gone"

        jobs.write_pending()

        assert read == []

    def test_a_job_already_written_is_not_waited_for(self, read, writes):
        job("a")
        job("b", written=True)

        jobs.write_pending()

        assert read == [Key("Ada", "t1")]
