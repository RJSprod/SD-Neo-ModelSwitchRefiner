"""How far a job has got, on its card (docs/28 §25), and what the status line says while
the conversation is read again after a re-roll (docs/07 §71).

2026-12-10: "So now we should have progress dialog for the images, progress dialog for the
videos, and progress dialog for switching cache, and these are in the places that they
belong." A WanGP job's card draws its steps, WanGP's own line and its time from Mini Paint
NEO's ``status()`` (bridge 1.22.0); the cache update after a re-roll says what it is doing
from its start, on every page's status line.
"""

from __future__ import annotations

import threading

import pytest

import mc_llm_cache_update as cache_update
import mc_llm_conversation_service as service
import mc_plus_jobs as jobs
from mc_llm_conversation_store import Key
from test_plus_jobs import Mini, call, data, job, key, made, macro  # noqa: F401


class TestTheCardsProgress:
    def test_steps_a_line_and_the_time_left(self):
        assert jobs.progress_of({"step": 12, "steps": 30, "text": "  Denoising \n",
                                 "elapsed": 42}) == {
            "fraction": 0.4, "step": 12, "steps": 30, "text": "Denoising", "elapsed": 42.0,
            "left": 63.0}

    def test_a_fraction_said_is_kept_and_held_to_one(self):
        assert jobs.progress_of({"fraction": 0.25})["fraction"] == 0.25
        assert jobs.progress_of({"fraction": 1.7})["fraction"] == 1.0
        assert jobs.progress_of({"fraction": -1})["fraction"] == 0.0

    @pytest.mark.parametrize("raw", [{"step": 31, "steps": 30}, {"step": 3, "steps": 0},
                                     {"step": True, "steps": 30}, {"step": "x", "steps": 30}])
    def test_steps_that_cannot_be_are_dropped(self, raw):
        found = jobs.progress_of(dict(raw, elapsed=5))
        assert (found["step"], found["steps"], found["fraction"]) == (None, None, None)

    def test_time_left_only_once_a_twentieth_is_done_and_never_from_nothing(self):
        assert jobs.progress_of({"fraction": 0.01, "elapsed": 5})["left"] is None
        assert jobs.progress_of({"fraction": 0.5, "elapsed": 5})["left"] == 5.0
        assert jobs.progress_of({"fraction": 0.5})["left"] is None
        assert jobs.progress_of({"fraction": 0.5, "left": 9})["left"] == 9.0

    def test_a_long_line_is_one_line_cut_short(self):
        assert len(jobs.progress_of({"text": "x " * 400})["text"]) == 160

    @pytest.mark.parametrize("raw", [None, "50%", {}, {"text": "  "}, {"elapsed": "soon"}])
    def test_nothing_to_draw_is_none(self, raw):
        assert jobs.progress_of(raw) is None


class TestAWanGPJobsCard:
    def test_while_wangp_makes_it_its_card_draws_how_far(self, key, monkeypatch, tmp_path):
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"not really a video")
        seen = []
        mini = Mini(monkeypatch, [{"found": True, "phase": "queued"},
                                  {"found": True, "phase": "running", "stage": "Step 3 / 8",
                                   "progress": {"step": 3, "steps": 8, "text": "Denoising",
                                                "elapsed": 6}},
                                  {"found": True, "phase": "running", "stage": "Step 3 / 8",
                                   "progress": {"step": 4, "steps": 8, "elapsed": 8}},
                                  "done"], [video])
        status = mini.status

        def watched(job_id):
            seen.append({key_: value for key_, value in
                         ((name, found.get(name)) for found in [jobs.describe(
                             next(iter(jobs._jobs.values())))] for name in
                          ("status", "progress", "seq"))})
            return status(job_id)

        mini.status = watched
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        # After the first running answer, its steps; after the second -- the same line,
        # further on -- the card's progress moves without the card being made again.
        assert seen[2]["progress"]["step"] == 3 and seen[2]["status"] == "Step 3 / 8"
        assert seen[3]["progress"]["step"] == 4 and seen[3]["seq"] == seen[2]["seq"]
        assert job(found["id"])["state"] == jobs.DONE and job(found["id"])["progress"] is None

    def test_queued_has_no_progress(self, key, monkeypatch):
        seen = []
        mini = Mini(monkeypatch, [{"found": True, "phase": "queued",
                                   "progress": {"step": 1, "steps": 8}}, "done"])
        status = mini.status
        mini.status = lambda job_id: seen.append(
            dict(next(iter(jobs._jobs.values())))) or status(job_id)
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert seen[1]["progress"] is None


class TestTheCacheLine:
    """The cache update after a re-roll says so from its start (mc_llm_cache_update)."""

    KEY = Key(character="Ada", thread_id="t-1")

    @pytest.fixture(autouse=True)
    def nothing_pending(self):
        cache_update.reset()
        yield
        cache_update.reset()

    @pytest.fixture
    def published(self, monkeypatch):
        found = []
        monkeypatch.setattr(service, "publish", lambda kind, key, **fields: found.append(
            (kind, fields)))
        return found

    @pytest.fixture
    def held(self, monkeypatch):
        """An update that reads until let go, reporting how far once."""
        gate = threading.Event()
        started = threading.Event()

        def update(build, update_):
            # One of llama-server's ``prompt_progress`` reports, a tenth read in two seconds.
            cache_update._heard(update_)({"total": 100, "cache": 0, "processed": 10,
                                          "time_ms": 2000})
            started.set()
            gate.wait(5)
            return ""

        monkeypatch.setattr(cache_update, "_update", update)
        yield gate, started
        gate.set()

    def test_it_says_what_it_is_for_before_llama_server_says_how_far(self, published, held):
        gate, started = held
        cache_update.schedule(self.KEY, lambda: None, said=cache_update.RESTORE)
        assert published[0] == (service.CACHE_UPDATE, {"updating": True,
                                                         "line": cache_update.RESTORE})
        name = service.conversation_name(self.KEY)
        assert cache_update.lead(name) == cache_update.RESTORE
        gate.set()

    def test_how_far_is_said_after_its_own_words(self, published, held):
        gate, started = held
        cache_update.schedule(self.KEY, lambda: None, said=cache_update.RESTORE)
        assert started.wait(5)
        reports = [fields for kind, fields in published if fields.get("progress")]
        assert reports, published
        assert reports[0]["line"] == f"{cache_update.RESTORE} 10% of 100 tokens, about 18 s left"
        assert reports[0]["progress"]["share"] == 0.1
        name = service.conversation_name(self.KEY)
        assert cache_update.progress(name)["processed"] == 10
        gate.set()

    def test_a_plain_update_says_nothing_of_its_own(self, published, held):
        gate, _ = held
        cache_update.schedule(self.KEY, lambda: None)
        assert published[0] == (service.CACHE_UPDATE, {"updating": True})
        gate.set()

    def test_a_reply_waiting_for_it_says_what_it_waits_for(self, held):
        gate, started = held
        cache_update.schedule(self.KEY, lambda: None, said=cache_update.RESTORE)
        assert started.wait(5)
        name = service.conversation_name(self.KEY)
        with cache_update._guard:
            update = cache_update._pending[name]
            update.reading = True
        text, _, _ = cache_update._told(update)
        assert text.startswith(cache_update.RESTORE_WAITING)
        gate.set()

    def test_one_asked_while_it_reads_reads_next_saying_what_that_reading_is_for(
            self, published, monkeypatch):
        gate = threading.Event()
        reads = []

        def update(build, update_):
            reads.append(update_.lead)
            if len(reads) == 1:
                gate.wait(5)
            return ""

        monkeypatch.setattr(cache_update, "_update", update)
        cache_update.schedule(self.KEY, lambda: None, said=cache_update.RESTORE)
        name = service.conversation_name(self.KEY)
        for _ in range(200):
            with cache_update._guard:
                running = cache_update._pending.get(name)
                if running is not None:
                    running.reading = True
                    break
        assert cache_update.schedule(self.KEY, lambda: None) is False
        assert cache_update.lead(name) == cache_update.RESTORE
        gate.set()
        for _ in range(500):
            if not cache_update.pending(name):
                break
            threading.Event().wait(0.01)
        assert reads == [cache_update.RESTORE, cache_update.LINE]
        assert (service.CACHE_UPDATE, {"updating": True, "line": cache_update.LINE}) in published

    def test_a_reroll_asked_while_a_plain_reading_reads_says_so_when_its_reading_starts(
            self, published, monkeypatch):
        gate = threading.Event()
        reads = []

        def update(build, update_):
            reads.append(update_.lead)
            if len(reads) == 1:
                gate.wait(5)
            return ""

        monkeypatch.setattr(cache_update, "_update", update)
        cache_update.schedule(self.KEY, lambda: None)
        name = service.conversation_name(self.KEY)
        with cache_update._guard:
            cache_update._pending[name].reading = True
        assert cache_update.schedule(self.KEY, lambda: None, said=cache_update.RESTORE) is False
        assert cache_update.lead(name) == cache_update.LINE
        gate.set()
        for _ in range(500):
            if not cache_update.pending(name):
                break
            threading.Event().wait(0.01)
        assert reads == [cache_update.LINE, cache_update.RESTORE]
        assert (service.CACHE_UPDATE, {"updating": True, "line": cache_update.RESTORE}) in published

    def test_the_reading_after_a_reroll_is_asked_for_saying_so(self, monkeypatch):
        import mc_llm_conversation_ops as ops

        asked = []
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        monkeypatch.setattr(cache_update, "schedule",
                            lambda key, build, said="": asked.append((key, said)) or True)
        assert ops.rewarm(self.KEY, said=cache_update.RESTORE) is True
        assert ops.rewarm(self.KEY) is True
        assert asked == [(self.KEY, cache_update.RESTORE), (self.KEY, "")]

    def test_llm_studios_own_quiet_line_says_it_too(self):
        import mc_llm_chat_panel as panel

        update = cache_update._Update()
        update.reading = True
        update.lead = cache_update.RESTORE
        with cache_update._guard:
            cache_update._pending["Ada/t-1"] = update
        cache_update._heard(update)({"total": 100, "cache": 0, "processed": 10,
                                     "time_ms": 2000})
        ended = threading.Timer(0.3, update.done.set)
        ended.start()
        said = list(panel._cache_status("Ada", "t-1"))
        ended.join()
        assert f"{cache_update.RESTORE} 10% of 100 tokens, about 18 s left" in said[0]
        assert "Ready." in said[-1]

    def test_the_snapshot_says_how_far_after_its_own_words(self, monkeypatch):
        monkeypatch.setattr(cache_update, "progress", lambda name: {
            "total": 100, "cache": 0, "processed": 10, "ms": 2000})
        monkeypatch.setattr(cache_update, "lead", lambda name: cache_update.RESTORE)
        found = service._cache_reading(self.KEY)
        assert found["line"] == f"{cache_update.RESTORE} 10% of 100 tokens, about 18 s left"
        assert found["share"] == 0.1

    def test_the_snapshot_says_it_before_llama_server_does(self, monkeypatch):
        monkeypatch.setattr(cache_update, "progress", lambda name: None)
        monkeypatch.setattr(cache_update, "lead", lambda name: cache_update.RESTORE)
        assert service._cache_reading(self.KEY) == {"line": cache_update.RESTORE}
        monkeypatch.setattr(cache_update, "lead", lambda name: cache_update.LINE)
        assert service._cache_reading(self.KEY) is None
