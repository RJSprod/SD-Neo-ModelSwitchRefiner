"""How far llama-server has read a prompt, said on the page (2026-12-08).

The user, after a long *Waiting for the cache update…* with the thread's
thinking turned to its highest: "I would like to have seen some sort of
progress dialogue for that waiting." llama-server reports how far it has read a
prompt to a streamed request that asks (``return_progress``; llama.cpp's
``prompt_progress``), and these tests hold each step from that report to the
two pages' lines:

* :mod:`mc_llm_reading` reads a report and says it -- the share of what this
  request reads, never of what its cache already held;
* the vendored client and the saving one ask only when told to, and hand the
  reports over beside the words, which are unchanged;
* a reply's own long reading is said on its status line, twice a second;
* the cache update keeps its reading and tells the pages, and a reply waiting
  for it says how far, waits while it hears and goes ahead only after silence;
* an operation carries the share with its status and drops it after;
* the snapshot and LLM Studio's lines say it.

The panel's half is ``tests/test_assistant_reading_js.py``; how the two bars
are drawn, ``tests/test_llm_reading_layout.py``.
"""

from __future__ import annotations

import json
import logging
import threading
import types
from pathlib import Path

import pytest

import mc_llm_cache_update as cache_update
import mc_llm_conversation_feed as feed
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_reading as reading
import mc_llm_sessions as sessions
import mc_llm_ui as ui
from test_character_emotion import Warm, real_update, request_for  # noqa: F401 (fixture)
from test_conversation_ops import chats, run, store, thread  # noqa: F401 (fixtures)
from test_llm_slot_cache import a_server, folder, server, wait_for  # noqa: F401 (fixtures)
from test_llm_thinking_mode import QUESTION, events_of, lines_of, serving, streamed_through  # noqa: F401

WAITING = "Waiting for the cache update…"


def report(total=1000, cache=0, processed=0, time_ms=0) -> dict:
    """One ``prompt_progress`` as llama.cpp writes it (``result_prompt_progress``):
    ``processed`` counts the cached tokens too, and ``time_ms`` runs from the
    start of the reading."""
    return {"total": total, "cache": cache, "processed": processed, "time_ms": time_ms}


# The shape of the user's wait: a conversation of 26,113 tokens read again with
# 113 of them in the cache, 11,700 read in ten seconds.
HALFWAY = report(26113, cache=113, processed=11813, time_ms=10000)
HALFWAY_VIEW = {"share": 0.45, "read": 11700, "of": 26000, "left": 12.2}
HALFWAY_SAID = "45% of 26,000 tokens, about 12 s left"
FURTHER = report(26113, cache=113, processed=24113, time_ms=20000)
FURTHER_SAID = "92% of 26,000 tokens, about 2 s left"

KEY = ("Ada", "one")
"""What the pages are told an update is about; nothing here reads it."""


@pytest.fixture(autouse=True)
def nothing_pending():
    cache_update.reset()
    yield
    cache_update.reset()


@pytest.fixture
def published(monkeypatch):
    """What the pages are told, recorded instead of sent."""
    told = []
    monkeypatch.setattr(service, "publish",
                        lambda kind, key=None, **payload: told.append((kind, key, payload)))
    return told


@pytest.fixture
def lines():
    """The ``model_chain`` logger's records, as its own handlers see them."""
    logger = logging.getLogger("model_chain")
    kept = []

    class Keep(logging.Handler):
        def emit(self, record):
            kept.append(record.getMessage())

    handler = Keep(level=logging.INFO)
    was = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(was)


def clocked(monkeypatch, module, start=1000.0):
    """``module``'s clock, moved by the test: ``clock[0]``."""
    clock = [start]
    monkeypatch.setattr(module, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    return clock


# --------------------------------------------------------------------------- #
# A report, and what is said of it
# --------------------------------------------------------------------------- #


class TestAReport:
    def test_it_is_read_as_llama_server_writes_it(self):
        assert reading.reading(HALFWAY) == {"total": 26113, "cache": 113, "processed": 11813,
                                            "ms": 10000}

    @pytest.mark.parametrize("wrong", [None, "45%", [], {}, {"total": 0, "processed": 0},
                                       {"total": "many", "processed": 1}, {"total": 10},
                                       {"total": 10, "processed": -1},
                                       {"total": None, "processed": 3}])
    def test_anything_else_is_no_report(self, wrong):
        assert reading.reading(wrong) is None

    def test_one_out_of_bounds_is_held_inside_them(self):
        assert reading.reading(report(100, cache=150, processed=400, time_ms=-5)) == {
            "total": 100, "cache": 100, "processed": 100, "ms": 0}
        assert reading.reading(report(100, cache=40, processed=10))["processed"] == 40

    def test_the_share_is_of_what_this_request_reads_not_of_the_prompt(self):
        """Nine tenths of a prompt cached and half of the rest read is half --
        never the 95% that would start every long reading most of the way."""
        found = reading.reading(report(1000, cache=900, processed=950, time_ms=2000))

        assert (reading.to_read(found), reading.read(found), reading.share(found)) == (100, 50,
                                                                                       0.5)

    def test_a_prompt_its_cache_held_whole_is_read(self):
        found = reading.reading(report(1000, cache=1000, processed=1000))

        assert reading.share(found) == 1.0 and reading.done(found)


class TestTheTimeLeft:
    def test_none_is_guessed_before_a_second_of_reading(self):
        found = reading.reading(report(1000, processed=500, time_ms=999))

        assert reading.left(found) is None and reading.rate(found) is None

    def test_it_goes_by_the_speed_so_far(self):
        found = reading.reading(HALFWAY)

        assert reading.rate(found) == 1170
        assert reading.left(found) == pytest.approx(14300 / 1170)

    def test_nothing_read_yet_has_no_speed(self):
        found = reading.reading(report(1000, cache=200, processed=200, time_ms=3000))

        assert reading.left(found) is None and reading.rate(found) is None

    def test_nothing_is_left_of_a_reading_done(self):
        found = reading.reading(report(100, processed=100, time_ms=5000))

        assert reading.left(found) is None and reading.done(found)

    @pytest.mark.parametrize("seconds, said", [(None, ""), (0.4, "a moment left"),
                                               (1.49, "a moment left"), (1.5, "about 2 s left"),
                                               (12.2, "about 12 s left"),
                                               (89.4, "about 89 s left"),
                                               (90, "about 2 min left"),
                                               (600, "about 10 min left")])
    def test_it_is_said_in_seconds_then_in_minutes(self, seconds, said):
        assert reading.time_left(seconds) == said


class TestWhatAPageIsHanded:
    def test_how_far_of_how_much_and_how_long(self):
        assert reading.said(WAITING, reading.reading(HALFWAY)) == f"{WAITING} {HALFWAY_SAID}"

    def test_before_a_second_only_how_far(self):
        found = reading.reading(report(1000, processed=250, time_ms=500))

        assert reading.said("Reading…", found) == "Reading… 25% of 1,000 tokens"

    def test_nothing_known_is_the_lead_alone(self):
        assert reading.said("Updating cache…", None) == "Updating cache…"

    def test_a_share_is_never_rounded_up_to_done(self):
        found = reading.reading(report(1000, processed=999, time_ms=500))

        assert reading.said("Reading…", found) == "Reading… 99% of 1,000 tokens"

    def test_what_a_page_draws_its_bar_from(self):
        assert reading.view(reading.reading(HALFWAY)) == HALFWAY_VIEW
        assert reading.view(None) is None

    def test_a_reply_s_own_reading_is_worth_showing_after_a_second_until_it_ends(self):
        shown = [reading.worth_showing(reading.reading(one)) for one in (
            report(1000, processed=10, time_ms=999), report(1000, processed=10, time_ms=1000),
            report(1000, processed=1000, time_ms=5000))]

        assert shown == [False, True, False]


# --------------------------------------------------------------------------- #
# The clients
# --------------------------------------------------------------------------- #


def progress_line(found: dict) -> str:
    """A report in a chat stream as llama.cpp writes it: a chunk of its own,
    whose one delta names the role and carries no content
    (``to_json_oaicompat_chat_stream``)."""
    return "data: " + json.dumps({
        "choices": [{"finish_reason": None, "index": 0,
                     "delta": {"role": "assistant", "content": None}}],
        "created": 1, "id": "chatcmpl-1", "model": "m", "object": "chat.completion.chunk",
        "prompt_progress": found})


READS = (report(100, cache=20, processed=20), report(100, cache=20, processed=60, time_ms=400),
         report(100, cache=20, processed=100, time_ms=800))
"""One report once the cache is matched, then one a batch, as llama-server sends them."""


def read_then_answered(thoughts=(), pieces=("Yes", "."), reports=READS) -> list[str]:
    """A streamed reply that reports its reading before its first word."""
    found = []
    for one in reports:
        found += [progress_line(one), ""]
    return found + lines_of(thoughts, pieces)


def a_client():
    from prompt_master.inference.llama_client import LlamaClient

    return LlamaClient("http://127.0.0.1:1", "k")


class TestTheVendoredClient:
    def test_asked_the_reports_are_read_apart_from_the_words(self):
        from prompt_master.inference.llama_client import assistant_parts

        found = list(assistant_parts(read_then_answered(), progress=True))

        assert found == [("progress", one) for one in READS] + [("content", "Yes"),
                                                                 ("content", ".")]

    def test_not_asked_no_report_is_read_and_upstream_s_reader_passes_them_over(self):
        from prompt_master.inference.llama_client import assistant_parts
        from prompt_master.inference.sse import assistant_chunks

        assert list(assistant_parts(read_then_answered())) == [("content", "Yes"),
                                                               ("content", ".")]
        assert list(assistant_chunks(read_then_answered())) == ["Yes", "."]

    def test_asked_the_body_says_so_and_each_report_is_heard(self, monkeypatch):
        sent = streamed_through(monkeypatch, read_then_answered())
        heard, reports = [], []

        text = a_client().stream_chat(QUESTION, 8, 1, heard.append, on_progress=reports.append)

        assert text == "Yes." and heard == ["Yes", "."]
        assert reports == list(READS)
        assert sent["return_progress"] is True

    def test_not_asked_the_body_is_the_one_it_always_sent(self, monkeypatch):
        sent = streamed_through(monkeypatch, read_then_answered())
        heard = []

        text = a_client().stream_chat(QUESTION, 8, 1, heard.append)

        assert text == "Yes." and heard == ["Yes", "."]
        assert "return_progress" not in sent

    def test_asked_for_the_reading_alone_the_thinking_stays_out_of_the_answer(self,
                                                                               monkeypatch):
        streamed_through(monkeypatch, read_then_answered(thoughts=("Hmm,",)))
        heard, reports = [], []

        text = a_client().stream_chat(QUESTION, 8, 1, heard.append, on_progress=reports.append)

        assert text == "Yes." and heard == ["Yes", "."] and len(reports) == 3

    def test_asked_for_both_each_goes_where_it_belongs(self, monkeypatch):
        streamed_through(monkeypatch, read_then_answered(thoughts=("Hmm,", " yes.")))
        heard, thought, reports = [], [], []

        text = a_client().stream_chat(QUESTION, 8, 1, heard.append, on_reasoning=thought.append,
                                      on_progress=reports.append)

        assert (text, heard, thought, reports) == ("Yes.", ["Yes", "."], ["Hmm,", " yes."],
                                                   list(READS))

    def test_the_exception_is_recorded_where_the_vendored_package_is(self):
        record = (Path(__file__).resolve().parent.parent / "prompt_master"
                  / "VENDORED_FROM.txt").read_text(encoding="utf-8")
        flat = " ".join(record.split())

        assert "on_progress" in flat and "return_progress" in flat


def reporting(fake, reports=READS):
    """The fake llama-server, reporting its reading to a request that asks."""
    answer = fake.chat

    def chat(body):
        found = []
        if body.get("return_progress"):
            for one in reports:
                found += [progress_line(one), ""]
        return found + answer(body)

    fake.chat = chat
    return fake


class TestTheSavingClient:
    def saving(self, folder):
        import mc_llm_slot_cache as cache

        return cache.client("http://127.0.0.1:58915", "k", None, a_server(folder))

    def test_a_saved_conversation_asks_and_hears_how_far(self, server, folder):
        reporting(server)
        heard, reports = [], []

        text = self.saving(folder).stream_conversation("Ada/thread-1", QUESTION, 512, 7,
                                                       heard.append, on_progress=reports.append)

        assert text == "Hello there" and heard == ["Hello", " there"]
        assert reports == list(READS)
        assert server.chats()[-1]["return_progress"] is True
        assert wait_for(lambda: server.saved), "the slot is still saved"

    def test_not_asked_its_body_is_the_one_it_always_sent(self, server, folder):
        reporting(server)
        heard = []

        self.saving(folder).stream_conversation("Ada/thread-1", QUESTION, 512, 7, heard.append)

        assert heard == ["Hello", " there"]
        assert "return_progress" not in server.chats()[-1]

    def test_without_a_conversation_it_still_asks(self, server, folder):
        reporting(server)
        reports = []

        text = self.saving(folder).stream_conversation("", QUESTION, 512, 7, lambda _text: None,
                                                       on_progress=reports.append)

        assert text == "Hello there" and reports == list(READS)
        assert server.chats()[-1]["return_progress"] is True


# --------------------------------------------------------------------------- #
# A reply's own reading
# --------------------------------------------------------------------------- #


class Reader:
    """A server that reports how far it has read before it answers."""

    def __init__(self, reports, pieces=("Yes", ".")):
        self.reports, self.pieces = list(reports), pieces
        self.calls = []

    def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, on_progress=None,
                    **kwargs):
        self.calls.append(dict(kwargs, on_progress=on_progress))
        for one in self.reports:
            if on_progress is not None:
                on_progress(one)
        for piece in self.pieces:
            on_text(piece)
        return "".join(self.pieces)


class Late(Reader):
    """A server whose first words come before its reports."""

    def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, on_progress=None,
                    **kwargs):
        self.calls.append(dict(kwargs, on_progress=on_progress))
        on_text(self.pieces[0])
        for one in self.reports:
            if on_progress is not None:
                on_progress(one)
        for piece in self.pieces[1:]:
            on_text(piece)
        return "".join(self.pieces)


class Unasked:
    """A client from before the reading: no ``on_progress``, no ``**kwargs``."""

    def __init__(self):
        self.calls = []

    def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, temperature=0.85,
                    top_p=0.95):
        self.calls.append((temperature, top_p))
        on_text("Yes.")
        return "Yes."


def readings(events):
    return [event for event in events
            if event.kind == sessions.STATUS and event.text.startswith(sessions.READING)]


class TestAReplysOwnReading:
    def test_a_long_one_is_said_with_its_share_and_the_words_are_unchanged(self, serving,
                                                                           monkeypatch):
        monkeypatch.setattr(sessions, "READING_EVERY", 0.0)
        client = serving(Reader([report(26113, cache=113, processed=113), HALFWAY,
                                 report(26113, cache=113, processed=26113, time_ms=20000)]))

        events = events_of(sessions.ChatRequest(messages=QUESTION))

        said = readings(events)
        assert [event.text for event in said] == [f"Reading the conversation… {HALFWAY_SAID}"]
        assert said[0].data == {"progress": HALFWAY_VIEW}
        assert [event.text for event in events if event.kind == sessions.CHUNK] == ["Yes", "."]
        assert events[-1].kind == sessions.DONE and events[-1].text == "Yes."
        assert callable(client.calls[0]["on_progress"])

    def test_the_log_says_how_much_of_its_prompt_came_from_the_cache(self, serving, lines):
        """Learn's conversation and the thread it was left for each find their copy in
        system RAM (mc_llm_prompt_ram): the log says how much was not read again."""
        serving(Reader([report(26113, cache=25000, processed=25500, time_ms=300),
                        report(26113, cache=25000, processed=26113, time_ms=900)]))

        events_of(sessions.ChatRequest(messages=QUESTION))

        said = [line for line in lines if "llama-server's cache" in line]
        assert len(said) == 1
        assert said[0].endswith("the reply's prompt was 26,113 tokens, 25,000 of them (96%) from "
                                "llama-server's cache; the other 1,113 read in 0.9s "
                                "(1,237 a second)")

    def test_a_report_that_is_no_reading_keeps_the_last_one(self, serving, lines):
        serving(Reader([report(26113, cache=25000, processed=26113, time_ms=900),
                        {"total": 0, "processed": 0}]))

        events_of(sessions.ChatRequest(messages=QUESTION))

        said = [line for line in lines if "llama-server's cache" in line]
        assert len(said) == 1 and "26,113 tokens, 25,000 of them (96%)" in said[0]

    def test_a_reply_with_no_report_says_nothing_of_it(self, serving, lines):
        serving(Unasked())

        events_of(sessions.ChatRequest(messages=QUESTION))

        assert not [line for line in lines if "llama-server's cache" in line]

    def test_a_short_one_says_nothing(self, serving, monkeypatch):
        """A short message on a warm cache would only flash a bar."""
        monkeypatch.setattr(sessions, "READING_EVERY", 0.0)
        serving(Reader([report(500, processed=250, time_ms=300),
                        report(500, processed=500, time_ms=600)]))

        assert readings(events_of(sessions.ChatRequest(messages=QUESTION))) == []

    def test_a_fast_stream_of_reports_is_said_a_few_times_not_every_time(self, serving):
        reports = [report(100000, processed=read, time_ms=1000 + read // 10)
                   for read in range(1000, 90000, 1000)]
        serving(Reader(reports))

        said = readings(events_of(sessions.ChatRequest(messages=QUESTION)))

        assert 1 <= len(said) <= 3, len(said)

    def test_a_prefilled_reply_hears_a_reading_after_its_first_words(self, serving,
                                                                      monkeypatch):
        """Re-roll prompt sends a reply that starts with words of its own, and a reading
        report can come after them (2026-12-14: the reply failed with "'str' object has
        no attribute 'due'", the status line's timer having been replaced by the words)."""
        monkeypatch.setattr(sessions, "READING_EVERY", 0.0)
        serving(Late([report(26113, cache=113, processed=113), HALFWAY], ("Go", " on.")))
        messages = QUESTION + [{"role": "assistant", "content": "I will"}]

        events = events_of(sessions.ChatRequest(messages=messages, prefilled=True))

        assert events[-1].kind == sessions.DONE, events[-1]
        assert [event.text for event in readings(events)] == [
            f"Reading the conversation… {HALFWAY_SAID}"]

    def test_twice_a_second_by_the_clock(self, monkeypatch):
        clock = clocked(monkeypatch, sessions, 100.0)
        shown = sessions._Shown()
        due = []

        for at in (100.0, 100.2, 100.49, 100.5, 100.7, 101.1):
            clock[0] = at
            due.append(shown.due())

        assert due == [True, False, False, True, False, True]

    def test_a_client_that_cannot_be_asked_is_called_as_it_always_was(self, serving):
        client = serving(Unasked())

        events = events_of(sessions.ChatRequest(messages=QUESTION))

        assert client.calls and readings(events) == []
        assert events[-1].kind == sessions.DONE and events[-1].text == "Yes."

    def test_a_keyword_is_taken_by_its_name_or_by_any_keyword(self):
        def plain(a, b=1):
            pass

        def named(a, on_progress=None):
            pass

        def loose(a, **kwargs):
            pass

        assert not sessions._takes(plain, "on_progress")
        assert sessions._takes(named, "on_progress") and sessions._takes(loose, "on_progress")
        assert not sessions._takes(object(), "on_progress")


# --------------------------------------------------------------------------- #
# The cache update's reading
# --------------------------------------------------------------------------- #


def pending_update(name="Ada/one", key=None):
    """An update reading, registered as the scheduler registers one."""
    update = cache_update._Update()
    update.reading = True
    update.key = key
    with cache_update._guard:
        cache_update._pending[name] = update
    return update


class TestTheUpdateKeepsHowFar:
    def test_each_report_is_kept_on_the_update(self, published):
        update = pending_update()

        cache_update._heard(update)(HALFWAY)

        assert cache_update.progress("Ada/one") == reading.reading(HALFWAY)
        assert update.reports == 1

    def test_what_is_no_report_is_neither_kept_nor_told(self, published):
        update = pending_update(key=KEY)

        cache_update._heard(update)({"total": "many"})

        assert cache_update.progress("Ada/one") is None and update.reports == 0
        assert published == []

    def test_an_update_that_has_ended_has_read_nothing(self, published):
        update = pending_update()
        cache_update._heard(update)(HALFWAY)

        update.done.set()

        assert cache_update.progress("Ada/one") is None

    def test_another_conversation_s_is_not_this_one_s(self, published):
        cache_update._heard(pending_update())(HALFWAY)

        assert cache_update.progress("Ada/two") is None

    def test_what_is_handed_out_is_a_copy(self, published):
        cache_update._heard(pending_update())(HALFWAY)

        cache_update.progress("Ada/one")["processed"] = 0

        assert cache_update.progress("Ada/one")["processed"] == 11813

    def test_the_pages_are_told_twice_a_second_and_at_the_end(self, published, monkeypatch):
        clock = clocked(monkeypatch, cache_update, 100.0)
        heard = cache_update._heard(pending_update(key=KEY))

        for at, one in ((100.0, report(1000, processed=100, time_ms=1000)),
                        (100.2, report(1000, processed=200, time_ms=1200)),
                        (100.6, report(1000, processed=500, time_ms=1600)),
                        (100.7, report(1000, processed=1000, time_ms=1700))):
            clock[0] = at
            heard(one)

        assert [payload["progress"]["read"] for _kind, _key, payload in published] == [100, 500,
                                                                                         1000]
        assert published[0] == (service.CACHE_UPDATE, KEY, {
            "updating": True, "progress": {"share": 0.1, "read": 100, "of": 1000, "left": 9.0},
            "line": "Updating cache… 10% of 1,000 tokens, about 9 s left"})

    def test_the_quiet_line_says_how_far_once_it_is_known(self):
        assert cache_update.line(None) == "Updating cache…"
        assert cache_update.line(reading.reading(HALFWAY)) == f"Updating cache… {HALFWAY_SAID}"


def waiting_for(name="Ada/one", cancel=None):
    """A reply's wait for the update, as a generator whose answer is kept."""
    answer = {}

    def consume():
        answer["went"] = yield from cache_update.wait(name, cancel or sessions.Cancellation())

    return consume(), answer


class TestAReplyWaitingForIt:
    def test_before_a_report_it_says_it_waits_and_draws_no_bar(self):
        update = pending_update()
        threading.Timer(0.05, update.done.set).start()
        walker, answer = waiting_for()

        steps = list(walker)

        assert [(step.text, step.data) for step in steps] == [(WAITING, None)]
        assert answer["went"] is True

    def test_it_says_how_far_at_once_and_again_as_it_reads(self, monkeypatch):
        monkeypatch.setattr(cache_update, "TELL_EVERY", 0.0)
        monkeypatch.setattr(cache_update, "POLL", 0.01)
        monkeypatch.setattr(cache_update, "WAIT_LIMIT", 5.0)
        update = pending_update()
        heard = cache_update._heard(update)
        heard(HALFWAY)
        walker, answer = waiting_for()

        first = next(walker)
        heard(FURTHER)
        second = next(walker)
        update.done.set()
        with pytest.raises(StopIteration):
            next(walker)

        assert (first.kind, first.text) == (sessions.STATUS, f"{WAITING} {HALFWAY_SAID}")
        assert first.data == {"progress": HALFWAY_VIEW}
        assert second.text == f"{WAITING} {FURTHER_SAID}"
        assert second.data["progress"]["share"] == pytest.approx(24000 / 26000, abs=1e-4)
        assert answer["went"] is True

    def test_a_report_that_lands_as_it_first_speaks_is_said_next(self, monkeypatch):
        """The first line and the count of reports it was said from are taken
        together: one that arrives before the wait looks again is still news."""
        monkeypatch.setattr(cache_update, "TELL_EVERY", 0.0)
        monkeypatch.setattr(cache_update, "POLL", 0.01)
        monkeypatch.setattr(cache_update, "WAIT_LIMIT", 5.0)
        update = pending_update()
        heard = cache_update._heard(update)
        walker, _answer = waiting_for()

        first = next(walker)
        heard(HALFWAY)
        threading.Timer(1.0, update.done.set).start()
        rest = list(walker)

        assert first.text == WAITING
        assert [step.text for step in rest] == [f"{WAITING} {HALFWAY_SAID}"]

    def test_a_reading_that_reports_is_waited_for_past_the_limit(self, monkeypatch, lines):
        """A conversation read again whole is minutes on a slow card: the limit is
        for a reading that hung, or a server too old to report."""
        monkeypatch.setattr(cache_update, "TELL_EVERY", 0.0)
        monkeypatch.setattr(cache_update, "POLL", 0.001)
        clock = clocked(monkeypatch, cache_update)
        update = pending_update()
        heard = cache_update._heard(update)
        walker, answer = waiting_for()
        said = [next(walker).text]

        for step in range(1, 6):
            clock[0] += 100.0
            heard(report(100000, processed=step * 10000, time_ms=step * 100000))
            said.append(next(walker).text)
        clock[0] += 181.0
        with pytest.raises(StopIteration):
            next(walker)

        assert said[0] == WAITING and said[-1].startswith(f"{WAITING} 50% of 100,000 tokens")
        assert answer["went"] is True and not update.done.is_set()
        assert any("heard nothing from the cache update for 180 s and went ahead without it"
                   in line for line in lines)

    def test_one_heard_from_no_longer_is_left_after_the_limit(self, monkeypatch, lines):
        monkeypatch.setattr(cache_update, "POLL", 0.001)
        clock = clocked(monkeypatch, cache_update)
        update = pending_update()
        walker, answer = waiting_for()
        next(walker)

        # Three minutes pass with nothing heard while it waits.
        silence = threading.Timer(0.2, lambda: clock.__setitem__(0, clock[0] + 181.0))
        silence.start()
        with pytest.raises(StopIteration):
            next(walker)
        silence.join()

        assert answer["went"] is True and not update.done.is_set()
        assert any("heard nothing from the cache update for 180 s" in line for line in lines)


class ReadingClient:
    """llama-server through the saving client, reporting as it reads."""

    base_url, api_key = "http://127.0.0.1:1", "k"

    def __init__(self, reports):
        self.reports = list(reports)
        self.streamed = []

    def stream_conversation(self, conversation, messages, max_tokens, seed, on_text, cancel=None,
                            on_progress=None, **kwargs):
        self.streamed.append(dict(kwargs, on_progress=on_progress))
        for one in self.reports:
            if on_progress is not None:
                on_progress(one)
        return "x"


class OlderClient:
    """A saving client from before the reading."""

    base_url, api_key = "http://127.0.0.1:1", "k"

    def __init__(self):
        self.streamed = []

    def stream_conversation(self, conversation, messages, max_tokens, seed, on_text, cancel=None,
                            temperature=0.85, top_p=0.95):
        self.streamed.append((conversation, max_tokens))
        return "x"


def resolved(monkeypatch, client):
    monkeypatch.setattr(sessions, "_runtime_for",
                        lambda role="": sessions._Resolved(Warm(client), None, None))


class TestTheUpdatesOwnRun:
    def test_it_asks_how_far_and_its_console_line_says_how_much(self, real_update, published):
        client = ReadingClient([report(26113, cache=113, processed=113),
                                report(26113, cache=113, processed=26113, time_ms=20000)])
        resolved(real_update, client)
        update = cache_update._Update()
        update.key = KEY

        said = cache_update._update(request_for, update)

        assert callable(client.streamed[-1]["on_progress"])
        assert said.startswith("the cache update read the conversation again in ")
        assert "s (26,000 tokens, 1,300 a second);" in said
        assert published[-1] == (service.CACHE_UPDATE, KEY, {
            "updating": True, "progress": {"share": 1.0, "read": 26000, "of": 26000, "left": None},
            "line": "Updating cache… 100% of 26,000 tokens"})

    def test_a_client_that_cannot_be_asked_is_asked_as_it_always_was(self, real_update,
                                                                     published):
        client = OlderClient()
        resolved(real_update, client)

        said = cache_update._update(request_for, cache_update._Update())

        assert client.streamed == [("Ada/one", 1)]
        assert said.startswith("the cache update read the conversation again in ")
        assert "tokens" not in said and published == []

    def test_a_second_reading_starts_from_nothing(self, monkeypatch, published):
        """A change while it reads has it read again; the second reading's bar
        starts empty, not at the first one's end."""
        seen = []

        def twice(build, update):
            seen.append(update.progress)
            if len(seen) == 1:
                cache_update._heard(update)(HALFWAY)
                update.again = build
            return ""

        monkeypatch.setattr(cache_update, "_update", twice)
        update = cache_update._Update()

        cache_update._run(KEY, "Ada/one", lambda: None, update)

        assert seen == [None, None]
        assert published[-1] == (service.CACHE_UPDATE, KEY, {"updating": False})


# --------------------------------------------------------------------------- #
# What the pages are handed
# --------------------------------------------------------------------------- #


def name_of(conversation) -> str:
    return f"{conversation.character}/{conversation.identifier}"


class TestTheSnapshot:
    def test_it_says_how_far_the_update_has_read_the_thread(self, thread):
        cache_update._heard(pending_update(name_of(thread)))(HALFWAY)

        found = service.snapshot("Ada", thread.identifier)["conversation"]

        assert found["cache_update"] is True
        assert found["cache_reading"] == dict(HALFWAY_VIEW,
                                              line=f"Updating cache… {HALFWAY_SAID}")

    def test_before_llama_server_has_said_there_is_nothing_to_draw(self, thread):
        pending_update(name_of(thread))

        found = service.snapshot("Ada", thread.identifier)["conversation"]

        assert found["cache_update"] is True and found["cache_reading"] is None

    def test_with_no_update_there_is_none(self, thread):
        found = service.snapshot("Ada", thread.identifier)["conversation"]

        assert found["cache_update"] is False and found["cache_reading"] is None


class TestAnOperation:
    def test_its_status_carries_the_share_and_the_next_move_drops_it(self, thread, monkeypatch):
        events = [sessions.Event(sessions.STATUS, f"{WAITING} {HALFWAY_SAID}",
                                 data={"progress": HALFWAY_VIEW}),
                  sessions.Event(sessions.STATUS, "Preparing…"),
                  sessions.Event(sessions.CHUNK, "Oh,"), sessions.Event(sessions.DONE, "Oh,")]
        monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter(events))
        cursor = feed.cursor()
        subscriber = feed.subscribe("page-1")

        run("send", thread, payload={"text": "Hi."})

        moves = [event["payload"] for event in subscriber.since(cursor)[0]
                 if event["kind"] in (service.OPERATION_PHASE, service.OPERATION_TERMINAL)]
        statuses = [move.get("status") for move in moves]
        waited = statuses.index(f"{WAITING} {HALFWAY_SAID}")
        assert moves[waited]["progress"] == HALFWAY_VIEW
        assert moves[waited + 1:] and all(move.get("progress") is None
                                          for move in moves[waited + 1:])

    def test_its_description_says_it_while_its_status_does(self, thread):
        from mc_llm_conversation_store import Key

        operation = ops.Operation(operation_id="op-r", key=Key(character="Ada",
                                                               thread_id=thread.identifier),
                                  action="send", target_index=len(thread.messages))

        ops._advance(operation, ops.PREPARING, status=f"{WAITING} {HALFWAY_SAID}",
                     progress=HALFWAY_VIEW)
        during = operation.describe()["progress"]
        ops._advance(operation, ops.GENERATING)

        assert during == HALFWAY_VIEW
        assert operation.describe()["progress"] is None


class TestLLMStudiosLines:
    def test_a_busy_line_with_a_share_fills_its_bar(self):
        drawn = ui.working("Reading the conversation…", progress=0.45)

        assert 'class="mc-llm-notice mc-llm-notice-info mc-llm-busy mc-llm-measured"' in drawn
        assert 'style="--mc-llm-reading: 45.0%"' in drawn
        assert drawn.count("mc-llm-busy-bar") == 1

    def test_the_quiet_line_with_a_share_gains_a_bar_that_fills(self):
        drawn = ui.updating("Updating cache… 45%", progress=0.45)

        assert "mc-llm-updating mc-llm-measured" in drawn
        assert 'style="--mc-llm-reading: 45.0%"' in drawn
        assert drawn.count("mc-llm-busy-bar") == 1

    def test_without_one_both_lines_are_as_they_were(self):
        assert ui.working("Replying…") == (
            '<div class="mc-llm-notice mc-llm-notice-info mc-llm-busy" role="status">'
            '<span class="mc-llm-busy-text">Replying…</span>'
            '<span class="mc-llm-busy-bar" aria-hidden="true"></span></div>')
        assert ui.updating("Updating cache…") == (
            '<div class="mc-llm-notice mc-llm-notice-info mc-llm-updating" role="status">'
            '<span class="mc-llm-updating-dot" aria-hidden="true"></span>'
            '<span class="mc-llm-updating-text">Updating cache…</span></div>')

    @pytest.mark.parametrize("given, width", [(0, "0.0%"), (1, "100.0%"), (1.7, "100.0%"),
                                              (-0.2, "0.0%"), (0.12345, "12.3%")])
    def test_a_share_is_held_between_none_and_all(self, given, width):
        assert f'style="--mc-llm-reading: {width}"' in ui.working("Reading…", progress=given)

    @pytest.mark.parametrize("given", [None, "half", float("nan")])
    def test_anything_else_is_no_share(self, given):
        assert ui.working("Reading…", progress=given) == ui.working("Reading…")

    def test_a_reply_s_line_is_handed_its_operation_s_share(self):
        import mc_llm_chat_panel as panel

        assert panel._share({"progress": HALFWAY_VIEW}) == 0.45
        assert [panel._share(state) for state in ({"progress": None}, {}, None,
                                                  {"progress": {"share": "x"}})] == [None] * 4

    def test_a_reply_waiting_on_a_reading_fills_the_bar_and_the_next_line_sweeps(self, thread,
                                                                                 monkeypatch):
        import mc_llm_chat_panel as panel

        states = [{"phase": ops.PREPARING, "status": f"{WAITING} {HALFWAY_SAID}",
                   "progress": HALFWAY_VIEW, "generated_text": ""},
                  {"phase": ops.GENERATING, "status": "Writing…", "progress": None,
                   "generated_text": "Oh"},
                  {"phase": ops.COMPLETED, "status": "Reply complete.", "generated_text": "Oh"}]
        monkeypatch.setattr(ops, "listen", lambda operation_id, *args, **kwargs: iter(states))
        outcome = {"ok": True, "operation_id": "op-1",
                   "target": {"kind": ops.APPEND, "index": len(thread.messages)}}

        drawn = [step[5] for step in panel._follow(outcome, "Ada", thread.identifier)]

        assert f"{WAITING} {HALFWAY_SAID}" in drawn[0]
        assert 'style="--mc-llm-reading: 45.0%"' in drawn[0]
        assert "mc-llm-busy" in drawn[1] and "mc-llm-measured" not in drawn[1]

    def test_the_quiet_line_says_how_far_as_the_update_reads(self, thread, monkeypatch):
        import mc_llm_chat_panel as panel

        monkeypatch.setattr(cache_update, "TELL_EVERY", 0.0)
        update = pending_update(name_of(thread))
        heard = cache_update._heard(update)
        heard(HALFWAY)
        later = threading.Timer(0.4, heard, args=(FURTHER,))
        ended = threading.Timer(0.9, update.done.set)
        later.start()
        ended.start()

        said = list(panel._cache_status("Ada", thread.identifier))
        later.join()
        ended.join()

        assert f"Updating cache… {HALFWAY_SAID}" in said[0]
        assert 'style="--mc-llm-reading: 45.0%"' in said[0]
        assert any(FURTHER_SAID in line and 'style="--mc-llm-reading: 92.3%"' in line
                   for line in said[1:-1])
        assert "Ready." in said[-1]
