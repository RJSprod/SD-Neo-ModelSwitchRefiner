"""Stop all images, Stop all videos: Conversation+'s queue breakers (docs/28 §46).

2026-12-12: "in Conversation+, Let's put some stop buttons on the generation of media.
So I should be able to stop either the LLM from doing something, stop the queue for
image processing, or stop the queue for video processing ... if there's a bunch of image
or video requests sitting in the pipeline, it's going to stop me from doing something
that I might want to do immediately. So I can see the queue breaker being right on the
media being generated."

A lane's stop ends every Conversation+ job of it -- waiting, writing its prompt or
running, from every thread -- as Cancelled: those waiting first, under one lock, so none
starts as the running one stops; then the running one where it is, as its card's Cancel
does. One waiting for Run under Ask first is no part of the queue.

Forge's interrupt is a stand-in; the jobs and their store are real.
"""

from __future__ import annotations

import logging

import pytest

import mc_plus_api as api
import mc_plus_jobs as jobs
from mc_llm_conversation_store import Key
from test_plus_jobs import call, data, job, key, macro, made  # noqa: F401
import mc_plus


@pytest.fixture
def interrupted(monkeypatch):
    import mc_plus_forge

    found = []
    monkeypatch.setattr(mc_plus_forge, "interrupt", lambda task: found.append(task))
    return found


@pytest.fixture
def lines():
    logger = logging.getLogger("model_chain")
    kept = []

    class Keep(logging.Handler):
        def emit(self, record):
            kept.append(record.getMessage().split("]: ", 1)[-1])

    handler = Keep(level=logging.INFO)
    was = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(was)


@pytest.fixture
def other():
    """A second Conversation+ thread."""
    found = Key(character="Ada", thread_id="t2")
    mc_plus.set_state(found, on=True)
    return found


@pytest.fixture
def macros_made():
    macro("krea.cat")
    macro("ltx.walk", target="wangp", family="ltx23", kind="video")


def states(*found):
    return [job(each["id"])["state"] for each in found]


class TestStopAllImages:
    def test_every_waiting_picture_of_every_thread_is_cancelled(self, key, other, macros_made,
                                                               interrupted):
        first, second = made(key, [call("krea.cat"), call("krea.cat")], named=["krea.cat"])
        (third,) = made(other, [call("krea.cat")], named=["krea.cat"])

        answer = jobs.stop_lane(jobs.FORGE)

        assert answer == {"ok": True, "lane": "forge", "stopped": 3}
        assert states(first, second, third) == ["cancelled"] * 3
        assert interrupted == []

    def test_the_video_queue_is_left_as_it_is(self, key, macros_made):
        (picture,) = made(key, [call("krea.cat")], named=["krea.cat"])
        (video,) = made(key, [call("ltx.walk")], named=["ltx.walk"])

        jobs.stop_lane(jobs.FORGE)

        assert states(picture, video) == ["cancelled", "queued"]

    def test_one_waiting_for_run_is_no_part_of_the_queue(self, key, macros_made):
        (proposed,) = made(key, [call("krea.cat")], ask_first=True)
        (queued,) = made(key, [call("krea.cat")], named=["krea.cat"])

        assert jobs.stop_lane(jobs.FORGE)["stopped"] == 1

        assert states(proposed, queued) == ["proposed", "cancelled"]

    def test_the_running_one_is_stopped_where_it_is(self, key, macros_made, interrupted):
        running, waiting = made(key, [call("krea.cat"), call("krea.cat")], named=["krea.cat"])
        taken = jobs._next("forge")
        assert taken["id"] == running["id"]
        taken["task"] = "task(plus-77)"
        tokens = jobs._cancels[running["id"]]

        answer = jobs.stop_lane(jobs.FORGE)

        assert answer["stopped"] == 2
        assert job(waiting["id"])["state"] == "cancelled"
        assert job(running["id"])["status"] == "Stopping…"
        assert tokens["job"].is_set() and tokens["model"].is_set()
        assert interrupted == ["task(plus-77)"]

    def test_none_starts_as_the_running_one_stops(self, key, macros_made, interrupted):
        made(key, [call("krea.cat"), call("krea.cat"), call("krea.cat")], named=["krea.cat"])
        jobs._next("forge")

        jobs.stop_lane(jobs.FORGE)

        assert jobs._next("forge") is None

    def test_what_is_over_stays_as_it_ended(self, key, macros_made):
        done, failed = made(key, [call("krea.cat"), call("krea.cat")], named=["krea.cat"])
        jobs._end(job(done["id"]), jobs.DONE)
        jobs._end(job(failed["id"]), jobs.FAILED, error="It went wrong.")

        assert jobs.stop_lane(jobs.FORGE)["stopped"] == 0
        assert states(done, failed) == ["done", "failed"]

    def test_the_log_counts_and_says_nothing_else(self, key, macros_made, lines):
        made(key, [call("krea.cat", "a grey cat on a sill")] * 2, named=["krea.cat"])

        jobs.stop_lane(jobs.FORGE)

        said = [line for line in lines if "queue was stopped" in line]
        assert said == ["Conversation+ — the image queue was stopped: 2 job(s)"]
        assert not any("grey cat" in line for line in lines)


class TestStopAllVideos:
    def test_every_waiting_and_running_video_is_cancelled_and_no_picture(self, key, other,
                                                                         macros_made,
                                                                         interrupted, lines):
        running, waiting = made(key, [call("ltx.walk"), call("ltx.walk")], named=["ltx.walk"])
        (elsewhere,) = made(other, [call("ltx.walk")], named=["ltx.walk"])
        (picture,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._next("wangp")["task"] = "task(plus-78)"
        tokens = jobs._cancels[running["id"]]

        answer = jobs.stop_lane(jobs.WANGP)

        assert answer == {"ok": True, "lane": "wangp", "stopped": 3}
        assert states(waiting, elsewhere, picture) == ["cancelled", "cancelled", "queued"]
        assert tokens["job"].is_set(), "WanGP's job is told to stop through its own token"
        assert interrupted == [], "no Forge run is interrupted for a video"
        assert "Conversation+ — the video queue was stopped: 3 job(s)" in lines


    def test_a_picture_being_made_runs_on_when_the_videos_stop(self, key, macros_made, interrupted):
        (picture,) = made(key, [call("krea.cat")], named=["krea.cat"])
        (video,) = made(key, [call("ltx.walk")], named=["ltx.walk"])
        jobs._next("forge")["task"] = "task(plus-79)"
        tokens = jobs._cancels[picture["id"]]

        assert jobs.stop_lane(jobs.WANGP)["stopped"] == 1

        assert job(video["id"])["state"] == "cancelled"
        assert job(picture["id"])["status"] != "Stopping…" and not tokens["job"].is_set()
        assert interrupted == []


class TestTheQueues:
    def test_a_queue_is_images_or_videos(self):
        with pytest.raises(jobs.Refused) as refusal:
            jobs.stop_lane("voice")
        assert str(refusal.value) == "A queue is images or videos."
        assert jobs.LANE_WORDS == {jobs.FORGE: "image", jobs.WANGP: "video"}

    def test_a_stop_with_nothing_waiting_stops_nothing(self):
        assert jobs.stop_lane(jobs.WANGP) == {"ok": True, "lane": "wangp", "stopped": 0}


class TestTheRoute:
    def test_image_and_video_are_the_pages_words_for_the_lanes(self, key, macros_made):
        made(key, [call("krea.cat")], named=["krea.cat"])
        made(key, [call("ltx.walk")], named=["ltx.walk"])

        assert api.lane_stop("image") == (200, {"ok": True, "lane": "forge", "stopped": 1})
        assert api.lane_stop("video") == (200, {"ok": True, "lane": "wangp", "stopped": 1})

    def test_any_other_word_is_not_found(self):
        status, body = api.lane_stop("forge")

        assert (status, body["error"]["code"], body["error"]["message"]) == (
            404, "not_found", "A queue is images or videos.")
