"""A thread's Batch size and Batch count for its Forge macros (docs/28 §22).

2026-12-10: "add batch size and count to this menu as well, i want to be able to get
lots more results to choose from quickly" -- "batch size and count for forge image
only, up to a 10 x 10". The room's bar keeps the two numbers on the thread
(``mc_plus.state``), every Forge job records them as it is made or run again
(``mc_plus_jobs``), Forge is handed them (``mc_plus_forge.prepared``), every picture a
run makes past Forge's grid is kept and numbered in a row, and the model reads them
as one range. The job runner's stand-ins are ``tests/test_plus_jobs.py``'s.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import json
import logging

import pytest

import mc_llm_media
import mc_plus
import mc_plus_api as api
import mc_plus_jobs as jobs
import mc_plus_macros as macros
from mc_llm_conversation_store import Key
from test_plus_jobs import Forge, call, conversation, data, job, key, macro, made  # noqa: F401


def lines(caplog):
    return [record.getMessage().split("]: ", 1)[-1] for record in caplog.records]


def pictures(count, size=(80, 64)):
    from PIL import Image

    made_ = []
    for at in range(count):
        image = Image.new("RGB", size, (at * 20 % 255, 40, 90))
        image.info["parameters"] = f"a cat\nSeed: {100 + at}"
        made_.append(image)
    return made_


# -- the thread keeps it ------------------------------------------------------------------ #


class TestTheThreadKeepsIt:
    def test_one_picture_until_the_bar_says_more(self, key):
        found = mc_plus.state(key)
        assert (found["batch_size"], found["batch_count"]) == (1, 1)
        assert mc_plus.state(Key("Ada", "never"))["batch_size"] == 1

    def test_kept_as_set_and_each_alone(self, key):
        mc_plus.set_state(key, batch_size=4, batch_count=3)
        assert (mc_plus.state(key)["batch_size"], mc_plus.state(key)["batch_count"]) == (4, 3)
        mc_plus.set_state(key, batch_count=10)
        mc_plus.set_state(key, ask_first=True)
        found = mc_plus.state(key)
        assert (found["batch_size"], found["batch_count"], found["ask_first"]) == (4, 10, True)

    @pytest.mark.parametrize("value", [0, 11, -1, 2.5, "x", "", True, [3], {"n": 2}])
    def test_anything_but_one_to_ten_is_refused_and_nothing_changes(self, key, value):
        mc_plus.set_state(key, batch_size=2)
        with pytest.raises(ValueError, match="Batch size is a number from 1 to 10"):
            mc_plus.set_state(key, batch_size=value)
        with pytest.raises(ValueError, match="Batch count is a number from 1 to 10"):
            mc_plus.set_state(key, batch_count=value)
        assert (mc_plus.state(key)["batch_size"], mc_plus.state(key)["batch_count"]) == (2, 1)

    def test_a_whole_number_written_as_text_or_a_float_is_taken(self, key):
        mc_plus.set_state(key, batch_size="7", batch_count=2.0)
        assert (mc_plus.state(key)["batch_size"], mc_plus.state(key)["batch_count"]) == (7, 2)

    def test_a_file_written_by_hand_is_read_within_bounds(self, key):
        data_ = mc_plus._read()
        data_["threads"][mc_plus.thread_key(key.character, key.thread_id)].update(
            {"batch_size": 50, "batch_count": "nonsense"})
        mc_plus._write(data_)
        assert (mc_plus.state(key)["batch_size"], mc_plus.state(key)["batch_count"]) == (10, 1)

    def test_a_forge_macro_makes_the_threads_batch_and_wangps_one_video_a_run(self, key):
        mc_plus.set_state(key, batch_size=3, batch_count=2)
        # The thread's Count is replies to your message since 2026-12-17
        # (test_plus_count): a job runs once, at the bar's size.
        assert mc_plus.batch_for(key, macro("krea.cat")) == {"size": 3, "count": 1}
        assert mc_plus.batch_for(key, macro("moss.fix", target="img2img", family="moss", kind="edit")) == \
            {"size": 3, "count": 1}
        # A WanGP macro makes one video a run: its size is 1.
        assert mc_plus.batch_for(key, macro("ltx.cat", target="wangp", family="ltx23", kind="video")) == \
            {"size": 1, "count": 1}
        assert mc_plus.batch_for(key, None) is None


class TestTheBar:
    @pytest.fixture
    def published(self, monkeypatch):
        import mc_llm_conversation_service as service

        sent = []
        monkeypatch.setattr(service, "publish", lambda kind, key_, **kw: sent.append((kind, key_)))
        return sent

    def test_the_route_reads_and_changes_both(self, published, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            status, found = api.thread_set({"character": "Ada", "thread": "t1", "batch_size": 4,
                                            "batch_count": "3"})
        assert status == 200 and (found["batch_size"], found["batch_count"]) == (4, 3)
        assert api.thread_state({"character": "Ada", "thread": "t1"})[1]["batch_size"] == 4
        assert "Conversation+ off for a thread, 4 x 3 pictures a Forge macro" in lines(caplog)

    def test_a_number_out_of_bounds_is_refused_in_a_sentence(self, published):
        status, found = api.thread_set({"character": "Ada", "thread": "t1", "batch_count": 12})
        assert status == 400 and found["error"]["message"] == "Batch count is a number from 1 to 10."
        assert published == [] and mc_plus.state(Key("Ada", "t1"))["batch_count"] == 1

    def test_the_conversation_says_it_with_conversation_pluss_switches(self, key):
        import mc_llm_conversation_service as service

        mc_plus.set_state(key, batch_size=5, batch_count=2)
        found = service._plus_of(key, [], type("C", (), {"messages": []})())
        assert (found["batch_size"], found["batch_count"]) == (5, 2)


# -- every Forge job records it ------------------------------------------------------------ #


class TestAJobRecordsIt:
    def test_a_forge_job_is_made_at_the_threads_batch_and_a_wangp_job_at_one_video_a_run(self, key):
        macro("krea.cat")
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        mc_plus.set_state(key, batch_size=4, batch_count=2)
        first, second = made(key, [call("krea.cat"), call("ltx.cat")], named=["krea.cat", "ltx.cat"])
        assert first["batch"] == {"size": 4, "count": 1} and second["batch"] == {"size": 1, "count": 1}
        assert "Batch size 4 ran as 1" in second["note"] and first["note"] == ""

    def test_again_runs_at_the_bar_as_it_is_when_it_is_pressed(self, conversation):
        first, second = conversation.ids
        assert job(first)["batch"] == {"size": 1, "count": 1}
        with jobs._lock:
            job(first)["prompt"] = "a tabby cat"
            jobs._end_locked(job(first), jobs.DONE)
        mc_plus.set_state(conversation.key, batch_size=10, batch_count=10)
        fresh = jobs.again(first)
        # A run at the bar's size, and the bar's Count of them on the card, each after
        # the first re-rolled (2026-12-17: "if I have it set to 3, I get 3 rerolled
        # images"); a reply's Count is replies to your message.
        assert fresh["batch"] == {"size": 10, "count": 1}
        runs = [one for one in jobs._jobs.values() if one.get("count_of") == fresh["id"]]
        assert len(runs) == 9 and all(one["reroll"] for one in runs)
        # The run it is again of keeps what it ran with.
        assert job(first)["batch"] == {"size": 1, "count": 1}

    def test_run_under_ask_first_runs_at_the_bar_as_it_is_when_run_is_pressed(self, key):
        macro("krea.cat")
        mc_plus.set_state(key, batch_size=2, batch_count=1)
        (found,) = made(key, [call("krea.cat")], ask_first=True)
        assert found["state"] == "proposed" and found["batch"] == {"size": 2, "count": 1}
        mc_plus.set_state(key, batch_size=6, batch_count=3)
        ran = jobs.run(found["id"])
        assert ran["batch"] == {"size": 6, "count": 1} and job(found["id"])["batch"] == {"size": 6, "count": 1}

    def test_a_job_made_before_the_thread_had_a_batch_makes_one_picture(self):
        assert jobs.batch_of({}) == {"size": 1, "count": 1}
        assert jobs.batch_of({"batch": None}) == {"size": 1, "count": 1}
        assert jobs.batch_of({"batch": {"size": 40, "count": 0}}) == {"size": 10, "count": 1}


class TestAForgeRunMakesThemAll:
    def test_forge_is_handed_the_batch_and_every_picture_is_kept_numbered_in_a_row(self, key, monkeypatch,
                                                                                 data, caplog):
        forge = Forge(monkeypatch, pictures=pictures(6))
        import mc_plus_forge

        monkeypatch.setattr(mc_plus_forge, "shape_words", lambda tab, args: "first pass 832x1024, no Hires fix")
        macro("krea.cat")
        mc_plus.number_pictures(key, ["you.jpg"])
        # The bar's Count is replies to your message since 2026-12-17: one job is
        # Forge's batch at the bar's size, once.
        mc_plus.set_state(key, batch_size=6, batch_count=2)
        (found,) = made(key, [call("krea.cat", "a grey cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        assert forge.prepared[0]["batch"] == {"size": 6, "count": 1}
        assert forge.wanted == [6]
        done = job(found["id"])
        assert done["state"] == "done"
        assert [output["number"] for output in done["outputs"]] == [2, 3, 4, 5, 6, 7]
        assert [output["file"] for output in done["outputs"]] == [f"{found['id']}-{n}.png" for n in range(1, 7)]
        from PIL import Image

        for n in range(1, 7):
            with Image.open(data / jobs.OUTPUTS_DIRNAME / f"{found['id']}-{n}.png") as opened:
                assert opened.info.get("parameters") == f"a cat\nSeed: {99 + n}"
        assert mc_plus.picture_record(key, 7) == f"plus:{found['id']}:6"
        assert f"Conversation+ macro @{TAG('krea.cat')} makes 6 x 1 pictures" in lines(caplog)
        assert f"Conversation+ macro @{TAG('krea.cat')} runs at first pass 832x1024, no Hires fix" \
            in lines(caplog)
        # Each keeps the seed its own infotext says; its result line says the pictures as
        # one range, and no seed (2026-12-12: a seed goes to the model only when asked).
        assert [output["seed"] for output in done["outputs"]] == list(range(100, 106))
        assert mc_plus.result_line(done) == "[@image.2 to @image.7 made by @krea.cat]"

    def test_one_picture_says_nothing_of_a_batch(self, key, monkeypatch, caplog):
        forge = Forge(monkeypatch)
        macro("krea.cat")
        made(key, [call("krea.cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        assert forge.wanted == [1]
        assert not any("pictures" in line and "makes" in line for line in lines(caplog))

    def test_a_hundred_pictures_are_each_one_of_the_threads(self, key, monkeypatch, data):
        Forge(monkeypatch, pictures=pictures(100, size=(16, 16)))
        macro("krea.cat")
        mc_plus.set_state(key, batch_size=10, batch_count=10)
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        done = job(found["id"])
        assert len(done["outputs"]) == 100 and done["outputs"][-1]["number"] == 100
        record = f"plus:{found['id']}:100"
        # The hundredth is found by its record, by the media list and by its route.
        assert jobs.output_file(record) == data / jobs.OUTPUTS_DIRNAME / f"{found['id']}-100.png"
        assert mc_llm_media.OUTPUT_RECORD.match(record)
        assert jobs.served(found["id"], 100)[1] == "image/png"
        assert jobs.output_file(f"plus:{found['id']}:1000") is None
        assert mc_plus.result_line(done) == "[@image.1 to @image.100 made by @krea.cat]"


# -- what the model reads ----------------------------------------------------------------- #


def outputs(*numbers, kind="image"):
    return [{"kind": kind, "number": n} for n in numbers]


class TestTheResultLine:
    @pytest.mark.parametrize("numbers, words", [
        ((4,), "@image.4"),
        ((4, 5), "@image.4, @image.5"),
        ((4, 5, 6), "@image.4 to @image.6"),
        ((4, 5, 6, 9, 10, 12), "@image.4 to @image.6, @image.9, @image.10, @image.12"),
        ((1, 3, 5), "@image.1, @image.3, @image.5"),
    ])
    def test_a_run_of_three_or_more_is_one_range(self, numbers, words):
        assert mc_plus.made_words(outputs(*numbers)) == words
        line = mc_plus.result_line({"macro": "krea.cat", "state": "done", "outputs": outputs(*numbers)})
        assert line == f"[{words} made by @krea.cat]"
        assert mc_plus.RESULT.fullmatch(line)

    def test_videos_are_ranges_of_their_own(self):
        found = mc_plus.made_words(outputs(2, 3, 4, kind="video") + outputs(5, 6, 7))
        assert found == "@video.2 to @video.4, @image.5 to @image.7"

    def test_numbers_interleaved_with_others_are_the_first_the_last_and_how_many(self):
        numbers = list(range(1, 200, 2))
        found = mc_plus.made_words(outputs(*numbers))
        assert found == "@image.1 to @image.199 (100 pictures)"
        line = mc_plus.result_line({"macro": "krea.cat", "state": "done", "outputs": outputs(*numbers)})
        # Still a line the reply's reading takes for a result, and the page hides.
        assert mc_plus.RESULT.fullmatch(line) and len(line) < 400

    def test_nothing_made_is_said_so(self):
        assert mc_plus.made_words([]) == ""
        assert mc_plus.result_line({"macro": "krea.cat", "state": "done", "outputs": []}) == \
            "[@krea.cat made nothing]"


# -- a tile's small copy -------------------------------------------------------------------- #


class TestASmallCopy:
    def kept(self, key, monkeypatch, size=(1200, 800)):
        Forge(monkeypatch, pictures=pictures(2, size=size))
        macro("krea.cat")
        mc_plus.set_state(key, batch_size=2)
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        return found["id"]

    def test_a_tile_is_handed_a_small_jpeg_made_once_and_kept_beside_it(self, key, monkeypatch, data):
        from PIL import Image

        job_id = self.kept(key, monkeypatch)
        path, kind = api.output(job_id, "2", small=True)
        assert kind == "image/jpeg" and path.name == f"{job_id}-2.small.jpg"
        with Image.open(path) as opened:
            assert opened.size == (384, 256) and opened.format == "JPEG"
        made_at = path.stat().st_mtime_ns
        assert jobs.small(job_id, 2)[0].stat().st_mtime_ns == made_at
        # The whole picture is still what full screen and a save are handed.
        assert api.output(job_id, "2") == (data / jobs.OUTPUTS_DIRNAME / f"{job_id}-2.png", "image/png")

    def test_a_small_picture_is_not_made_larger(self, key, monkeypatch):
        from PIL import Image

        job_id = self.kept(key, monkeypatch, size=(100, 60))
        with Image.open(jobs.small(job_id, 1)[0]) as opened:
            assert opened.size == (100, 60)

    def test_a_copy_older_than_its_picture_is_made_again(self, key, monkeypatch):
        import os

        job_id = self.kept(key, monkeypatch)
        path = jobs.small(job_id, 1)[0]
        whole = path.with_name(f"{job_id}-1.png")
        os.utime(path, (1, 1))
        jobs.small(job_id, 1)
        assert path.stat().st_mtime > whole.stat().st_mtime - 5

    def test_what_is_not_there_is_not_answered(self, key, monkeypatch):
        job_id = self.kept(key, monkeypatch)
        assert api.output(job_id, "9", small=True) is None
        assert api.output("jffffffffffffffff", "1", small=True) is None
        assert api.output(job_id, "x", small=True) is None

    def test_a_deleted_thread_takes_its_small_copies_with_it(self, key, monkeypatch, data):
        job_id = self.kept(key, monkeypatch)
        jobs.small(job_id, 1)
        jobs.forget(key)
        assert sorted(path.name for path in (data / jobs.OUTPUTS_DIRNAME).iterdir()) == []
