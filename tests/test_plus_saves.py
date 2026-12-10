"""Conversation+'s cards: Again's runs of one call, and the gallery's two saves (docs/28 §19).

2026-12-10: "if I keep pressing again over and over, right now it creates new messages
in a reply, but I actually want to be able to swipe left and right" -- every run of one
call answers that call's id (:func:`mc_plus_jobs.call_of`), so a page draws them as one
card -- and "I need some sort of save buttons that match the gallery buttons that I
have now for the 2 save buttons": :func:`mc_plus_jobs.save_output` copies what a job
made where the Gallery Quadrant's two zones save a picture, the top-left one into its
folder when the Settings page says so, the top-right one into Forge's Save folder.
The job runner's own fixtures, stand-ins and store (``tests/test_plus_jobs.py``).
"""

from __future__ import annotations

import logging

import pytest

import mc_gallery_quadrant as quadrant
import mc_plus
import mc_plus_api as api
import mc_plus_jobs as jobs
import mc_plus_macros as macros
from test_plus_jobs import (SETTINGS, Forge, Mini, call, conversation, data, job, key,  # noqa: F401
                            lines, macro, made)


# -- Again's runs, one call ---------------------------------------------------------- #


class TestTheCallARunIsOf:
    def test_a_job_is_the_call_its_reply_made_it_for(self):
        first, second = "j" + "1" * 16, "j" + "2" * 16
        assert jobs.call_of({"id": second, "siblings": [first, second], "step": 2}) == second
        # Again's copy keeps its place among the reply's calls, and so the call.
        assert jobs.call_of({"id": "j" + "3" * 16, "siblings": [first, second], "step": 2}) == second

    @pytest.mark.parametrize("record", [
        {"id": "j" + "4" * 16},
        {"id": "j" + "4" * 16, "siblings": ["j" + "1" * 16], "step": 2},
        {"id": "j" + "4" * 16, "siblings": ["not-an-id"], "step": 1},
        {"id": "j" + "4" * 16, "siblings": "j1111111111111111", "step": 1},
        {"id": "j" + "4" * 16, "siblings": {"first": "j" + "1" * 16}, "step": 1},
        {"id": "j" + "4" * 16, "siblings": ["j" + "1" * 16], "step": "one"},
    ])
    def test_a_job_whose_record_says_nothing_of_its_call_is_a_call_of_its_own(self, record):
        assert jobs.call_of(record) == record["id"]

    def test_again_is_a_run_of_the_same_call_and_a_page_is_told_so(self, conversation):
        first, second = conversation.ids
        with jobs._lock:
            jobs._end_locked(job(second), jobs.DONE)
        fresh = jobs.again(second)
        assert fresh["call"] == second and jobs.describe(job(second))["call"] == second
        with jobs._lock:
            jobs._end_locked(job(fresh["id"]), jobs.DONE)
        # Again of an Again: still the reply's second call.
        assert jobs.again(fresh["id"])["call"] == second
        assert jobs.describe(job(first))["call"] == first


# -- the gallery's two saves --------------------------------------------------------- #


@pytest.fixture
def opts(monkeypatch, tmp_path):
    from modules import shared

    found = shared.opts
    monkeypatch.setattr(found, quadrant.OPT_DESTINATION, quadrant.DESTINATION_FOLDER, raising=False)
    monkeypatch.setattr(found, quadrant.OPT_FOLDER, str(tmp_path / "kept"), raising=False)
    monkeypatch.setattr(found, "outdir_save", "log/images", raising=False)
    monkeypatch.setattr(quadrant, "data_directory", lambda: tmp_path / "webui")
    return found


@pytest.fixture
def a_picture(key, monkeypatch, data):
    Forge(monkeypatch)
    macro("krea.cat")
    (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
    jobs._work(jobs._next("forge"))
    return found["id"]


class TestSavingWhatAJobMade:
    def test_the_first_save_copies_a_picture_into_the_gallery_quadrants_folder(self, opts, a_picture,
                                                                           tmp_path, data):
        found = jobs.save_output(a_picture, 1, "folder")
        name = f"krea.cat-{a_picture}-1.png"
        assert found == {"ok": True, "name": name}
        kept = data / jobs.OUTPUTS_DIRNAME / (a_picture + "-1.png")
        assert (tmp_path / "kept" / name).read_bytes() == kept.read_bytes()
        # The same picture again is the one already there.
        assert jobs.save_output(a_picture, "1", "folder") == found
        assert sorted(path.name for path in (tmp_path / "kept").iterdir()) == [name]

    def test_the_second_is_forges_save_into_its_folder_beside_the_webuis_data(self, opts, a_picture,
                                                                          tmp_path):
        found = jobs.save_output(a_picture, 1, "forge")
        assert (tmp_path / "webui" / "log" / "images" / found["name"]).is_file()

    def test_a_folder_given_whole_is_taken_as_it_is(self, opts, a_picture, tmp_path, monkeypatch):
        monkeypatch.setattr(opts, "outdir_save", str(tmp_path / "elsewhere"), raising=False)
        found = jobs.save_output(a_picture, 1, "forge")
        assert (tmp_path / "elsewhere" / found["name"]).is_file()

    def test_with_the_zone_saving_to_downloads_the_server_saves_nothing(self, opts, a_picture,
                                                                       monkeypatch, tmp_path):
        monkeypatch.setattr(opts, quadrant.OPT_DESTINATION, quadrant.DESTINATION_BROWSER, raising=False)
        with pytest.raises(jobs.Refused, match="saves to the browser's downloads"):
            jobs.save_output(a_picture, 1, "folder")
        assert not (tmp_path / "kept").exists()

    def test_a_folder_not_set_and_a_save_folder_not_set_say_so(self, opts, a_picture, monkeypatch):
        monkeypatch.setattr(opts, quadrant.OPT_FOLDER, "", raising=False)
        with pytest.raises(jobs.Refused, match="No folder is set"):
            jobs.save_output(a_picture, 1, "folder")
        monkeypatch.setattr(opts, "outdir_save", "  ", raising=False)
        with pytest.raises(jobs.Refused, match="Forge's Save has no folder"):
            jobs.save_output(a_picture, 1, "forge")

    @pytest.mark.parametrize("index, to", [(2, "folder"), ("one", "folder"), (1, "desktop"), (1, "")])
    def test_what_is_not_there_or_not_a_save(self, opts, a_picture, index, to):
        with pytest.raises(jobs.Refused):
            jobs.save_output(a_picture, index, to)

    def test_a_job_that_is_no_longer_kept(self, opts):
        with pytest.raises(jobs.Refused, match="no longer here"):
            jobs.save_output("j" + "0" * 16, 1, "folder")

    def test_a_video_goes_into_the_folder_by_wangps_name_and_forges_save_keeps_pictures(
            self, opts, key, monkeypatch, tmp_path):
        video = tmp_path / "2026-12-10-clip.mp4"
        video.write_bytes(b"a video")
        Mini(monkeypatch, ["done"], [video])
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert jobs.save_output(found["id"], 1, "folder") == {"ok": True, "name": "2026-12-10-clip.mp4"}
        assert (tmp_path / "kept" / "2026-12-10-clip.mp4").read_bytes() == b"a video"
        with pytest.raises(jobs.Refused, match="Forge's Save keeps pictures"):
            jobs.save_output(found["id"], 1, "forge")

    def test_a_folder_that_is_a_file_is_said_in_a_sentence(self, opts, a_picture, monkeypatch, tmp_path):
        (tmp_path / "kept").write_text("not a folder")
        with pytest.raises(jobs.Refused, match="That folder"):
            jobs.save_output(a_picture, 1, "folder")
        (tmp_path / "webui").mkdir()
        (tmp_path / "webui" / "log").write_text("not a folder")
        with pytest.raises(jobs.Refused, match="That folder"):
            jobs.save_output(a_picture, 1, "forge")

    def test_the_log_says_what_was_saved_and_where_in_words(self, opts, a_picture, caplog, tmp_path):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs.save_output(a_picture, 1, "folder")
            jobs.save_output(a_picture, 1, "forge")
        said = [record.getMessage() for record in caplog.records]
        assert lines(caplog) == ["a Conversation+ picture saved into the Gallery Quadrant's folder",
                                 "a Conversation+ picture saved into Forge's Save folder"]
        assert not any(str(tmp_path) in line or a_picture in line for line in said)

    def test_a_name_from_the_macro_never_leaves_the_folder(self, opts, key, monkeypatch, tmp_path):
        Forge(monkeypatch)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        with jobs._lock:
            job(found["id"])["macro"] = "../../Krea Cat"
        saved = jobs.save_output(found["id"], 1, "folder")
        assert saved["name"] == f"kreacat-{found['id']}-1.png"
        assert (tmp_path / "kept" / saved["name"]).is_file()


class TestTheSaveRoute:
    def test_a_save_answers_its_name_or_why_not(self, monkeypatch):
        asked = []

        def save(job_id, index, to):
            asked.append((job_id, index, to))
            if to == "forge":
                raise jobs.Refused("Forge's Save keeps pictures. Save a video with ⬇.")
            if to == "folder":
                return {"ok": True, "name": "clip.mp4"}
            raise OSError("disk full")

        monkeypatch.setattr(jobs, "save_output", save)
        assert api.output_save("j1", "1", {"to": "folder"}) == (200, {"ok": True, "name": "clip.mp4"})
        status, found = api.output_save("j1", "1", {"to": "forge"})
        assert status == 409 and found["error"]["code"] == "refused"
        assert found["error"]["message"] == "Forge's Save keeps pictures. Save a video with ⬇."
        status, found = api.output_save("j1", "1", {"to": "elsewhere"})
        assert status == 500 and found["error"]["message"] == "It could not be saved; the log says why."
        assert api.output_save("j1", "1", None)[0] == 500
        assert asked[-1] == ("j1", "1", "")

    def test_it_is_a_route_of_conversation_pluss(self):
        assert api.SAVE_ROUTE == api.PREFIX + "/output/{job}/{index}/save"
        assert api.SAVE_ROUTE in api.ROUTES


# -- a picture's name, given ------------------------------------------------------------ #


class TestACopyUnderAName:
    def test_a_copy_is_made_under_the_name_given_and_numbered_beside_another(self, tmp_path):
        source = tmp_path / "made.png"
        source.write_bytes(b"one")
        folder = tmp_path / "out"
        assert quadrant.save_copy(source, folder, name="krea.cat-j1-1.png").name == "krea.cat-j1-1.png"
        other = tmp_path / "other.png"
        other.write_bytes(b"two")
        assert quadrant.save_copy(other, folder, name="krea.cat-j1-1.png").name == "krea.cat-j1-1-1.png"
        assert quadrant.save_copy(source, folder).name == "made.png"

    @pytest.mark.parametrize("name", ["../out.png", "a/b.png", ".", "..", ""])
    def test_a_name_that_is_not_a_files_is_refused(self, tmp_path, name):
        source = tmp_path / "made.png"
        source.write_bytes(b"one")
        with pytest.raises(quadrant.SaveRefused, match="not a file's name"):
            quadrant.save_copy(source, tmp_path / "out", name=name)
        assert not (tmp_path / "out" / "made.png").exists()


# -- a macro taken before its snapshot kept the model's reference setting ---------------- #


class TestAnOlderImageStitchMacro:
    def edit(self, key, settings):
        from PIL import Image

        macros.create(target="txt2img", family="krea2", kind="edit", name="krea.fix", settings=settings,
                      stitch=True)
        mc_plus.keep_original("you.jpg", Image.new("RGB", (32, 32), "green"))
        mc_plus.number_pictures(key, ["you.jpg"])
        (found,) = made(key, [call("krea.fix", "add a hat")], named=["krea.fix"], given="@image.1")
        return found

    def test_one_the_settings_page_would_leave_unread_is_refused_in_a_sentence(self, key, monkeypatch):
        import mc_plus_forge

        forge = Forge(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "references_now",
                            lambda family: {"krea2_do_reference": {"value": False}})
        found = self.edit(key, dict(SETTINGS))
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "failed"
        assert job(found["id"])["error"] == (
            "On the Settings page, Krea 2's Enable Reference leaves ImageStitch's picture unread. Set it, "
            "then Macros…, Edit, Retake snapshot, so the macro keeps it.")
        assert forge.runs == []

    def test_one_the_settings_page_lets_read_runs_under_it(self, key, monkeypatch):
        import mc_plus_forge

        forge = Forge(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "references_now",
                            lambda family: {"krea2_do_reference": {"value": True}})
        found = self.edit(key, dict(SETTINGS))
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "done"
        assert forge.settings == [{}]

    def test_a_macro_that_kept_them_runs_at_them_whatever_the_page_says(self, key, monkeypatch):
        import mc_plus_forge

        forge = Forge(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "references_now",
                            lambda family: {"krea2_do_reference": {"value": False}})
        found = self.edit(key, dict(SETTINGS, references={"krea2_do_reference": True,
                                                          "reference_max_side": 768}))
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "done"
        assert forge.settings == [{"krea2_do_reference": True, "reference_max_side": 768}]

    def test_a_macro_without_imagestitch_runs_whatever_the_page_says(self, key, monkeypatch):
        import mc_plus_forge

        forge = Forge(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "references_now",
                            lambda family: {"krea2_do_reference": {"value": False}})
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "done" and forge.settings == [{}]

    def test_a_calls_change_to_a_reference_setting_it_may_change_goes_to_forge_by_key(self, key,
                                                                                      monkeypatch):
        forge = Forge(monkeypatch)
        row = {"key": "krea2_do_reference", "name": "[Krea2] Enable Reference", "type": "bool",
               "value": False, "option": True, "default": False, "setting": "krea2_do_reference"}
        macros.create(target="txt2img", family="krea2", kind="image", name="krea.cat",
                      settings=dict(SETTINGS, references={"krea2_do_reference": False}), sheet=[row],
                      editable=["krea2_do_reference"])
        (found,) = made(key, [call("krea.cat", settings={"krea2_do_reference": "true"})], named=["krea.cat"])
        assert found["changes"] == {"krea2_do_reference": True}
        jobs._work(jobs._next("forge"))
        assert forge.settings == [{"krea2_do_reference": True}]
