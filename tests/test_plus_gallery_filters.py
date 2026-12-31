"""The Gallery's filters: what each picture was made with (:mod:`mc_plus_made_with`), and the page.

2026-12-31: "we need a upscaled only filter for gallery. Maybe a few other filters as well, like a
way to turn off user submitted media, or only a particular model that was used" (docs/28 §133).

The real conversation service, store and jobs with made-up pictures, and the room drawn as
``test_plus_gallery_page`` draws it.
"""
from __future__ import annotations

import pytest
from PIL import Image, PngImagePlugin

import mc_llm_media as media
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_made_with as made_with
from test_plus_conversation import chats, macro, plus, send, store, thread  # noqa: F401
from test_plus_every_picture import finish, talked  # noqa: F401
from test_plus_gallery_page import OUT, TILES, VIEWER, clip, gallery, picture, serve_gallery, tile, video
from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_tree import key

INFO = "a cat\nSteps: 8, Sampler: Euler, Seed: 5, Size: 64x64, Model: {}, Version: neo"


def drawn(job_id, said="", index=1):
    """The file of what ``job_id`` made, its infotext ``said``."""
    root = jobs.outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    about = PngImagePlugin.PngInfo()
    if said:
        about.add_text("parameters", said)
    Image.new("RGB", (8, 8)).save(root / f"{job_id}-{index}.png", pnginfo=about)


def job(thread_id, job_id, said="", count=1, **fields):
    """A finished job of ``thread_id`` with its pictures on disk."""
    records = [f"plus:{job_id}:{index}" for index in range(1, count + 1)]
    numbers = mc_plus.number_pictures(key(thread_id), records)
    one = {"id": job_id, "character": "Ada", "thread_id": thread_id, "state": jobs.DONE, "step": 1,
           "created": float(len(jobs._jobs)), "outputs": [{"kind": "image", "number": numbers[record]} for record in records],
           **fields}
    with jobs._lock:
        jobs._jobs[job_id] = one
    drawn(job_id, said)
    return numbers[records[0]]


def name(number):
    return f"j{number:016x}"


def about(number):
    return made_with.about(f"plus:{name(number)}:1")


class TestWhatItWasMadeWith:
    @pytest.fixture(autouse=True)
    def on(self, talked):  # noqa: F811
        self.thread = talked

    def test_a_macros_model_and_its_checkpoint(self):
        job(self.thread, name(1), INFO.format("krea2_turbo"), family="krea2", target="txt2img")
        assert about(1) == {"upscaled": False, "family": "Krea 2", "models": ["krea2_turbo"]}

    def test_the_model_it_was_finished_with_as_well_and_no_folder(self):
        said = INFO.format("base") + r', Model Chain Enabled: True, Model Chain Target: xl\fine_v2.safetensors [0a1b2c3d4e]'
        job(self.thread, name(1), said, family="sdxl", target="txt2img")
        assert about(1)["models"] == ["base", "fine_v2"]

    def test_an_upscale_and_an_edit_have_the_model_of_what_they_were_given(self):
        first = job(self.thread, name(1), INFO.format("krea2_turbo"), family="krea2", target="txt2img")
        second = job(self.thread, name(2), family="upscale", target="upscale", inputs={"picture": f"@image.{first}"})
        job(self.thread, name(3), family="edit", target="edit", inputs={"picture": f"@image.{second}"})
        assert about(2) == {"upscaled": True, "family": "Krea 2", "models": ["krea2_turbo"]}
        # Cropped or made smaller since, it is no upscale any more.
        assert about(3) == {"upscaled": False, "family": "Krea 2", "models": ["krea2_turbo"]}

    def test_a_step_of_its_own_reply_is_followed_not_the_picture_of_that_number(self):
        job(self.thread, name(9), INFO.format("other"), family="sdxl", target="txt2img")
        job(self.thread, name(1), INFO.format("krea2_turbo"), family="krea2", target="txt2img")
        job(self.thread, name(2), family="upscale", target="upscale", step=2, siblings=[name(1), name(2)],
            inputs={"picture": "@step.1"})
        assert about(2)["family"] == "Krea 2"

    def test_an_upscale_of_your_own_picture_has_no_model(self):
        number = mc_plus.number_pictures(key(self.thread), ["Ada/mine.png"])["Ada/mine.png"]
        job(self.thread, name(2), family="upscale", target="upscale", inputs={"picture": f"@image.{number}"})
        assert about(2) == {"upscaled": True, "family": "", "models": []}

    def test_one_that_is_gone_or_unreadable_is_only_not_known(self, monkeypatch):
        none = {"upscaled": False, "family": "", "models": []}
        assert about(5) == none
        job(self.thread, name(1), family="krea2", target="txt2img")
        (jobs.outputs_root() / f"{name(1)}-1.png").write_bytes(b"no picture")
        assert about(1) == {**none, "family": "Krea 2"}
        monkeypatch.setattr(jobs, "_known", lambda job_id: 1 / 0)
        assert about(1) == none

    def test_the_gallery_says_it_of_each_and_which_are_yours(self, monkeypatch):
        first = job(self.thread, name(1), INFO.format("krea2_turbo"), family="krea2", target="txt2img")
        job(self.thread, name(2), family="upscale", target="upscale", inputs={"picture": f"@image.{first}"})
        items = media.gallery_of("Ada", self.thread, whole=True)["items"]
        assert [(item["yours"], item["upscaled"], item["family"], item["models"]) for item in items] == [
            (False, False, "Krea 2", ["krea2_turbo"]), (False, True, "Krea 2", ["krea2_turbo"])]
        monkeypatch.setattr(media, "listing", lambda *a, **k: [{"name": "image.1", "same": "Ada/x.png", "number": 1}])
        (yours,) = media.gallery_of("Ada", self.thread)["items"]
        assert yours["yours"] is True and "upscaled" not in yours


def of(item, **about):
    return {**item, "yours": False, "upscaled": False, "family": "", "models": [], **about}


GROUPS = [
    {"thread_id": "t1", "title": "Cats", "updated": 2.0, "items": [
        of(picture("image.1", "j1"), family="Krea 2", models=["krea2_turbo"]),
        of(video("video.1", "j2"), family="LTX 2.3"),
        of(picture("image.2", "j3"), family="Krea 2", models=["krea2_turbo"], upscaled=True)]},
    {"thread_id": "t3", "title": "Dogs", "updated": 1.0, "items": [
        {**clip("video.1", "k1"), "yours": True},
        of(picture("image.1", "j7"), family="SDXL", models=["base", "fine_v2"])]},
]
SHOWN = f"{TILES}.filter((tile) => tile.offsetParent).map((tile) => tile.closest('section')" \
        ".querySelector('.mc-plus-gallery-title').textContent + ' ' + tile.dataset.name)"
SAID = "(() => { const said = document.querySelector('.mc-plus-gallery-left');" \
       " return said.offsetParent ? said.firstChild.textContent : ''; })()"


class TestThePage:
    @pytest.fixture
    def open(self, page):  # noqa: F811
        serve_gallery(page, GROUPS)
        gallery(page)
        return page

    def press(self, page, name):  # noqa: F811
        page.click(f".mc-plus-gallery-{name}")

    def choose(self, page, name, value):  # noqa: F811
        page.select_option(f"select.mc-plus-gallery-{name}", value)

    def test_nothing_is_left_out_to_begin_with(self, open):
        assert len(open.evaluate(SHOWN)) == 5 and open.evaluate(SAID) == ""

    def test_upscaled_only(self, open):
        self.press(open, "upscaled")
        assert open.evaluate(SHOWN) == ["Cats image.2"] and open.evaluate(SAID) == "1 of 5 shown"
        # A thread with nothing left goes with it, and the head counts what is shown.
        assert open.evaluate("""[...document.querySelectorAll('.mc-plus-gallery-group')].map((one) =>
            [one.offsetHeight > 0, one.querySelector('.mc-plus-gallery-count').textContent])""") == [
            [True, "1 picture"], [False, ""]]
        assert open.get_attribute(".mc-plus-gallery-upscaled", "aria-pressed") == "true"
        self.press(open, "upscaled")
        assert len(open.evaluate(SHOWN)) == 5 and open.evaluate(SAID) == ""

    def test_without_what_you_sent(self, open):
        self.press(open, "made")
        assert open.evaluate(SHOWN) == ["Cats image.1", "Cats video.1", "Cats image.2", "Dogs image.1"]

    def test_pictures_or_videos(self, open):
        self.choose(open, "kind", "video")
        assert open.evaluate(SHOWN) == ["Cats video.1", "Dogs video.1"]
        self.press(open, "made")  # together
        assert open.evaluate(SHOWN) == ["Cats video.1"]

    def test_a_model_by_its_kind_or_its_checkpoint(self, open):
        offered = open.evaluate("""[...document.querySelectorAll('select.mc-plus-gallery-model optgroup')]
            .map((group) => [group.label, ...[...group.children].map((one) => one.textContent)])""")
        assert offered == [["Kind of model", "Krea 2", "LTX 2.3", "SDXL"],
                           ["Checkpoint", "base", "fine_v2", "krea2_turbo"]]
        self.choose(open, "model", "family:Krea 2")
        assert open.evaluate(SHOWN) == ["Cats image.1", "Cats image.2"]
        self.choose(open, "model", "model:fine_v2")
        assert open.evaluate(SHOWN) == ["Dogs image.1"]

    def test_full_screen_moves_through_what_is_shown(self, open):
        self.choose(open, "kind", "image")
        spot = tile(open, 0)
        open.mouse.click(spot["x"], spot["y"])
        open.wait_for_function(f"!!{VIEWER}")
        settle(open, 300)
        seen = []
        for _ in range(2):
            open.keyboard.press("ArrowRight")
            settle(open, 300)
            seen.append(open.evaluate("calls.filter((call) => call[0] === 'picture').map((call) => call[1])"
                                      ".filter((url) => !url.includes('small')).pop()"))
        assert not any(OUT.format("j2") == url for url in open.evaluate(
            "calls.filter((call) => call[0] === 'picture').map((call) => call[1])"))
        assert OUT.format("j7") in seen

    def test_it_is_kept_and_cleared(self, open):
        self.press(open, "upscaled")
        self.choose(open, "model", "model:base")
        # Nothing is both: it says so.
        assert open.evaluate(SHOWN) == []
        assert open.inner_text(".mc-plus-gallery-none") == "Nothing here matches these filters."
        open.click(".mc-sheet-layer[data-sheet='plus-gallery'] .mc-sheet-done")
        settle(open, 300)
        gallery(open)
        assert open.evaluate(SAID) == "0 of 5 shown"
        assert open.input_value("select.mc-plus-gallery-model") == "model:base"
        self.press(open, "clear")
        assert len(open.evaluate(SHOWN)) == 5 and open.query_selector(".mc-plus-gallery-none") is None

    def test_a_model_nothing_here_has_stays_chosen_and_what_is_kept_wrong_is_nothing(self, page):  # noqa: F811
        serve_gallery(page, GROUPS)
        page.evaluate("""localStorage.setItem('forge-assistant:/:plus-gallery-filter',
            JSON.stringify({model: 'model:gone', kind: 'sound', upscaled: 'yes'}))""")
        gallery(page)
        assert page.input_value("select.mc-plus-gallery-model") == "model:gone"
        assert page.input_value("select.mc-plus-gallery-kind") == "" and page.evaluate(SAID) == "0 of 5 shown"

    def test_a_video_left_out_stops(self, open):
        spot = tile(open, 1)
        open.mouse.click(spot["x"], spot["y"])
        open.wait_for_function(f"!!{TILES}[1].querySelector('video') && !{TILES}[1].querySelector('video').paused")
        self.press(open, "upscaled")
        assert open.evaluate(f"{TILES}[1].querySelector('video').paused")
