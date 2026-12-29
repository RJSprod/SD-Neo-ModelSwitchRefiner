"""The lighter copy full screen opens with (mc_screen_copy, ``?view=1``; docs/28 §127)."""
from __future__ import annotations

import io

import pytest

import mc_screen_copy

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")


@pytest.fixture(autouse=True)
def nothing_kept():
    mc_screen_copy.forget()
    yield
    mc_screen_copy.forget()


def picture(path, size=(900, 1200), mode="RGB", **saved):
    """A picture with a camera's grain, as large on disk as a real one."""
    rng = np.random.default_rng(3)
    soft = np.linspace(40, 200, size[1])[:, None, None] + rng.normal(0, 4, (size[1], size[0], 3))
    made = Image.fromarray(soft.clip(0, 255).astype("uint8"))
    if mode == "RGBA":
        made = made.convert("RGBA")
        made.putpixel((0, 0), (0, 0, 0, saved.pop("clear")))
    made.save(path, **saved)
    return path


def opened(data):
    return Image.open(io.BytesIO(data))


def test_a_copy_is_the_picture_at_its_own_size_in_far_fewer_bytes(tmp_path):
    path = picture(tmp_path / "a.png")
    copy = mc_screen_copy.copy_of(path)
    assert opened(copy).format == "WEBP" and opened(copy).size == (900, 1200)
    assert len(copy) < path.stat().st_size / 2
    away = np.abs(np.asarray(opened(copy)).astype(int) - np.asarray(Image.open(path)).astype(int))
    assert away.mean() < 4
    assert sorted(one.name for one in tmp_path.iterdir()) == ["a.png"], "nothing is written beside it"


def test_a_very_large_one_is_brought_to_the_screens_side(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_screen_copy, "SIDE", 600)
    assert opened(mc_screen_copy.copy_of(picture(tmp_path / "a.png"))).size == (450, 600)


def test_it_is_made_once_and_again_when_the_picture_changes(tmp_path, monkeypatch):
    made = []
    real = mc_screen_copy._made
    monkeypatch.setattr(mc_screen_copy, "_made", lambda *a: (made.append(1), real(*a))[1])
    path = picture(tmp_path / "a.png")
    first = mc_screen_copy.copy_of(path)
    assert mc_screen_copy.copy_of(path) == first and len(made) == 1
    picture(path, size=(1200, 900))
    assert opened(mc_screen_copy.copy_of(path)).size == (1200, 900) and len(made) == 2


def test_a_messages_copy_is_small_and_kept_apart_from_full_screens(tmp_path):
    path = picture(tmp_path / "a.png")
    small = mc_screen_copy.copy_of(path, small=True)
    whole = mc_screen_copy.copy_of(path)
    assert opened(small).size == (576, 768) and opened(whole).size == (900, 1200)
    assert len(small) < len(whole) / 1.5
    assert mc_screen_copy.copy_of(path, small=True) == small and len(mc_screen_copy._kept) == 2


def test_what_shows_through_still_does(tmp_path):
    copy = opened(mc_screen_copy.copy_of(picture(tmp_path / "clear.png", mode="RGBA", clear=0)))
    assert copy.mode == "RGBA" and copy.getpixel((0, 0))[3] == 0


def test_without_webp_it_is_a_jpeg_and_what_that_would_spoil_is_sent_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr("PIL.features.check", lambda name: False)
    monkeypatch.setattr(mc_screen_copy, "_made_quickly", lambda *a: None)
    copy = mc_screen_copy.copy_of(picture(tmp_path / "a.png"))
    assert opened(copy).format == "JPEG" and mc_screen_copy.media_of(copy) == "image/jpeg"
    assert mc_screen_copy.copy_of(picture(tmp_path / "clear.png", mode="RGBA", clear=0)) is None


def test_what_a_copy_would_not_lighten_is_sent_as_it_is(tmp_path):
    assert mc_screen_copy.copy_of(picture(tmp_path / "solid.png", mode="RGBA", clear=255)) is not None
    assert mc_screen_copy.copy_of(picture(tmp_path / "tiny.png", size=(64, 64))) is None
    assert mc_screen_copy.copy_of(picture(tmp_path / "low.jpg", quality=60)) is None
    (tmp_path / "broken.png").write_bytes(b"x" * 500_000)
    assert mc_screen_copy.copy_of(tmp_path / "broken.png") is None
    (tmp_path / "film.mp4").write_bytes(b"x" * 500_000)
    assert mc_screen_copy.copy_of(tmp_path / "film.mp4") is None
    assert mc_screen_copy.copy_of(tmp_path / "gone.png") is None


def test_a_photo_turned_by_its_camera_stands_upright(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    copy = mc_screen_copy.copy_of(picture(tmp_path / "a.png", exif=exif))
    assert opened(copy).size == (1200, 900)


# -- ready before they are asked for (2026-12-29: "it all took about 5 seconds each to open") #

@pytest.fixture()
def ours(tmp_path, monkeypatch):
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    return tmp_path


def never(*_a):
    raise AssertionError("made again")


def test_a_copy_of_our_own_picture_is_kept_beside_it_and_read_after_a_restart(ours, monkeypatch):
    path = picture(ours / "a.png")
    whole, took = mc_screen_copy.copy_in(path)
    small = mc_screen_copy.copy_of(path, small=True)
    assert took > 0 and sorted(one.name for one in ours.iterdir()) == ["a.png", "a.png.bubble.webp",
                                                                       "a.png.view.webp"]
    mc_screen_copy.forget()
    monkeypatch.setattr(mc_screen_copy, "_made", never)
    assert mc_screen_copy.copy_in(path) == (whole, 0) and mc_screen_copy.copy_of(path, small=True) == small


def test_one_kept_is_made_again_for_a_newer_picture(ours):
    import os

    path = picture(ours / "a.png")
    mc_screen_copy.copy_of(path)
    old = path.stat().st_mtime_ns - 10**10
    os.utime(ours / "a.png.view.webp", ns=(old, old))
    picture(path, size=(1200, 900))
    mc_screen_copy.forget()
    assert opened(mc_screen_copy.copy_of(path)).size == (1200, 900)


def test_one_to_be_sent_as_it_is_is_looked_at_once(ours, monkeypatch):
    path = ours / "a.png"
    monkeypatch.setattr(mc_screen_copy, "_made", lambda *a: None)
    picture(path)
    assert mc_screen_copy.copy_of(path) is None
    mc_screen_copy.forget()
    monkeypatch.setattr(mc_screen_copy, "_made", never)
    assert mc_screen_copy.copy_in(path) == (None, 0)


def test_the_copies_go_with_their_picture(ours):
    path = picture(ours / "a.png")
    mc_screen_copy.copy_of(path)
    mc_screen_copy.copy_of(path, small=True)
    mc_screen_copy.drop(path)
    assert [one.name for one in ours.iterdir()] == ["a.png"]


def test_a_picture_deleted_as_its_copy_is_made_leaves_none(ours, monkeypatch):
    path = picture(ours / "a.png")
    real = mc_screen_copy._made
    monkeypatch.setattr(mc_screen_copy, "_made", lambda *a: (real(*a), path.unlink())[0])
    assert mc_screen_copy.copy_of(path)
    assert list(ours.iterdir()) == []


def test_a_picture_just_made_gets_its_copy_before_anybody_opens_it(ours, monkeypatch):
    import time

    path = picture(ours / "a.png")
    monkeypatch.setitem(mc_screen_copy._ahead_state, "on", False)
    mc_screen_copy.ahead(path)
    assert not mc_screen_copy._ahead, "not until the pages are served"
    mc_screen_copy.start()
    mc_screen_copy.ahead(path)
    until = time.time() + 20
    while not (ours / "a.png.view.webp").is_file() and time.time() < until:
        time.sleep(0.02)
    monkeypatch.setattr(mc_screen_copy, "_made", never)
    assert opened(mc_screen_copy.copy_of(path)).size == (900, 1200)


def test_a_picture_elsewhere_gets_nothing_beside_it(ours, tmp_path_factory):
    path = picture(tmp_path_factory.mktemp("elsewhere") / "a.png")
    assert mc_screen_copy.copy_of(path)
    mc_screen_copy.start()
    mc_screen_copy.ahead(path)
    assert not mc_screen_copy._ahead and [one.name for one in path.parent.iterdir()] == ["a.png"]


def test_a_macros_picture_and_an_attached_one_ask_for_theirs(ours, monkeypatch, host):
    import mc_llm_attachments
    import mc_plus
    import mc_plus_jobs

    asked = []
    monkeypatch.setattr(mc_screen_copy, "ahead", lambda path: asked.append(path.name))
    monkeypatch.setattr(mc_plus, "number_pictures", lambda key, records: {one: 1 for one in records})
    drawn = Image.new("RGB", (24, 18), (200, 30, 30))
    job = {"id": "j" + "1" * 16, "character": "Ada", "thread_id": "t1"}
    kept = mc_plus_jobs._keep_outputs(job, [drawn])
    assert asked == [kept[0]["file"]]
    record = mc_llm_attachments.store(drawn, "Ada")
    mc_llm_attachments.keep_original(record, drawn)
    assert asked[-1] == mc_llm_attachments.original(record).name and len(asked) >= 2


class TestOpenCV:
    """Forge has OpenCV, which leaves the rest of Python running (skips without it)."""

    @pytest.fixture(autouse=True)
    def there(self):
        pytest.importorskip("cv2")

    @pytest.fixture()
    def quickly(self, monkeypatch):
        used = []
        real = mc_screen_copy._made_quickly
        monkeypatch.setattr(mc_screen_copy, "_made_quickly", lambda *a: (used.append(1), real(*a))[1])
        return used

    def test_it_makes_the_same_picture(self, tmp_path, quickly):
        path = picture(tmp_path / "a.png")
        copy = opened(mc_screen_copy.copy_of(path))
        assert quickly and copy.format == "WEBP" and copy.size == (900, 1200)
        away = np.abs(np.asarray(copy.convert("RGB")).astype(int) - np.asarray(Image.open(path)).astype(int))
        assert away.mean() < 4
        assert opened(mc_screen_copy.copy_of(path, small=True)).size == (576, 768)

    def test_colours_are_not_swapped(self, tmp_path, quickly):
        path = picture(tmp_path / "a.png")
        with Image.open(path) as image:
            red, _green, _blue = image.split()
            Image.merge("RGB", (red, red.point(lambda _v: 20), red.point(lambda _v: 20))).save(path)
        shown = np.asarray(opened(mc_screen_copy.copy_of(path)).convert("RGB")).reshape(-1, 3).mean(0)
        assert quickly and shown[0] > 80 and shown[2] < 40

    def test_pillow_reads_none_of_the_picture(self, tmp_path, quickly, monkeypatch):
        from PIL import PngImagePlugin

        path = picture(tmp_path / "a.png")
        monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", never)
        assert mc_screen_copy.copy_of(path) and quickly

    @pytest.mark.parametrize("saved", [{"mode": "RGBA", "clear": 0}, {"icc_profile": b"x" * 200}])
    def test_what_it_would_lose_is_pillows(self, tmp_path, quickly, saved):
        assert mc_screen_copy.copy_of(picture(tmp_path / "a.png", **saved))
        assert not quickly


def test_what_is_kept_has_a_bound(tmp_path, monkeypatch):
    one = len(mc_screen_copy.copy_of(picture(tmp_path / "0.png")))
    monkeypatch.setattr(mc_screen_copy, "KEPT_BYTES", int(one * 2.5))
    for n in range(1, 5):
        mc_screen_copy.copy_of(picture(tmp_path / f"{n}.png"))
    assert len(mc_screen_copy._kept) == 2


class TestTheRoutes:
    """On a real FastAPI app: a tile's, a card's and a message's picture (skips without FastAPI)."""

    @pytest.fixture()
    def served(self, monkeypatch, tmp_path):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import mc_llm_attachments
        import mc_llm_conversation_api as conversation
        import mc_plus_api as api

        path = picture(tmp_path / "a.png")
        monkeypatch.setattr(api, "output", lambda job, index, small=False: (path, "image/png"))
        monkeypatch.setattr(mc_llm_attachments, "serving_path", lambda ticket: path)
        import mc_plus_jobs
        monkeypatch.setattr(mc_plus_jobs, "start", lambda *a, **k: None)
        app = fastapi.FastAPI()
        conversation.install(None, app)
        api.install(None, app)
        return testclient.TestClient(app), {conversation.HEADER: conversation.session_token()}, path

    @pytest.mark.parametrize("address", ["/model-chain/conversation/v2/plus/output/j1/1",
                                         "/model-chain/conversation/v2/attachment/ticket"])
    def test_view_answers_the_copy_and_nothing_else_does(self, served, address):
        client, headers, path = served
        copy = client.get(address + "?view=1", headers=headers)
        assert copy.status_code == 200 and copy.headers["content-type"] == "image/webp"
        assert opened(copy.content).size == (900, 1200)
        assert int(copy.headers[mc_screen_copy.MADE_HEADER]) > 0
        again = client.get(address + "?view=1", headers=headers)
        assert again.headers[mc_screen_copy.MADE_HEADER] == "0" and again.content == copy.content
        assert client.get(address, headers=headers).content == path.read_bytes()
        assert client.get(address + "?view=1").status_code in (401, 403)

    def test_a_messages_picture_has_a_small_one(self, served):
        client, headers, _path = served
        small = client.get("/model-chain/conversation/v2/attachment/ticket?small=1", headers=headers)
        assert small.headers["content-type"] == "image/webp" and opened(small.content).size == (576, 768)

    @pytest.mark.parametrize("asked", ["", "?view=1"])
    @pytest.mark.parametrize("address", ["/model-chain/conversation/v2/plus/output/j1/1",
                                         "/model-chain/conversation/v2/attachment/ticket"])
    def test_none_is_compressed_again_and_each_says_its_length(self, served, address, asked):
        """Forge compresses every answer, on its one loop: a picture is let through."""
        from starlette.middleware.gzip import GZipMiddleware

        client, headers, _path = served
        client.app.add_middleware(GZipMiddleware, minimum_size=1000)
        client.app.middleware_stack = None
        found = client.get(address + asked, headers=headers)
        assert found.headers["content-encoding"] == "identity"
        assert int(found.headers["content-length"]) == len(found.content) > 1000
