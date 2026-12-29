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
