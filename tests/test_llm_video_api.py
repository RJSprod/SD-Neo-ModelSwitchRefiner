"""Videos over HTTP: five routes behind the conversation's gate, each a request
and its answer, and what each leaves behind.

The handlers' work is plain functions (``capability``, ``adopt_wangp``, ``cut``),
checked here against real videos; the routes themselves are checked through a
real FastAPI app where there is one, as the instruction route's are.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_video as video
import mc_llm_video_api as api

pytest.importorskip("av")
from test_llm_video import make_video  # noqa: E402  (after the skip: it imports PyAV)


class Configuration:
    def __init__(self, mmproj):
        self.mmproj = mmproj


@pytest.fixture(autouse=True)
def places(tmp_path, monkeypatch):
    import mc_llm_paths

    monkeypatch.setattr(video, "staging_root", lambda: tmp_path / "staging")
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "data")
    video.reset()
    staging.reset()
    yield tmp_path / "staging"
    video.reset()
    staging.reset()


@pytest.fixture
def reads_video(monkeypatch):
    """A model that reads video, with ffmpeg where llama-server looks."""
    import mc_llm_ffmpeg
    import mc_llm_runtime

    class Ready:
        ready = True

    monkeypatch.setattr(mc_llm_runtime, "config", lambda: Configuration("/models/mmproj.gguf"))
    monkeypatch.setattr(video, "_projector_metadata",
                        lambda path: {"clip.vision.projector_type": "qwen3vl_merger",
                                      "clip.vision.patch_size": 16,
                                      "clip.vision.spatial_merge_size": 2} if path else {})
    monkeypatch.setattr(mc_llm_ffmpeg, "find", lambda: Ready())


@pytest.fixture
def wangp(monkeypatch, tmp_path):
    """Mini Paint's studio module, standing in: it answers one address."""
    import mc_wangp

    outputs = tmp_path / "wangp_outputs"
    outputs.mkdir()
    asked = []

    class Studio:
        def video_file(self, src):
            asked.append(src)
            return outputs / "made.mp4" if src.endswith("file=outputs/made.mp4") else None

    mc_wangp.use_studio(Studio())
    yield {"outputs": outputs, "asked": asked}
    mc_wangp.use_studio(None)


class TestTheHandlers:
    def test_a_mini_paint_whose_studio_cannot_answer_names_no_file(self, tmp_path):
        """An older Mini Paint, or one whose answer is not a function: no file,
        never the address itself."""
        import types

        import mc_wangp

        made = make_video(tmp_path / "anywhere.mp4", seconds=1.0)
        for studio in (types.SimpleNamespace(), types.SimpleNamespace(video_file="not a function")):
            mc_wangp.use_studio(studio)
            try:
                assert mc_wangp.studio_video_file(str(made)) is None
                status, payload = api.adopt_wangp({"src": str(made)})
                assert status == 404 and payload["error"]["code"] == "not_found"
            finally:
                mc_wangp.use_studio(None)

    def test_the_capability_is_the_modules_answer(self, reads_video):
        status, payload = api.capability()
        assert status == 200 and payload["ok"] is True and payload["readable"] is True
        assert payload["default_seconds"] == video.DEFAULT_SECONDS

    def test_wangps_video_is_the_file_mini_paint_names_and_never_a_path_the_page_names(
            self, wangp, tmp_path):
        made = make_video(wangp["outputs"] / "made.mp4", seconds=1.0)
        status, payload = api.adopt_wangp({"src": "/gradio_api/file=outputs/made.mp4"})
        assert status == 200 and payload["ok"] is True and payload["seconds"] > 0
        assert video.source(payload["source"]).path == made
        assert video.source(payload["source"]).folder is None
        assert wangp["asked"] == ["/gradio_api/file=outputs/made.mp4"]
        status, payload = api.adopt_wangp({"src": str(made)})
        assert (status, payload["error"]["code"]) == (404, "not_found")

    def test_wangps_address_missing_or_not_a_video_is_said(self, wangp):
        status, payload = api.adopt_wangp({})
        assert status == 400 and payload["error"]["message"] == "Which video?"
        (wangp["outputs"] / "made.mp4").write_bytes(b"not a video at all" * 100)
        status, payload = api.adopt_wangp({"src": "x/file=outputs/made.mp4"})
        assert status == 422 and "not a video" in payload["error"]["message"]

    def test_without_mini_paints_studio_module_wangps_video_is_not_found(self, monkeypatch):
        import mc_wangp
        import sys

        mc_wangp.use_studio(None)
        monkeypatch.delitem(sys.modules, mc_wangp.PACKAGE, raising=False)
        assert api.wangp_file("x/file=outputs/made.mp4") is None

    def test_a_cut_is_staged_as_a_messages_attachment_and_its_source_let_go(
            self, reads_video, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", width=640, height=360,
                                             seconds=4.0), api.SCOPE)
        status, payload = api.cut(source.token, {"start": 1, "end": 3, "name": "clip.mp4"})
        assert status == 200 and payload["ok"] is True
        assert (payload["kind"], payload["state"], payload["name"]) == ("VIDEO", "ready", "clip.mp4")
        assert payload["video"]["frames"] == 4 and payload["video"]["tokens"] == 454
        assert payload["video"]["preview"].startswith("data:image/jpeg;base64,")
        assert video.source(source.token) is None, "the source is let go once its clip is cut"
        held = staging.resolve(payload["token"])
        assert held is not None and held.ready and held.video.clip.is_file()

    def test_a_cut_keeps_the_settings_wangp_wrote_into_the_whole_video(
            self, reads_video, tmp_path, monkeypatch):
        # @object.info.attach: read from the whole video before it is let go of.
        import mc_plus_attached

        settings = ("wangp", '{"type": "WanGP v9.2 by DeepBeepMeep", "prompt": "a fox"}')
        read = []
        monkeypatch.setattr(mc_plus_attached, "settings_of_video",
                            lambda path: read.append(Path(path)) or settings)
        made = make_video(tmp_path / "in.mp4", seconds=2.0)
        source = video.adopt_file(made, api.SCOPE)
        status, payload = api.cut(source.token, {"start": 0, "end": 1, "name": "clip.mp4"})
        assert status == 200 and payload["info"] == "wangp"
        held = staging.resolve(payload["token"])
        assert (held.info, held.info_text) == settings
        assert read == [Path(source.path)]

    def test_a_cut_from_a_source_that_has_gone_is_said(self, reads_video):
        status, payload = api.cut("no-such-source", {"start": 0, "end": 5})
        assert (status, payload["error"]["code"]) == (404, "expired")

    def test_a_cut_for_a_model_that_cannot_read_video_keeps_its_source(self, monkeypatch, tmp_path):
        import mc_llm_runtime

        monkeypatch.setattr(mc_llm_runtime, "config", lambda: Configuration(None))
        source = video.adopt_file(make_video(tmp_path / "in.mp4", seconds=1.0), api.SCOPE)
        status, payload = api.cut(source.token, {"start": 0, "end": 1})
        assert (status, payload["error"]["code"]) == (409, "video_unavailable")
        assert "no vision projector" in payload["error"]["message"]
        assert video.source(source.token) is source

    def test_a_cut_that_cannot_be_decoded_is_said_and_stages_nothing(self, reads_video, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", seconds=1.0), api.SCOPE)
        Path(source.path).write_bytes(b"gone bad")
        status, payload = api.cut(source.token, {"start": 0, "end": 1})
        assert status == 422 and payload["error"]["retryable"] is False
        assert staging.pending() == []

    def test_an_uploads_name_is_a_label_never_a_path(self):
        assert api._label("C%3A%5Cclips%5Cmy%20holiday.mp4") == "my holiday.mp4"
        assert api._label("%2Fhome%2Fsomeone%2Fa.webm") == "a.webm"
        assert api._label("a\x00b\x1bc.mp4") == "abc.mp4"
        assert len(api._label("x" * 500)) == 120 and api._label(None) == ""


class TestTheRoutesAreRegistered:
    def test_where_the_other_routes_are(self):
        script = (Path(__file__).resolve().parents[1] / "scripts" / "model_chain.py").read_text(
            encoding="utf-8")
        assert "script_callbacks.on_app_started(mc_llm_video_api.install)" in script

    def test_with_no_app_or_no_fastapi_nothing_is_registered(self, monkeypatch):
        assert api.install(None, None) is False
        monkeypatch.setattr(api, "Request", None)

        class App:
            routes: list = []

            def add_api_route(self, *args, **kwargs):
                raise AssertionError("registered without FastAPI")

        assert api.install(None, App()) is False


class TestTheRoutesOnFastAPI:
    """The gate and every answer through a real FastAPI app, where there is one."""

    @pytest.fixture
    def http(self):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import mc_llm_conversation_api as conversation

        app = fastapi.FastAPI()
        assert api.install(None, app) is True
        assert api.install(None, app) is True, "a second install is the first"
        paths = [getattr(route, "path", "") for route in app.routes]
        assert all(paths.count(path) == 1 for path in api.ROUTES)
        return testclient.TestClient(app), {conversation.HEADER: conversation.session_token()}

    def test_without_the_pages_key_every_route_is_refused(self, http):
        client, _key = http
        assert client.get(api.CAPABILITY_ROUTE).status_code == 401
        assert client.post(api.UPLOAD_ROUTE, content=b"x").status_code == 401
        assert client.post(api.WANGP_ROUTE, json={"src": "x"}).status_code == 401
        assert client.post(f"{api.PREFIX}/abc/cut", json={}).status_code == 401
        assert client.delete(f"{api.PREFIX}/abc").status_code == 401

    def test_a_video_sent_up_is_a_source_cut_into_a_staged_clip(self, http, reads_video, tmp_path):
        client, key = http
        raw = make_video(tmp_path / "in.mp4", width=640, height=360, seconds=3.0).read_bytes()
        answered = client.post(api.UPLOAD_ROUTE, content=raw,
                               headers={**key, "content-type": "application/octet-stream",
                                        api.NAME_HEADER: "C%3A%5Cclips%5Cbeach.mp4"})
        assert answered.status_code == 200 and answered.headers["cache-control"] == "no-store"
        found = answered.json()
        assert found["name"] == "beach.mp4" and (found["width"], found["height"]) == (640, 360)
        assert video.source(found["source"]).path.read_bytes() == raw
        cut = client.post(f"{api.PREFIX}/{found['source']}/cut", headers=key,
                          json={"start": 0.5, "end": 2.5, "name": found["name"]})
        assert cut.status_code == 200 and cut.json()["video"]["frames"] == 4
        assert video.source(found["source"]) is None

    def test_a_declared_size_past_the_limit_is_refused_before_it_is_read(self, http, monkeypatch,
                                                                         places):
        client, key = http
        monkeypatch.setattr(video, "MAX_SOURCE_BYTES", 10)
        answered = client.post(api.UPLOAD_ROUTE, content=b"0123456789ABCDEF", headers=key)
        assert answered.status_code == 413
        assert not places.exists() or not any(places.iterdir())

    def test_a_file_that_is_no_video_is_refused_and_leaves_nothing(self, http, places):
        client, key = http
        answered = client.post(api.UPLOAD_ROUTE, content=b"not a video at all" * 100, headers=key)
        assert answered.status_code == 422 and "not a video" in answered.json()["error"]["message"]
        assert not any(places.iterdir())

    def test_a_source_given_up_is_removed(self, http, tmp_path):
        client, key = http
        source = video.receive([make_video(tmp_path / "in.mp4", seconds=1.0).read_bytes()],
                               api.SCOPE)
        assert client.delete(f"{api.PREFIX}/{source.token}", headers=key).json() == {"ok": True}
        assert not source.folder.exists()
        assert client.delete(f"{api.PREFIX}/{source.token}", headers=key).json() == {"ok": False}

    def test_wangps_video_by_its_address(self, http, wangp):
        client, key = http
        make_video(wangp["outputs"] / "made.mp4", seconds=1.0)
        answered = client.post(api.WANGP_ROUTE, headers=key,
                               json={"src": "https://host/gradio_api/file=outputs/made.mp4"})
        assert answered.status_code == 200 and answered.json()["ok"] is True
        refused = client.post(api.WANGP_ROUTE, headers=key, json={"src": "file=/etc/passwd"})
        assert refused.status_code == 404
