"""Enhanced deep vision's worker and runtime (docs/30-spatial.md §10).

The runtime is driven against a fake worker that speaks the real framing, so
starting, the handshake, a job's answer on the grid, an error, a hang and a stop
are the code's own. The worker's arithmetic -- the detector's letterbox, RTMPose's
crop and SimCC, the flip test, the depth model's input size -- is checked here in
NumPy against what OpenCV and the models' processors do. A live test, marked
``spatial_live``, runs the real models when they are installed.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import ssl
import sys
import textwrap
import urllib.error
import zipfile
from pathlib import Path

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mc_llm_paths  # noqa: E402
import mc_spatial_runtime as runtime  # noqa: E402
from spatial_worker import worker  # noqa: E402

FAKE = textwrap.dedent('''
    import json, os, sys, time
    sys.path.insert(0, {root!r})
    from spatial_worker import worker as w
    plan = json.loads({plan!r})
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        frame = w.read_frame(stdin)
        if frame is None:
            sys.exit(0)
        header, payload = frame
        op = header.get("op")
        reply = {{"id": header.get("id"), "ok": True, "op": op}}
        if op == "start":
            reply.update(protocol_version=plan.get("protocol", w.PROTOCOL_VERSION),
                         backend=plan.get("backend", "openvino"),
                         parent_death=w.containment(header.get("parent_pid") or 0),
                         cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                         openvino="2026.5.1", numpy="2.4.6", devices=["CPU"],
                         models=sorted(header.get("models") or {{}}))
            w.write_frame(stdout, reply)
        elif op == "pose":
            if plan.get("hang"):
                time.sleep(30)
            if plan.get("fail"):
                w.write_frame(stdout, {{"id": header.get("id"), "ok": False,
                    "error": "RuntimeError: the pose model is not installed at C:/Users/x/m.onnx"}})
                continue
            width, height = header["width"], header["height"]
            assert len(payload) == width * height * 3
            points = [[width / 2, height / 4, 0.9]] * 16 + [[-1, -1, 0.0]]
            w.write_frame(stdout, dict(reply, device=header["device"], note="",
                peak_bytes=300 << 20, elapsed_ms=12,
                people=[{{"box": [0, 0, width / 2, height], "score": 0.9, "points": points}}]))
        elif op == "depth":
            width, height = header["width"], header["height"]
            rows, cols = height // 2, width // 2
            import numpy
            array = numpy.linspace(0, 1, rows * cols, dtype="float32").reshape(rows, cols)
            w.write_frame(stdout, dict(reply, device="CPU", note="", peak_bytes=0,
                                       elapsed_ms=40, shape=[rows, cols], dtype="float32"),
                          array.astype("<f4").tobytes())
        elif op == "stop":
            w.write_frame(stdout, dict(reply, op="stopping"))
            sys.exit(0)
''')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The runtime against a fake worker. ``fake(plan)`` writes it and points the
    runtime at it."""
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(runtime, "ready", lambda: True)
    monkeypatch.setattr(runtime, "model_paths", lambda: {"pose": tmp_path / "pose.onnx"})
    monkeypatch.setattr(runtime, "_admit", lambda: None)

    def make(plan=None):
        script = tmp_path / "fake_worker.py"
        script.write_text(FAKE.format(root=str(ROOT), plan=json.dumps(plan or {})),
                          encoding="utf-8")
        monkeypatch.setattr(runtime, "worker_command",
                            lambda: [sys.executable, str(script)])
        return script

    yield make
    runtime.stop("the test ended")


def picture(width=200, height=100):
    from PIL import Image

    return Image.new("RGB", (width, height), (120, 80, 40))


def test_a_pose_comes_back_on_the_grid_with_unseen_points_zeroed(fake):
    fake()
    found = runtime.pose(picture(200, 100))
    person = found["people"][0]
    assert person["box"] == [0.0, 0.0, 500.0, 1000.0]
    assert person["points"][0] == [500.0, 250.0, 0.9]
    assert person["points"][16] == [0.0, 0.0, 0.0]
    assert found["width"] == 200 and found["device"] in ("GPU", "CPU")
    assert runtime.running()


def test_a_depth_map_comes_back_as_float32_at_the_workers_size(fake):
    fake()
    array, info = runtime.depth(picture(200, 100))
    assert array.dtype == numpy.float32 and array.shape == (50, 100)
    assert info["device"] == "CPU" and 0.0 <= array.min() <= array.max() <= 1.0


def test_the_worker_sees_no_cuda_device_and_is_tied_to_this_process(fake):
    fake()
    shook = runtime.ensure_started()
    assert shook["cuda_visible"] == ""
    if sys.platform.startswith("linux"):
        assert shook["parent_death"] == "pdeathsig"


def test_a_large_picture_is_sent_at_the_workers_largest_side(fake):
    fake()
    found = runtime.pose(picture(4000, 1000))
    assert found["width"] == worker.MAX_SIDE and found["height"] == 512


@pytest.mark.parametrize("plan, said", [({"protocol": 99}, "protocol 99"),
                                        ({"backend": "onnxruntime"}, "not the OpenVINO")])
def test_a_handshake_that_is_not_this_workers_is_refused(fake, plan, said):
    fake(plan)
    with pytest.raises(runtime.SpatialRuntimeError, match=said):
        runtime.ensure_started()
    assert not runtime.running()


def test_a_workers_error_is_a_sentence_without_its_path(fake):
    fake({"fail": True})
    with pytest.raises(runtime.SpatialRuntimeError) as raised:
        runtime.pose(picture())
    assert "not installed" in str(raised.value) and "Users" not in str(raised.value)
    assert runtime.running(), "an answered error leaves the worker running"


def test_a_worker_that_stops_answering_is_ended(fake, monkeypatch):
    fake({"hang": True})
    monkeypatch.setattr(runtime, "JOB_TIMEOUT", 1.0)
    with pytest.raises(runtime.SpatialRuntimeError, match="stopped answering"):
        runtime.pose(picture())
    assert not runtime.running()


def test_stop_ends_the_worker(fake):
    fake()
    runtime.ensure_started()
    runtime.stop("the switch went off")
    assert not runtime.running()


def test_nothing_starts_when_it_is_not_installed(tmp_path, monkeypatch):
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    with pytest.raises(runtime.SpatialRuntimeError, match="not installed"):
        runtime.ensure_started()
    assert runtime.status()["ready"] is False


@pytest.mark.parametrize("place, device", [("sycl:0", "CPU"), ("card:0", "GPU"),
                                           ("cpu", "GPU")])
def test_the_arc_is_wanted_unless_the_language_model_is_on_it(monkeypatch, place, device):
    import mc_llm_setup_panel

    monkeypatch.setattr(mc_llm_setup_panel, "current_place", lambda: place)
    assert runtime.wanted_device() == device


def test_where_the_language_model_runs_unread_means_the_cpu(monkeypatch):
    import mc_llm_setup_panel

    def broken():
        raise RuntimeError("no configuration")

    monkeypatch.setattr(mc_llm_setup_panel, "current_place", broken)
    assert runtime.wanted_device() == "CPU"


# ------------------------------------------------------------------ install --


def test_the_manifest_pins_every_wheel_for_every_platform():
    found = runtime.manifest()
    platforms = found["runtime"]["platforms"]
    assert {entry["python"] for entry in platforms} >= {"3.11", "3.12", "3.13"}
    for entry in platforms:
        names = [item["filename"] for item in entry["artifacts"]]
        assert any(name.startswith("openvino-") for name in names)
        assert any(name.startswith("numpy-") for name in names)
        for item in entry["artifacts"]:
            assert item["url"].startswith("https://files.pythonhosted.org/")
            assert len(item["sha256"]) == 64 and int(item["bytes"]) > 0
            assert entry["python"].replace(".", "") in item["filename"]
    models = found["models"]
    assert {"detector", "pose", "depth"} <= set(models)
    assert "rtmpose-m" in runtime.sources(models["pose"])[0]
    assert "small" in runtime.sources(models["depth"])[0]
    assert all(model["local_name"].endswith(".onnx") for model in models.values())


def test_the_manifest_pins_every_model_it_needs():
    models = runtime.manifest()["models"]
    for name, model in models.items():
        if not model.get("required"):
            continue
        assert len(model["sha256"]) == 64, name
        int(model["sha256"], 16)
        assert int(model["bytes"]) > 0 and int(model["about_bytes"]) == int(model["bytes"])
    depth = models["depth"]
    assert "/resolve/main/" not in runtime.sources(depth)[0]
    assert f"/resolve/{depth['revision']}/" in runtime.sources(depth)[0]
    assert len(depth["revision"]) == 40


def test_openmmlabs_models_come_from_hugging_face_first_then_openmmlab():
    """Set up on Windows could not reach download.openmmlab.com (2026-12-18). The
    same zips, byte for byte, are in RTMLib's author's repository on Hugging Face."""
    models = runtime.manifest()["models"]
    for name in ("detector", "pose"):
        model = models[name]
        first, second = runtime.sources(model)
        revision = model["mirror_revision"]
        assert len(revision) == 40
        assert first.startswith(f"https://huggingface.co/Tau-J/RTMPose/resolve/{revision}/")
        assert second.startswith("https://download.openmmlab.com/")
        assert first.rsplit("/", 1)[1] == second.rsplit("/", 1)[1]


@pytest.mark.parametrize("error, words, reached", [
    (urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")),
     "the address could not be found", False),
    (urllib.error.URLError(TimeoutError()), "it timed out", False),
    (TimeoutError(), "it timed out", False),
    (urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer")),
     "its certificate could not be checked", False),
    (urllib.error.URLError(ConnectionRefusedError()), "the connection was refused", False),
    (ConnectionResetError(), "the connection was cut off", True),
    (urllib.error.HTTPError("https://example.invalid/x", 404, "Not Found", {}, None),
     "HTTP 404", True),
])
def test_a_failed_download_says_why_in_words(error, words, reached):
    assert runtime._reason(error) == words
    assert runtime._reached(error) is reached


def test_a_source_that_fails_or_sends_another_file_gives_way_to_the_next(tmp_path,
                                                                          monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "data")
    right, wrong = tmp_path / "right.bin", tmp_path / "wrong.bin"
    right.write_bytes(b"\x08right")
    wrong.write_bytes(b"\x08wrong")
    digest = hashlib.sha256(right.read_bytes()).hexdigest()
    kept = runtime.fetch([wrong.as_uri(), right.as_uri()], "model.onnx", digest, 6)
    assert kept == runtime.downloads_root() / "model.onnx"
    assert kept.read_bytes() == b"\x08right"
    with pytest.raises(runtime.SpatialRuntimeError) as failed:
        runtime.fetch([wrong.as_uri()], "other.onnx", digest, 6, label="The model")
    assert str(failed.value).startswith("The model could not be downloaded (?: it sent a "
                                        "different file). Nothing was installed.")
    assert "firewall" not in str(failed.value)


def test_set_up_pressed_again_fetches_only_what_it_lacked(tmp_path, monkeypatch):
    """The user's Set up failed three times on the person detector, fetching the
    95 MB of wheels again each time."""
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "data")
    wheel, model = b"wheel", b"\x08model"

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    system, machine, python = runtime.current_platform()
    entry = {"id": "test", "system": system, "machines": [machine], "python": python,
             "artifacts": [{"filename": "openvino-test.whl", "bytes": len(wheel),
                            "url": "https://files.example/openvino-test.whl",
                            "sha256": sha(wheel)}]}
    models = {"detector": {"label": "The detector", "member": "", "required": True,
                           "urls": ["https://mirror.example/d.onnx",
                                    "https://origin.example/d.onnx"],
                           "local_name": "detector.onnx", "bytes": len(model),
                           "sha256": sha(model), "about_bytes": len(model)}}
    monkeypatch.setattr(runtime, "manifest",
                        lambda: {"runtime": {"platforms": [entry]}, "models": models})
    asked, offline = [], {"mirror.example", "origin.example"}

    def download(url, destination, sha256, size, report=None):
        asked.append(runtime.host_of(url))
        if runtime.host_of(url) in offline:
            raise runtime.DownloadError("unused", "the address could not be found",
                                        reachable=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(wheel if url.endswith(".whl") else model)
        return sha256

    monkeypatch.setattr(runtime, "download", download)
    monkeypatch.setattr(runtime, "_build_environment",
                        lambda staging, entry, wheels=None: (staging / "env").mkdir())
    monkeypatch.setattr(runtime, "_selftest",
                        lambda interpreter: {"openvino": "t", "numpy": "t", "devices": []})
    monkeypatch.setattr(runtime, "stop", lambda *args, **kwargs: None)
    with pytest.raises(runtime.SpatialRuntimeError) as failed:
        runtime.install()
    assert str(failed.value) == (
        "The detector could not be downloaded (mirror.example: the address could not be "
        "found; origin.example: the address could not be found). Nothing was installed. "
        "This machine could not reach any of them: a firewall, a proxy or a DNS filter may "
        "be blocking them.")
    assert asked == ["files.example", "mirror.example", "origin.example"]
    assert (runtime.downloads_root() / "openvino-test.whl").read_bytes() == wheel

    asked.clear()
    offline.discard("origin.example")
    runtime.install()
    assert asked == ["mirror.example", "origin.example"]
    assert (runtime.models_root() / "detector.onnx").read_bytes() == model
    assert not runtime.downloads_root().exists()


def test_a_model_is_checked_against_the_manifests_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "data")
    pinned = {"label": "Pinned", "url": "https://example.invalid/pinned.onnx",
              "member": "", "local_name": "pinned.onnx", "bytes": 3,
              "sha256": "a" * 64, "about_bytes": 3, "required": True}
    unpinned = dict(pinned, label="Unpinned", url="https://example.invalid/other.onnx",
                    local_name="other.onnx", sha256="", bytes=0)
    monkeypatch.setattr(runtime, "manifest",
                        lambda: {"models": {"one": pinned, "two": unpinned}})
    asked = []

    def download(url, destination, sha256, size, report=None):
        asked.append((url, sha256, size))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"\x08ok")
        return sha256 or "b" * 64

    monkeypatch.setattr(runtime, "download", download)
    digests = runtime._fetch_models(tmp_path / "staging")
    assert asked == [(pinned["url"], "a" * 64, 3), (unpinned["url"], "", 0)]
    assert digests[pinned["url"]]["sha256"] == "a" * 64
    assert (tmp_path / "staging" / "models" / "pinned.onnx").exists()


def test_a_changed_wheel_reads_as_an_install_from_an_earlier_build():
    entry = runtime.manifest()["runtime"]["platforms"][0]
    changed = dict(entry, artifacts=[dict(entry["artifacts"][0], sha256="0" * 64)]
                   + entry["artifacts"][1:])
    assert runtime.closure_id(entry) != runtime.closure_id(changed)


def test_a_download_is_kept_only_when_it_is_what_was_expected(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"spatial" * 100)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    url = source.as_uri()
    target = tmp_path / "out" / "kept.bin"
    assert runtime.download(url, target, digest, 700) == digest and target.exists()
    wrong = tmp_path / "out" / "wrong.bin"
    with pytest.raises(runtime.SpatialRuntimeError, match="not the file"):
        runtime.download(url, wrong, "0" * 64, 700)
    assert not wrong.exists() and not wrong.with_name("wrong.bin.part").exists()
    with pytest.raises(runtime.SpatialRuntimeError, match="not the file"):
        runtime.download(url, wrong, "", 701)
    recorded = runtime.download(url, tmp_path / "out" / "recorded.bin", "", 0)
    assert recorded == digest


def test_a_model_is_taken_from_its_archive_under_our_own_name(tmp_path):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("rtmpose-m_x/end2end.onnx", b"\x08onnx")
        bundle.writestr("rtmpose-m_x/pipeline.json", "{}")
    runtime._extract(archive, "end2end.onnx", tmp_path / "pose-m.onnx")
    assert (tmp_path / "pose-m.onnx").read_bytes() == b"\x08onnx"
    with zipfile.ZipFile(archive, "a") as bundle:
        bundle.writestr("other/end2end.onnx", b"\x08two")
    with pytest.raises(runtime.SpatialRuntimeError, match="2 files"):
        runtime._extract(archive, "end2end.onnx", tmp_path / "again.onnx")


def test_an_unsupported_python_is_said(monkeypatch):
    monkeypatch.setattr(runtime, "current_platform", lambda: ("linux", "x86_64", "3.9"))
    found = runtime.status()
    assert found["supported"] is False and "3.11 to 3.14" in found["message"]


def test_a_workers_error_loses_everything_from_a_path_on():
    said = runtime._without_paths("RuntimeError: could not read C:\\Users\\me\\x.onnx")
    assert said == "RuntimeError: could not read"
    assert runtime._without_paths("ValueError: unknown device 'NPU'") == \
        "ValueError: unknown device 'NPU'"


# ------------------------------------------------------- the worker's sums --


def test_the_framing_round_trips():
    stream = io.BytesIO()
    worker.write_frame(stream, {"op": "pose", "width": 2}, b"abc")
    stream.seek(0)
    assert worker.read_frame(stream) == ({"op": "pose", "width": 2}, b"abc")
    assert worker.read_frame(stream) is None


def test_resize_matches_opencvs_linear_resize():
    import cv2

    rng = numpy.random.default_rng(3)
    image = rng.integers(0, 255, (37, 53, 3), dtype=numpy.uint8)
    for width, height in ((20, 14), (53, 37), (90, 70)):
        ours = worker.resize(image, width, height)
        theirs = cv2.resize(image.astype(numpy.float32), (width, height),
                            interpolation=cv2.INTER_LINEAR)
        assert numpy.abs(ours - theirs).max() < 0.02


def test_the_letterbox_is_yoloxs():
    image = numpy.full((300, 400, 3), (10, 20, 30), dtype=numpy.uint8)
    tensor, ratio = worker.letterbox(image)
    assert tensor.shape == (1, 3, 640, 640) and ratio == pytest.approx(1.6)
    assert tensor[0, :, 0, 0].tolist() == [30, 20, 10], "BGR"
    assert tensor[0, 0, 600, 10] == 114 and tensor[0, 0, 470, 630] == 30


def test_detections_are_scaled_back_thresholded_and_people_only():
    dets = numpy.array([[[16, 16, 160, 320, 0.9], [0, 0, 64, 64, 0.2],
                         [32, 32, 96, 96, 0.8]]], dtype=numpy.float32)
    labels = numpy.array([[0, 0, 3]])
    found = worker.detections([dets, labels], 1.6, 400, 300)
    assert found == [[10.0, 10.0, 100.0, 200.0, pytest.approx(0.9)]]


def test_the_crop_is_rtmposes_affine():
    import cv2

    rng = numpy.random.default_rng(5)
    image = rng.integers(0, 255, (300, 200, 3), dtype=numpy.uint8)
    center, scale = worker.crop_frame([40, 30, 140, 270])
    assert scale[0] / scale[1] == pytest.approx(192 / 256)
    assert scale[1] == pytest.approx(240 * 1.25)
    step = scale[0] / 192
    matrix = numpy.array([[1 / step, 0, 96 - center[0] / step],
                          [0, 1 / step, 128 - center[1] / step]])
    theirs = cv2.warpAffine(image.astype(numpy.float32), matrix, (192, 256),
                            flags=cv2.INTER_LINEAR, borderValue=0)
    ours = worker.crop(image, center, scale)[0].transpose(1, 2, 0)
    ours = ours * numpy.array(worker.POSE_STD) + numpy.array(worker.POSE_MEAN)
    inside = theirs.sum(axis=2) > 0
    assert numpy.abs(ours - theirs)[inside].max() < 0.05


def test_simcc_decodes_into_the_picture_and_the_flip_mirrors_back():
    center, scale = (100.0, 150.0), (150.0, 200.0)
    x = numpy.zeros((1, 17, 384), numpy.float32)
    y = numpy.zeros((1, 17, 512), numpy.float32)
    x[0, :, 192] = 0.9   # the crop's middle column
    y[0, :, 256] = 0.7
    x[0, 5, 100] = 1.0   # left shoulder at crop column 50
    points = worker.decode(x, y, center, scale)
    assert points[0][:2] == [pytest.approx(100.0), pytest.approx(150.0)]
    assert points[0][2] == pytest.approx(0.7), "the lesser of the two maxima"
    assert points[5][0] == pytest.approx(50 / 192 * 150 + 100 - 75)
    # A real model reads the flipped crop's column 141 (= 191 - 50) as the right
    # shoulder; back, it is the left shoulder at column 50 again.
    flipped_x = numpy.zeros_like(x)
    flipped_x[0, 6, 2 * 141] = 1.0
    back_x, _ = worker.flipped_back(flipped_x, y)
    assert int(back_x[0, 5].argmax()) == 100
    dead = worker.decode(numpy.zeros_like(x), y, center, scale)
    assert dead[0] == [-1.0, -1.0, 0.0]


@pytest.mark.parametrize("size, short, expected", [((1024, 768), 518, (686, 518)),
                                                   ((768, 1024), 518, (518, 686)),
                                                   ((1024, 1024), 518, (518, 518)),
                                                   ((1024, 1536), 518, (518, 784)),
                                                   ((300, 200), 518, (784, 518)),
                                                   ((1920, 1080), 518, (924, 518)),
                                                   ((2048, 800), 518, (1204, 518)),
                                                   ((1920, 1080), 770, (1372, 770))])
def test_the_depth_input_is_the_nearest_fixed_shape(size, short, expected):
    width, height = worker.depth_shape(*size, short)
    assert (width, height) == expected
    assert width % 14 == 0 and height % 14 == 0
    assert (width, height) in worker.depth_shapes(short)


def test_there_are_nine_depth_shapes_a_size_each_compiled_once():
    """2026-12-18: every new shape of picture was a model of its own to compile for the
    Arc, 30 to 50 seconds each on the user's machine."""
    shapes = worker.depth_shapes(518)
    assert len(set(shapes)) == 9
    seen = {worker.depth_shape(width, height)
            for width in range(256, 2049, 64) for height in range(256, 2049, 64)}
    assert seen <= set(shapes)
    assert worker.shape_label((784, 518)) == "3:2"


def test_a_picture_sits_in_its_shape_with_its_edges_carried_out_and_comes_back_cut():
    rgb = numpy.zeros((100, 300, 3), numpy.uint8)   # 3:1, nearest 21:9
    rgb[:, :150] = 255
    tensor, box = worker.depth_input(rgb, 518)
    assert tensor.shape == (1, 3, 518, 1204)
    left, top, fitted_w, fitted_h = box
    assert (fitted_w, left) == (1204, 0) and fitted_h < 518 and top > 0
    # The rows over and under the picture repeat its first and last row.
    assert numpy.allclose(tensor[0, :, 0, :], tensor[0, :, top, :])
    assert numpy.allclose(tensor[0, :, -1, :], tensor[0, :, top + fitted_h - 1, :])
    raw = numpy.zeros((518, 1204), numpy.float32)
    raw[top:top + fitted_h, left:left + fitted_w] = 1.0
    cut = worker.depth_cropped(raw[None], (1204, 518), box)
    assert cut.shape == (fitted_h, fitted_w) and float(cut.min()) == 1.0
    half = worker.depth_cropped(numpy.ones((259, 602), numpy.float32), (1204, 518), box)
    assert half.shape == (round((top + fitted_h) / 2) - round(top / 2), 602)


def test_depth_is_normalized_nearest_one_with_nan_kept():
    raw = numpy.array([[[2.0, 4.0], [numpy.nan, 6.0]]], dtype=numpy.float32)
    found = worker.normalized_depth(raw)
    assert found[0, 0] == 0.0 and found[1, 1] == 1.0 and numpy.isnan(found[1, 0])


def test_the_arcs_check_against_the_cpu():
    person = {"points": [[100.0, 100.0, 0.9]] * 17}
    near = {"points": [[100.5, 100.0, 0.9]] * 17}
    far = {"points": [[110.0, 100.0, 0.9]] * 17}
    assert worker.joints_agree([person], [near], 1000, 1000) is True
    assert worker.joints_agree([person], [far], 1000, 1000) is False
    assert worker.joints_agree([person], [], 1000, 1000) is False
    assert worker.joints_agree([], [], 1000, 1000) is None
    rng = numpy.random.default_rng(1)
    depth = rng.random((40, 40)).astype(numpy.float32)
    assert worker.depth_agrees(depth, depth + 0.001)
    assert not worker.depth_agrees(depth, rng.random((40, 40)).astype(numpy.float32))


class _Engine(worker.Engine):
    """The engine's placement without OpenVINO: two jobs whose answers are given, the
    Arc's models compiled already unless ``ready`` says otherwise."""

    def __init__(self, gpu="GPU", answers=None, broken=False, ready=True, checks=""):
        self._fresh()
        self.gpu = gpu
        self.gpu_name = "Intel(R) Arc(TM) Graphics" if gpu else ""
        self.openvino = "2026.5.1"
        self.paths = {"detector": "", "pose": "", "depth": ""}
        self.checks_path = checks
        self.answers = answers or {}
        self.broken = broken
        self.ready = ready
        self.ran = []
        self.later = []
        self._recall()

    def _ready(self, job, shape=None):
        return self.ready

    def _compile_later(self, job, shape=None):
        self.later.append((job, shape))

    def pose(self, rgb, device, settings):
        self.ran.append(device)
        if device == "GPU" and self.broken:
            raise RuntimeError("compile failed")
        return self.answers.get(device, [])


def test_a_job_on_the_arc_is_checked_once_then_kept_there():
    person = [{"points": [[100.0, 100.0, 0.9]] * 17}]
    engine = _Engine(answers={"GPU": person, "CPU": person})
    rgb = numpy.zeros((10, 10, 3), numpy.uint8)
    assert engine.run("pose", rgb, "GPU", {})[1] == "GPU"
    assert engine.ran == ["GPU", "CPU"] and engine.placed["pose"]["state"] == "passed"
    engine.run("pose", rgb, "GPU", {})
    assert engine.ran == ["GPU", "CPU", "GPU"]


def test_a_job_that_disagrees_or_breaks_on_the_arc_stays_on_the_cpu():
    rgb = numpy.zeros((10, 10, 3), numpy.uint8)
    wrong = _Engine(answers={"GPU": [{"points": [[300.0, 100.0, 0.9]] * 17}],
                             "CPU": [{"points": [[100.0, 100.0, 0.9]] * 17}]})
    answer, device, note = wrong.run("pose", rgb, "GPU", {})
    assert device == "CPU" and "did not match" in note
    assert "grid units from the CPU's" in note
    assert wrong.run("pose", rgb, "GPU", {})[1] == "CPU"
    broken = _Engine(broken=True)
    assert broken.run("pose", rgb, "GPU", {})[1] == "CPU"
    assert broken.placed["pose"]["state"] == "refused"


def test_nobody_in_the_picture_proves_nothing_and_the_check_waits():
    rgb = numpy.zeros((10, 10, 3), numpy.uint8)
    engine = _Engine(answers={"GPU": [], "CPU": []})
    assert engine.run("pose", rgb, "GPU", {})[1] == "GPU"
    assert engine.placed["pose"]["state"] == "unchecked"


def test_no_arc_or_the_cpu_wanted_means_the_cpu():
    rgb = numpy.zeros((10, 10, 3), numpy.uint8)
    assert _Engine(gpu="").run("pose", rgb, "GPU", {})[1] == "CPU"
    assert _Engine().run("pose", rgb, "CPU", {})[1] == "CPU"


class TestTheCpuAnswersWhileTheArcCompiles:
    """2026-12-18: the first ``@deepvision`` waited 48 s for depth to compile for the
    Arc, and a picture of a new shape 31 s more."""

    def test_a_job_not_compiled_for_the_arc_yet_is_answered_by_the_cpu(self):
        person = [{"points": [[100.0, 100.0, 0.9]] * 17}]
        engine = _Engine(answers={"GPU": person, "CPU": person}, ready=False)
        rgb = numpy.zeros((10, 10, 3), numpy.uint8)

        answer, device, note = engine.run("pose", rgb, "GPU", {})

        assert (device, note) == ("CPU", "") and answer == person
        assert engine.ran == ["CPU"]
        assert engine.later == [("pose", None)]
        assert engine.placed["pose"]["state"] == "unchecked"

    def test_a_model_that_did_not_compile_puts_the_job_on_the_cpu(self):
        engine = _Engine(ready=False)
        engine.failed[("detector", None)] = "RuntimeError"
        rgb = numpy.zeros((10, 10, 3), numpy.uint8)

        answer, device, note = engine.run("pose", rgb, "GPU", {})

        assert device == "CPU" and "did not compile" in note
        assert engine.placed["pose"]["state"] == "refused"

    def test_the_compiling_thread_compiles_each_model_once_on_the_arc(self, monkeypatch):
        import threading

        engine = _Engine()
        compiled, done = [], threading.Event()

        def compile_(name, device, shape=None):
            compiled.append((name, device, shape))
            engine.compiled[(name, device, shape)] = object()
            if len(compiled) == 2:
                done.set()

        monkeypatch.setattr(engine, "_compile", compile_)
        worker.Engine._compile_later(engine, "pose")
        worker.Engine._compile_later(engine, "pose")
        assert done.wait(5)
        time = __import__("time")
        time.sleep(0.05)
        assert compiled == [("detector", "GPU", None), ("pose", "GPU", None)]
        assert worker.Engine._ready(engine, "pose")
        worker.Engine._compile_later(engine, "pose")
        time.sleep(0.05)
        assert len(compiled) == 2


class TestWhatTheArcsCheckFoundIsKept:
    def test_a_job_that_did_not_match_goes_to_the_cpu_next_session(self, tmp_path):
        checks = str(tmp_path / worker.CHECKS_FILE)
        rgb = numpy.zeros((10, 10, 3), numpy.uint8)
        wrong = _Engine(answers={"GPU": [{"points": [[300.0, 100.0, 0.9]] * 17}],
                                 "CPU": [{"points": [[100.0, 100.0, 0.9]] * 17}]},
                        checks=checks)
        wrong.run("pose", rgb, "GPU", {})

        later = _Engine(answers={"GPU": [], "CPU": []}, checks=checks)

        assert later.placed["pose"]["state"] == "refused"
        assert later.run("pose", rgb, "GPU", {})[1] == "CPU" and later.ran == ["CPU"]
        assert later.placed["depth"]["state"] == "unchecked"

    def test_a_job_that_matched_is_not_checked_again(self, tmp_path):
        checks = str(tmp_path / worker.CHECKS_FILE)
        person = [{"points": [[100.0, 100.0, 0.9]] * 17}]
        rgb = numpy.zeros((10, 10, 3), numpy.uint8)
        _Engine(answers={"GPU": person, "CPU": person}, checks=checks).run(
            "pose", rgb, "GPU", {})

        later = _Engine(answers={"GPU": person, "CPU": person}, checks=checks)
        assert later.run("pose", rgb, "GPU", {})[1] == "GPU"
        assert later.ran == ["GPU"]

    def test_a_failed_compile_is_this_sessions_alone(self, tmp_path):
        checks = str(tmp_path / worker.CHECKS_FILE)
        rgb = numpy.zeros((10, 10, 3), numpy.uint8)
        _Engine(broken=True, checks=checks).run("pose", rgb, "GPU", {})

        assert _Engine(checks=checks).placed["pose"]["state"] == "unchecked"

    def test_another_gpu_or_openvino_is_checked_afresh(self, tmp_path):
        checks = str(tmp_path / worker.CHECKS_FILE)
        rgb = numpy.zeros((10, 10, 3), numpy.uint8)
        _Engine(answers={"GPU": [{"points": [[300.0, 100.0, 0.9]] * 17}],
                         "CPU": [{"points": [[100.0, 100.0, 0.9]] * 17}]},
                checks=checks).run("pose", rgb, "GPU", {})

        other = _Engine.__new__(_Engine)
        other._fresh()
        other.gpu, other.gpu_name, other.openvino = "GPU.1", "Another GPU", "2026.5.1"
        other.paths = {"detector": "", "pose": "", "depth": ""}
        other.checks_path = checks
        other._recall()
        assert other.placed["pose"]["state"] == "unchecked"

    def test_the_depth_shapes_last_used_are_warmed_first(self, tmp_path):
        checks = str(tmp_path / worker.CHECKS_FILE)
        engine = _Engine(checks=checks)
        engine._used(518, (784, 518))
        engine._used(518, (518, 518))

        later = _Engine(checks=checks)
        later.warm()
        assert later.later == [("pose", None), ("depth", (518, 518)),
                               ("depth", (784, 518))]


class _Core:
    def __init__(self, names):
        self.names = names
        self.available_devices = ["CPU", *names, "NPU"]

    def get_property(self, device, key):
        return self.names[device]


def test_the_arc_is_picked_by_its_own_name():
    assert worker.pick_gpu(_Core({"GPU.0": "NVIDIA GeForce RTX 5090",
                                  "GPU.1": "Intel(R) UHD Graphics",
                                  "GPU.2": "Intel(R) Arc(TM) Graphics"})) == \
        ("GPU.2", "Intel(R) Arc(TM) Graphics")
    assert worker.pick_gpu(_Core({"GPU": "Intel(R) Arc(TM) B580 Graphics"}))[0] == "GPU"
    assert worker.pick_gpu(_Core({})) == ("", "")


# --------------------------------------------------------------------- live --


@pytest.mark.spatial_live
def test_the_real_models_find_a_person_and_a_depth_map(monkeypatch):
    folder = os.environ.get("MC_SPATIAL_LIVE")
    if not folder:
        pytest.skip("MC_SPATIAL_LIVE does not name an LLM data folder with the models")
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: Path(folder))
    if not runtime.ready():
        pytest.skip("the models are not installed there")
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (512, 768), (200, 200, 200))
    draw = ImageDraw.Draw(image)
    draw.ellipse((216, 80, 296, 170), fill=(90, 60, 50))
    draw.rectangle((206, 170, 306, 420), fill=(40, 40, 120))
    draw.rectangle((216, 420, 250, 700), fill=(30, 30, 30))
    draw.rectangle((262, 420, 296, 700), fill=(30, 30, 30))
    try:
        array, info = runtime.depth(image)
        assert array.shape[0] > 0 and numpy.nanmax(array) == pytest.approx(1.0)
        runtime.pose(image)
    finally:
        runtime.stop("the live test ended")
