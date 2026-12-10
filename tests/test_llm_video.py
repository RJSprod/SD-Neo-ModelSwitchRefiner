"""A video in a conversation: what a clip costs, how it is cut, kept and sent.

Asked on 2026-12-09 -- "enhance conversation mode with the ability to attach
video or reasonable length (maybe need a quick trimmer option)", then "yes to
all": twenty seconds to start with, a video one picture for a thread's last
picture or every picture. Qwen 3.5 and Qwen4 read a video at two frames a
second, each pair of frames one group of the vision tower's tokens
(llama.cpp b13007, ``tools/mtmd``), so ``mc_llm_video`` cuts the part chosen
into exactly what llama.cpp would make of it -- two frames a second, at the
size the model reads, upright -- and prices it as llama.cpp does.

The cost is checked against numbers worked out by hand from llama.cpp's own
``smart_resize``; the cut against real videos written here with PyAV, and the
turn against what ffmpeg itself makes of a phone's rotation; the record against
a thread's picture folder in a temporary data root.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
from fractions import Fraction
from pathlib import Path

import pytest

import mc_llm_video as video

av = pytest.importorskip("av")
Image = pytest.importorskip("PIL.Image")


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def staging(tmp_path, monkeypatch):
    """Sources, clips and pictures in temporary folders, nothing remembered."""
    import mc_llm_paths

    root = tmp_path / "staging"
    monkeypatch.setattr(video, "staging_root", lambda: root)
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "data")
    video.reset()
    with video._encoded_guard:
        video._encoded.clear()
    yield root
    video.reset()
    with video._encoded_guard:
        video._encoded.clear()


def shade(index: int) -> int:
    """The grey frame ``index`` is painted: eight levels from its neighbours', so
    a frame read back after two encodes still says which it was."""
    return (index * 8) % 256


def make_video(path: Path, *, width=320, height=240, fps=25, seconds=3.0, rotation=0,
               aspect=None, codec="libx264") -> Path:
    """A video whose every frame is grey by its number, with a yellow square in
    its stored top-left corner, so a frame says which it was and which way up."""
    container = av.open(str(path), "w")
    stream = container.add_stream(codec, rate=fps)
    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
    if aspect is not None:
        stream.codec_context.sample_aspect_ratio = aspect
    if rotation:
        stream.set_display_rotation(rotation)
    from PIL import ImageDraw

    for index in range(int(round(fps * seconds))):
        picture = Image.new("RGB", (width, height), (shade(index),) * 3)
        ImageDraw.Draw(picture).rectangle((0, 0, width // 4, height // 4), fill=(255, 255, 0))
        frame = av.VideoFrame.from_image(picture).reformat(format="yuv420p")
        frame.pts = index
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


def frames_of(path: Path) -> list:
    container = av.open(str(path))
    try:
        return [frame.to_image().convert("RGB") for frame in container.decode(video=0)]
    finally:
        container.close()


def middle_grey(picture) -> int:
    """The grey in the lower right quarter, away from the yellow corner."""
    width, height = picture.size
    return picture.getpixel((width * 3 // 4, height * 3 // 4))[0]


def yellow_corner(picture) -> str:
    """Which corner holds the yellow square."""
    width, height = picture.size
    corners = {"top-left": (width // 16, height // 16), "top-right": (width - 1 - width // 16, height // 16),
               "bottom-left": (width // 16, height - 1 - height // 16),
               "bottom-right": (width - 1 - width // 16, height - 1 - height // 16)}
    for name, at in corners.items():
        red, green, blue = picture.getpixel(at)[:3]
        if red > 200 and green > 200 and blue < 80:
            return name
    return "none"


# --------------------------------------------------------------------------- #
# What a clip costs
# --------------------------------------------------------------------------- #


class TestTheCost:
    """llama.cpp's sizing, line for line, with the numbers worked by hand."""

    def test_twenty_seconds_of_a_16_by_9_video(self):
        # 40 frames; 640 by 360 is put to multiples of 32: 640 by 352; each
        # pair is 20 by 11 = 220 tokens and its time, 6; the video's ends, 2.
        assert video.estimate(1280, 720, 20) == {"frames": 40, "width": 640, "height": 352,
                                                 "tokens": 20 * (220 + 6) + 2}

    def test_a_phone_held_upright(self):
        # 720 by 1280 shown: 360 by 640, then 352 by 640; 4 pairs of 11 by 20.
        assert video.estimate(720, 1280, 4) == {"frames": 8, "width": 352, "height": 640,
                                                "tokens": 4 * (220 + 6) + 2}

    def test_a_minute_is_taken_under_the_whole_video_limit(self):
        # 120 frames at 640 by 352 is 27,033,600 pixels, over llama.cpp's
        # 25,165,824 for a whole video: it shrinks every frame to 608 by 320.
        found = video.estimate(1920, 1080, 60)
        assert (found["frames"], found["width"], found["height"]) == (120, 608, 320)
        assert found["tokens"] == 60 * (19 * 10 + 6) + 2

    def test_past_a_minute_is_priced_as_a_minute(self):
        assert video.estimate(1280, 720, 300) == video.estimate(1280, 720, 60)

    def test_a_tiny_video_is_grown_to_llama_cpps_least(self):
        # 16 by 16 is grown to 32 by 32, then two frames of it are under the
        # least a video may be, 4096 pixels: 64 by 64. Two frames are one pair.
        assert video.estimate(16, 16, 1) == {"frames": 2, "width": 64, "height": 64,
                                             "tokens": 1 * (2 * 2 + 6) + 2}

    def test_a_clip_is_one_pair_of_frames_at_least(self):
        # llama.cpp counts a video's frames in pairs, rounding half a pair to
        # none, and gives one frame the least a video may have: 96 by 64.
        assert video.smart_resize(640, 360, 1) == (96, 64)
        found = video.estimate(640, 360, 0.5)
        assert (found["frames"], found["width"], found["height"]) == (2, 640, 352)
        assert found["tokens"] == 1 * (20 * 11 + 6) + 2
        assert video.MIN_SECONDS * video.FPS == 2

    def test_rounding_is_half_to_even_as_cs_nearbyint(self):
        # 11.5 tokens a side rounds to 12, 12.5 to 12: half to even.
        assert video.smart_resize(368, 368, 2) == (384, 384)
        assert video.smart_resize(400, 400, 2) == (384, 384)

    def test_a_frame_size_settles_where_llama_cpp_would_leave_it(self):
        for width, height, seconds in ((1280, 720, 20), (720, 1280, 13.5), (1000, 1000, 60),
                                       (1920, 800, 33), (333, 777, 7.5)):
            frames = video.frames_for(seconds)
            size = video.frame_size(width, height, frames)
            assert video.smart_resize(size[0], size[1], frames) == size, (width, height, seconds)
            assert max(size) <= video.MAX_SIDE

    def test_a_projectors_own_factor_is_used(self):
        assert video.estimate(1280, 720, 20, factor=28)["tokens"] != video.estimate(1280, 720, 20)["tokens"]
        assert video.smart_resize(640, 360, 2, factor=28) == (644, 364)

    def test_llama_cpp_samples_every_frame_within_its_clamp(self):
        assert video.sampled(1) == 1
        assert video.sampled(40) == 40
        assert video.sampled(5000) == video.MAX_FRAMES
        assert video.sampled(0) == 0


class TestTheRange:
    def test_a_range_is_kept_inside_the_video_and_a_minute(self):
        assert video.span(-5, 100, 30) == (0.0, 30.0)
        assert video.span(0, 200, 300) == (0.0, 60.0)
        assert video.span(10, 10, 30) == (10.0, 11.0)
        assert video.span(29.9, 40, 30) == (29.0, 30.0)

    def test_what_is_not_a_number_starts_at_the_start_and_lasts_the_default(self):
        assert video.span("x", None, 30) == (0.0, 20.0)
        assert video.span(float("nan"), float("inf"), 30) == (0.0, 20.0)

    def test_a_video_of_unknown_length_still_gets_a_bounded_range(self):
        assert video.span(5, 500, 0) == (5.0, 65.0)


# --------------------------------------------------------------------------- #
# Whether the model running reads video
# --------------------------------------------------------------------------- #


class Configuration:
    def __init__(self, mmproj):
        self.mmproj = mmproj


class TestWhetherAVideoCanBeSent:
    @pytest.fixture
    def ffmpeg(self, monkeypatch):
        import mc_llm_ffmpeg

        state = {"ready": True}

        class Found:
            @property
            def ready(self):
                return state["ready"]

        monkeypatch.setattr(mc_llm_ffmpeg, "find", lambda: Found())
        return state

    def projector(self, monkeypatch, kind, patch=16, merge=2):
        monkeypatch.setattr(video, "_projector_metadata",
                            lambda path: {"clip.vision.projector_type": kind,
                                          "clip.vision.patch_size": patch,
                                          "clip.vision.spatial_merge_size": merge} if path else {})

    def test_no_projector_is_no_video(self, ffmpeg):
        said = video.refusal(Configuration(None))
        assert "no vision projector" in said

    def test_a_projector_for_pictures_only_is_sent_a_clips_frames(self, monkeypatch, ffmpeg):
        """Translated on 2026-12-10: a model that reads pictures but not video was
        refused a video. It is sent the clip's frames ("I think we need a converter to
        convert first so that we can allow the LLM to read images")."""
        self.projector(monkeypatch, "gemma3")
        assert video.refusal(Configuration("/models/mmproj.gguf")) == ""
        assert video.way(Configuration("/models/mmproj.gguf")) == video.FRAMES
        assert "reads pictures but not video" in video.frames_reason(Configuration("/models/mmproj.gguf"))

    def test_qwen3vl_without_ffmpeg_is_sent_frames_and_says_where_ffmpeg_is(self, monkeypatch,
                                                                            ffmpeg):
        """Translated on 2026-12-10: without ffmpeg a video was refused with where to get
        it. It goes as its frames, and the reason says where to get ffmpeg."""
        self.projector(monkeypatch, "qwen3vl_merger")
        ffmpeg["ready"] = False
        assert video.refusal(Configuration("/models/mmproj.gguf")) == ""
        assert video.way(Configuration("/models/mmproj.gguf")) == video.FRAMES
        assert "ffmpeg" in video.frames_reason(Configuration("/models/mmproj.gguf"))

    def test_qwen3vl_with_ffmpeg_reads_video_at_its_projectors_factor(self, monkeypatch, ffmpeg):
        self.projector(monkeypatch, "qwen3vl_merger", patch=14, merge=2)
        found = video.capability(Configuration("/models/mmproj.gguf"))
        assert found["readable"] is True and found["reason"] == ""
        assert found["factor"] == 28
        assert (found["fps"], found["max_seconds"], found["default_seconds"]) == (2, 60.0, 20.0)

    def test_the_older_key_for_a_projectors_type_is_read_too(self, monkeypatch):
        monkeypatch.setattr(video, "_projector_metadata",
                            lambda path: {"clip.projector_type": "qwen3vl_merger"})
        assert video.reads_video("/models/mmproj.gguf")
        assert video.factor_of("/models/mmproj.gguf") == video.FACTOR

    def test_a_capability_refused_names_its_reason_and_the_numbers_stand(self, ffmpeg):
        found = video.capability(Configuration(None))
        assert found["readable"] is False and "no vision projector" in found["reason"]
        assert found["min_seconds"] == 1.0 and found["max_source_bytes"] == 1024 ** 3


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #


class TestSources:
    def test_an_upload_is_kept_as_a_source_and_read(self, tmp_path, staging):
        made = make_video(tmp_path / "in.mp4", seconds=2.0)
        raw = made.read_bytes()
        found = video.receive([raw[:1000], raw[1000:]], "local")
        assert found.describe()["source"] == found.token
        assert (found.width, found.height) == (320, 240)
        assert abs(found.seconds - 2.0) < 0.1 and abs(found.fps - 25) < 0.01
        assert found.path.read_bytes() == raw and found.folder.parent == staging

    def test_an_upload_past_the_limit_is_refused_as_it_arrives_and_leaves_nothing(self, monkeypatch, staging):
        monkeypatch.setattr(video, "MAX_SOURCE_BYTES", 10)
        arrived = []

        def chunks():
            for chunk in (b"12345", b"67890", b"x", b"never read"):
                arrived.append(chunk)
                yield chunk

        with pytest.raises(video.VideoError, match="larger than 1 GB"):
            video.receive(chunks(), "local")
        assert arrived == [b"12345", b"67890", b"x"]
        assert not any(staging.iterdir())

    def test_an_empty_file_and_a_file_that_is_no_video_are_refused_and_leave_nothing(self, staging):
        with pytest.raises(video.VideoError, match="empty"):
            video.receive([b""], "local")
        with pytest.raises(video.VideoError, match="not a video"):
            video.receive([b"not a video at all" * 100], "local")
        assert not any(staging.iterdir())

    def test_a_page_keeps_three_sources_at_most_the_oldest_going_first(self, tmp_path, staging):
        raw = make_video(tmp_path / "in.mp4", seconds=1.0).read_bytes()
        made = [video.receive([raw], "local") for _ in range(4)]
        assert video.source(made[0].token) is None and not made[0].folder.exists()
        assert all(video.source(found.token) is found for found in made[1:])
        other = video.receive([raw], "another page")
        assert video.source(other.token) is other and video.source(made[1].token) is made[1]

    def test_a_source_given_up_takes_its_folder_with_it(self, tmp_path):
        found = video.receive([make_video(tmp_path / "in.mp4", seconds=1.0).read_bytes()], "local")
        assert video.discard_source(found.token) is True
        assert not found.folder.exists() and video.source(found.token) is None
        assert video.discard_source(found.token) is False

    def test_a_file_on_this_machine_is_read_never_moved_or_removed(self, tmp_path):
        made = make_video(tmp_path / "wangp.mp4", seconds=1.0)
        found = video.adopt_file(made, "local")
        assert found.folder is None and found.path == made
        video.discard_source(found.token)
        assert made.is_file()
        with pytest.raises(video.VideoError, match="not there"):
            video.adopt_file(tmp_path / "gone.mp4", "local")

    def test_a_day_old_source_and_a_day_old_folder_nobody_knows_are_swept(self, tmp_path, staging, monkeypatch):
        import os

        found = video.receive([make_video(tmp_path / "in.mp4", seconds=1.0).read_bytes()], "local")
        stray = staging / "left-by-a-restart"
        stray.mkdir()
        old = found.created - video.SOURCE_TTL - 10
        os.utime(stray, (old, old))
        found.created = old
        assert video.sweep() == 2
        assert video.source(found.token) is None and not found.folder.exists() and not stray.exists()

    def test_a_source_in_use_is_never_swept_whatever_its_folders_time_says(self, tmp_path, staging):
        import os
        import time

        found = video.receive([make_video(tmp_path / "in.mp4", seconds=1.0).read_bytes()], "local")
        old = time.time() - video.SOURCE_TTL - 10
        os.utime(found.folder, (old, old))
        assert video.sweep() == 0
        assert video.source(found.token) is found and found.folder.is_dir()

    def test_a_clip_waiting_to_be_sent_outlives_the_next_videos_arrival(self, tmp_path, staging):
        """Every new video sweeps the staging folder; a clip cut a moment ago is
        no day-old leftover."""
        clip = video.cut(video.adopt_file(make_video(tmp_path / "in.mp4", seconds=2.0)), 0, 2)
        video.receive([make_video(tmp_path / "next.mp4", seconds=1.0).read_bytes()], "local")
        video.adopt_file(make_video(tmp_path / "wangp.mp4", seconds=1.0), "local")
        assert clip.folder.is_dir() and clip.clip.is_file() and clip.sheet.is_file()

    def test_a_phones_rotation_and_an_anamorphic_pixel_are_how_it_is_shown(self, tmp_path):
        turned = video.probe(make_video(tmp_path / "turned.mp4", width=320, height=240, rotation=90))
        assert (turned["width"], turned["height"]) == (240, 320)
        wide = video.probe(make_video(tmp_path / "wide.mp4", width=320, height=240, aspect=Fraction(2, 1)))
        assert (wide["width"], wide["height"]) == (640, 240)


# --------------------------------------------------------------------------- #
# Cutting
# --------------------------------------------------------------------------- #


class TestCutting:
    def test_the_part_chosen_is_two_frames_a_second_at_the_size_the_model_reads(self, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", width=1280, height=720, fps=30,
                                             seconds=6.0))
        progress = []
        clip = video.cut(source, 1.0, 3.0, on_progress=progress.append)
        assert (clip.frames, clip.width, clip.height) == (4, 640, 352)
        assert clip.seconds == 2.0 and (clip.start, clip.end) == (1.0, 3.0)
        assert clip.tokens == video.tokens(640, 352, 4) == video.estimate(1280, 720, 2)["tokens"]
        assert progress[-1] == 1.0 and progress == sorted(progress)
        # The frames at 1.0, 1.5, 2.0 and 2.5 s of a 30 fps video.
        written = frames_of(clip.clip)
        assert [frame.size for frame in written] == [(640, 352)] * 4
        greys = [middle_grey(frame) for frame in written]
        assert all(abs(grey - shade(index)) <= 3 for grey, index in zip(greys, (30, 45, 60, 75))), greys

    def test_the_clip_is_an_avi_whose_header_says_its_frames_and_size(self, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", seconds=3.0))
        clip = video.cut(source, 0, 3)
        raw = clip.clip.read_bytes()
        assert video.avi_header(raw) == {"frames": 6, "width": clip.width, "height": clip.height}
        container = av.open(str(clip.clip))
        try:
            stream = container.streams.video[0]
            assert stream.codec_context.name == "mjpeg"
            assert stream.average_rate == 2
        finally:
            container.close()

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg to compare the turn with")
    @pytest.mark.parametrize("rotation", [90, 180, 270])
    def test_a_turned_video_is_upright_the_way_ffmpeg_turns_it(self, tmp_path, rotation):
        made = make_video(tmp_path / f"turned{rotation}.mp4", width=320, height=240, seconds=1.0,
                          rotation=rotation)
        clip = video.cut(video.adopt_file(made), 0, 1)
        ours = frames_of(clip.clip)[0]
        theirs_path = tmp_path / f"ffmpeg{rotation}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(made), "-frames:v", "1", str(theirs_path)],
                       check=True)
        theirs = Image.open(theirs_path).convert("RGB")
        assert (ours.width > ours.height) == (theirs.width > theirs.height)
        assert yellow_corner(ours) == yellow_corner(theirs) != "none"

    def test_an_anamorphic_videos_frames_are_drawn_at_the_shape_they_are_shown(self, tmp_path):
        made = make_video(tmp_path / "wide.mp4", width=320, height=240, seconds=1.0,
                          aspect=Fraction(2, 1))
        clip = video.cut(video.adopt_file(made), 0, 1)
        assert (clip.width, clip.height) == (640, 256)
        assert [frame.size for frame in frames_of(clip.clip)] == [(640, 256)] * 2

    def test_the_sheet_shows_six_frames_and_how_long(self, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", width=640, height=360, seconds=8.0))
        clip = video.cut(source, 1, 7)
        sheet = Image.open(clip.sheet)
        assert sheet.format == "JPEG" and sheet.width == video.SHEET_WIDTH
        assert clip.preview.startswith("data:image/jpeg;base64,")
        assert video.sheet_line(clip) == "6 s · 12 frames · 0:01-0:07 of 0:08"
        assert json.loads((clip.folder / "meta.json").read_text())["kind"] == "video"
        # The three columns share the whole width: the last column of pixels is
        # the third frame's, not the sheet's ground (640 is not three equal ones).
        rgb = sheet.convert("RGB")
        middle = rgb.height // 4
        inside, edge = rgb.getpixel((600, middle)), rgb.getpixel((video.SHEET_WIDTH - 1, middle))
        assert all(abs(a - b) <= 12 for a, b in zip(inside, edge)), (inside, edge)

    def test_decoding_stops_a_second_past_the_part(self, tmp_path, monkeypatch):
        """A clip of the first two seconds of a long video reads no further."""
        source = video.adopt_file(make_video(tmp_path / "in.mp4", fps=25, seconds=10.0))
        opened = video._open
        decoded = []

        class Counted:
            def __init__(self, container):
                self.container = container

            def __getattr__(self, name):
                return getattr(self.container, name)

            def decode(self, stream):
                for frame in self.container.decode(stream):
                    decoded.append(frame.time)
                    yield frame

        monkeypatch.setattr(video, "_open", lambda path: Counted(opened(path)))
        clip = video.cut(source, 0, 2)
        assert clip.frames == 4
        assert decoded and max(decoded) <= 2 + 1.0 + 0.1, max(decoded)

    def test_a_cancel_stops_the_cut_and_leaves_no_clip(self, tmp_path, staging):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", seconds=2.0))
        cancel = threading.Event()
        cancel.set()
        before = set(staging.iterdir()) if staging.exists() else set()
        with pytest.raises(video.VideoError, match="Cancelled"):
            video.cut(source, 0, 2, cancel=cancel)
        assert (set(staging.iterdir()) if staging.exists() else set()) == before

    def test_a_range_past_the_videos_end_is_its_last_second(self, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", seconds=2.0))
        clip = video.cut(source, 1.5, 30)
        assert (clip.start, clip.end, clip.frames) == (1.0, 2.0, 2)

    def test_a_video_shorter_than_a_second_is_its_frame_twice(self, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", width=640, height=360,
                                             seconds=0.3))
        clip = video.cut(source, 0, 5)
        assert (clip.frames, clip.width, clip.height) == (2, 640, 352)
        first, second = frames_of(clip.clip)
        assert abs(middle_grey(first) - middle_grey(second)) <= 1
        assert clip.tokens == 1 * (20 * 11 + 6) + 2

    def test_a_source_that_is_gone_is_said(self, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", seconds=1.0))
        source.path.unlink()
        with pytest.raises(video.VideoError):
            video.cut(source, 0, 1)


# --------------------------------------------------------------------------- #
# Kept with a thread, and sent
# --------------------------------------------------------------------------- #


class Message:
    def __init__(self, image_path):
        self.image_path = image_path


class TestKeptAndSent:
    @pytest.fixture
    def kept(self, tmp_path):
        source = video.adopt_file(make_video(tmp_path / "in.mp4", width=640, height=360, seconds=3.0))
        clip = video.cut(source, 0, 3)
        return clip, video.keep(clip, "Ada")

    def test_a_kept_clip_is_a_picture_record_with_its_clip_beside_it(self, kept):
        import mc_llm_attachments

        clip, record = kept
        sheet = mc_llm_attachments.locate(record)
        assert record.startswith("Ada/") and record.endswith(".jpg")
        assert sheet.read_bytes() == clip.sheet.read_bytes()
        assert video.clip_of(record) == sheet.with_suffix(".avi")
        assert video.clip_of(record).read_bytes() == clip.clip.read_bytes()
        assert video.meta_of(record) == clip.meta()
        assert video.is_video(Message(record)) and not video.is_video(Message("Ada/plain.jpg"))

    def test_the_same_clip_kept_twice_is_one_set_of_files(self, kept):
        clip, record = kept
        files = sorted(video.clip_of(record).parent.iterdir())
        written = {path.name: path.stat().st_ino for path in files}
        assert video.keep(clip, "Ada") == record
        assert sorted(video.clip_of(record).parent.iterdir()) == files and len(files) == 3
        # Kept again, nothing is written again: a file being read meanwhile is
        # the same file.
        assert {path.name: path.stat().st_ino for path in files} == written

    def test_a_record_whose_clip_is_gone_is_a_plain_picture(self, kept):
        _clip, record = kept
        video.clip_of(record).unlink()
        assert video.clip_of(record) is None and not video.is_video(Message(record))

    @pytest.mark.parametrize("numbers", [None, {"kind": "picture"}])
    def test_a_clip_whose_numbers_are_gone_or_not_a_videos_is_a_plain_picture(self, kept, numbers):
        """Sent as what it is priced as: a clip with no numbers of a video's
        beside it is never sent as a clip while counted as a still."""
        _clip, record = kept
        beside = video.clip_of(record).with_suffix(".json")
        if numbers is None:
            beside.unlink()
        else:
            beside.write_text(json.dumps(numbers), encoding="utf-8")
        assert video.meta_of(record) is None and not video.is_video(Message(record))
        assert video.message_tokens(Message(record), video.VIDEO) is None
        assert video.request_url(record, video.VIDEO).startswith("data:image/jpeg;base64,")

    def test_a_model_shown_pictures_is_sent_the_clip_and_one_shown_none_the_sheet(self, kept):
        """Translated on 2026-12-10: a model that could not read video was sent the
        sheet. The clip goes to any model shown pictures -- its frames are read off it
        as the request is put together -- and only a model shown none is sent the sheet."""
        clip, record = kept
        sent = video.request_url(record, video.VIDEO)
        assert sent.startswith("data:video/x-msvideo;base64,")
        assert base64.b64decode(sent.split(",", 1)[1]) == clip.clip.read_bytes()
        assert video.request_url(record, video.FRAMES) == sent
        assert video.request_url(record, "").startswith("data:image/jpeg;base64,")

    def test_a_videos_cost_is_how_it_goes_and_a_pictures_where_it_is_sent_none(self, kept):
        """Translated on 2026-12-10: as its frames a clip costs a still's price for each
        frame sent, where it cost a still as its sheet."""
        clip, record = kept
        assert video.message_tokens(Message(record), video.VIDEO) == clip.tokens
        assert video.message_tokens(Message(record), video.FRAMES) == video.frames_tokens(clip.frames)
        assert video.message_tokens(Message(record), "") is None
        assert video.message_tokens(Message("Ada/plain.jpg"), video.VIDEO) is None

    def test_a_clips_cost_is_read_off_its_own_header_as_it_is_sent(self, kept):
        clip, record = kept
        assert video.url_tokens(video.clip_url(record)) == clip.tokens
        assert video.url_tokens("data:image/png;base64,AAAA") == 0
        assert video.url_tokens("data:video/x-msvideo;base64,bm90IGFuIGF2aQ==") == 0

    def test_only_two_clips_are_kept_encoded(self, tmp_path):
        records = []
        for index in range(3):
            source = video.adopt_file(make_video(tmp_path / f"in{index}.mp4", seconds=1.0 + index))
            records.append(video.keep(video.cut(source, 0, 1 + index), "Ada"))
        for record in records:
            assert video.clip_url(record)
        assert len(video._encoded) == video.CLIPS_KEPT


class TestTheRequest:
    URL = "data:video/x-msvideo;base64,AAAA"

    def test_a_clip_goes_in_llama_cpps_video_part_and_nothing_else_moves(self):
        wire = [{"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "what happens?"},
                                             {"type": "image_url", "image_url": {"url": self.URL}},
                                             {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BB"}}]}]
        moved = video.as_video_parts(wire)
        assert moved[0] is wire[0]
        assert moved[1]["content"] == [{"type": "text", "text": "what happens?"},
                                       {"type": "input_video", "input_video": {"url": self.URL}},
                                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BB"}}]
        assert wire[1]["content"][1]["type"] == "image_url", "the request handed in is not changed"

    def test_a_request_with_no_clip_is_handed_back_as_it_was(self):
        wire = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,A"}}]}]
        assert video.as_video_parts(wire) is wire
        assert not video.carries_video(wire)

    def test_a_clip_is_found_in_any_of_its_parts(self):
        for part in ({"type": "input_video", "input_video": {"url": self.URL}},
                     {"type": "video_url", "video_url": {"url": self.URL}},
                     {"type": "image_url", "image_url": self.URL}):
            assert video.video_url_of(part) == self.URL
            assert video.carries_video([{"role": "user", "content": [part]}])
        assert video.video_url_of({"type": "text", "text": "data:video/x"}) == ""
