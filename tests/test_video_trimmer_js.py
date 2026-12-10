"""The video trimmer's arithmetic, executed under node against Python's.

The trimmer says what the part chosen will cost before it is cut
(``javascript/mc_video_trimmer.js``); the server cuts it at what
``mc_llm_video`` works out. Both follow llama.cpp's own ``smart_resize``, and
the line on screen is worth something only while the two give the same number,
so they are held to one table here: every size and length below, with the
projector's factor at 32 and 28, through both.

JavaScript rounds half away from zero and Python and C half to even; the
table's sizes are chosen so that rounding meets halves (640 by 360 is 11.25 and
20 a side; 368 and 400 are 11.5 and 12.5; 333 by 777 is a half at 8.5625 once
fitted, and its frame count rounds a half too).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import mc_llm_video as video

TRIMMER = Path(__file__).resolve().parent.parent / "javascript" / "mc_video_trimmer.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

SIZES = [(1280, 720), (720, 1280), (1920, 1080), (640, 360), (368, 368), (400, 400),
         (333, 777), (16, 16), (100, 4000), (4000, 100), (1000, 1000), (1920, 800), (854, 480),
         (2, 2), (641, 359), (3840, 2160)]
SECONDS = [0.25, 0.5, 1, 1.25, 1.5, 2.75, 7.5, 13.25, 20, 33.75, 59.75, 60, 61, 300]
FACTORS = [32, 28]


def run(script: str):
    found = subprocess.run(["node", "-"], input=script, capture_output=True, text=True,
                           timeout=60)
    assert found.returncode == 0, found.stderr
    return json.loads(found.stdout.strip().splitlines()[-1])


def harness(body: str) -> str:
    return ("global.window = {};\n" + TRIMMER.read_text(encoding="utf-8") + "\n"
            + "const T = window.mcVideoTrimmer;\n" + body)


def test_every_estimate_is_the_one_the_server_cuts_at():
    cases = [[width, height, seconds, factor] for width, height in SIZES for seconds in SECONDS
             for factor in FACTORS]
    found = run(harness(
        f"const cases = {json.dumps(cases)};\n"
        "console.log(JSON.stringify(cases.map(([w, h, s, f]) => "
        "T.estimate(w, h, s, {factor: f}))));"))
    wanted = [video.estimate(width, height, seconds, factor)
              for width, height, seconds, factor in cases]
    differ = [(case, got, want) for case, got, want in zip(cases, found, wanted) if got != want]
    assert not differ, differ[:5]


def test_as_frames_every_estimate_is_the_one_the_server_says():
    """A model sent a clip's frames (mc_llm_video.way): the trimmer counts the
    frames that go as pictures, and their price, as the server does."""
    cases = [[width, height, seconds, factor] for width, height in SIZES for seconds in SECONDS
             for factor in FACTORS]
    found = run(harness(
        f"const cases = {json.dumps(cases)};\n"
        "console.log(JSON.stringify(cases.map(([w, h, s, f]) => "
        "T.estimate(w, h, s, {factor: f, way: 'frames'}))));"))
    wanted = [video.estimate(width, height, seconds, factor, how=video.FRAMES)
              for width, height, seconds, factor in cases]
    differ = [(case, got, want) for case, got, want in zip(cases, found, wanted) if got != want]
    assert not differ, differ[:5]
    assert {got["pictures"] for got in found} >= {video.FRAMES_MOST, 2}


def test_the_frames_that_go_are_counted_as_the_server_chooses_them():
    cases = [[frames, most] for frames in range(0, 130) for most in (1, 2, 3, 5, 19, 20, 64)]
    found = run(harness(
        f"const cases = {json.dumps(cases)};\n"
        "console.log(JSON.stringify(cases.map(([n, m]) => "
        "T._arithmetic.framesSent(n, {frames_most: m}))));"))
    assert found == [len(video.frames_sent(frames, most)) for frames, most in cases]


def test_the_sizing_is_llama_cpps_line_for_line():
    cases = [[width, height, frames, factor] for width, height in SIZES
             for frames in (1, 2, 3, 5, 40, 121, 768) for factor in FACTORS]
    found = run(harness(
        f"const cases = {json.dumps(cases)};\n"
        "const c = (f) => Object.assign({factor: f, min_pixels: 4096, max_pixels: 25165824});\n"
        "console.log(JSON.stringify(cases.map(([w, h, n, f]) => "
        "[T._arithmetic.smartResize(w, h, n, c(f)), "
        " T._arithmetic.tokens(w, h, n, Object.assign({}, c(f), {min_frames: 4, max_frames: 768, "
        "stamp_tokens: 6, wrap_tokens: 2}))])));"))
    wanted = [[list(video.smart_resize(width, height, frames, factor)),
               video.tokens(width, height, frames, factor)]
              for width, height, frames, factor in cases]
    differ = [(case, got, want) for case, got, want in zip(cases, found, wanted) if got != want]
    assert not differ, differ[:5]


def test_rounding_meets_a_half_the_way_python_and_c_do():
    found = run(harness("console.log(JSON.stringify([0.5, 1.5, 2.5, 3.5, -0.5, 11.5, 12.5, "
                        "2.4999, 2.5001].map(T._arithmetic.roundEven)));"))
    assert found == [round(value) for value in (0.5, 1.5, 2.5, 3.5, -0.5, 11.5, 12.5, 2.4999,
                                                2.5001)]


def test_its_defaults_are_the_servers_numbers():
    """What the estimate falls back on before the server has said, read the way
    the page reads the capability: a missing number is the default's."""
    found = run(harness("console.log(JSON.stringify(T.estimate(1280, 720, 20, {})));"))
    assert found == video.estimate(1280, 720, 20)
    text = TRIMMER.read_text(encoding="utf-8")
    capability = video.capability(type("C", (), {"mmproj": None})())
    for name in ("factor", "fps", "max_side", "max_seconds", "default_seconds", "min_seconds",
                 "min_pixels", "max_pixels", "min_frames", "max_frames", "stamp_tokens",
                 "wrap_tokens", "frames_most", "still_tokens", "note_tokens"):
        value = capability[name]
        shown = int(value) if float(value).is_integer() else value
        assert f"{name}: {shown}," in text or f"{name}: {shown}}}" in text, name


def test_a_video_is_known_by_its_type_or_else_by_its_name():
    found = run(harness(
        "console.log(JSON.stringify(["
        "{type: 'video/mp4', name: 'a.bin'}, {type: 'video/webm'}, {type: '', name: 'a.MOV'},"
        "{type: '', name: 'clip.mkv'}, {type: 'image/png', name: 'a.mp4'}, {type: '', name: 'a.txt'},"
        "null].map(T.isVideo)));"))
    assert found == [True, True, True, True, False, False, False]


def test_without_the_pop_over_it_refuses_in_a_sentence():
    found = run(harness(
        "T.open({file: {name: 'a.mp4'}}).then((answer) => console.log(JSON.stringify(answer)));"))
    assert "pop-over" in found["refused"]
