"""A WanGP video's progress is the whole video's, not one phase's (docs/28 §119).

2026-12-26: "I don't find the conversation+ reporting of wan2gp video generation to be
accurate. Wan2gp has multiple steps that go to 100% before the final video is done, this is
for LTX 2.3, 2.5, and Minimax." The lines below are WanGP's own, in the order its pipelines
write them, counts still standing from the phase before included, as Mini Paint NEO's bridge
keeps them.
"""

from __future__ import annotations

import pytest

import mc_plus_jobs as jobs
import mc_plus_video_progress as progress
from test_plus_jobs import Mini, call, data, job, key, made, macro  # noqa: F401

#: LTX 2.3 and 2.5, distilled: eight steps, the latent upscaled, three steps.
LTX = [("Loading...", None), ("Loading - Pinning Model Transformer to Reserved RAM", (5, 10)),
       ("Loading - Pinning Model Transformer to Reserved RAM", (10, 10)),
       ("Encoding Prompt", (10, 10)), ("Encoding Text Prompt | 1.0s", (0, 48)),
       ("Encoding Text Prompt | 3.0s", (48, 48)), ("Preparing Conditioning", (48, 48)),
       ("VAE Encoding", (48, 48)), ("Denoising First Phase | 5.0s", (0, 8)),
       ("Denoising First Phase | 9.0s / 21.0s", (4, 8)), ("VAE Decoding | 13.0s / 13.0s", (8, 8)),
       ("VAE Encoding", (8, 8)), ("Denoising Second Phase | 15.0s", (0, 3)),
       ("Denoising Second Phase | 20.0s / 30.0s", (1, 3)),
       ("Denoising Second Phase | 25.0s / 30.0s", (2, 3)), ("VAE Decoding | 30.0s / 30.0s", (3, 3)),
       ("VAE decoding", (3, 3)), ("VAE Decoding | 31.0s", (0, 12)),
       ("VAE Decoding | 34.0s / 36.0s", (6, 12)), ("VAE Decoding | 36.0s / 36.0s", (12, 12)),
       ("Audio VAE Decoding", (12, 12)), ("Saving File <file>.mp4", (12, 12))]

#: MiniMax H3 in one pass, its sound refined after it.
H3 = [("Encoding H3 prompt and references", None), ("Encoding Text Prompt | 1.0s", (36, 36)),
      ("Denoising", (36, 36)), ("Denoising | 2.0s", (0, 30)), ("Denoising | 40.0s / 80.0s", (15, 30)),
      ("VAE Decoding | 80.0s / 80.0s", (30, 30)),
      ("Audio Refinement Extra Phase (4 steps, denoising 0.5)", (30, 30)),
      ("Denoising Second Phase | Audio Refinement Extra Phase | 82.0s", (2, 4)),
      ("VAE Decoding of Video and Audio", (4, 4)), ("VAE Decoding | 90.0s", (3, 9)),
      ("Saving File <file>.mp4", (9, 9))]

#: MiniMax H3 in two.
H3_TWO = [("Phase 1/2 Low Resolution", (36, 36)),
          ("Denoising First Phase | Phase 1/2 Low Resolution | 2.0s / 9.0s", (4, 8)),
          ("VAE Decoding | 9.0s / 9.0s", (8, 8)), ("Upscaling H3 latent between phases (12/12)", (8, 8)),
          ("Encoding H3 phase 2 prompt and references", (8, 8)),
          ("Encoding Text Prompt | 11.0s", (36, 36)), ("Phase 2/2 High Resolution", (36, 36)),
          ("Denoising Second Phase | Phase 2/2 High Resolution | 20.0s", (2, 4)),
          ("VAE Decoding | 30.0s / 30.0s", (4, 4)), ("VAE Decoding of Video and Audio", (4, 4)),
          ("VAE Decoding | 34.0s", (8, 9)), ("Saving File <file>.mp4", (9, 9))]


def run(lines, video=None, every=1):
    video = video or progress.Video()
    return [video.read({"text": text, "step": count[0] if count else None,
                        "steps": count[1] if count else None, "fraction": None, "elapsed": 2.0 * at})
            for at, (text, count) in enumerate(lines)][::every]


@pytest.mark.parametrize("lines", [LTX, H3, H3_TWO], ids=["ltx", "h3", "h3-two"])
def test_it_only_grows_and_is_never_whole_before_the_video_is(lines):
    shares = [found["fraction"] or 0 for found in run(lines)]
    assert shares == sorted(shares)
    assert max(shares) < 1.0 and shares[-1] >= 0.95


def shown(lines):
    return {text: (round(found["fraction"] or 0, 2), found["text"], found["step"], found["steps"])
            for (text, _), found in zip(lines, run(lines))}


def test_ltx_first_pass_done_is_not_the_video_done():
    found = shown(LTX)
    assert found["Encoding Text Prompt | 3.0s"][0] <= 0.06
    assert found["Denoising First Phase | 9.0s / 21.0s"] == (0.22, "First pass of 2", 4, 8)
    # WanGP says "VAE Decoding" at the end of the first pass too.
    assert found["VAE Decoding | 13.0s / 13.0s"] == (0.36, "Preparing the second pass", None, None)
    assert found["Denoising Second Phase | 15.0s"] == (0.4, "Second pass of 2", 0, 3)
    assert found["VAE Decoding | 30.0s / 30.0s"][0] == 0.8
    assert found["VAE decoding"][:2] == (0.84, "Decoding the video")
    assert found["VAE Decoding | 34.0s / 36.0s"] == (0.89, "Decoding the video", None, None)
    assert found["Audio VAE Decoding"][1] == "Decoding the sound"
    assert found["Saving File <file>.mp4"][1] == "Saving the video"


def test_h3s_count_from_the_phase_before_is_not_this_ones():
    found = shown(H3)
    assert found["Denoising"] == (0.08, "Denoising", None, None)
    assert found["Denoising | 40.0s / 80.0s"] == (0.44, "Denoising", 15, 30)
    assert found["Denoising Second Phase | Audio Refinement Extra Phase | 82.0s"] == (
        0.82, "Refining the sound", 2, 4)
    assert found["VAE Decoding of Video and Audio"][0] == 0.84
    two = shown(H3_TWO)
    assert two["Phase 1/2 Low Resolution"][0] == 0.08
    assert two["Encoding Text Prompt | 11.0s"][1] == "Preparing the second pass"
    assert two["Phase 2/2 High Resolution"] == (0.4, "Second pass of 2", None, None)
    assert two["VAE Decoding of Video and Audio"][0] == 0.84


def test_a_count_almost_full_when_its_phase_ended_does_not_carry_on():
    video = progress.Video()
    run([("Denoising | 40.0s / 80.0s", (28, 30))], video)
    (found,) = run([("VAE Decoding of Video and Audio", (29, 30))], video)
    assert found["fraction"] == pytest.approx(0.84)


def test_each_window_is_its_part_of_the_video():
    first = run([(f"Sliding Window 1/2 - {text}", count) for text, count in LTX[4:]])
    assert first[-1]["fraction"] < 0.5
    assert first[-1]["text"] == "Part 1 of 2 · Saving the video"
    video = progress.Video()
    run([(f"Sliding Window 1/2 - {text}", count) for text, count in LTX[4:]], video)
    second = run([(f"Sliding Window 2/2 - {text}", count) for text, count in LTX[4:]], video)
    assert 0.5 <= second[0]["fraction"] < 0.55
    assert second[-1]["fraction"] >= 0.95
    # "Encoding Text Prompt 1/2" is a phase, not the first of two videos.
    (one,) = run([("Encoding Text Prompt 1/2 | 1.0s", (1, 48))])
    assert one["text"] == "Reading the prompt"


def test_a_window_added_while_it_runs_does_not_take_the_share_back():
    video = progress.Video()
    (before,) = run([("Sliding Window 2/2 - VAE Decoding", None)], video)
    (after,) = run([("Sliding Window 2/3 - VAE Decoding", None)], video)
    assert after["fraction"] == before["fraction"] and after["text"].startswith("Part 2 of 3")


def test_what_wangp_does_after_the_decoding_is_said_in_its_words():
    video = progress.Video()
    run(LTX[:-1], video)
    (found,) = run([("Upscaling with FlashVSR", (2, 4))], video)
    assert found["text"] == "Upscaling with FlashVSR" and found["fraction"] == pytest.approx(0.97)


def test_the_time_left_leaves_the_loading_out():
    video = progress.Video()

    def at(text, step, steps, elapsed):
        return jobs.progress_of(video.read({"text": text, "step": step, "steps": steps,
                                            "elapsed": elapsed}))

    assert at("Loading - Transformer Model", 1, 2, 200)["left"] is None
    assert at("Denoising | 1.0s", 0, 10, 300)["left"] is None
    # Half of the pass took 36 s: 0.36 of the video, 0.56 still to come.
    assert at("Denoising | 37.0s", 5, 10, 336)["left"] == pytest.approx(56, abs=0.2)


@pytest.mark.parametrize("raw", [None, "50%", 3])
def test_what_is_no_reading_is_left_as_it_is(raw):
    assert progress.Video().read(raw) == raw


def test_only_the_time_is_said_as_the_time():
    found = progress.Video().read({"step": None, "steps": None, "text": "", "elapsed": 4})
    assert found["fraction"] is None and found["elapsed"] == 4


def test_a_jobs_card_is_never_whole_before_its_video_is(key, monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not really a video")
    answers = [{"found": True, "phase": "running", "progress": {
        "text": text, "step": count and count[0], "steps": count and count[1], "elapsed": 2 * at}}
        for at, (text, count) in enumerate(LTX)]
    mini = Mini(monkeypatch, [*answers, "done"], [clip])
    seen, status = [], mini.status

    def watched(job_id):
        seen.append(jobs.describe(next(iter(jobs._jobs.values()))).get("progress"))
        return status(job_id)

    mini.status = watched
    macro("ltx.cat", target="wangp", family="ltx23", kind="video")
    (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
    jobs._work(jobs._next("wangp"))
    shares = [one["fraction"] or 0 for one in seen if one]
    assert len(shares) == len(LTX) and shares == sorted(shares) and max(shares) < 1.0
    assert job(found["id"])["state"] == jobs.DONE
