"""A WanGP video with its source pictures embedded is read, and a video that cannot be
read says why in the log (2026-12-14).

WanGP's *Embed Source Images* (on by default in its Outputs settings) writes the pictures
a video was made from into an MP4's metadata as their own bytes -- the ``EMBEDDED_IMAGES``
tag, through mutagen (Wan2GP's ``shared/utils/video_metadata.py``,
``embed_source_images_metadata_mp4``). PyAV decodes every metadata value as UTF-8 when it
opens a file and raised on the PNG's first byte, so every such video was refused as one
"this machine cannot read", and ``@object.info.attach`` found no settings in it. The
fixture is a one-second clip with a WanGP comment and a 16 x 16 PNG embedded the way WanGP
embeds it, made with mutagen once and kept, so no test needs mutagen.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

av = pytest.importorskip("av")

import mc_llm_video  # noqa: E402
import mc_plus_attached  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "wangp_embedded_source_images.mp4"


@pytest.fixture
def lines(caplog):
    caplog.set_level(logging.INFO, logger="model_chain")
    return caplog


def test_the_fixture_is_one_plain_pyav_refuses():
    """Without the fix the file is not opened at all: the fixture still shows the defect."""
    with pytest.raises(UnicodeDecodeError):
        av.open(str(FIXTURE))


def test_it_is_read_as_a_video():
    assert mc_llm_video.probe(FIXTURE) == {"seconds": 1.0, "width": 64, "height": 48, "fps": 8.0}


def test_its_settings_are_found_for_object_info_attach():
    kind, text = mc_plus_attached.settings_of_video(FIXTURE)
    assert kind == mc_plus_attached.WANGP
    assert '"prompt": "a red fox in snow"' in text and '"model_type": "ltx2_22B_gguf"' in text


def test_a_video_that_cannot_be_opened_says_why_and_names_no_file(tmp_path, lines):
    unreadable = tmp_path / "my private holiday.mp4"
    unreadable.write_bytes(b"not a video at all" * 64)

    with pytest.raises(mc_llm_video.VideoError, match="not a video this machine can read"):
        mc_llm_video.probe(unreadable)

    said = [record.getMessage() for record in lines.records
            if "a video could not be opened" in record.getMessage()]
    assert len(said) == 1, [record.getMessage() for record in lines.records]
    assert said[0].split("could not be opened: ", 1)[1].strip()
    assert "holiday" not in said[0] and str(tmp_path) not in said[0]


def test_settings_that_cannot_be_read_say_why_and_name_no_file(tmp_path, lines):
    unreadable = tmp_path / "my private holiday.mp4"
    unreadable.write_bytes(b"not a video at all" * 64)

    assert mc_plus_attached.settings_of_video(unreadable) is None

    said = [record.getMessage() for record in lines.records
            if "a video's settings could not be read" in record.getMessage()]
    assert len(said) == 1 and "holiday" not in said[0]


@pytest.mark.parametrize("error, said", [
    (OSError("[Errno 2] No such file or directory: 'C:\\\\Users\\\\me\\\\fox.mp4'"),
     "OSError: [Errno 2] No such file or directory: '…'"),
    (UnicodeDecodeError("utf-8", b"\x89", 0, 1, "invalid start byte"),
     "UnicodeDecodeError: '…' codec can't decode byte 0x89 in position 0: invalid start byte"),
    (ValueError(), "ValueError"),
])
def test_why_keeps_the_words_and_leaves_out_what_is_quoted(error, said):
    assert mc_llm_video.why(error) == said
