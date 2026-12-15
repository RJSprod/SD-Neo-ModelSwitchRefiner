"""A video in a conversation: a clip of it, cut to what the model reads.

Qwen 3.5 and Qwen4 read video (their projector is Qwen3-VL's,
``qwen3vl_merger``), and llama.cpp b13007 serves it: a chat message may carry
an ``input_video`` part, and llama-server reads it with ffmpeg beside itself
(:mod:`mc_llm_ffmpeg`), sampling **two frames a second**, putting each pair of
frames through the vision tower as one group with ``<x.x seconds>`` before it
(``tools/mtmd/mtmd-helper.cpp``, the ``QWEN3VL`` template). A group costs what
one still of its size costs, so a video's price is its pairs times a still's.

So a video is never sent as the file somebody picked. The part they chose is
cut here, once, into the shape llama.cpp would make of it anyway:

* **two frames a second**, so llama.cpp samples every one of them and nothing
  is decoded twice;
* **at the size the model is shown**, the stills' 640-pixel cap
  (:data:`mc_llm_attachments.VISION_MAX_SIDE`) put through llama.cpp's own
  ``smart_resize`` (:func:`frame_size`), so its decoder resizes nothing;
* **upright and square-pixelled**, a phone's rotation and an anamorphic
  source's pixel shape taken in, as a player shows them;
* **as an MJPEG AVI**, because an AVI header gives ffprobe the frame count and
  the length at the stream's own level, which llama.cpp reads to size the
  frames (an MKV gives neither there, and the size check is then skipped);
* **twenty seconds by default, a minute at most**: a minute of a 16:9 video is
  about 11,800 tokens (608 by 320, llama.cpp's limit on a whole video taking
  it under the 640-pixel cap), twenty seconds about 4,500.

What a conversation keeps is a **picture**: a contact sheet of the clip -- six
of its frames and a line saying how long it is -- under the name every picture
in a thread has (:mod:`mc_llm_attachments`), with the clip and a few numbers
about it beside it under the same name (``<hash>.avi``, ``<hash>.json``). So
the transcript shows the sheet where a picture would be; the thread's *last
picture or every picture* counts a video as one picture (2026-12-09: "yes to
all"); a branch, an edit and a window treat it as the picture it is; and a
request reads the clip back off disk, as it reads a picture back, at the one
moment it is sent (:func:`request_url`).

**Since 2026-12-10 a clip reaches any model that reads pictures.** Where it
cannot go as a video -- a projector that reads pictures only, no ffmpeg, or a
llama-server that could not read one -- it goes as **its frames**, pictures
every vision model reads (:func:`way`, :func:`frame_parts`; the user: "I think
we need a converter to convert first so that we can allow the LLM to read
images"). Every frame of a clip is a whole JPEG in its AVI, its time in the
video in its corner (:func:`stamp`), so the conversion is a read of the clip's
packets: nothing is decoded, and nothing beside llama-server is run. Up to
:data:`FRAMES_MOST` go, every one of a short clip and as many spread evenly over
a longer one, after a line saying what they are. Only a model shown no pictures
at all is refused a video (:func:`refusal`).

A clip is cut from a **source**: a file uploaded from the page
(:func:`receive`), or one already on this machine, such as WanGP's video
(:func:`adopt_file`). A source is kept in the LLM data folder's cache for a
day at most and removed as soon as its clip has been sent.

**Since 2026-12-09 a video is seen once.** It is no part of a thread's *last
picture or every picture* any more (the user: "Video takes up more space, I
never want it to be apart of that list"): the model is shown a clip with the
message it goes with and that message's reply, and after that it has what it
wrote down about it (:mod:`mc_llm_video_descriptions`, :mod:`mc_llm_media`).
So that what it writes down keeps the video's own times, every frame of a clip
cut since then carries its time **in the source video** in its top-left corner
(:func:`stamp`), like a camcorder's clock -- llama.cpp's own ``<x.x seconds>``
count from the clip's start, which is not the video's time for a trimmed part.
And a source is fingerprinted by its bytes (``Source.digest``), so the same
video, uploaded again or found in WanGP's folder, is known for the same video
whatever its name or folder (:func:`identity`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import math
import secrets
import shutil
import struct
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

FPS = 2
"""Frames a second in a clip: what llama.cpp's Qwen3-VL template samples at
(``mtmd_video_config_init``: ``cfg.fps = 2.0f``)."""

MAX_SIDE = 640
"""The longest side a clip's frames may have before llama.cpp's own sizing:
the stills' cap, :data:`mc_llm_attachments.VISION_MAX_SIDE`, for the same
reasons (a pose, an outfit, a movement -- never a face to identify)."""

MAX_SECONDS = 60.0
"""The longest clip. A minute of a 16:9 video is about 11,800 tokens."""

DEFAULT_SECONDS = 20.0
"""How long the trimmer's choice starts: twenty seconds (2026-12-09), or the
whole video when it is shorter."""

MIN_SECONDS = 1.0
"""The shortest clip: two frames, one pair. llama.cpp sizes a one-frame video
as if it had none (``smart_resize`` counts the whole video's frames in pairs,
rounding half a pair to none) and gives its frame the least a video may have:
96 by 64 for a 16:9 video, which shows the model nothing."""

QUALITY = 3
"""The JPEG quantiser every frame is written at (``qmin`` = ``qmax``, which is
what pins it for ffmpeg's MJPEG encoder: its ``qscale`` option is not read
through PyAV). Near-lossless at this size; a frame is about 30 to 50 KB."""

FACTOR = 32
"""Pixels per token side for a Qwen3-VL projector: a 16-pixel patch, merged
two by two (``clip.vision.patch_size`` times ``clip.vision.spatial_merge_size``),
read from the projector when it says (:func:`factor_of`)."""

MIN_PIXELS = 4096
MAX_PIXELS = 25_165_824
"""llama.cpp's bounds for a video's frames, over all of them
(``get_video_frame_size``: Qwen3VLVideoProcessor's ``shortest_edge`` and
``longest_edge``)."""

MIN_FRAMES = 4
MAX_FRAMES = 768
"""llama.cpp's clamp on the frames it samples (``mtmd_video_config_init``)."""

STAMP_TOKENS = 6
"""What ``<12.5 seconds>`` before each pair of frames costs, about."""

WRAP_TOKENS = 2
"""``<|vision_start|>`` and ``<|vision_end|>`` around the whole video."""

PROJECTOR_TYPES = ("qwen3vl_merger",)
"""The projectors llama.cpp reads video with as the model was trained to: its
``QWEN3VL`` template. Any other vision model would be shown a video as a row of
separate pictures at a cost nobody can bound, so it is not offered one."""

SHEET_WIDTH = 640
"""The contact sheet's width: the stills' cap, so a sheet sent as a picture
(the model running cannot read video) is sent as any picture is."""

SHEET_FRAMES = 6
"""Frames on a contact sheet: three across, two down."""

SHEET_BAR = 40
"""The height of the sheet's line saying it is a video and how long."""

VIDEO = "video"
FRAMES = "frames"
"""How a clip reaches the model running (:func:`way`): as llama.cpp's video, or as
its frames, pictures any vision model reads."""

FRAMES_MOST = 20
"""The most of a clip's frames sent as pictures: every frame of a clip of ten
seconds or less (two a second), and twenty spread evenly over a longer one. A
picture costs what a still costs (:data:`prompt_master.chat.prompt.IMAGE_TOKENS`),
so twenty are about 6,000 tokens of the conversation -- about what a minute of
video costs as a video."""

FRAMES_NOTE_TOKENS = 40
"""What the line before a clip's frames costs, about."""

FRAMES_NOTE = "[The video"
"""How the line before a clip's frames begins (:func:`frame_parts`): how a request's
frames are told from its pictures (:func:`frames_in`)."""

MAX_SOURCE_BYTES = 1024 ** 3
"""The largest upload kept as a source: a gibibyte, a few minutes of a phone's
1080p. Counted as it arrives and refused past it, before it is all on disk."""

SOURCE_TTL = 86400.0
"""How long a source or a cut clip not yet sent is kept: a day, as a staged
picture is (:data:`mc_llm_attachment_staging.STAGING_TTL`)."""

MAX_SOURCES = 3
"""How many sources a page may have waiting at once. Oldest first past it: a
source is a whole video, and a gibibyte at most."""

STAGING_DIRNAME = "video-staging"
"""The folder in the LLM data folder's cache that sources and cut clips wait
in, each in a folder of its own."""

MIME = "video/x-msvideo"
CLIP_SUFFIX = ".avi"
META_SUFFIX = ".json"
META_VERSION = 1

CLIP_NAME = "clip.avi"
SHEET_NAME = "sheet.jpg"
SOURCE_NAME = "source"


class VideoError(RuntimeError):
    """A video that will not be used, with the sentence to show for it."""


# --------------------------------------------------------------------------- #
# What a clip costs, the way llama.cpp sizes it
# --------------------------------------------------------------------------- #


def _nearbyint(value: float) -> int:
    """C's ``nearbyint`` under the default rounding: half to even, as Python's."""
    return int(round(value))


def smart_resize(width: int, height: int, frames: int, factor: int = FACTOR) -> tuple[int, int]:
    """The size llama.cpp gives every frame of a video of ``frames`` frames.

    ``mtmd_image_preprocessor_qwen3vl::smart_resize`` with its video arguments
    (``tools/mtmd/mtmd-image.cpp``, b13007), line for line: each side to the
    nearest multiple of ``factor``, then the whole video into
    :data:`MIN_PIXELS` .. :data:`MAX_PIXELS`.
    """
    factor = max(int(factor), 1)
    h, w = float(max(int(height), 1)), float(max(int(width), 1))
    frames = max(int(frames), 1)
    if h < factor or w < factor:
        scale = max(factor / h, factor / w)
        h, w = float(int(h * scale)), float(int(w * scale))
    t_bar = _nearbyint(frames / 2) * 2
    h_bar = _nearbyint(h / factor) * factor
    w_bar = _nearbyint(w / factor) * factor
    if t_bar * h_bar * w_bar > MAX_PIXELS:
        beta = math.sqrt(frames * h * w / MAX_PIXELS)
        h_bar = int(math.floor(h / beta / factor)) * factor
        w_bar = int(math.floor(w / beta / factor)) * factor
    elif t_bar * h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (frames * h * w))
        h_bar = int(math.ceil(h * beta / factor)) * factor
        w_bar = int(math.ceil(w * beta / factor)) * factor
    return max(factor, w_bar), max(factor, h_bar)


def fitted(width: float, height: float, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """A picture of this shape with its longest side at most ``max_side``."""
    width, height = max(float(width), 1.0), max(float(height), 1.0)
    scale = min(1.0, max_side / max(width, height))
    return max(int(round(width * scale)), 1), max(int(round(height * scale)), 1)


def frame_size(width: float, height: float, frames: int,
               factor: int = FACTOR) -> tuple[int, int]:
    """The size a clip's frames are written at: shown at no more than
    :data:`MAX_SIDE`, then llama.cpp's sizing until it changes nothing.

    llama.cpp sizes a clip's frames again when it reads them; written at a size
    its sizing leaves as it is, they are read exactly as they are written. One
    pass settles every clip this cuts -- checked for every side up to
    :data:`MAX_SIDE` and every count from 2 to 120 frames -- and the passes
    after it are a guard for a sizing that one day does not.
    """
    size = fitted(width, height)
    for _ in range(4):
        settled = smart_resize(size[0], size[1], frames, factor)
        if settled == size:
            break
        size = settled
    return size


def sampled(frames: int) -> int:
    """How many of a clip's frames llama.cpp samples: every one, at two a second,
    within its clamp (``mtmd_video_config_init``)."""
    frames = max(int(frames), 0)
    return min(min(max(frames, MIN_FRAMES), MAX_FRAMES), frames)


def tokens(width: int, height: int, frames: int, factor: int = FACTOR) -> int:
    """What a clip of ``frames`` frames at ``width`` by ``height`` costs a prompt.

    Each pair of frames is one group of the vision tower's tokens at the size
    llama.cpp reads them at, with its timestamp before it; the whole video is
    wrapped once. Exact for the frames, about right for the words around them.
    """
    count = sampled(frames)
    if count <= 0:
        return 0
    width, height = smart_resize(width, height, count, factor)
    per_pair = (width // factor) * (height // factor)
    return math.ceil(count / 2) * (per_pair + STAMP_TOKENS) + WRAP_TOKENS


def frames_for(seconds: float) -> int:
    """How many frames a clip of ``seconds`` has: two a second, and two at
    least (:data:`MIN_SECONDS`)."""
    return max(2, int(round(max(float(seconds), 0.0) * FPS)))


def estimate(width: float, height: float, seconds: float, factor: int = FACTOR,
             how: str = VIDEO) -> dict:
    """What a clip of ``seconds`` from a video shown at ``width`` by ``height``
    would be: its frames, their size and its tokens -- as a video, or as its
    frames (``how``, :func:`way`), with how many of them go. The trimmer's line."""
    count = frames_for(min(float(seconds), MAX_SECONDS))
    size = frame_size(width, height, count, factor)
    if how == FRAMES:
        return {"frames": count, "width": size[0], "height": size[1],
                "pictures": len(frames_sent(count)), "tokens": frames_tokens(count)}
    return {"frames": count, "width": size[0], "height": size[1],
            "tokens": tokens(size[0], size[1], count, factor)}


def frames_sent(frames: int, most: int = FRAMES_MOST) -> list:
    """Which of a clip's ``frames`` go as pictures, by their place: every one up to
    ``most``, else ``most`` spread evenly, the first and the last among them."""
    count = max(int(frames or 0), 0)
    most = max(int(most or 0), 1)
    if count <= most:
        return list(range(count))
    if most == 1:
        return [0]
    return sorted({int(round(at * (count - 1) / (most - 1))) for at in range(most)})


def frames_tokens(frames: int) -> int:
    """What a clip of ``frames`` costs sent as its frames: a still's price for each
    picture, and the line before them."""
    from prompt_master.chat.prompt import IMAGE_TOKENS

    count = len(frames_sent(frames))
    return count * IMAGE_TOKENS + FRAMES_NOTE_TOKENS if count else 0


# --------------------------------------------------------------------------- #
# Whether the model running can read a video
# --------------------------------------------------------------------------- #


def _projector_metadata(projector) -> dict:
    if not projector:
        return {}
    try:
        import mc_gguf

        found = mc_gguf.describe(projector)
    except Exception:
        logger.debug("Model Chain: could not read the vision projector's header", exc_info=True)
        return {}
    return dict(getattr(found, "metadata", None) or {})


def projector_type(projector) -> str:
    """The projector's type as llama.cpp reads it, or ``""``."""
    metadata = _projector_metadata(projector)
    return str(metadata.get("clip.vision.projector_type")
               or metadata.get("clip.projector_type") or "")


def reads_video(projector) -> bool:
    """Whether a projector is one llama.cpp reads video with: Qwen3-VL's."""
    return projector_type(projector) in PROJECTOR_TYPES


def factor_of(projector) -> int:
    """Pixels per token side for this projector: its patch, merged. 32 unless it says."""
    metadata = _projector_metadata(projector)
    try:
        patch = int(metadata.get("clip.vision.patch_size") or 0)
        merge = int(metadata.get("clip.vision.spatial_merge_size") or 0)
    except (TypeError, ValueError):
        return FACTOR
    return patch * merge if patch > 0 and merge > 0 else FACTOR


def _configuration(configuration=None):
    if configuration is not None:
        return configuration
    import mc_llm_runtime

    return mc_llm_runtime.config()


def refusal(configuration=None) -> str:
    """Why a video cannot be sent to the model as it is set up, or ``""``.

    Only a model shown no pictures at all is refused one (2026-12-10): a model
    that reads pictures but not video, or a llama-server without ffmpeg, is sent
    the clip's frames (:func:`way`).
    """
    try:
        configuration = _configuration(configuration)
        projector = getattr(configuration, "mmproj", None)
    except Exception:
        logger.debug("Model Chain: could not read the vision configuration", exc_info=True)
        return "The language model's setup could not be read."
    if projector is None:
        return ("The model running has no vision projector, so a video cannot be sent "
                "to it. Choose one in Setup.")
    return ""


_refused: dict = {}
"""The projectors whose llama-server could not read a video this session, with the
sentence for it: a clip goes to them as its frames until Forge starts again."""


def frames_reason(configuration=None) -> str:
    """Why a clip goes to the model running as its frames rather than as a video,
    or ``""`` when it goes as a video. Never a refusal: any model that reads
    pictures reads a clip's frames."""
    try:
        configuration = _configuration(configuration)
        projector = getattr(configuration, "mmproj", None)
    except Exception:
        logger.debug("Model Chain: could not read the vision configuration", exc_info=True)
        return "The language model's setup could not be read."
    if projector is None:
        return ""
    if not reads_video(projector):
        return ("The model running reads pictures but not video, so a clip goes as its "
                "frames.")
    said = _refused.get(str(projector))
    if said:
        return said
    import mc_llm_ffmpeg

    if not mc_llm_ffmpeg.find().ready:
        return ("ffmpeg is not installed, so a clip goes as its frames. To send it as a "
                "video, install ffmpeg under LLM Studio → Setup → Advanced → Video."
                if mc_llm_ffmpeg.downloadable() else
                "ffmpeg is not on the PATH, so a clip goes as its frames.")
    return ""


def way(configuration=None) -> str:
    """How a clip reaches the model running: :data:`VIDEO`, :data:`FRAMES`, or ``""``
    for a model shown no pictures at all (:func:`refusal` says why)."""
    if refusal(configuration):
        return ""
    return FRAMES if frames_reason(configuration) else VIDEO


def readable(configuration=None) -> bool:
    """Whether a clip sent now goes as llama.cpp's video (:func:`way`)."""
    return way(configuration) == VIDEO


def sendable(configuration=None) -> bool:
    """Whether a clip can be sent now at all: as a video or as its frames."""
    return way(configuration) in (VIDEO, FRAMES)


def note_refused(configuration=None) -> bool:
    """The running llama-server could not read a video: clips go to it as their
    frames from now on. True the first time for this projector."""
    try:
        projector = getattr(_configuration(configuration), "mmproj", None)
    except Exception:
        return False
    if projector is None:
        return False
    first = str(projector) not in _refused
    _refused[str(projector)] = ("llama-server could not read a video earlier, so a clip "
                                "goes as its frames until Forge starts again.")
    return first


def capability(configuration=None) -> dict:
    """What a page needs before it offers a video: whether, why not, and the
    numbers its trimmer estimates with."""
    said = refusal(configuration)
    factor = FACTOR
    if not said:
        try:
            factor = factor_of(_configuration(configuration).mmproj)
        except Exception:
            factor = FACTOR
    how = "" if said else way(configuration)
    from prompt_master.chat.prompt import IMAGE_TOKENS

    return {"readable": not said, "reason": said, "way": how,
            "frames_reason": frames_reason(configuration) if how == FRAMES else "",
            "frames_most": FRAMES_MOST, "still_tokens": IMAGE_TOKENS,
            "note_tokens": FRAMES_NOTE_TOKENS, "factor": factor, "fps": FPS,
            "max_side": MAX_SIDE, "max_seconds": MAX_SECONDS,
            "default_seconds": DEFAULT_SECONDS, "min_seconds": MIN_SECONDS,
            "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
            "min_frames": MIN_FRAMES, "max_frames": MAX_FRAMES,
            "stamp_tokens": STAMP_TOKENS, "wrap_tokens": WRAP_TOKENS,
            "max_source_bytes": MAX_SOURCE_BYTES}


# --------------------------------------------------------------------------- #
# Sources: a video waiting to be cut
# --------------------------------------------------------------------------- #


@dataclass
class Source:
    """A video a clip can be cut from, and how it is shown."""

    token: str
    path: Path
    seconds: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    folder: Path | None = None
    """The staging folder this source lives in, removed with it; ``None`` for a
    file that is somebody else's (WanGP's video), which is never removed."""
    created: float = field(default_factory=time.time)
    scope: str = ""
    digest: str = ""
    """SHA-256 of the source's bytes: which video this is, whatever its name or
    folder (:func:`identity`). Taken as an upload arrives, and read through once
    for a file already on this machine."""

    def describe(self) -> dict:
        return {"source": self.token, "seconds": round(self.seconds, 3),
                "width": self.width, "height": self.height, "fps": round(self.fps, 3)}


_guard = threading.Lock()
_sources: dict[str, Source] = {}


def staging_root() -> Path:
    """Where sources and cut clips wait: the LLM data folder's cache. Creates nothing."""
    import mc_llm_paths

    return Path(mc_llm_paths.app_paths().cache) / STAGING_DIRNAME


def _new_folder() -> Path:
    folder = staging_root() / secrets.token_hex(12)
    folder.mkdir(parents=True, exist_ok=False)
    return folder


class Upload:
    """An uploaded video arriving: written to disk as it comes, and counted.

    An upload past :data:`MAX_SOURCE_BYTES` is refused at the chunk that
    passes it, before the rest arrives. :meth:`finish` probes the file: one
    that is not a video somebody can play is refused in a sentence, and
    nothing is kept. Any way out but a source removes the folder.
    """

    def __init__(self, scope: str = ""):
        sweep()
        self.scope = str(scope or "")
        self.folder = _new_folder()
        self.path = self.folder / SOURCE_NAME
        self.written = 0
        self._hash = hashlib.sha256()
        self._handle = self.path.open("wb")

    def write(self, chunk) -> None:
        if not chunk:
            return
        self.written += len(chunk)
        if self.written > MAX_SOURCE_BYTES:
            self.abandon()
            raise VideoError("That video is larger than 1 GB. Choose a shorter one, or a "
                             "smaller copy of it.")
        self._hash.update(chunk)
        self._handle.write(chunk)

    def finish(self) -> Source:
        self._handle.close()
        try:
            if self.written == 0:
                raise VideoError("That file was empty.")
            return _register(self.path, self.folder, self.scope, self._hash.hexdigest())
        except BaseException:
            self.abandon()
            raise

    def abandon(self) -> None:
        try:
            self._handle.close()
        except OSError:
            pass
        shutil.rmtree(self.folder, ignore_errors=True)


def receive(chunks, scope: str = "") -> Source:
    """Keep an uploaded video as a source, from its bytes as they arrive
    (``chunks``, an iterable of byte strings). See :class:`Upload`."""
    upload = Upload(scope)
    try:
        for chunk in chunks:
            upload.write(chunk)
    except BaseException:
        upload.abandon()
        raise
    return upload.finish()


def adopt_file(path, scope: str = "") -> Source:
    """A video already on this machine, as a source. The file is read, never
    moved, copied or removed."""
    found = Path(path)
    if not found.is_file():
        raise VideoError("That video is not there any more.")
    sweep()
    return _register(found, None, scope, digest_of(found))


HASH_CHUNK = 1024 * 1024


def digest_of(path) -> str:
    """SHA-256 of a file's bytes, read through once; ``""`` when it cannot be read."""
    found = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
                found.update(chunk)
    except OSError:
        return ""
    return found.hexdigest()


def _register(path: Path, folder: Path | None, scope: str, digest: str = "") -> Source:
    shown = probe(path)
    source = Source(token=secrets.token_urlsafe(18), path=path, seconds=shown["seconds"],
                    width=shown["width"], height=shown["height"], fps=shown["fps"],
                    folder=folder, scope=str(scope or ""), digest=str(digest or ""))
    with _guard:
        _sources[source.token] = source
        mine = sorted((found for found in _sources.values() if found.scope == source.scope),
                      key=lambda found: found.created)
        for old in mine[:max(len(mine) - MAX_SOURCES, 0)]:
            _forget_source_locked(old.token)
    return source


def source(token: str) -> Source | None:
    with _guard:
        return _sources.get(str(token or ""))


def discard_source(token: str) -> bool:
    """Remove a source nobody will cut from. Its folder goes with it."""
    with _guard:
        return _forget_source_locked(str(token or ""))


def _forget_source_locked(token: str) -> bool:
    found = _sources.pop(token, None)
    if found is None:
        return False
    if found.folder is not None:
        shutil.rmtree(found.folder, ignore_errors=True)
    return True


def sweep() -> int:
    """Remove sources and unsent clips older than :data:`SOURCE_TTL`.

    Sources this process knows, and folders on disk it does not -- a restart
    forgets every source, and their folders would otherwise wait for ever.
    """
    now = time.time()
    removed = 0
    with _guard:
        for token in [token for token, found in _sources.items()
                      if now - found.created > SOURCE_TTL]:
            removed += _forget_source_locked(token)
        held = {str(found.folder) for found in _sources.values() if found.folder is not None}
    try:
        folders = list(staging_root().iterdir())
    except OSError:
        return removed
    for folder in folders:
        try:
            old = now - folder.stat().st_mtime > SOURCE_TTL
        except OSError:
            continue
        if folder.is_dir() and old and str(folder) not in held:
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    return removed


def reset() -> None:
    """Forget every source and remove their folders, what records said about
    their clips, the frames read off clips and the servers that could not read a
    video. For the tests."""
    with _guard:
        for token in list(_sources):
            _forget_source_locked(token)
    forget_metas()
    _refused.clear()
    with _encoded_guard:
        _framed.clear()


# --------------------------------------------------------------------------- #
# Reading a video
# --------------------------------------------------------------------------- #


def open_to_read(path):
    """``av.open`` for reading a video, whatever its metadata holds.

    PyAV decodes every metadata value of a file as UTF-8 when it opens it, and
    raises at the first that is not. WanGP with *Embed Source Images* on writes
    the pictures a video was made from into an MP4's metadata as their own bytes
    (its ``EMBEDDED_IMAGES`` tag, a PNG's first byte 0x89), so every such video
    was refused as one "this machine cannot read" (2026-12-14). A value that is
    not text is read with the bad bytes replaced; nothing read here uses it."""
    import av

    return av.open(str(path), metadata_errors="replace")


def why(error) -> str:
    """What a failure to read a video says, for the log: its type and its words,
    with anything quoted in them -- a file's name, a path -- left out."""
    words = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", str(error or ""))
    words = " ".join(words.split())[:200]
    return f"{type(error).__name__}: {words}" if words else type(error).__name__


def _refused_because(error, what: str) -> None:
    logger.info("Model Chain: LLM conversation — a video %s: %s", what, why(error))


def _open(path: Path):
    try:
        import av  # noqa: F401
    except ImportError:
        raise VideoError("Videos need PyAV, which Forge installs; it could not be imported.")
    try:
        container = open_to_read(path)
    except Exception as error:
        _refused_because(error, "could not be opened")
        raise VideoError("That file is not a video this machine can read.")
    if not container.streams.video:
        container.close()
        raise VideoError("That file has no video in it.")
    return container


def _seconds_of(container, stream) -> float:
    for value, base in ((stream.duration, stream.time_base),
                        (container.duration, Fraction(1, 1_000_000))):
        try:
            if value:
                return max(float(value * base), 0.0)
        except (TypeError, ValueError):
            continue
    return 0.0


def _rate_of(stream) -> float:
    for rate in (stream.average_rate, stream.guessed_rate, stream.base_rate):
        try:
            if rate and float(rate) > 0:
                return float(rate)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    return 0.0


def _aspect_of(stream) -> float:
    """The shape of a video's pixels, wide over tall: 1 for square ones.

    Read off the stream: PyAV's frames carry no ``sample_aspect_ratio``.
    """
    for owner in (stream, getattr(stream, "codec_context", None)):
        try:
            aspect = float(getattr(owner, "sample_aspect_ratio", 0) or 0)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if aspect > 0 and math.isfinite(aspect):
            return aspect
    return 1.0


def _shown_size(frame, aspect: float = 1.0) -> tuple[float, float]:
    """A frame's size as a player shows it: its pixels' shape (``aspect``, from
    :func:`_aspect_of`) and its rotation taken in."""
    width, height = float(frame.width), float(frame.height)
    if aspect > 0 and aspect != 1.0:
        width *= aspect
    if _quarter_turns(frame) % 2:
        width, height = height, width
    return width, height


def _quarter_turns(frame) -> int:
    """How many quarter turns counter-clockwise the frame is shown at."""
    try:
        rotation = float(getattr(frame, "rotation", 0) or 0)
    except (TypeError, ValueError):
        return 0
    return int(round(rotation / 90.0)) % 4


def _upright(frame, aspect: float = 1.0):
    """A decoded frame as a picture, as a player shows it."""
    from PIL import Image

    picture = frame.to_image()
    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    width, height = _shown_size(frame, aspect)
    turns = _quarter_turns(frame)
    if turns:
        # Counter-clockwise, as the display matrix says and ffmpeg's own
        # autorotate turns it.
        picture = picture.transpose({1: Image.Transpose.ROTATE_90,
                                     2: Image.Transpose.ROTATE_180,
                                     3: Image.Transpose.ROTATE_270}[turns])
    wanted = (max(int(round(width)), 1), max(int(round(height)), 1))
    if picture.size != wanted:
        picture = picture.resize(wanted, Image.Resampling.BICUBIC)
    return picture


def first_picture(path):
    """A video's first frame as a player shows it (a PIL picture), or ``None`` when it
    cannot be read: what the @video list shows for it (2026-12-10: "can we get first
    frames as the thumb on @video so i can see what?"). Decodes that frame, no more."""
    try:
        container = _open(Path(path))
    except VideoError:
        return None
    try:
        stream = container.streams.video[0]
        frame = next(container.decode(stream), None)
        return _upright(frame, _aspect_of(stream)) if frame is not None else None
    except Exception:
        logger.debug("Model Chain: a video's first frame could not be read", exc_info=True)
        return None
    finally:
        container.close()


def first_frame(sheet) -> bytes | None:
    """A kept clip's first frame, by the clip's sheet beside it: the JPEG its AVI
    holds, read off with nothing decoded. ``None`` for a picture, or a clip that
    cannot be read."""
    clip = Path(sheet).with_suffix(CLIP_SUFFIX)
    try:
        import av

        with open_to_read(clip) as container:
            stream = container.streams.video[0]
            for packet in container.demux(stream):
                if packet.size:
                    found = bytes(packet)
                    return found if found[:2] == b"\xff\xd8" else None
    except Exception:
        logger.debug("Model Chain: a clip's first frame could not be read", exc_info=True)
    return None


def probe(path) -> dict:
    """A video's length, rate and size as shown. Decodes its first frame, no more."""
    container = _open(Path(path))
    try:
        stream = container.streams.video[0]
        seconds = _seconds_of(container, stream)
        rate = _rate_of(stream)
        width, height = float(stream.codec_context.width or 0), float(
            stream.codec_context.height or 0)
        try:
            first = next(container.decode(stream), None)
        except Exception:
            first = None
        if first is None:
            raise VideoError("That video has no frame this machine can decode.")
        width, height = _shown_size(first, _aspect_of(stream))
        if seconds <= 0 and rate > 0:
            frames = int(getattr(stream, "frames", 0) or 0)
            seconds = frames / rate if frames else 0.0
    except VideoError:
        raise
    except Exception as error:
        _refused_because(error, "could not be read")
        raise VideoError("That file is not a video this machine can read.")
    finally:
        container.close()
    if width < 2 or height < 2:
        raise VideoError("That video has no size.")
    return {"seconds": seconds, "width": int(round(width)), "height": int(round(height)),
            "fps": rate}


# --------------------------------------------------------------------------- #
# Cutting a clip
# --------------------------------------------------------------------------- #


@dataclass
class Clip:
    """A cut clip waiting to be sent: its folder, and what it is."""

    folder: Path
    seconds: float
    frames: int
    width: int
    height: int
    tokens: int
    start: float
    end: float
    source_seconds: float
    preview: str = ""
    """The contact sheet as a ``data:`` URL, for the composer's chip."""
    source_digest: str = ""
    """The source's fingerprint (``Source.digest``): with the clip's start and
    frames, which part of which video this is (:func:`identity`)."""
    clock: bool = False
    """Whether every frame carries its time in the source video (:func:`stamp`)."""

    @property
    def clip(self) -> Path:
        return self.folder / CLIP_NAME

    @property
    def sheet(self) -> Path:
        return self.folder / SHEET_NAME

    def meta(self) -> dict:
        found = {"kind": "video", "version": META_VERSION, "fps": FPS,
                 "seconds": round(self.seconds, 3), "frames": self.frames,
                 "width": self.width, "height": self.height, "tokens": self.tokens,
                 "start": round(self.start, 3), "end": round(self.end, 3),
                 "source_seconds": round(self.source_seconds, 3)}
        if self.source_digest:
            found["source"] = self.source_digest
        if self.clock:
            found["clock"] = True
        return found

    def describe(self) -> dict:
        found = self.meta()
        found["preview"] = self.preview
        return found


def span(start, end, seconds: float) -> tuple[float, float]:
    """A chosen range made one a clip can be cut to: inside the video, at least
    :data:`MIN_SECONDS` and at most :data:`MAX_SECONDS` long."""
    try:
        start = float(start)
    except (TypeError, ValueError):
        start = 0.0
    try:
        end = float(end)
    except (TypeError, ValueError):
        end = start + DEFAULT_SECONDS
    if not math.isfinite(start):
        start = 0.0
    if not math.isfinite(end):
        end = start + DEFAULT_SECONDS
    seconds = max(float(seconds or 0.0), 0.0)
    if seconds > 0:
        start = min(max(start, 0.0), max(seconds - MIN_SECONDS, 0.0))
        end = min(max(end, start + MIN_SECONDS), seconds)
    else:
        start = max(start, 0.0)
        end = max(end, start + MIN_SECONDS)
    end = min(end, start + MAX_SECONDS)
    return start, end


def cut(found: Source, start, end, factor: int = FACTOR, cancel=None,
        on_progress=None) -> Clip:
    """Cut ``start`` .. ``end`` of a source into a clip: frames, sheet and numbers.

    Decoded from the keyframe before ``start`` to ``end`` and no further, the
    frame nearest each half second taken, upright and sized; written as an
    MJPEG AVI at two frames a second, with a contact sheet beside it. Into a
    folder of its own in the staging folder; :func:`keep` puts it with the
    thread's pictures when the message is sent.
    """
    start, end = span(start, end, found.seconds)
    wanted = frames_for(end - start)
    targets = [start + index / FPS for index in range(wanted)]
    tolerance = 0.5 / max(found.fps, FPS * 2)
    pictures = []
    container = _open(found.path)
    try:
        stream = container.streams.video[0]
        aspect = _aspect_of(stream)
        try:
            stream.thread_type = "AUTO"
        except Exception:
            pass
        if start > 0 and stream.time_base:
            try:
                container.seek(int(start / stream.time_base), stream=stream, backward=True,
                               any_frame=False)
            except Exception:
                container.seek(0)
        index = 0
        last = None
        for frame in container.decode(stream):
            if cancel is not None and cancel.is_set():
                raise VideoError("Cancelled.")
            moment = frame.time
            if moment is None:
                continue
            while index < wanted and moment >= targets[index] - tolerance:
                if last is None or last[0] is not frame:
                    last = (frame, _upright(frame, aspect))
                pictures.append(last[1])
                index += 1
                if on_progress is not None:
                    on_progress(0.8 * index / wanted)
            if index >= wanted or moment > end + 1.0:
                break
    except VideoError:
        raise
    except Exception:
        logger.warning("Model Chain: a video could not be decoded", exc_info=True)
        raise VideoError("That video could not be decoded at that point.")
    finally:
        container.close()
    if not pictures:
        raise VideoError("No frame of that video could be read between those times.")
    if len(pictures) == 1:
        # A video shorter than a second: its frame twice, so llama.cpp reads one
        # pair at the clip's size rather than a frame at its least (MIN_SECONDS).
        pictures.append(pictures[0])
    shown = pictures[0].size
    width, height = frame_size(shown[0], shown[1], len(pictures), factor)
    # Sized once, then each frame stamped with its time in the video at the size
    # the model reads it: the sheet is drawn from the same frames.
    pictures = stamped(pictures, start, width, height)
    folder = _new_folder()
    try:
        _write_clip(folder / CLIP_NAME, pictures, width, height)
        if on_progress is not None:
            on_progress(0.95)
        clip = Clip(folder=folder, seconds=len(pictures) / FPS, frames=len(pictures),
                    width=width, height=height,
                    tokens=tokens(width, height, len(pictures), factor), start=start,
                    end=start + len(pictures) / FPS, source_seconds=found.seconds,
                    source_digest=str(getattr(found, "digest", "") or ""), clock=True)
        sheet = _sheet(pictures, clip)
        (folder / SHEET_NAME).write_bytes(sheet)
        clip.preview = "data:image/jpeg;base64," + base64.b64encode(sheet).decode("ascii")
        (folder / "meta.json").write_text(json.dumps(clip.meta()), encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    if on_progress is not None:
        on_progress(1.0)
    return clip


def _write_clip(path: Path, pictures, width: int, height: int) -> None:
    import av
    from PIL import Image

    container = av.open(str(path), "w", format="avi")
    try:
        stream = container.add_stream("mjpeg", rate=FPS)
        stream.width, stream.height = int(width), int(height)
        stream.pix_fmt = "yuvj420p"
        stream.codec_context.time_base = Fraction(1, FPS)
        stream.codec_context.qmin = QUALITY
        stream.codec_context.qmax = QUALITY
        for position, picture in enumerate(pictures):
            if picture.size != (width, height):
                picture = picture.resize((width, height), Image.Resampling.LANCZOS)
            frame = av.VideoFrame.from_image(picture).reformat(format="yuvj420p")
            frame.pts = position
            frame.time_base = Fraction(1, FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def stamped(pictures, start: float, width: int, height: int) -> list:
    """The frames at the size they are written, each with its time in the video:
    frame *k* of a clip starting at ``start`` is ``start + k / FPS``.

    One decoded frame can stand at several places -- a source slower than two
    frames a second, or a clip shorter than a second -- and each place has its
    own time, so each is a copy stamped with its own; the frame is sized once."""
    from PIL import Image

    sized: dict = {}
    made = []
    for index, picture in enumerate(pictures):
        found = sized.get(id(picture))
        if found is None:
            found = picture if picture.size == (width, height) else picture.resize(
                (width, height), Image.Resampling.LANCZOS)
            sized[id(picture)] = found
        made.append(stamp(found.copy(), start + index / FPS))
    return made


STAMP_HEIGHT = 0.06
"""The clock's text, as a share of the frame's height: about 19 pixels on a
320-pixel frame, which the model reads and which covers little of the picture."""


def stamp(picture, seconds: float):
    """``picture`` with ``seconds`` -- its time in the video -- drawn in its
    top-left corner, white on a dark box, like a camcorder's clock."""
    from PIL import ImageDraw

    width, height = picture.size
    size = max(int(round(height * STAMP_HEIGHT)), 10)
    font = _font(size)
    text = _clock(seconds)
    canvas = ImageDraw.Draw(picture)
    margin = max(size // 4, 2)
    try:
        left, top, right, bottom = canvas.textbbox((0, 0), text, font=font)
    except Exception:
        left, top, right, bottom = 0, 0, len(text) * size // 2, size
    box = (margin, margin, margin + (right - left) + 2 * margin,
           margin + (bottom - top) + 2 * margin)
    canvas.rectangle(box, fill=(0, 0, 0))
    canvas.text((2 * margin - left, 2 * margin - top), text, font=font, fill=(255, 255, 255))
    return picture


def _clock(seconds: float) -> str:
    seconds = max(int(round(float(seconds))), 0)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def sheet_line(clip: Clip) -> str:
    """What the sheet's bar says: the stretch, its length and its frames."""
    length = clip.seconds
    said = (f"{length:.0f} s" if length >= 10 else f"{length:.1f} s").replace(".0 s", " s")
    where = (f"{_clock(clip.start)}-{_clock(clip.end)} of {_clock(clip.source_seconds)}"
             if clip.source_seconds > 0 else "")
    return " · ".join(part for part in (said, f"{clip.frames} frames", where) if part)


def _sheet(pictures, clip: Clip) -> bytes:
    """Six frames, three across, and a bar saying it is a video and how long."""
    import io

    from PIL import Image, ImageDraw

    count = min(SHEET_FRAMES, len(pictures))
    if count <= 1:
        chosen = [pictures[0]]
    else:
        chosen = [pictures[round(index * (len(pictures) - 1) / (count - 1))]
                  for index in range(count)]
    columns = min(3, len(chosen))
    rows = math.ceil(len(chosen) / columns)
    # The columns share the sheet's whole width: 640 is not three equal ones.
    edges = [int(round(index * SHEET_WIDTH / columns)) for index in range(columns + 1)]
    shown = chosen[0].size
    cell_height = max(int(round(SHEET_WIDTH / columns * shown[1] / max(shown[0], 1))), 1)
    sheet = Image.new("RGB", (SHEET_WIDTH, cell_height * rows + SHEET_BAR), (17, 17, 17))
    for position, picture in enumerate(chosen):
        column = position % columns
        tile = picture.resize((edges[column + 1] - edges[column], cell_height),
                              Image.Resampling.LANCZOS)
        sheet.paste(tile, (edges[column], (position // columns) * cell_height))
    canvas = ImageDraw.Draw(sheet)
    top = cell_height * rows
    middle = top + SHEET_BAR // 2
    # A play triangle drawn, not a glyph: Pillow's default font has none.
    canvas.polygon([(14, middle - 9), (14, middle + 9), (29, middle)], fill=(255, 255, 255))
    font = _font(17)
    if font is not None:
        canvas.text((40, middle), sheet_line(clip), font=font, fill=(235, 235, 235),
                    anchor="lm")
    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        pass
    except Exception:
        logger.debug("Model Chain: the scalable font could not be read", exc_info=True)
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def forget_clip(clip) -> None:
    """Remove a cut clip nobody will send."""
    folder = getattr(clip, "folder", None)
    if folder is not None:
        shutil.rmtree(folder, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Keeping a clip with a thread's pictures
# --------------------------------------------------------------------------- #


def keep(clip: Clip, character: str) -> str:
    """Put a cut clip with ``character``'s pictures. Returns the message's record.

    The sheet is the record, a picture like any other; the clip and its numbers
    go beside it under the same name, which is the hash of the clip's bytes, so
    the same clip kept twice is one set of files -- and a write retried keeps
    nothing twice. The staging folder is left for whoever staged it to remove
    once the message is saved (:func:`mc_llm_attachment_staging.consume`): a
    write that fails leaves the clip where a retry finds it.
    """
    import mc_llm_attachments

    raw = clip.clip.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()[:mc_llm_attachments.NAME_LENGTH]
    folder = mc_llm_attachments.folder(character)
    folder.mkdir(parents=True, exist_ok=True)
    sheet = folder / f"{digest}{mc_llm_attachments.SUFFIX}"
    for destination, data in ((folder / f"{digest}{CLIP_SUFFIX}", raw),
                              (folder / f"{digest}{META_SUFFIX}",
                               json.dumps(clip.meta()).encode("utf-8")),
                              (sheet, clip.sheet.read_bytes())):
        if destination.is_file():
            continue
        partial = destination.with_name(destination.name + ".part")
        partial.write_bytes(data)
        partial.replace(destination)
    return mc_llm_attachments._record(sheet)


def _video_of(recorded) -> tuple[Path, dict] | None:
    """A video record's clip and its numbers, or ``None`` for a plain picture.

    One rule for both, so a clip is sent only where it is priced as one: the
    clip beside the sheet, and numbers beside it that say they are a video's.
    A clip or its numbers taken out of the folder -- it is the user's -- and
    the message is its sheet, a picture like any other, sent and priced so.
    """
    import mc_llm_attachments

    sheet = mc_llm_attachments.locate(str(recorded or ""))
    if sheet is None:
        return None
    clip = sheet.with_suffix(CLIP_SUFFIX)
    if not clip.is_file():
        return None
    try:
        found = json.loads(sheet.with_suffix(META_SUFFIX).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(found, dict) or found.get("kind") != "video":
        return None
    return clip, found


def clip_of(recorded) -> Path | None:
    """The clip a picture record stands for, or ``None`` for a plain picture."""
    found = _video_of(recorded)
    return found[0] if found is not None else None


_metas: dict = {}
_metas_guard = threading.Lock()
META_TTL = 30.0
"""How long what a record says about its clip is remembered. A kept clip never
changes -- it is named by its bytes -- but its files are the user's to remove,
and a prompt asks after every picture of a thread several times a reply."""
METAS_KEPT = 512


def meta_of(recorded) -> dict | None:
    """What a video record says about its clip, or ``None``."""
    name = str(recorded or "")
    now = time.monotonic()
    with _metas_guard:
        held = _metas.get(name)
    if held is not None and now - held[0] < META_TTL:
        return dict(held[1]) if held[1] is not None else None
    found = _video_of(name)
    meta = found[1] if found is not None else None
    with _metas_guard:
        _metas[name] = (now, meta)
        while len(_metas) > METAS_KEPT:
            _metas.pop(next(iter(_metas)))
    return dict(meta) if meta is not None else None


def forget_metas() -> None:
    """Forget what records said about their clips. For the tests."""
    with _metas_guard:
        _metas.clear()


def identity(recorded, meta: dict | None = None) -> str:
    """Which part of which video a record's clip is, for the description library
    (:mod:`mc_llm_video_descriptions`): its source's fingerprint, where the part
    starts to the half second and how many frames it has -- the same file,
    uploaded again or found in another folder, cut to the same part, is the same
    video. A clip cut before sources were fingerprinted is known by its own bytes
    (its record's name). ``""`` for a record that is not a video's."""
    meta = meta if meta is not None else meta_of(recorded)
    if not meta:
        return ""
    source = str(meta.get("source") or "")
    if source:
        try:
            start = round(float(meta.get("start") or 0.0) * FPS) / FPS
            frames = int(meta.get("frames") or 0)
        except (TypeError, ValueError):
            start, frames = 0.0, 0
        return f"{source}:{start:.1f}:{frames}"
    # A clip cut before fingerprints, by its own record; a clip not kept yet has
    # none, and is no video the library can know.
    name = Path(str(recorded or "")).stem
    return "clip:" + name if name else ""


def planned_identity(found: Source, start, end) -> str:
    """The :func:`identity` the clip of ``start`` .. ``end`` of a source will have,
    before it is cut: what the trimmer asks the description library about. ``""``
    for a source from before sources were fingerprinted."""
    digest = str(getattr(found, "digest", "") or "")
    if not digest:
        return ""
    start, end = span(start, end, getattr(found, "seconds", 0.0))
    return identity("", {"source": digest, "start": start, "frames": frames_for(end - start)})


def span_words(meta: dict | None) -> str:
    """Where a clip is in its video, as a person reads it: ``0:20-0:40`` and, when
    it is part of a longer video, ``of 1:30``."""
    if not meta:
        return ""
    try:
        start = float(meta.get("start") or 0.0)
        end = float(meta.get("end") or start)
        whole = float(meta.get("source_seconds") or 0.0)
    except (TypeError, ValueError):
        return ""
    said = f"{_clock(start)}–{_clock(end)}"
    if whole > 0 and (start > 0.25 or end < whole - 0.75):
        said += f" of {_clock(whole)}"
    return said


def is_video(message) -> bool:
    """Whether a message's picture is a video's sheet."""
    return meta_of(getattr(message, "image_path", "") or "") is not None


def message_tokens(message, how: str | None = None) -> int | None:
    """What a message's video costs a prompt, sent as it goes now (``how``,
    :func:`way`, asked when not given): its clip as a video, its frames as
    pictures. ``None`` for a picture, and for a video sent as its sheet (a model
    shown no pictures is sent none)."""
    found = meta_of(getattr(message, "image_path", "") or "")
    if found is None:
        return None
    if how is None:
        how = way()
    try:
        if how == VIDEO:
            return max(int(found.get("tokens") or 0), 0)
        if how == FRAMES:
            return frames_tokens(int(found.get("frames") or 0))
    except (TypeError, ValueError):
        return None
    return None


# --------------------------------------------------------------------------- #
# Sending a clip
# --------------------------------------------------------------------------- #


CLIPS_KEPT = 2
"""How many clips are kept read and encoded, as :data:`mc_llm_attachments.FITTED_KEPT`
keeps pictures: the newest of a thread's is sent with every request until the
next one, and a minute's clip is several megabytes to read and encode."""

_encoded: dict = {}
_encoded_guard = threading.Lock()


def clip_url(recorded) -> str:
    """A video record's clip as the ``data:`` URL a request carries, or ``""``."""
    clip = clip_of(recorded)
    if clip is None:
        return ""
    try:
        stamp = clip.stat()
        key = (str(clip), stamp.st_mtime_ns, stamp.st_size)
        with _encoded_guard:
            cached = _encoded.get(key)
        if cached is not None:
            return cached
        url = f"data:{MIME};base64," + base64.b64encode(clip.read_bytes()).decode("ascii")
        with _encoded_guard:
            if len(_encoded) >= CLIPS_KEPT:
                _encoded.pop(next(iter(_encoded)))
            _encoded[key] = url
        return url
    except OSError:
        logger.warning("Model Chain: could not read a video clip", exc_info=True)
        return ""


def request_url(recorded, how: str | None = None) -> str:
    """What a request carries for a message's picture: the clip, for a video that
    goes as a video or as its frames (``how``, :func:`way`; the frames are read
    off it as the request is put together, :func:`as_video_parts`); else the
    picture itself, a video's sheet included."""
    import mc_llm_attachments

    if clip_of(recorded) is not None:
        if how is None:
            how = way()
        if how in (VIDEO, FRAMES):
            url = clip_url(recorded)
            if url:
                return url
    return mc_llm_attachments.data_url(recorded)


def is_video_url(url) -> bool:
    return str(url or "").strip().casefold().startswith("data:video/")


def as_video_parts(wire, how: str | None = None):
    """The request with every clip in the part the model reads it from.

    The prompt builder knows pictures only, so a clip goes into a request as a
    picture's part with a ``data:video/...`` URL; here it is given the part
    llama.cpp names for it (``input_video``) when it goes as a video, and made
    its frames when it goes as pictures (``how``, :func:`way`, asked once and only
    of a request with a clip in it; :func:`frame_parts`). Everything else is left
    as it is, and so is the list when nothing in it is a clip.
    """
    changed = False
    out = []
    for message in wire or ():
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list) or not any(_clip_part(part) for part in content):
            out.append(message)
            continue
        if how is None:
            how = way()
        parts = []
        for part in content:
            if _clip_part(part):
                url = part.get("image_url")
                url = url.get("url") if isinstance(url, dict) else url
                if how == FRAMES:
                    parts.extend(frame_parts(url))
                else:
                    parts.append({"type": "input_video", "input_video": {"url": url}})
                changed = True
            else:
                parts.append(part)
        moved = dict(message)
        moved["content"] = parts
        out.append(moved)
    return out if changed else wire


def as_frames(wire):
    """The request with every video in it as its frames: what is sent again to a
    llama-server that could not read one (mc_llm_sessions). A clip in a picture's
    part or in llama.cpp's video part alike; the list as it is when it has none."""
    changed = False
    out = []
    for message in wire or ():
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list) or not any(video_url_of(part) for part in content):
            out.append(message)
            continue
        parts = []
        for part in content:
            url = video_url_of(part)
            if url:
                parts.extend(frame_parts(url))
                changed = True
            else:
                parts.append(part)
        moved = dict(message)
        moved["content"] = parts
        out.append(moved)
    return out if changed else wire


_framed: dict = {}


def clip_frames(url) -> list:
    """The frames of a clip carried as a ``data:`` URL that go as pictures
    (:func:`frames_sent`), as JPEG bytes, in order: every frame of a clip's
    MJPEG AVI is a whole JPEG, read off its packets with nothing decoded. Empty
    for anything that is not a clip, or one that cannot be read."""
    text = str(url or "")
    if not is_video_url(text) or "," not in text:
        return []
    key = (len(text), hash(text))
    with _encoded_guard:
        cached = _framed.get(key)
    if cached is not None:
        return list(cached)
    try:
        import io

        import av

        data = base64.b64decode(text.split(",", 1)[1], validate=False)
        with av.open(io.BytesIO(data), metadata_errors="replace") as container:
            stream = container.streams.video[0]
            packets = [bytes(packet) for packet in container.demux(stream) if packet.size]
    except Exception:
        logger.warning("Model Chain: a video clip's frames could not be read", exc_info=True)
        return []
    frames = [packets[at] for at in frames_sent(len(packets))
              if packets[at][:2] == b"\xff\xd8"]
    with _encoded_guard:
        if len(_framed) >= CLIPS_KEPT:
            _framed.pop(next(iter(_framed)))
        _framed[key] = tuple(frames)
    return frames


def frame_parts(url) -> list:
    """A clip as the parts a request carries it in as pictures: a line saying what
    they are, then its frames (:func:`clip_frames`). A clip whose frames cannot be
    read is a line saying so, and no picture."""
    frames = clip_frames(url)
    if not frames:
        return [{"type": "text", "text": FRAMES_NOTE + " attached here could not be read."}]
    every = len(frames) == _frame_count(url)
    seconds = _frame_count(url) / FPS
    if every:
        said = (f"{FRAMES_NOTE}, as its {len(frames)} frames in order, two a second; each "
                "shows its time in the video at its top left.]")
    else:
        said = (f"{FRAMES_NOTE}, as {len(frames)} of its frames in order, spread over its "
                f"{seconds:g} seconds; each shows its time in the video at its top left.]")
    parts = [{"type": "text", "text": said}]
    for frame in frames:
        parts.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")}})
    return parts


def _frame_count(url) -> int:
    """A clip's frame count, off its AVI header."""
    text = str(url or "")
    try:
        encoded = text.split(",", 1)[1][:8192]
        encoded = encoded[:len(encoded) - len(encoded) % 4]
        header = avi_header(base64.b64decode(encoded, validate=False))
    except (IndexError, ValueError, TypeError):
        return 0
    return int(header["frames"]) if header else 0


def frames_in(wire) -> int:
    """How many of a request's pictures are a clip's frames (:func:`frame_parts`)."""
    import re

    found = 0
    for message in wire or ():
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else ""
            if isinstance(text, str) and text.startswith(FRAMES_NOTE):
                said = re.match(r"\[The video, as (?:its )?(\d+)", text)
                found += int(said.group(1)) if said else 0
    return found


def _clip_part(part) -> bool:
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return False
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    return is_video_url(url)


def video_url_of(part) -> str:
    """The URL of a video part, or ``""``."""
    if not isinstance(part, dict):
        return ""
    kind = part.get("type")
    if kind in ("input_video", "video_url"):
        held = part.get(kind)
        if isinstance(held, dict):
            return str(held.get("url") or held.get("data") or "")
        return str(held or "")
    if kind == "image_url":
        held = part.get("image_url")
        url = held.get("url") if isinstance(held, dict) else held
        return str(url or "") if is_video_url(url) else ""
    return ""


def carries_video(wire) -> bool:
    """Whether a request carries a clip, in either part."""
    for message in wire or ():
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(video_url_of(part) for part in content):
            return True
    return False


def avi_header(raw: bytes) -> dict | None:
    """An AVI's frame count and size from its main header (``avih``), or ``None``."""
    if len(raw) < 64 or raw[:4] != b"RIFF" or raw[8:12] != b"AVI ":
        return None
    at = raw.find(b"avih", 12, 4096)
    if at < 0 or len(raw) < at + 8 + 40:
        return None
    fields = struct.unpack("<10I", raw[at + 8:at + 48])
    frames, width, height = fields[4], fields[8], fields[9]
    if frames <= 0 or width <= 0 or height <= 0:
        return None
    return {"frames": int(frames), "width": int(width), "height": int(height)}


def url_tokens(url, factor: int = FACTOR) -> int:
    """What a clip carried as a ``data:`` URL costs, read off its own header.
    0 for anything that is not one."""
    text = str(url or "")
    if not is_video_url(text) or "," not in text:
        return 0
    encoded = text.split(",", 1)[1][:8192]
    encoded = encoded[:len(encoded) - len(encoded) % 4]
    try:
        header = avi_header(base64.b64decode(encoded, validate=False))
    except (ValueError, TypeError):
        return 0
    if header is None:
        return 0
    return tokens(header["width"], header["height"], header["frames"], factor)


__all__ = ["DEFAULT_SECONDS", "FPS", "FRAMES", "FRAMES_MOST", "MAX_SECONDS", "MAX_SIDE", "VIDEO",
           "Clip", "Source", "VideoError", "adopt_file", "as_frames", "as_video_parts",
           "capability", "carries_video", "clip_frames", "first_frame", "first_picture",
           "frame_parts", "frames_in",
           "frames_reason", "frames_sent", "frames_tokens", "note_refused", "sendable", "way",
           "clip_of", "clip_url", "cut", "digest_of", "discard_source", "estimate",
           "frame_size", "identity", "is_video", "keep", "message_tokens", "meta_of", "probe",
           "readable", "receive", "refusal", "request_url", "smart_resize", "source", "span",
           "span_words", "stamp", "stamped", "sweep", "tokens", "url_tokens"]
