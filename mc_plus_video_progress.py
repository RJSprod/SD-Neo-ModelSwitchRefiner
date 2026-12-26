"""How far a whole WanGP video has got, from WanGP's word on one phase of it (docs/28 §119).

WanGP counts each phase of a video on its own: the text encoder's layers, each denoising
pass and the decoder's tiles all run from nothing to their full count, and LTX 2.3,
LTX 2.5 and MiniMax H3 have two denoising passes. A card that drew that count as the
video's was at 100% several times before there was a video. :class:`Video` keeps where in
the video each phase stands and answers one share that only grows and is never whole:
the job being done says that.

The phases are known by the words WanGP puts beside its count (its ``wgp.py``'s
``callback`` and ``get_generation_status``, and each pipeline's ``set_progress_status``).
The shares are estimates of the work, not measurements. Two things those words do not
say, and are allowed for here:

- WanGP says *VAE Decoding* at the last step of **every** pass, the first one included.
- Mini Paint NEO's bridge keeps the last count it read while a phase that counts nothing
  goes on, so a count is only read beside words that come with one (:meth:`Video._own`).
"""

from __future__ import annotations

import re

#: Where each stage of one stretch of video begins and ends, in the order they come. The
#: second pass has fewer steps and four times the pixels: a little more work than the
#: first. None ends at 1: that is the video being there.
STARTING, LOADING, ENCODING, PREPARING = "starting", "loading", "encoding", "preparing"
FIRST, BETWEEN, SECOND, ONLY = "first", "between", "second", "only"
AUDIO, DECODING, SOUND, AFTER, SAVING = "audio", "decoding", "sound", "after", "saving"
SPANS = {
    STARTING: (0.00, 0.00), LOADING: (0.00, 0.03), ENCODING: (0.03, 0.06), PREPARING: (0.06, 0.08),
    FIRST: (0.08, 0.36), BETWEEN: (0.36, 0.40), SECOND: (0.40, 0.80), ONLY: (0.08, 0.80),
    AUDIO: (0.80, 0.84), DECODING: (0.84, 0.94), SOUND: (0.94, 0.95),
    AFTER: (0.95, 0.99), SAVING: (0.99, 0.99),
}
ORDER = {stage: index for index, stage in enumerate(
    (STARTING, LOADING, ENCODING, PREPARING, FIRST, BETWEEN, SECOND, ONLY, AUDIO, DECODING,
     SOUND, AFTER, SAVING))}
WORDS = {
    STARTING: "Starting", LOADING: "Loading the model", ENCODING: "Reading the prompt",
    PREPARING: "Preparing",
    FIRST: "First pass of 2", BETWEEN: "Preparing the second pass", SECOND: "Second pass of 2",
    ONLY: "Denoising", AUDIO: "Refining the sound", DECODING: "Decoding the video",
    SOUND: "Decoding the sound", AFTER: "Finishing the video", SAVING: "Saving the video",
}
PASSES = (FIRST, SECOND, ONLY, AUDIO)
#: The time left is worked out from the passes on, once this much more of the video is
#: done: loading a model takes as long as it takes and says nothing of the rest.
LEFT_AFTER = 0.08

#: What WanGP puts in front of a phase when a job is more than one stretch of video,
#: outermost first.
UNITS = ("Prompt", "Sample", "Sliding Window", "Segment")
_UNIT = re.compile(r"(Prompt|Sample|Sliding Window|Segment) (\d+)/(\d+)(?:, | - | \| |$)")


def _units(text: str) -> tuple[dict, str]:
    """``({unit: (number, count)}, the phase's own words)`` of WanGP's line."""
    found, at = {}, 0
    while (match := _UNIT.match(text, at)) is not None:
        number, count = int(match.group(2)), max(int(match.group(3)), 1)
        found[match.group(1)] = (min(max(number, 1), count), count)
        at = match.end()
    return found, text[at:]


class Video:
    """One WanGP job's progress, from its first reading to its last."""

    def __init__(self):
        self.stage = None
        self.units = {}
        self.share = 0.0      # of this stage
        self.most = 0.0       # of the video: it never goes back
        self.pass_steps = None
        self.pair = None      # the last count read, in whatever phase
        self.after = ""       # WanGP's own words for what it does once it has decoded
        self.began = None     # (elapsed, share) at the first pass's first reading

    def read(self, raw) -> dict | None:
        """``raw``, Mini Paint NEO's word on the job, as the whole video's: its
        ``fraction``, ``step`` and ``steps`` of a denoising pass alone, ``text`` in plain
        words and ``left``. What is not a reading is returned as it came."""
        if not isinstance(raw, dict):
            return raw
        units, words = _units(" ".join(str(raw.get("text") or "").split()))
        if units and units != self.units:
            # The next stretch: its stages run again from the first.
            self.units, self.stage, self.share, self.pass_steps = units, None, 0.0, None
        step, steps = self._count(raw)
        if words:
            self._to(self._stage_of(words.lower(), step, steps))
            if self.stage == AFTER:
                self.after = words.split("|")[0].strip()[:80]
        if self.stage is None:
            return {**raw, "fraction": self.most or None, "step": None, "steps": None, "left": None}
        own = steps is not None and self._own(words.lower(), step, steps)
        in_pass = own and self.stage in PASSES
        if own:
            self.share = max(self.share, step / steps)
            if in_pass:
                self.pass_steps = steps
        self.pair = (step, steps)
        low, high = SPANS[self.stage]
        index, count = self._place()
        self.most = max(self.most, (index + low + (high - low) * self.share) / count)
        return {"fraction": self.most, "step": step if in_pass else None,
                "steps": steps if in_pass else None, "text": self._words(),
                "elapsed": raw.get("elapsed"), "left": self._left(raw.get("elapsed"))}

    @staticmethod
    def _count(raw) -> tuple:
        step, steps = raw.get("step"), raw.get("steps")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (step, steps)):
            return None, None
        return (step, steps) if 0 <= step <= steps and steps > 0 else (None, None)

    def _own(self, words: str, step: int, steps: int) -> bool:
        """Whether the count is this phase's, not the last one's still standing there. A
        phase that is counted begins at nothing, so a full count at its first reading is
        never its own."""
        if step == steps and self.share == 0.0:
            return False
        if self.stage in PASSES:
            # Its last step comes with the decoder's words (``_stage_of``).
            return not words or words.startswith("denoising") or self.share == 1.0
        if self.stage in (ENCODING, DECODING):
            return "|" in words         # the time WanGP puts beside a count of its own
        return self.stage in (LOADING, AFTER) and (step, steps) != self.pair

    def _stage_of(self, words: str, step, steps) -> str:
        """The stage WanGP's ``words`` name, read with the stage the video is at."""
        at = ORDER.get(self.stage, -1)
        if words.startswith("saving"):
            return SAVING
        if words.startswith(("loading", "pinning", "model loaded")):
            return LOADING
        if "audio refinement" in words:
            return AUDIO
        if re.search(r"second phase|phase 2/2", words):
            return SECOND
        if re.search(r"first phase|phase 1/2", words):
            return FIRST
        if words.startswith("denoising"):
            return self.stage if self.stage in (BETWEEN, SECOND, AUDIO) else ONLY
        if "decoding" in words:
            if self.stage in (FIRST, BETWEEN):
                return BETWEEN
            if (self.stage in PASSES and words.startswith("vae decoding |")
                    and steps is not None and step == steps == self.pass_steps):
                # The pass's last step, said as decoding: no tile is decoded yet.
                self.share = 1.0
                return self.stage
            return SOUND if "audio" in words and "video" not in words else DECODING
        if re.match(r"encoding (h3 )?(text )?prompt", words) and at < ORDER[PREPARING]:
            return ENCODING
        if self.stage in (FIRST, BETWEEN):
            return BETWEEN
        if at < ORDER[FIRST]:
            if re.search(r"encoding|conditioning", words):
                return PREPARING
            return self.stage or STARTING
        return AFTER if at >= ORDER[DECODING] else self.stage

    def _to(self, stage: str) -> None:
        """On to ``stage``; a stage before this one is WanGP's words for a part of this."""
        if self.stage is None or ORDER[stage] > ORDER[self.stage]:
            self.stage, self.share = stage, 0.0

    def _place(self) -> tuple[int, int]:
        """``(which stretch of video this is, from 0, how many the job has)``."""
        index, count = 0, 1
        for unit in UNITS:
            number, of = self.units.get(unit, (1, 1))
            index, count = index * of + number - 1, count * of
        return index, count

    def _words(self) -> str:
        index, count = self._place()
        return (f"Part {index + 1} of {count} · " if count > 1 else "") + (
            self.stage == AFTER and self.after or WORDS[self.stage])

    def _left(self, elapsed) -> float | None:
        """The seconds left at the pace since the first pass began, or None."""
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
            return None
        if self.began is None:
            if ORDER[self.stage] >= ORDER[FIRST]:
                self.began = (elapsed, self.most)
            return None
        since, done = elapsed - self.began[0], self.most - self.began[1]
        return since * (1.0 - self.most) / done if since > 0 and done >= LEFT_AFTER else None
