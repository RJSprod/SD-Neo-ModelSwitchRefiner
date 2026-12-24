"""Conversation+'s older jobs: kept one file each, and made again where they were lost.

The jobs in memory, and in ``plus-jobs.json``, are the newest
:data:`mc_plus_jobs.MAX_KEPT`: that file is written whole at every change, so it stays
small. Until 2026-12-24 a job past them was dropped for good -- and with it the card of
the reply that made it, its pictures in the Gallery and what an ``@image.N`` of it says --
while its pictures stayed on disk. The user: "my very old threads don't have an image, can
we initialize it?", and then "fix the old picture cards first".

* A job past the newest is kept here now, ``plus-jobs-old/<job id>.json``, read when a
  thread that shows it is opened (:func:`keep`, :func:`read`).
* One dropped before is made again (:func:`rebuild`) from what is left of it: the reply's
  own call (its macro, prompt, pictures and settings), the result line after it, the
  thread's numbers, and its pictures, whose infotext says the prompt, the seed and the
  size. What nothing kept -- the LoRAs of the conversation, the literals, a note, where
  WanGP put its video -- is left out, and its card says so. It is kept here too, once
  made, so it is made once.

Nothing is made up: a job with no picture, no first frame and no result line has no
record, as before. docs/28 §111 is the record.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
from pathlib import Path

logger = logging.getLogger("model_chain")

DIRNAME = "plus-jobs-old"
JOB_ID = re.compile(r"^j[0-9a-f]{16}$")

FROM_PICTURE = ("Its record was made again from its pictures and its reply: some of what it ran "
                "with is not known any more.")
VIDEO_LOST = ("Its record was lost, and with it where its video is: it cannot be played here. "
              "The video is still in WanGP's outputs folder, unless it was removed there.")

NUMBERED = re.compile(r"@(image|video)\.(\d+)(?:\s+to\s+@(?:image|video)\.(\d+))?")
ENDED = re.compile(r"^\[@[a-z0-9][a-z0-9._-]*\s+(did not run|was cancelled|was not run|"
                   r"was not started|made nothing)(?::\s*(.*))?\]$", re.DOTALL)
STATES = {"did not run": "failed", "was cancelled": "cancelled", "was not run": "dismissed",
          "was not started": "not_started", "made nothing": "done"}
TYPED = re.compile(r'(?:^|[\n,]\s*)msr_prompt_positive:\s*("(?:\\.|[^"\\])*"|[^,\n]*)')
LORA = re.compile(r"<lora:[^<>]*>", re.IGNORECASE)
MOST_OUTPUTS = 100


# ----------------------------------------------------------------- their files --


def root() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / DIRNAME


def _path(job_id) -> Path | None:
    job_id = str(job_id or "")
    return root() / f"{job_id}.json" if JOB_ID.match(job_id) else None


def read(job_id) -> dict | None:
    """The older job kept under ``job_id``, or None. Never raises."""
    where = _path(job_id)
    try:
        if where is None or not where.is_file():
            return None
        job = json.loads(where.read_text(encoding="utf-8"))
        return job if isinstance(job, dict) and job.get("id") == str(job_id) else None
    except Exception:
        logger.debug("Model Chain: an older Conversation+ job could not be read", exc_info=True)
        return None


def keep(job: dict) -> bool:
    """Keep ``job`` in a file of its own: whether it is there."""
    where = _path(job.get("id"))
    if where is None:
        return False
    partial = where.with_name(f"{where.name}.{secrets.token_hex(4)}.part")
    try:
        where.parent.mkdir(parents=True, exist_ok=True)
        try:
            partial.write_text(json.dumps(job, ensure_ascii=False, separators=(",", ":")),
                               encoding="utf-8", newline="\n")
            os.replace(partial, where)
        finally:
            partial.unlink(missing_ok=True)
        return True
    except Exception:
        logger.warning("Model Chain: an older Conversation+ job could not be kept")
        return False


def drop(job_id) -> None:
    where = _path(job_id)
    try:
        if where is not None:
            where.unlink(missing_ok=True)
    except OSError:
        pass


# ------------------------------------------------------------------ made again --


def job_ids(records) -> list:
    """The jobs whose outputs ``records`` name (``plus:<job>:<n>``), each once, in order."""
    import mc_plus_jobs

    found = {}
    for record in records or ():
        match = mc_plus_jobs.OUTPUT_RECORD.match(str(record or ""))
        if match:
            found.setdefault(match.group(1))
    return list(found)


def _numbers(state) -> dict:
    """``{job id: {n: (kind, number)}}`` of what a thread numbered of its jobs' outputs."""
    import mc_plus_jobs

    found = {}
    for field, kind in (("pictures", "image"), ("videos", "video")):
        for record, number in ((state or {}).get(field) or {}).items():
            match = mc_plus_jobs.OUTPUT_RECORD.match(str(record))
            if match:
                found.setdefault(match.group(1), {})[int(match.group(2))] = (kind, int(number or 0))
    return found


def _owners(threads: dict, character: str) -> dict:
    """``{job id: thread id}``: the oldest thread that numbered each job's outputs, which is
    the one it was made in -- a branch copies its thread's numbers, and a thread's id is the
    time it was made."""
    prefix = str(character or "").strip() + "/"
    owners = {}
    for name in sorted(name for name in threads if name.startswith(prefix)):
        for job_id in _numbers(threads[name]):
            owners.setdefault(job_id, name[len(prefix):])
    return owners


def _outputs(job_id: str, numbered: dict) -> tuple:
    """``(outputs, when, infotext)`` of what is known of a job's: those its thread numbered
    and those on disk."""
    import mc_plus_jobs

    outputs, when, said = [], 0.0, ""
    last = max(numbered, default=0)
    for index in range(1, MOST_OUTPUTS + 1):
        left = mc_plus_jobs._left(job_id, index)
        kind, number = numbered.get(index, ("", 0))
        if left is None and not kind:
            if index > last:
                break
            continue
        kind = kind or left[0]
        output = {"kind": kind, "number": number, "width": 0, "height": 0}
        if kind == "image":
            output.update(file=f"{job_id}-{index}.png", seed=None)
        if left is not None:
            try:
                when = when or left[1].stat().st_mtime
                if left[0] == "image":
                    from PIL import Image

                    with Image.open(left[1]) as picture:
                        info = str((picture.info or {}).get("parameters") or "")
                        output.update(width=int(picture.size[0]), height=int(picture.size[1]),
                                      seed=mc_plus_jobs.seed_in(info))
                    said = said or info
            except Exception:
                logger.debug("Model Chain: an older picture could not be read", exc_info=True)
        # A record is its place in this list (output_url): one missing keeps its place.
        while len(outputs) < index - 1:
            outputs.append({"kind": kind, "number": 0, "width": 0, "height": 0})
        outputs.append(output)
    return outputs, when, said


def _words(text) -> str:
    return " ".join(LORA.sub(" ", str(text or "")).split())


def _made_from(said: str) -> str:
    """The prompt a picture's infotext says it was made from: the box as typed where this
    extension recorded it, else its prompt, its LoRA tags left out."""
    import mc_plus_jobs

    match = TYPED.search(said or "")
    if match:
        value = match.group(1).strip()
        if value.startswith('"'):
            try:
                value = str(json.loads(value))
            except ValueError:
                value = ""
        if value.strip():
            return LORA.sub("", value).strip()
    return LORA.sub("", mc_plus_jobs.prompt_in(said)).strip()


def _lines(text: str, calls: list) -> list:
    """The result lines after each of a reply's calls, in order."""
    import mc_plus

    found = []
    for call in calls:
        at, mine = call["span"][1], []
        while True:
            gap = re.match(r"\s*", text[at:])
            line = mc_plus.RESULT.match(text, at + gap.end())
            if line is None:
                break
            mine.append(line.group(0))
            at = line.end()
        found.append(mine)
    return found


def _steps(ids: list, calls: list, lines: list, known, by_number: dict, said_of: dict) -> dict:
    """``{job id: its call, from 1}`` of a reply's jobs: what a kept job says of itself, the
    result line that names what it made, its place among the first ids, which are the calls'
    own, and the prompt its picture was made from."""
    steps = {}
    for job_id in ids:
        job = known(job_id)
        if job is not None and int(job.get("step") or 0):
            steps[job_id] = int(job["step"])
    for step, mine in enumerate(lines, start=1):
        for line in mine:
            made = line.split(" made by @", 1)
            if len(made) < 2:
                continue
            for kind, low, high in NUMBERED.findall(made[0]):
                low, high = int(low), int(high or low)
                for number in range(low, min(high, low + 999) + 1):
                    job_id = by_number.get((kind, number))
                    if job_id in ids:
                        steps.setdefault(job_id, step)
    for at, job_id in enumerate(ids[:len(calls)], start=1):
        steps.setdefault(job_id, at)
    for job_id in ids:
        if job_id in steps:
            continue
        if len(calls) == 1:
            steps[job_id] = 1
            continue
        made = _words(_made_from(said_of.get(job_id, "")))
        for at, call in enumerate(calls, start=1):
            words = _words(call.get("prompt"))
            if len(words) >= 12 and words in made:
                steps[job_id] = at
                break
    return steps


def _job(key, job_id: str, step: int, siblings: list, call: dict | None, record: dict | None,
         outputs: list, when: float, said: str, line: str) -> dict:
    """The record of one job, as :func:`mc_plus_jobs._job_for_call` lays one out."""
    import mc_plus_jobs
    import mc_plus_layout
    import mc_plus_macros as macros
    import mc_plus_size

    call = call or {}
    video = any(output["kind"] == "video" for output in outputs)
    asked = str(call.get("prompt") or "").strip()
    made = _made_from(said)
    fixed = bool(record) and record["prompt"]["mode"] == macros.FIXED
    layout = mc_plus_layout.read(asked) is not None
    # The reply's words where they are what the picture was made from -- a re-roll's
    # picture says its own -- or where the picture cannot say: a layout is drawn as one.
    prompt = asked if asked and (not made or layout or _words(asked) in _words(said)) else made
    if fixed and not prompt:
        prompt = str(record["prompt"]["text"] or "")
    state, error = "done", ""
    if not outputs:
        ended = ENDED.match(line)
        state, error = STATES[ended.group(1)], (ended.group(2) or "").strip()
        if state in ("failed", "not_started") and error:
            error = error.rstrip(".") + "."
    size = mc_plus_jobs.size_in(said)
    seed = next((output.get("seed") for output in outputs if output.get("seed") is not None), None)
    job = {
        "id": job_id, "character": key.character, "thread_id": key.thread_id,
        "step": step, "steps": len(siblings), "siblings": siblings,
        "macro": str((record or {}).get("name") or call.get("name") or ""),
        "macro_id": str((record or {}).get("id") or ""),
        "label": str((record or {}).get("label") or ""),
        "target": str((record or {}).get("target") or ("wangp" if video else "")),
        "kind": str((record or {}).get("kind") or ""),
        "family": str((record or {}).get("family") or ""),
        "draft": asked, "prompt": prompt, "inputs": dict(call.get("inputs") or {}),
        "given": "", "refine": False, "fixed": fixed, "chosen": False,
        "state": state, "status": "", "error": error,
        "created": when, "started": 0.0, "finished": when, "task": "", "wangp_job": "",
        "outputs": outputs,
        "size": ({"width": size[0], "height": size[1], "shape": mc_plus_size.shape_of(*size)}
                 if size else None),
        "changes": macros.changes(record, call.get("settings") or {})[0] if record else {},
        "literals": None, "batch": None, "wildcards": None, "bbox": layout,
        "thread_loras": None, "thread_set": None, "layout": layout,
        "wrote": (mc_plus_jobs.WROTE_FIXED if fixed else
                  mc_plus_jobs.WROTE_REPLY if asked else mc_plus_jobs.WROTE_REFINE),
        "note": VIDEO_LOST if video else FROM_PICTURE if outputs else "",
        "written": True, "seq": 1, "rebuilt": True,
    }
    if seed is not None:
        job["seed"] = seed
    return job


def rebuild(key, conversation, missing, known, find) -> list:
    """The records of ``missing`` -- job ids of ``key``'s thread with none -- made again
    from its conversation, as far as something is left of each. ``known(id)`` is a job
    that has its record, ``find(key, name)`` a macro. One no reply shows any more is made
    from its pictures alone, by the thread that made it."""
    from mc_llm_conversation_store import Key

    import mc_plus

    missing = [str(item) for item in missing if JOB_ID.match(str(item))]
    if not missing:
        return []
    with mc_plus._lock:
        threads = mc_plus._read()["threads"]
    numbers = _numbers(threads.get(mc_plus.thread_key(key.character, key.thread_id)))
    owners = _owners(threads, key.character)
    by_number = {place: job_id for job_id, places in numbers.items() for place in places.values()}
    left = {job_id: _outputs(job_id, numbers.get(job_id) or {}) for job_id in missing}
    made = {}
    clock = float(getattr(conversation, "created", 0.0) or 0.0)

    def add(job_id, step, siblings, call, line):
        nonlocal clock
        outputs, when, said = left[job_id]
        if not outputs and not line:
            return
        clock = when or clock
        owner = Key(character=key.character, thread_id=owners.get(job_id) or key.thread_id)
        record = find(owner, call["name"]) if call else None
        made[job_id] = _job(owner, job_id, step, siblings, call, record, outputs, clock, said, line)

    kept = mc_plus.reply_jobs(conversation) if conversation is not None else {}
    seen = set()
    for message in getattr(conversation, "messages", None) or ():
        if getattr(message, "role", "") != "assistant":
            continue
        for text in getattr(message, "versions", None) or ():
            reply = mc_plus.digest(text)
            ids = kept.get(reply) or []
            if reply in seen or not any(job_id in left for job_id in ids):
                continue
            seen.add(reply)
            calls = mc_plus.calls(text)
            lines = _lines(str(text), calls)
            steps = _steps(ids, calls, lines, known, by_number,
                           {job_id: left[job_id][2] for job_id in ids if job_id in left})
            heads = {}
            for job_id in ids:
                heads.setdefault(steps.get(job_id, 0), job_id)
            siblings = [heads.get(step, "") for step in range(1, len(calls) + 1)]
            # The lines of runs that made nothing, in the order their runs ended.
            ended = [[line for line in mine if ENDED.match(line)] for mine in lines]
            for job_id in ids:
                job = known(job_id) if job_id not in left else None
                step = steps.get(job_id, 0)
                spare = ended[step - 1] if 1 <= step <= len(ended) else []
                if job is not None:
                    clock = float(job.get("created") or 0.0) or clock
                    if not job.get("outputs") and spare:
                        spare.pop(0)
                    continue
                if job_id not in left or job_id in made:
                    continue
                line = spare.pop(0) if spare and not left[job_id][0] else ""
                add(job_id, step, list(siblings), calls[step - 1] if 1 <= step <= len(calls) else None,
                    line)
    for job_id in missing:
        # No reply shows it: written again since, or taken out. The Gallery still does.
        if job_id not in made:
            add(job_id, 0, [], None, "")
    return list(made.values())
