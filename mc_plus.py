"""Conversation+: a conversation whose model can make pictures and videos with your macros.

Asked for (2026-12-09), with LLM Studio's existing modes left as they are: the same local
model, in threads of their own, calling the user's macros (:mod:`mc_plus_macros`) to make
pictures in Forge and videos in WanGP and bringing them back into the conversation, five
ways at once (docs/28-conversation-plus.md):

A  name the macro (``@krea.portrait a woman by a window``) and it runs -- its guide goes
   with your message, so the model writes the prompt its model wants, once;
B  Ask first: the model proposes, a card waits for Run;
C  plain words: the model picks from your macros, and chains them ("make a picture, then
   animate it"); once it has picked, it is given the macro's guide and writes the final
   prompt ("the refine pass");
D  a macro with a fixed prompt, named, runs at once and the model is not asked at all;
E  pin a macro to the thread and every message iterates with it.

THE SYSTEM PROMPT CARRIES A LIST, NEVER A GUIDE. A Conversation+ thread's system prompt
ends with :func:`plus_note` -- the kinds of request (a new image, an image edit, a new
video, a first frame to video), the macros for each by name and a few words, how a call is
written, and what to do when nothing fits: say so and suggest a Snapshot, never invent a
macro, ask for a picture that is missing. It is drawn from the list alone, so editing a
guide or a size moves nothing in it, and llama-server keeps the conversation cached from
one message to the next. Each guide travels only when its macro is used: appended to your
message for that request (A, E), or in the refine pass right after the model picks one
(B, C). Neither is saved in the thread.

THE PROTOCOL IS TEXT. A call is ``<macro name="NAME" picture="@image.3">the prompt</macro>``,
or ``<macro name="NAME"/>`` for a fixed prompt, in the reply as the model wrote it, so the
model reads its own earlier calls back and keeps to the form. Pictures are numbered in the
order they enter the thread (``[@image.N]`` before your message's text, as the model sees
it; ``@output.last``; ``@step.K`` within one reply's chain). When a job ends, its reply is
written once more -- its call's prompt as run, and a line saying what it made -- which the
model reads from then on. Results wait while a reply is being written into the thread.

Nothing here logs a prompt or a message.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "plus-threads.json"
JOBS_KEY = "plus_jobs"
"""Where a reply's jobs are kept in its conversation's ``extra``: by the digest of the
reply's text, as its thinking is (``mc_llm_thinking``)."""
NOTES_KEY = "plus_notes"
"""Where a reply that made nothing, though something was asked of it, keeps why: a
sentence by the digest of its text, as its jobs are, which the page shows where its
cards would be (:func:`keep_note`)."""

RESERVED = ("image", "video", "output", "step", "media", "wildcard", "object", "deepvision",
            "token", "upscale", "inspect", "edit", "mask", "concatenate")
"""First parts that name no macro, being the conversation's own words: as
:data:`mc_plus_macros.RESERVED`, which refuses them as names -- here so that a
macro saved before one was reserved is never what ``@media`` names."""
MENTION = re.compile(r"(?<![\w@.])@([a-z0-9][a-z0-9._-]{0,47})(?![\w-])", re.IGNORECASE)
CALL = re.compile(r"<macro\b(?P<attrs>[^<>]*?)(?:/>|>(?P<body>(?:(?!<macro\b).)*?)</macro\s*>)",
                  re.IGNORECASE | re.DOTALL)
TAG = re.compile(r"<macro\b(?P<attrs>[^<>]*?)(?P<closing>/)?>", re.IGNORECASE)
CLOSE = re.compile(r"</macro\s*>", re.IGNORECASE)
ATTR = re.compile(r"""([a-z][a-z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|[\u201c\u201d]([^\u201c\u201d]*)[\u201c\u201d]"""
                  r"""|[\u2018\u2019]([^\u2018\u2019]*)[\u2018\u2019]|([^\s"'\u201c\u201d\u2018\u2019<>/]+))""",
                  re.IGNORECASE)
PARAGRAPH_END = re.compile(r"\n[ \t]*\n")
TOOL_CALL = re.compile(r"<tool_call>(?P<body>.*?)(?:</tool_call>|\Z)", re.IGNORECASE | re.DOTALL)
FUNCTION = re.compile(r"<function\s*=\s*[\"']?(?P<name>[^\s\"'<>]+?)[\"']?\s*>(?P<body>.*?)(?:</function>|\Z)",
                      re.IGNORECASE | re.DOTALL)
PARAMETER = re.compile(r"<parameter\s*=\s*[\"']?(?P<name>[^\s\"'<>]+?)[\"']?\s*>(?P<value>.*?)"
                       r"(?:</parameter>|(?=<parameter\b)|(?=</function>)|\Z)", re.IGNORECASE | re.DOTALL)
GENERIC_TOOLS = ("macro", "run_macro", "call_macro", "use_macro", "macros")
"""Names a tool call may give itself while naming the macro in its arguments."""
PROMPT_KEYS = ("prompt", "text", "description", "input")
REFERENCE = re.compile(r"^@(?:(image)\.(\d{1,4})|(output)\.last|(step)\.(\d{1,2}))$", re.IGNORECASE)
PICTURE_LABEL = "[@image.{n}]"
ORDERED_LABEL = "[picture {i}: @image.{n}]"
"""A message of several pictures numbers each in the order it was attached, so "image 1"
and "the second image" mean what you said (2026-12-14: "i need the LLM to know about them
in the order they were attached, so i can refer to them in my message, like "image 1", or
"the second image")."""
VIDEO_LABEL = "[@video.{n}]"
INPUTS = ("picture", "first", "last", "mask")
MASK = re.compile(r"^@(?:mask\.\d{1,3}|step\.\d{1,2})$", re.IGNORECASE)
"""What a call's ``mask`` names: a mask of the thread, or one an earlier call makes
(:mod:`mc_plus_mask`)."""
NO_PICTURE = "none"
"""``picture="none"``: a reference to video made with no reference picture (2026-12-23: "I
need the LLM to have the ability to choose"). Its frames are said apart from it."""
CALL_WORDS = ("name", "prompt") + INPUTS
"""A call's own attributes; every other is a setting it changes (``steps="40"``)."""
MAX_SETTINGS = 12
MAX_BATCH = 10
"""A thread's Batch size and Batch count, each 1 to this (2026-12-10: "batch size and
count for forge image only, up to a 10 x 10")."""
MAX_PROMPT = 24000
"""The longest prompt a call carries, in characters: 24,000 since 2026-12-12 (6,000 until
then), for "creating very long prompts" -- a layout of twelve boxes is about 5,000."""

_lock = threading.RLock()


# --------------------------------------------------------------- thread state --


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def thread_key(character, thread_id) -> str:
    return f"{str(character or '').strip()}/{str(thread_id or '').strip()}"


def _read() -> dict:
    where = path()
    if not where.is_file():
        return {"threads": {}}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: Conversation+'s thread list could not be read")
        return {"threads": {}}
    threads = data.get("threads") if isinstance(data.get("threads"), dict) else {}
    return {"threads": {str(name): value for name, value in threads.items() if isinstance(value, dict)}}


def _write(data: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"threads": data["threads"]})


def _blank() -> dict:
    return {"on": False, "ask_first": False, "pin": "", "pictures": {}, "next": 1, "videos": {},
            "next_video": 1, "kept_off": False, "batch_size": 1, "batch_count": 1, "reroll": 1,
            "bbox": False}


def _batch_value(value) -> int:
    """A kept Batch size or count as it is used: 1 to :data:`MAX_BATCH`, 1 when it is
    no number."""
    try:
        found = int(value)
    except (TypeError, ValueError):
        return 1
    return min(max(found, 1), MAX_BATCH)


def batch_number(value, name: str) -> int:
    """A Batch size or count a page asks for, as it is kept; ValueError for anything
    but a whole number from 1 to :data:`MAX_BATCH`."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} is a number from 1 to {MAX_BATCH}.")
    try:
        found = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is a number from 1 to {MAX_BATCH}.")
    if found != int(found) or not 1 <= found <= MAX_BATCH:
        raise ValueError(f"{name} is a number from 1 to {MAX_BATCH}.")
    return int(found)


def state(key) -> dict:
    """``{on, ask_first, pin}`` for a thread, and its pictures' numbers. ``kept_off``:
    its switch was last turned off by hand, which a message sent from Conversation+'s
    room respects (:func:`adopt`). ``batch_size``: how many pictures each run of a Forge
    macro makes; ``batch_count``: the Count, how many replies to each message of yours;
    ``reroll``: how many runs each call of a reply makes, each after the first with its
    prompt written again (:func:`mc_plus_jobs.count_runs`).
    ``bbox``: a Krea 2 or MOSS-Image macro is called with a layout (:mod:`mc_plus_layout`)."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id))
    shown = _blank()
    if found:
        shown.update({"on": bool(found.get("on")), "ask_first": bool(found.get("ask_first")),
                      "pin": str(found.get("pin") or "")[:48],
                      "pictures": dict(found.get("pictures") or {}),
                      "next": int(found.get("next") or 1),
                      "videos": dict(found.get("videos") or {}),
                      "next_video": int(found.get("next_video") or 1),
                      "kept_off": bool(found.get("kept_off")),
                      "batch_size": _batch_value(found.get("batch_size", 1)),
                      "batch_count": _batch_value(found.get("batch_count", 1)),
                      "reroll": _batch_value(found.get("reroll", 1)),
                      "bbox": bool(found.get("bbox"))})
    return shown


FORGE_TARGETS = ("txt2img", "img2img")
# mc_plus_macros.WANGP and .FIXED, written here as mc_plus_macros imports this module.
WANGP_TARGET = "wangp"
FIXED_PROMPT = "fixed"


def batch_for(key, record) -> dict | None:
    """``{size, count}`` a job of ``record``'s makes in ``key``'s thread: the thread's
    Batch size and count for a Forge macro -- every one makes pictures. A WanGP macro
    makes one video a run, so its size is always 1, and its count is the thread's where
    the model writes its prompt -- that many runs, each after the first re-rolled
    (2026-12-14: "batch count greater than one should work as defined and re roll with
    new prompt"); a fixed prompt has nothing to re-roll, and runs once. What was asked
    for and not done is said on its card (:func:`batch_note`). None for no macro."""
    if not isinstance(record, dict):
        return None
    target = record.get("target")
    if target not in FORGE_TARGETS and target != WANGP_TARGET:
        return None
    try:
        settings = state(key)
    except Exception:
        logger.debug("Model Chain: could not read a thread's batch", exc_info=True)
        return {"size": 1, "count": 1}
    # The thread's Count is replies to your message since 2026-12-17, each with its own
    # calls (mc_llm_conversation_ops._count_left): a job runs once.
    if target == WANGP_TARGET:
        return {"size": 1, "count": 1}
    return {"size": settings["batch_size"], "count": 1}


def batch_note(key, record) -> str:
    """What a WanGP macro's card says of the thread's Batch it could not do, or ``""``:
    a Batch size above 1 -- WanGP makes one video a run -- and a Batch count above 1 on a
    macro whose prompt is fixed. Said, never refused (2026-12-14: "make size always map
    to 1 with a graceful message in the status area")."""
    if not isinstance(record, dict) or record.get("target") != WANGP_TARGET:
        return ""
    try:
        settings = state(key)
    except Exception:
        return ""
    said = []
    if int(settings.get("batch_size") or 1) > 1:
        said.append(f"WanGP makes one video a run, so Batch size {settings['batch_size']} "
                    "ran as 1; Count writes more replies.")
    return " ".join(said)


def threads_of(character) -> list:
    """The ids of ``character``'s Conversation+ threads."""
    prefix = str(character or "").strip() + "/"
    with _lock:
        found = _read()["threads"]
    return [name[len(prefix):] for name, value in found.items()
            if name.startswith(prefix) and value.get("on")]


def _learn(key) -> bool:
    """Whether ``key`` is a character's Learn conversation, which is never a Conversation+
    thread: no macro runs in it and no @ name reads anything (:mod:`mc_plus_learn`)."""
    try:
        import mc_plus_learn

        return mc_plus_learn.is_learn(key)
    except Exception:
        return False


def is_plus(key) -> bool:
    try:
        return bool(key is not None and key.valid and state(key)["on"])
    except Exception:
        logger.debug("Model Chain: could not read whether a thread is Conversation+", exc_info=True)
        return False


def set_state(key, *, on=None, ask_first=None, pin=None, batch_size=None, batch_count=None,
              reroll=None, bbox=None) -> dict:
    """Change a thread's Conversation+ switches. No revision: a thread file is not
    written, so a reply streaming meanwhile still saves (the emotions' rule)."""
    import mc_plus_macros

    if _learn(key):
        import mc_plus_learn

        raise ValueError(mc_plus_learn.NOT_PLUS)
    if pin is not None and pin and mc_plus_macros.get(pin) is None:
        raise ValueError("There is no macro called @" + str(pin).lstrip("@") + ".")
    if batch_size is not None:
        batch_size = batch_number(batch_size, "Batch size")
    if batch_count is not None:
        batch_count = batch_number(batch_count, "Batch count")
    if reroll is not None:
        reroll = batch_number(reroll, "Reroll")
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        if on is not None:
            found["on"] = bool(on)
            found["kept_off"] = not bool(on)
        if ask_first is not None:
            found["ask_first"] = bool(ask_first)
        if pin is not None:
            found["pin"] = str(pin or "").lstrip("@").lower()[:48]
        if batch_size is not None:
            found["batch_size"] = batch_size
        if batch_count is not None:
            found["batch_count"] = batch_count
        if reroll is not None:
            found["reroll"] = reroll
        if bbox is not None:
            found["bbox"] = bool(bbox)
        data["threads"][name] = found
        _write(data)
    return state(key)


def lora_cleared(key) -> dict:
    """Where ``@NAME.update`` last spent the LoRAs the thread adds to each macro
    (:func:`mc_plus_loras.save_last_run`): ``{macro_id: {count, digest}}`` -- how many
    messages of yours there were then, and the newest one's words, by digest."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id)) or {}
    cleared = found.get("lora_cleared")
    return {str(macro): dict(marker) for macro, marker in (cleared or {}).items()
            if isinstance(marker, dict)} if isinstance(cleared, dict) else {}


def clear_loras(key, macro_id: str, marker: dict) -> None:
    """Spend the LoRAs the thread has added to a macro, up to now (``marker``), and those
    chosen for it there (:func:`choose_loras`): it runs its own again. Kept with the
    thread's switches, so a branch carries it and a delete takes it away."""
    _keep_loras(key, macro_id, None, marker)


def _keep_loras(key, macro_id: str, loras, marker: dict) -> None:
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        kept = found.get("lora_sets") if isinstance(found.get("lora_sets"), dict) else {}
        if loras is None:
            kept.pop(str(macro_id), None)
        else:
            kept[str(macro_id)] = {"loras": copy.deepcopy(list(loras)), "at": time.time()}
        found["lora_sets"] = kept
        cleared = found.get("lora_cleared") if isinstance(found.get("lora_cleared"), dict) else {}
        cleared[str(macro_id)] = {"count": int(marker.get("count") or 0),
                                  "digest": str(marker.get("digest") or "")[:64]}
        found["lora_cleared"] = cleared
        data["threads"][name] = found
        _write(data)


# The LoRAs you chose for a macro in one thread (2026-12-22, mc_plus_compare: "I should see
# a component that comes back in the sub component of the reply that lets me choose which
# to keep and apply to my current run"): the whole set, which every run of the macro there
# uses in place of its own until its own are put back. Naming the macro again does not end
# it, as it ends what ``@forge.lora`` added.


def lora_set(key, macro_id) -> dict | None:
    """``{loras: [{name, file, weight}], at}``: the LoRAs chosen for ``macro_id`` in
    ``key``'s thread, and when; None where the macro runs its own."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id)) or {}
    kept = found.get("lora_sets") if isinstance(found.get("lora_sets"), dict) else {}
    chosen = kept.get(str(macro_id))
    if not isinstance(chosen, dict) or not isinstance(chosen.get("loras"), list):
        return None
    try:
        at = float(chosen.get("at") or 0.0)
    except (TypeError, ValueError):
        at = 0.0
    return {"loras": copy.deepcopy(chosen["loras"]), "at": at}


def choose_loras(key, macro_id: str, loras, marker: dict) -> None:
    """Keep ``loras`` as what ``macro_id`` runs with in the thread, until its own are put
    back (:func:`clear_loras`); what ``@forge.lora`` had added until now is spent
    (``marker``), being among them."""
    _keep_loras(key, macro_id, list(loras or ()), marker)


def lora_choice(key, compare_id) -> dict:
    """What was last chosen on a reply's LoRA compare (:mod:`mc_plus_compare`): ``{picks,
    macro_id, at}``, or ``{}`` for one nothing was applied from."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id)) or {}
    kept = found.get("lora_choices") if isinstance(found.get("lora_choices"), dict) else {}
    chosen = kept.get(str(compare_id))
    return copy.deepcopy(chosen) if isinstance(chosen, dict) else {}


def keep_lora_choice(key, compare_id: str, choice: dict | None) -> None:
    """Keep what was chosen on a LoRA compare, or forget it (None): so its reply shows it
    in every window and after a reload."""
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        kept = found.get("lora_choices") if isinstance(found.get("lora_choices"), dict) else {}
        if choice is None:
            kept.pop(str(compare_id), None)
        else:
            kept[str(compare_id)] = copy.deepcopy(choice)
        found["lora_choices"] = kept
        data["threads"][name] = found
        _write(data)


# The boxes you moved in one thread (2026-12-28, mc_plus_boxes): by the id of the message that
# opened them, ``{edit, applied, at, ran, jobs, rev}``, the newest few.


def box_edits(key) -> dict:
    """Every picture's boxes changed in ``key``'s thread, by the id they were opened under."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id)) or {}
    kept = found.get("box_edits")
    return copy.deepcopy({name: one for name, one in kept.items() if isinstance(one, dict)}) \
        if isinstance(kept, dict) else {}


def keep_box_edit(key, boxes_id: str, **changes) -> None:
    """Change what is kept of one picture's boxes; ``rev`` goes up with every new ``edit``, so
    a page knows its own from another's."""
    import mc_plus_boxes

    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        kept = found.get("box_edits") if isinstance(found.get("box_edits"), dict) else {}
        one = {**(kept.pop(str(boxes_id), None) or {}), **copy.deepcopy(changes)}
        if "edit" in changes:
            one["rev"] = int(one.get("rev") or 0) + 1
        kept[str(boxes_id)] = one
        found["box_edits"] = dict(list(kept.items())[-mc_plus_boxes.KEPT_EDITS:])
        data["threads"][name] = found
        _write(data)


def fixed_seed(key, macro_id) -> int | None:
    """The seed a call fixed for ``macro_id`` in ``key``'s thread, which every later run
    of that macro there uses (2026-12-12: "lets give llm the ability to fix or set a seed
    instead if random"): a number, -1 where a call asked for a new one each run again, or
    None where no call has said, and the macro's own way stands
    (:func:`mc_plus_macros.seed_of`)."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id)) or {}
    seeds = found.get("fixed_seeds") if isinstance(found.get("fixed_seeds"), dict) else {}
    value = seeds.get(str(macro_id))
    if isinstance(value, bool) or not isinstance(value, int) or value < -1:
        return None
    return value


def fix_seed(key, macro_id, seed: int) -> None:
    """Keep ``seed`` for every later run of ``macro_id`` in the thread: a number, or -1
    for a new one each run. Kept with the thread's switches, so a branch carries it and a
    delete takes it away."""
    seed = int(seed)
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        seeds = found.get("fixed_seeds") if isinstance(found.get("fixed_seeds"), dict) else {}
        seeds[str(macro_id)] = seed
        found["fixed_seeds"] = seeds
        data["threads"][name] = found
        _write(data)


def adopt(key, text, *, asked: bool = False) -> bool:
    """Make a thread Conversation+ when its message asks for it; whether it is one now.

    Added on 2026-12-09, after a macro named in a thread whose switch was off made
    nothing and said nothing: such a message is answered as an ordinary one, with
    no list in its system prompt and no call read from its reply. So

    - a message sent from Conversation+'s own room (``asked``) turns it on, unless
      its switch was last turned off by hand (``kept_off``).

    Until 2026-12-15 a message that named one of your macros turned its thread on
    wherever it was sent from. Since then @ names are Conversation+'s alone ("I actually
    don't want any of these tools to be available to the normal conversation mode. That
    @ symbol to open up a tool is intended to only be used in the conversation+ mode"):
    in any other thread a macro's name is a word.

    Never fails a message: a thread that cannot be turned on is answered as it is.
    """
    try:
        if key is None or not key.valid or _learn(key):
            return False
        settings = state(key)
        if settings["on"]:
            return True
        if asked and not settings["kept_off"]:
            set_state(key, on=True)
            logger.info("Model Chain: Conversation+ on for a thread: its message was sent from "
                        "Conversation+")
            return True
    except Exception:
        logger.warning("Model Chain: a thread could not be made a Conversation+ thread; its "
                       "message is answered as an ordinary one", exc_info=True)
    return False


def forget(key) -> None:
    """A thread deleted: its switches, numbers and macros of objects go with it."""
    with _lock:
        data = _read()
        gone = data["threads"].pop(thread_key(key.character, key.thread_id), None)
        if gone is not None:
            _closed_up(data["threads"], key, gone)
            _write(data)
    try:
        import mc_plus_objects

        mc_plus_objects.forget(key)
    except Exception:
        logger.debug("Model Chain: a deleted thread's macros of objects were not removed",
                     exc_info=True)
    try:
        import mc_plus_history

        mc_plus_history.forget(key)
    except Exception:
        logger.debug("Model Chain: a deleted thread's @ history was not removed", exc_info=True)


def carry(source, target) -> None:
    """A branch keeps its thread's Conversation+ switches, numbers and macros of objects."""
    with _lock:
        data = _read()
        found = data["threads"].get(thread_key(source.character, source.thread_id))
        if found:
            data["threads"][thread_key(target.character, target.thread_id)] = copy.deepcopy(found)
            _write(data)
    try:
        import mc_plus_objects

        mc_plus_objects.carry(source, target)
    except Exception:
        logger.debug("Model Chain: a branch's macros of objects were not carried", exc_info=True)
    try:
        import mc_plus_history

        mc_plus_history.carry(source, target)
    except Exception:
        logger.debug("Model Chain: a branch's @ history was not carried", exc_info=True)


# -------------------------------------------------- a family of threads, as one --
#
# The user (2026-12-17): "could you imagine this being a way to navigate branches? ... a
# swipe gesture, that swipes the message and all message after it in the same branch ...
# set it to 3, and i get back the three replies, and i respond to two of them ... those
# response could exist as branches in the same conversation view. Even though they are
# really different threads, i am navigating them in one page."
#
# A branch keeps where it came from (``branch_of``: its thread and the index of the last
# message it copied). The threads one thread's branches came from and went to are its
# family; two of them read the same up to where their lines part, and the message where
# they part is where a swipe moves from one to the other (mc_plus_tree).


def note_branch(source, made, index) -> None:
    """``made`` is a branch of ``source`` through message ``index``. A Conversation+
    thread's alone: a plain thread has no family drawn as one."""
    with _lock:
        data = _read()
        name = thread_key(made.character, made.thread_id)
        found = data["threads"].get(name)
        if not found or not found.get("on"):
            return
        found["branch_of"] = {"thread": str(source.thread_id), "at": int(index)}
        _write(data)


def _lineage(threads: dict, character: str, thread_id: str) -> list:
    """``[(thread, copied through)]`` from ``thread_id`` up to its family's root: each
    thread with the index of the last message the one below it copied from it."""
    chain, seen, current, through = [], set(), thread_id, None
    while current and current not in seen:
        seen.add(current)
        chain.append((current, through))
        found = threads.get(thread_key(character, current)) or {}
        parent = found.get("branch_of") if isinstance(found.get("branch_of"), dict) else None
        if not parent:
            break
        current, through = str(parent.get("thread") or ""), int(parent.get("at", -1))
    return chain


def _closed_up(threads: dict, key, gone: dict) -> None:
    """A thread deleted from the middle of its family: what was branched from it was
    branched, as far as they still share, from the one it came from itself."""
    parent = gone.get("branch_of") if isinstance(gone.get("branch_of"), dict) else None
    if not parent:
        return
    prefix = str(key.character).strip() + "/"
    for name, found in threads.items():
        came = found.get("branch_of") if name.startswith(prefix) else None
        if isinstance(came, dict) and str(came.get("thread")) == str(key.thread_id):
            found["branch_of"] = {"thread": str(parent.get("thread") or ""),
                                  "at": min(int(came.get("at", -1)), int(parent.get("at", -1)))}


def copied_through(character) -> dict:
    """``{thread: index}``: the last message each branch of ``character``'s copied from the
    thread it came from."""
    prefix = str(character or "").strip() + "/"
    with _lock:
        threads = _read()["threads"]
        return {name[len(prefix):]: int(found["branch_of"].get("at", -1))
                for name, found in threads.items()
                if name.startswith(prefix) and isinstance(found.get("branch_of"), dict)}


def roots(character) -> dict:
    """``{thread: the first thread of its family}`` for every Conversation+ thread of
    ``character``'s: what the room lists a family under once."""
    character = str(character or "").strip()
    with _lock:
        threads = dict(_read()["threads"])
    prefix = character + "/"
    return {name[len(prefix):]: _lineage(threads, character, name[len(prefix):])[-1][0]
            for name in threads if name.startswith(prefix)}


def family(key) -> list:
    """Every Conversation+ thread of ``key``'s family: its root's, and each one branched
    from a thread of it, ``key``'s own first."""
    character = str(key.character)
    with _lock:
        threads = dict(_read()["threads"])
    mine = _lineage(threads, character, key.thread_id)
    root = mine[-1][0]
    prefix = str(character).strip() + "/"
    found = [key.thread_id]
    for name in threads:
        if not name.startswith(prefix):
            continue
        thread_id = name[len(prefix):]
        if thread_id in found:
            continue
        if _lineage(threads, character, thread_id)[-1][0] == root:
            found.append(thread_id)
    return found


# ----------------------------------------------------------- picture numbers --


def _number(key, field: str, counter: str, records) -> dict:
    records = [str(record) for record in records if record]
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        numbers = dict(found.get(field) or {})
        following = int(found.get(counter) or 1)
        changed = False
        for record in records:
            if record not in numbers:
                numbers[record] = following
                following += 1
                changed = True
        if changed:
            found[field], found[counter] = numbers, following
            data["threads"][name] = found
            _write(data)
        return {record: numbers[record] for record in records}


def number_pictures(key, records) -> dict:
    """``{record: N}`` for every picture ``records`` names, numbering the new ones in
    the order given. Numbers are kept: a picture keeps its number for the thread's life."""
    return _number(key, "pictures", "next", records)


def made_in(key, held: dict) -> list:
    """The records of every picture and video a thread ever numbered, what macros made in
    it among them, the newest first of each kind, pictures before videos.
    ``held`` keeps the file as read, for a list that asks this of many threads."""
    if "threads" not in held:
        with _lock:
            held["threads"] = _read()["threads"]
    found = held["threads"].get(thread_key(key.character, key.thread_id)) or {}
    return [record for field in ("pictures", "videos")
            for record, _ in sorted((found.get(field) or {}).items(),
                                    key=lambda one: -int(one[1] or 0))]


def number_videos(key, records) -> dict:
    """``{record: N}`` for the videos a thread's jobs made, as :func:`number_pictures`."""
    return _number(key, "videos", "next_video", records)


def alias(key, kind: str, record: str, number: int) -> None:
    """Give ``record`` the thread's number ``number`` when it has none: a picture or
    video a macro made, kept again with your pictures as a message names it
    (:mod:`mc_llm_media`), is still ``@image.N`` or ``@video.N``."""
    field_name = "videos" if kind == "video" else "pictures"
    record = str(record or "")
    if not record or number < 1:
        return
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        numbers = dict(found.get(field_name) or {})
        if record in numbers:
            return
        numbers[record] = int(number)
        found[field_name] = numbers
        data["threads"][name] = found
        _write(data)


def _is_video_record(record: str) -> bool:
    try:
        import mc_llm_video

        return mc_llm_video.meta_of(record) is not None
    except Exception:
        return False


def _records_of(message) -> list:
    """Every picture a message of yours keeps, first to last, or none."""
    if getattr(message, "role", "") != "user" or not getattr(message, "image_path", ""):
        return []
    more = getattr(message, "more_images", None) or ()
    return [message.image_path] + [str(entry.get("path") or "") for entry in more
                                   if isinstance(entry, dict) and entry.get("path")]


def picture_record(key, number: int) -> str:
    """The record of picture ``@image.number`` in a thread, or ``""``."""
    for record, found in state(key)["pictures"].items():
        if found == number:
            return record
    return ""


def picture_refs(value) -> list:
    """The pictures a call's ``picture`` names, in order, each once: one reference, or
    several separated by spaces or commas (``picture="@image.3 @image.5"``). Empty when
    any part is no reference."""
    parts = [part for part in re.split(r"[\s,]+", str(value or "").strip()) if part]
    if not parts or not all(REFERENCE.match(part) for part in parts):
        return []
    found = []
    for part in parts:
        if part.lower() not in [each.lower() for each in found]:
            found.append(part)
    return found


def inputs_of(attributes) -> dict:
    """A call's pictures: ``picture`` as one reference or several in order (an edit of
    Krea 2 or MOSS-Image reads more than one), ``first`` and ``last`` one each."""
    inputs = {}
    for slot in INPUTS:
        raw = str((attributes or {}).get(slot) or "").strip()
        if slot == "picture":
            refs = picture_refs(raw)
            if refs:
                inputs[slot] = " ".join(refs)
            elif raw.lower() == NO_PICTURE:
                inputs[slot] = NO_PICTURE
        elif (MASK if slot == "mask" else REFERENCE).match(raw):
            inputs[slot] = raw
    return inputs


def labelled(key, history) -> list:
    """``history`` as the model reads it in a Conversation+ thread: each of your
    messages that holds a picture begins with its number, ``[@image.N]``, and one that
    holds a video with the video's, ``[@video.N]`` (2026-12-09: a video is a video,
    numbered as one, never a picture). Copies: the thread's own messages are never
    changed."""
    if not is_plus(key):
        return list(history)
    records = [record for message in history for record in _records_of(message)]
    videos = [record for record in records if _is_video_record(record)]
    pictures = [record for record in records if record not in videos]
    numbers = number_pictures(key, pictures) if pictures else {}
    video_numbers = number_videos(key, videos) if videos else {}
    shown = []
    for message in history:
        found = _records_of(message)
        record = found[0] if found else ""
        label = ""
        if record and record in video_numbers:
            label = VIDEO_LABEL.format(n=video_numbers[record])
        elif record and record in numbers:
            # A message of several pictures names each of them, first to last, with its
            # place among them.
            shown_numbers = [numbers[each] for each in found if each in numbers]
            if len(shown_numbers) > 1:
                label = " ".join(ORDERED_LABEL.format(i=place, n=number)
                                 for place, number in enumerate(shown_numbers, 1))
            else:
                label = " ".join(PICTURE_LABEL.format(n=number) for number in shown_numbers)
        if label:
            copied = copy.copy(message)
            copied.versions = list(message.versions)
            copied.text = (label + " " + str(message.text or "")).strip()
            shown.append(copied)
        else:
            shown.append(message)
    return shown


# ------------------------------------------------------------- what is said --


def resolve(name, catalog=None) -> dict | None:
    """The macro ``name`` means: the one of that name (or id), else the one macro whose
    name starts with it and a dot -- ``@moss`` when ``moss.image`` is the only MOSS
    macro there is. ``None`` for a name that means none, or more than one."""
    import mc_plus_macros
    import mc_plus_tools

    wanted = str(name or "").strip().lstrip("@").rstrip(".").lower()
    every = mc_plus_macros.catalog() if catalog is None else catalog
    if wanted.startswith("object.info."):
        # A thread's macro of an object (mc_plus_objects), by its exact name or id: it
        # is in ``catalog`` only where its thread handed it in.
        return next((record for record in every if record.get("temporary")
                     and wanted in (record["name"], record["id"])), None)
    if wanted in mc_plus_tools.NAMES:
        # Conversation+'s own tool (mc_plus_tools), where the caller handed it in.
        return next((record for record in every if record["name"] == wanted), None)
    if not wanted or wanted.split(".", 1)[0] in RESERVED:
        return None
    for record in every:
        if record["name"] == wanted or record["id"] == wanted:
            return record
    started = [record for record in every if record["name"].startswith(wanted + ".")]
    return started[0] if len(started) == 1 else None


OBJECT_MACRO_PREFIX = "object.info."
"""The names of the macros ``@object.info`` makes (:data:`mc_plus_objects.MACRO_PREFIX`)."""


def logged(name) -> str:
    """A macro as a log line names it: never by its name, which is the user's own
    (2026-12-14: "we need to remove the real name of the macros out, that's leaking
    PII"), but by a tag (``macro-3f2a``) that is the same for the same macro until Forge
    starts again; a macro of an object's settings, named by the user's file, is
    ``object.info`` alone (:func:`mc_log_privacy.macro_tag`)."""
    import mc_log_privacy

    return mc_log_privacy.macro_tag(name)


_OBJECT_MACRO_NAME = re.compile(re.escape(OBJECT_MACRO_PREFIX) + r"[a-z0-9._-]*[a-z0-9_]",
                                re.IGNORECASE)
"""A macro of an object's settings by its name, which never ends in a full stop
(``mc_plus_objects.macro_name``): a sentence's own stays."""


def logged_words(text) -> str:
    """Words a log line repeats -- a card's error -- with every macro of an object's
    settings named as :func:`logged` names it: ``object.info``, never the file."""
    import mc_log_privacy

    return mc_log_privacy.unmacro(_OBJECT_MACRO_NAME.sub("object.info", str(text or "")))


def mentions(text) -> list:
    """The macros a message names, in order, each once: names that are macros
    (:func:`resolve`)."""
    import mc_plus_macros

    found = []
    every = None
    for match in MENTION.finditer(str(text or "")):
        name = match.group(1).lower().rstrip(".")
        if name.split(".", 1)[0] in RESERVED:
            continue
        if every is None:
            every = mc_plus_macros.catalog()
        record = resolve(name, every)
        if record is not None and record["name"] not in found:
            found.append(record["name"])
    return found


def _inspects(message) -> bool:
    """Whether a message asks to see a picture's notes (:mod:`mc_plus_inspect`)."""
    import mc_plus_inspect

    return mc_plus_inspect.names_in(getattr(message, "text", "") or "")


def _inspected(key, history: list, index: int) -> dict:
    """What a message with ``@inspect`` does (:func:`decide`): its reply is words, the
    notes under them, and no macro runs. One that is nothing but names needs no model."""
    import mc_plus_inspect

    opened = mc_plus_inspect.targets(key, history, index)
    found = {"compare": True, "inspect": True,
             "guides": mc_plus_inspect.block(key, opened, history[:index + 1])}
    if mc_plus_inspect.bare(history[index].text):
        found["canned"] = mc_plus_inspect.canned(key, opened)
    return found


def your_words(text) -> str:
    """A message of yours as a macro's draft: its words with the macros it names, the
    LoRAs it adds (``@forge.lora``) and its picture's number taken out."""
    words = re.sub(r"^(?:\[(?:picture \d{1,2}: )?@image\.\d+\]\s*)+", "", str(text or "").strip())
    import mc_plus_loras

    if mc_plus_loras.names_in(words):
        words = mc_plus_loras.without(words)

    def named(match):
        name = match.group(1).lower().rstrip(".")
        if name.split(".", 1)[0] in RESERVED or resolve(name) is None:
            return match.group(0)
        return ""

    words = MENTION.sub(named, words)
    words = re.sub(r"[ \t]{2,}", " ", words)
    return re.sub(r"^[\s,:;.\-–—]+", "", words).strip()[:6000]


# ----------------------------------------------------------------- wildcards --

WILDCARD_REF = re.compile(r"(?<![\w@.])@wildcard\.([\w\-/.]+)", re.IGNORECASE)
"""``@wildcard.NAME``, ``@wildcard.NAME.before``, ``@wildcard.NAME.after`` in a message:
a wildcard file of the user's (:mod:`mc_wildcards`), ``NAME`` as it is written in
``__NAME__`` -- its path in the Wildcards folder without ``.txt``."""

PLACES = ("before", "after")
MAX_WILDCARDS = 8


OBJECT_WILDCARD_REF = re.compile(r"(?<![\w@.])@object\.wildcard\.([\w\-/.]+?)\.txt(?![\w-]|\.[\w-])",
                                 re.IGNORECASE)
"""``@object.wildcard.FILE.txt``: a line of the Wildcards folder's ``FILE.txt``, read where
it stands as a bare ``@wildcard.FILE`` is (2026-12-11: "Object.wildcard should read from
wildcard folder"); the full file name, as every object is named."""


def wildcard_refs(text) -> list:
    """The wildcards a message names, in order: ``{name, place, span}`` each, ``place``
    ``""`` for a line the model is given (the bare name), ``"before"`` or ``"after"`` for
    one put in front of or after the prompt. A sentence's full stop is no part of a name.
    ``@object.wildcard.FILE.txt`` is a bare name too (:data:`OBJECT_WILDCARD_REF`)."""
    found = []
    for match in OBJECT_WILDCARD_REF.finditer(str(text or "")):
        name = match.group(1).strip("/").rstrip(".")
        if name:
            found.append({"name": name, "place": "", "span": (match.start(), match.end()),
                          "written": match.group(0)})
    for match in WILDCARD_REF.finditer(str(text or "")):
        name = match.group(1).rstrip(".")
        place = ""
        for word in PLACES:
            if name.lower().endswith("." + word):
                name, place = name[:-len(word) - 1], word
                break
        name = name.strip("/").rstrip(".")
        if not name:
            continue
        end = match.start(1) + len(match.group(1).rstrip("."))
        found.append({"name": name, "place": place, "span": (match.start(), end)})
    found.sort(key=lambda ref: ref["span"][0])
    return found[:MAX_WILDCARDS]


def missing_wildcards(text) -> list:
    """The wildcards a message names that have no lines in the Wildcards folder."""
    refs = wildcard_refs(text)
    if not refs:
        return []
    import mc_wildcards

    library = mc_wildcards.Library()
    missing = []
    for ref in refs:
        if not library.values(ref["name"]) and ref["name"] not in missing:
            missing.append(ref["name"])
    return missing


def draw_wildcards(refs, seed: int) -> list:
    """A line for each of ``refs``, drawn from one ``random.Random(seed)`` in order, as
    ``__NAME__`` would be drawn: ``{name, place, line}`` each, ``""`` for one with no
    lines."""
    import random

    import mc_wildcards

    library = mc_wildcards.Library()
    rng = random.Random(int(seed))
    drawn = []
    for ref in refs or ():
        line = library.draw(ref["name"], rng)
        drawn.append({"name": ref["name"], "place": ref.get("place") or "",
                      "line": line if line is not None else ""})
    return drawn


def drawn_for(text) -> list:
    """What a message's wildcards draw when it is sent (:attr:`Message.drawn`), from a
    new seed; ``[]`` for a message that names none."""
    import random

    refs = wildcard_refs(text)
    return draw_wildcards(refs, random.SystemRandom().randrange(2 ** 32)) if refs else []


def becomes_plus(key, text, *, asked: bool = False) -> bool:
    """Whether a thread is Conversation+, or is made one by this message
    (:func:`adopt`), changing nothing."""
    try:
        if key is None or not key.valid or _learn(key):
            return False
        settings = state(key)
        return bool(settings["on"] or (asked and not settings["kept_off"]))
    except Exception:
        logger.debug("Model Chain: could not read whether a thread is Conversation+", exc_info=True)
        return False


def wildcard_refusal(key, text, *, asked: bool = False) -> str:
    """The sentence a message is refused with when it names a wildcard the Wildcards
    folder has no lines for, in a thread that is Conversation+ or that this message
    makes one; ``""`` when it may go. A name is quoted, so the log leaves it out."""
    if not wildcard_refs(text) or not becomes_plus(key, text, asked=asked):
        return ""
    try:
        missing = missing_wildcards(text)
    except Exception:
        logger.debug("Model Chain: could not read the Wildcards folder", exc_info=True)
        return ""
    if not missing:
        return ""
    written = {}
    for ref in wildcard_refs(text):
        written.setdefault(ref["name"], ref.get("written") or f"@wildcard.{ref['name']}")
    if len(missing) == 1:
        return f'The Wildcards folder has no lines for "{written.get(missing[0], "@wildcard." + missing[0])}".'
    named = ", ".join(f'"{written.get(name, "@wildcard." + name)}"' for name in missing[:3])
    return f"The Wildcards folder has no lines for {named}."


_LABELS = re.compile(r"^(?:\[@(?:image|video)\.\d{1,4}\]\s*)+")


def _seed_text(text) -> str:
    """A message's words without the numbers a Conversation+ thread puts in front of
    them (:func:`labelled`): what its wildcards' own seed is taken from, so a reading
    with the numbers and one without draw the same."""
    return _LABELS.sub("", str(text or "")).strip()


def _drawn_of(message, refs) -> list:
    """The lines a message's wildcards drew: those it kept when it was sent, when they
    are for the names it holds now; else drawn from its words' own seed, the same at
    every reading -- a message kept before there were wildcards, or one edited since."""
    kept = list(getattr(message, "drawn", None) or [])
    if [(entry.get("name"), entry.get("place")) for entry in kept] == \
            [(ref["name"], ref["place"]) for ref in refs]:
        return kept
    import zlib

    return draw_wildcards(refs, zlib.crc32(_seed_text(getattr(message, "text", "")).encode("utf-8")))


def wildcard_words(entry: dict, bbox: bool) -> str:
    """What the model reads where a message names a wildcard: the line it drew, and
    for one put in front of or after the prompt, that it is put there."""
    name, line = entry["name"], str(entry.get("line") or "").strip()
    if not line:
        return f"[wildcard {name}: it has no lines]"
    place = entry.get("place") or ""
    if not place:
        return f"[wildcard {name}: {line}]"
    where = "in front of" if place == "before" else "at the end of"
    if bbox:
        return f"[wildcard {name}, put {where} your caption for you: {line}]"
    return (f"[wildcard {name}: a line of it is put {where} your prompt for you, a new one "
            f"for each picture, such as: {line}]")


def with_wildcards(text, entries, bbox: bool) -> str:
    """``text`` with each wildcard it names as the model reads it (:func:`wildcard_words`)."""
    refs = wildcard_refs(text)
    if not refs:
        return str(text or "")
    out, last = [], 0
    for ref, entry in zip(refs, entries):
        start, end = ref["span"]
        out.append(text[last:start])
        out.append(wildcard_words(entry, bbox))
        last = end
    out.append(text[last:])
    return "".join(out)


def drawn_history(key, history, last=None) -> list:
    """``history`` as the model reads it, each wildcard a message of yours names in its
    place (:func:`with_wildcards`), the lines each message drew (:func:`_drawn_of`) --
    or, for your last message, ``last`` when given: a re-rolled prompt's own. Copies:
    the thread's own messages are never changed."""
    history = list(history)
    if not is_plus(key):
        # Elsewhere a message is sent as it was typed: a wildcard is Conversation+'s.
        return history
    try:
        bbox = bool(state(key)["bbox"])
    except Exception:
        bbox = False
    final = max((at for at, message in enumerate(history)
                 if getattr(message, "role", "") == "user"), default=-1)
    shown = []
    for at, message in enumerate(history):
        text = str(getattr(message, "text", "") or "")
        refs = wildcard_refs(text) if getattr(message, "role", "") == "user" else []
        if not refs:
            shown.append(message)
            continue
        entries = list(last) if (last is not None and at == final) else _drawn_of(message, refs)
        if len(entries) != len(refs):
            entries = _drawn_of(message, refs)
        copied = copy.copy(message)
        copied.versions = list(message.versions)
        copied.text = with_wildcards(text, entries, bbox)
        shown.append(copied)
    return shown


def message_wildcards(message) -> list:
    """``{name, place, line}`` for each wildcard a message of yours names, as it drew."""
    text = str(getattr(message, "text", "") or "")
    refs = wildcard_refs(text)
    return _drawn_of(message, refs) if refs else []


def redrawn(entries, seed: int) -> list:
    """``entries`` drawn again from ``seed``: a re-rolled prompt's lines."""
    return draw_wildcards([{"name": entry["name"], "place": entry.get("place") or ""}
                           for entry in entries or ()], seed)


def redraft(draft, old, new) -> str:
    """``draft`` with each line a bare wildcard drew in ``old`` replaced by the one it
    drew in ``new``, where the draft holds it word for word -- your words as a draft
    hold it (:func:`spoken`): a re-rolled prompt's draft. A line the model wrote in its
    own words is left; the conversation it reads carries the new one."""
    text = str(draft or "")
    for was, now in zip(old or (), new or ()):
        if (was.get("place") or "") or (now.get("place") or ""):
            continue
        line, fresh = str(was.get("line") or ""), str(now.get("line") or "")
        if line and line in text:
            text = text.replace(line, fresh, 1)
    return text


def spoken(text, entries) -> str:
    """``text`` as a macro's draft: a bare wildcard's line where it stands, and a name
    whose line is put in front of or after the prompt taken out."""
    refs = wildcard_refs(text)
    if not refs:
        return str(text or "")
    out, last = [], 0
    for ref, entry in zip(refs, entries):
        start, end = ref["span"]
        out.append(text[last:start])
        if not (entry.get("place") or ""):
            out.append(str(entry.get("line") or ""))
        last = end
    out.append(text[last:])
    return "".join(out)


def _attributes(text) -> tuple:
    """``(attributes, quoted)``: a call's attributes by lower-case name, and whether
    every one was in double quotes, as asked."""
    found, quoted = {}, True
    for match in ATTR.finditer(str(text or "")):
        groups = match.groups()[1:]
        value = next((group for group in groups if group is not None), "")
        quoted = quoted and groups[0] is not None
        found.setdefault(match.group(1).lower().replace("-", "_"), value.strip())
    return found, quoted


def _call(attrs_text, body, span, closed: bool = True) -> dict | None:
    attrs, quoted = _attributes(attrs_text)
    name = attrs.get("name", "").lstrip("@").lower()
    if not name:
        return None
    inputs = inputs_of(attrs)
    form = "macro"
    if attrs.get("prompt") and not (body or "").strip():
        body, form = attrs["prompt"], "prompt"
    elif not closed:
        form = "open"
    elif not quoted:
        form = "quotes"
    settings = {key: value[:200] for key, value in attrs.items() if key not in CALL_WORDS}
    return {"name": name[:48], "prompt": (body or "").strip()[:MAX_PROMPT], "inputs": inputs,
            "fixed": body is None, "span": span, "form": form,
            "settings": dict(list(settings.items())[:MAX_SETTINGS])}


def calls(text) -> list:
    """The calls a reply makes: ``[{name, prompt, inputs, fixed, span, form, settings}]``,
    every one, in order; ``settings`` are the attributes that are not the call's own
    (:data:`CALL_WORDS`), each a setting it changes, by its key in the macro's sheet.

    As many as the reply wrote: a reply asked for five pictures runs five (2026-12-11:
    "I need it to run however many i told it to!"). Until then a reply's fifth call and
    every one after it were dropped, and nothing said so.

    As asked -- ``<macro name="NAME">the prompt</macro>``, or ``<macro name="NAME"/>`` --
    and as models write them otherwise: in other quotes or none (``form`` "quotes"),
    with the prompt in a ``prompt`` attribute ("prompt"), and the last call left open
    to the end of its paragraph ("open"). :func:`settle` writes those again as asked
    before a reply is saved."""
    text = str(text or "")
    found = []
    at = 0
    while True:
        tag = TAG.search(text, at)
        if tag is None:
            break
        if tag.group("closing"):
            call = _call(tag.group("attrs"), None, tag.span())
            at = tag.end()
        else:
            # A call's words end at its close; one left open ends at its paragraph's
            # end, or where the next call starts.
            following = TAG.search(text, tag.end())
            limit = following.start() if following else len(text)
            close = CLOSE.search(text, tag.end(), limit)
            if close is not None:
                call = _call(tag.group("attrs"), text[tag.end():close.start()],
                             (tag.start(), close.end()))
                at = close.end()
            else:
                stop = PARAGRAPH_END.search(text, tag.end(), limit)
                end = stop.start() if stop else limit
                words = text[tag.end():end].rstrip()
                call = _call(tag.group("attrs"), words, (tag.start(), tag.end() + len(words)),
                             closed=False)
                at = max(end, tag.end())
        if call is not None:
            found.append(call)
    return found


ESCAPED_CALL = re.compile(r"""<macro\b[^<>]*?=\s*\\["']""", re.IGNORECASE)
"""A call whose quotes are escaped, as one written inside a JSON string has them."""
_JSON_STRING = re.compile(r'"((?:[^"\\]|\\.)*)(?:"|\\?\Z)', re.DOTALL)
_JSON_OPENS = re.compile(r"^[ \t]*(?:```(?:json)?[ \t]*\n[ \t]*)?(?=[\[{\"])", re.IGNORECASE | re.MULTILINE)
_ESCAPES = {"n": "\n", "r": "", "t": "\t"}


def _unescaped(text: str) -> str:
    """``text`` with one level of a JSON string's escapes taken off."""
    plain = re.sub(r"\\(?:u([0-9a-fA-F]{4})|([\"'\\/nrt]))",
                   lambda found: chr(int(found.group(1), 16)) if found.group(1)
                   else _ESCAPES.get(found.group(2), found.group(2)), text)
    # A character JSON writes as two halves is one again.
    return plain.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def unwrapped(text) -> str:
    """A reply written inside JSON -- ``{"reply": "Here is one.\\n\\n<macro
    name=\\"NAME\\">..."}`` -- as the reply it holds: the words and the calls its strings
    carry, their escapes taken off, one whose end was cut off included. Any other reply
    is answered as it was.

    2026-12-24: after deep vision's questions, answered in JSON, the model went on in
    JSON for the reply. Nine calls with layouts were read as calls of a macro named
    ``\\``, none ran, and your message ran as a prompt instead: one picture made of
    pictures."""
    text = str(text or "")
    escaped = ESCAPED_CALL.search(text)
    if escaped is None:
        return text
    opens = list(_JSON_OPENS.finditer(text, 0, escaped.start()))
    if opens:
        found = opens[0]
        held = []
        for string in _JSON_STRING.finditer(text, found.end()):
            # The words and the calls: a key or a tool's name is one word.
            words = _unescaped(string.group(1))
            if "<macro" in words.lower() or len(words.split()) > 2:
                held.append(words.strip())
        inside = "\n\n".join(held)
        # Every call there was, or it was no JSON: words that open with a quotation mark.
        if len(TAG.findall(inside)) == len(re.findall(r"<macro\b", text, re.IGNORECASE)):
            return "\n\n".join(part for part in (text[:found.start()].rstrip(), inside) if part)
    # No JSON around it that reads: its escapes alone come off.
    before, after = text[:escaped.start()], text[escaped.start():]
    if re.search(r"\{\s*\"", after):
        # A layout with its quotes as they should be, in a call whose own are escaped:
        # only the tags and the line breaks between the calls are read.
        after = re.sub(r"<macro\b[^<>]*>", lambda tag: _unescaped(tag.group(0)), after,
                       flags=re.IGNORECASE)
        after = re.sub(r"(?<=</macro>)(?:\\n|\s)+", lambda gap: _unescaped(gap.group(0)), after,
                       flags=re.IGNORECASE)
        return re.sub(r"(?:\\n)+\Z", lambda gap: _unescaped(gap.group(0)), before) + after
    return (_unescaped(before) if "\\n" in before else before) + _unescaped(after)


def _attribute(value) -> str:
    return " ".join(str(value).replace('"', "'").replace("<", "‹").replace(">", "›").split())[:200]


def written(name, prompt="", inputs=None, fixed: bool = False, settings=None) -> str:
    """A call as it is asked for, and as the thread keeps it."""
    attrs = f' name="{name}"' + "".join(f' {slot}="{(inputs or {})[slot]}"' for slot in INPUTS
                                         if (inputs or {}).get(slot))
    attrs += "".join(f' {key}="{_attribute(value)}"' for key, value in list((settings or {}).items())[:MAX_SETTINGS]
                     if re.match(r"^[a-z][a-z0-9_]{0,39}$", str(key)) and str(key) not in CALL_WORDS)
    words = _safe_prompt(prompt)
    if fixed or not words:
        return f"<macro{attrs}/>"
    return f"<macro{attrs}>{words}</macro>"


def _tool_call(body) -> tuple:
    """``(name, arguments)`` from a tool call's body -- JSON, as Hermes and Qwen write
    it, or Qwen's XML (``<function=NAME><parameter=prompt>``) -- or ``("", {})``."""
    body = str(body or "").strip()
    if body.startswith("{"):
        try:
            data, _ = json.JSONDecoder().raw_decode(body)
        except ValueError:
            return "", {}
        if not isinstance(data, dict):
            return "", {}
        name = data.get("name") or data.get("function") or data.get("macro") or ""
        arguments = data.get("arguments", data.get("parameters", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {"prompt": arguments}
        return str(name or ""), arguments if isinstance(arguments, dict) else {}
    function = FUNCTION.search(body)
    if function is None:
        return "", {}
    arguments = {match.group("name").lower(): match.group("value").strip()
                 for match in PARAMETER.finditer(function.group("body"))}
    return function.group("name"), arguments


def _from_tool(body, every) -> dict | None:
    """The macro call a tool call makes, or ``None`` for a tool call naming none."""
    name, arguments = _tool_call(body)
    arguments = {str(key).lower(): value for key, value in arguments.items()}
    record = resolve(name, every)
    if record is None and str(name).lower() in GENERIC_TOOLS:
        record = resolve(arguments.get("name") or arguments.get("macro") or "", every)
    if record is None:
        return None
    prompt = next((str(arguments[key]) for key in PROMPT_KEYS if arguments.get(key)), "")
    inputs = inputs_of(arguments)
    # Every other argument is a setting the call changes, as an attribute is (``_call``).
    own = set(PROMPT_KEYS) | set(CALL_WORDS) | {"macro", "function"}
    settings = {}
    for given, value in arguments.items():
        word = str(given).lower().replace("-", "_")
        if (word not in own and isinstance(value, (str, int, float, bool))
                and re.match(r"^[a-z][a-z0-9_]{0,39}$", word)):
            settings[word] = str(value).strip()[:200]
    return {"name": record["name"], "prompt": prompt.strip()[:MAX_PROMPT], "inputs": inputs,
            "fixed": not prompt.strip(), "settings": dict(list(settings.items())[:MAX_SETTINGS])}


def _settings_kept(record, settings) -> tuple:
    """A call's ``settings`` as the thread keeps them: ``(kept, dropped)``, by their keys
    as :func:`calls` reads them (lower case, ``_`` for ``-``: the sheet's own). Kept: the
    ones ``record`` lets the model change. Dropped: every other -- a setting the macro
    runs as it has it, or a word that names none of its settings -- left out of the
    saved reply, so the model never reads back a change that did not run and writes it
    again. With no macro to read them against, all are kept: the call fails for its name."""
    if record is None:
        return dict(settings or {}), {}
    import mc_plus_macros

    allowed = mc_plus_macros.allowed_keys(record)
    kept, dropped = {}, {}
    for key, value in (settings or {}).items():
        (kept if key in allowed else dropped)[key] = value
    return kept, dropped


def settle(text, *, mentioned=(), pinned: str = "", words: str = "", picture: str = "",
           said: list | None = None, extra=(), cut: bool = False,
           drafted: str = "", chosen: str = "", each=(), frames: bool = True,
           shaped: bool = True) -> tuple:
    """A Conversation+ reply as it is saved: ``(text, calls, notes)``.

    Added on 2026-12-09, when a reply to a message naming a macro called nothing the
    server could read and nothing said so. So the reply's calls are written as asked
    wherever the model wrote them otherwise (:func:`calls`; a tool call naming a
    macro, in Hermes's JSON or Qwen's XML; a macro's name cut short, :func:`resolve`),
    which keeps one form in the thread for the page to draw and the model to read
    back; and a macro ``mentioned`` -- named in your message -- or ``pinned`` -- the
    thread's pin, named in every message that names none (E) -- that the reply does
    not call is called at its end, with ``words`` (:func:`your_words`) as its draft:
    naming a macro runs it. One that needs a picture is called only with ``picture``,
    the ``@image.N`` your message carries; without one, the model's answer -- most
    likely asking for one -- stands, and ``said`` (a list, when given) is handed the
    sentence the page shows for it.

    A call keeps only the settings its macro lets the model change (:func:`_settings_kept`):
    since 2026-12-09 nothing is, until the user ticks it, and a setting the model writes
    anyway is left out of the reply and handed to its job as ``refused``, which says on
    its card that it ran as the macro has it.

    ``cut``: the reply's length limit ended it (llama-server's ``finish_reason`` was
    ``length``), so its last call, left open, was cut off where it stood -- marked
    ``cut``, it is never run (2026-12-12: a BBox layout cut short ran as words).

    ``chosen``: a macro ``@deepvision.layout`` chose to make its layout into, from a
    message that named none, called as a named one is with ``drafted``.

    ``each``: ``(pictures, unnamed)`` (:func:`mc_plus_refer.each_of`) -- a call of a
    macro that takes pictures naming two or more of ``pictures``, and none of anything
    else, is written as one call a picture, and a call naming none as one call for each
    of ``unnamed``: your *each*, and results, which are alternatives (2026-12-19).

    ``frames``: whether you spoke of a first or a last frame (:func:`frames_asked`). When
    you did not, a call of a reference to video keeps one picture, its reference
    (:func:`_roles_kept`).

    ``shaped``: whether you asked for a shape (:func:`shape_asked`). When you did not, a
    size in a call is marked ``size_area``, which a reference to video reads as how many
    pixels to spend: the shape is its reference's (:func:`mc_plus_jobs._takes_reference_size`).

    ``calls``: as :func:`calls` reads the settled text, those added last marked
    ``added``, those that set what their macro does not let them ``refused``, and one
    the limit cut off ``cut``.
    ``notes``: what was done, in a few words each, for the log -- never the reply's
    text, a prompt or the file a macro of an object was made of (:func:`logged`)."""
    import mc_plus_macros
    import mc_plus_tools

    text = str(text or "")
    notes = []
    # ``extra``: the thread's macros of objects (mc_plus_objects), which a reply may call
    # by name though no list names them.
    every = mc_plus_macros.catalog() + [record for record in extra or () if isinstance(record, dict)]
    pieces = []
    for match in TOOL_CALL.finditer(text):
        call = _from_tool(match.group("body"), every)
        if call is None:
            notes.append("a tool call that names no macro was left as written")
            continue
        pieces.append((match.span(), written(call["name"], call["prompt"], call["inputs"],
                                             call["fixed"], call.get("settings"))))
        notes.append(f"a tool call of @{logged(call['name'])} was written as a macro call")
    for (start, end), piece in reversed(pieces):
        text = text[:start] + piece + text[end:]
    if not frames:
        text = _roles_kept(text, every, notes)
    if each or any(name in text for name in mc_plus_tools.NAMES):
        text = _one_each(text, each or ((), ()), every, notes)
    text = mc_plus_tools.joined_as_asked(mc_plus_tools.before_upscale(text), words)
    refused = {}
    read = calls(text)
    cut_at = len(read) - 1 if cut and read and read[-1]["form"] == "open" else None
    if cut_at is not None:
        notes.append(f"the reply reached its length limit inside its call of "
                     f"@{logged(read[cut_at]['name'])}, which was cut off and is not run")
    for index in reversed(range(len(read))):
        call = read[index]
        record = resolve(call["name"], every)
        name = record["name"] if record is not None else call["name"]
        settings, dropped = _settings_kept(record, call.get("settings"))
        if dropped:
            refused[index] = dropped
            named = [key for key in dropped if key in {row["key"] for row in record["sheet"]}]
            if named:
                notes.append(f"the call of @{logged(name)} set {', '.join(named)}, which the macro does "
                             "not let the model change: left out, it runs as the macro has it")
            if len(dropped) > len(named):
                notes.append(f"the call of @{logged(name)} had {len(dropped) - len(named)} word(s) that "
                             "name no setting of its, left out")
        if call["form"] == "macro" and name == call["name"] and not dropped:
            continue
        start, end = call["span"]
        text = text[:start] + written(name, call["prompt"], call["inputs"], call["fixed"],
                                      settings) + text[end:]
        if call["form"] == "macro" and name == call["name"]:
            continue
        reason = {"quotes": "written in other quotes", "prompt": "with its prompt in an attribute",
                  "open": "left open"}.get(call["form"], f"named @{logged(call['name'])}")
        notes.append(f"a call of @{logged(name)} {reason} was written as asked")
    found = calls(text)
    called = {call["name"] for call in found}
    added = 0
    drafted_names = set()
    wanted = [(name, "your message named") for name in mentioned or ()]
    if pinned:
        wanted.append((pinned, "the thread pins"))
    if chosen:
        wanted.append((chosen, "deep vision chose for its layout"))
    for name, why in wanted:
        record = resolve(name, every)
        if record is None or record["name"] in called:
            continue
        if record["name"] in mc_plus_tools.WORDED:
            # Its call is steps or what to look for, not your words: the reply says those or
            # asks you for them.
            notes.append(f"the reply did not call @{record['name']}, which {why}; nothing ran for it")
            if said is not None and not found:
                said.append(f"Nothing was made: the reply did not call @{record['name']}.")
            continue
        fixed = record["prompt"]["mode"] == mc_plus_macros.FIXED
        inputs = {}
        refs = picture_refs(picture)
        if mc_plus_macros.needs_picture(record):
            if not refs:
                notes.append(f"the reply did not call @{logged(record['name'])}, which {why}; it "
                             "needs a picture and your message carries none, so nothing ran")
                if said is not None:
                    said.append(f"Nothing was made: @{record['name']} needs a picture, and "
                                "your message carries none.")
                continue
            inputs["first"] = refs[0]
        elif record["kind"] in mc_plus_macros.WORKS_FROM_PICTURES and refs:
            # Every picture your message carries, in the order attached; the run hands
            # the macro's model as many of them as it reads.
            inputs["picture"] = " ".join(refs)
        elif record["kind"] == mc_plus_macros.REF_VIDEO and no_picture_asked(words):
            inputs["picture"] = NO_PICTURE
        # ``drafted``: what the reply itself wrote for it -- the layout
        # ``@deepvision.layout`` asked for -- which runs as written, not your words
        # (2026-12-15: a layout of one picture with the character of another ran from
        # the words of the message instead).
        own = drafted if drafted and not fixed else ""
        apart = _apart(each, refs) if mc_plus_macros.takes_pictures(record) else []
        asked = "" if fixed else (own or words)
        if record["name"] == "upscale":
            apart = refs
            asked = mc_plus_tools.words_of("upscale", words)
        for piece in ([{**inputs, "picture": ref} for ref in apart] or [inputs]):
            text = text.rstrip() + "\n\n" + written(record["name"], asked, piece, not asked and fixed)
            added += 1
        called.add(record["name"])
        if own:
            drafted_names.add(record["name"])
        notes.append(f"the reply did not call @{logged(record['name'])}, which {why}; "
                     + ("it was called with its fixed prompt" if fixed
                        else "it was called with the layout deep vision wrote" if own
                        else "it was called with your words as its draft"))
    found = calls(text)
    for call in found[len(found) - added:] if added else ():
        call["added"] = True
        if call["name"] in drafted_names:
            call["drafted"] = True
    for index, dropped in refused.items():
        if index < len(found):
            found[index]["refused"] = dropped
    if cut_at is not None and cut_at < len(found):
        found[cut_at]["cut"] = True
    if not shaped:
        for call in found:
            if (call.get("settings") or {}).get("size"):
                call["size_area"] = True
    read = [call["span"] for call in found]
    if any(not any(start <= at.start() < end for start, end in read)
           for at in re.finditer(r"<\s*macro\b", text, re.IGNORECASE)):
        notes.append("the reply wrote a call that could not be read")
    return text, found, notes


FRAME_WORDS = re.compile(
    r"\b(?:first|last|start(?:s|ed|ing)?|begin(?:s|ning)?|opens|opening|end(?:s|ed|ing)?|"
    r"finish(?:es|ed|ing)?|final|closes|closing|(?:key)?frames?)\b", re.IGNORECASE)
"""The words a message that gives a picture a place in the video uses."""
FRAMES_BACK = 4
"""How many of your messages back such a word still counts: "the same, but slower" keeps
the frames you asked for before it."""


def frames_asked(history) -> bool:
    """Whether one of your last :data:`FRAMES_BACK` messages speaks of a first or a last
    frame, or of what a video starts or ends on (:data:`FRAME_WORDS`)."""
    yours = [message for message in history or () if getattr(message, "role", "") == "user"]
    return any(FRAME_WORDS.search(re.sub(r"@\S+", " ", str(getattr(message, "text", "") or "")))
               for message in yours[-FRAMES_BACK:])


SHAPE_WORDS = re.compile(
    r"\b(?:portrait|landscape|vertical(?:ly)?|horizontal(?:ly)?|squared?|(?:ultra)?wide\s?screen|"
    r"wider|narrower|taller|aspect|ratio|shape|"
    r"wide(?!\s*-?\s*(?:shot|angle|lens|eyed|open|awake|smile))|"
    r"tall(?=\s*(?:video|clip|one|version|format|frame|screen|[.,!?;]|$)))\b"
    r"|\b\d{2,5}\s*[x\u00d7]\s*\d{2,5}\b|\b\d{1,2}\s*:\s*\d{1,2}\b", re.IGNORECASE)
"""The words of a message that asks for a video's shape, not only for how big it is."""


def shape_asked(history) -> bool:
    """Whether one of your last :data:`FRAMES_BACK` messages asks for a shape
    (:data:`SHAPE_WORDS`). With none, a reference to video takes its reference's
    (2026-12-26: "i want our reference macro to use first reference image as output
    dimensions"), and a size the model writes is only how many pixels it may spend."""
    yours = [message for message in history or () if getattr(message, "role", "") == "user"]
    return any(SHAPE_WORDS.search(re.sub(r"@\S+", " ", str(getattr(message, "text", "") or "")))
               for message in yours[-FRAMES_BACK:])


NO_PICTURE_WORDS = re.compile(
    r"\b(?:(?:no|without)\s+(?:(?:a|an|any|the|my)\s+)?(?:(?:reference|input|source|starting)\s+)?"
    r"(?:image|picture|photo|reference|input)s?|(?:text|prompt|words)[\s-]+(?:only|alone)|"
    r"(?:only|just)\s+(?:(?:the|my|a)\s+)?(?:text|prompt|words)|text[\s-]+to[\s-]+video)\b", re.IGNORECASE)
"""The words that ask for a video made of the prompt alone."""


def no_picture_asked(text) -> bool:
    """Whether a message asks for no picture at all ("prompt only", "without a reference").
    Read only where no reply chose: a macro of a fixed prompt, and one the reply did not
    call. A reply's own ``picture="none"`` stands whatever the words."""
    return bool(NO_PICTURE_WORDS.search(re.sub(r"@\S+", " ", str(text or ""))))


def _roles_kept(text: str, every, notes: list) -> str:
    """``text`` with each call of a reference to video written with its reference alone:
    a picture you gave no place in the video is the reference, never a frame (2026-12-23:
    "i would need to tell the LLM explicitly ... if i just pass one image and don't
    declare ... the model should know to choose the most relevant single image as a
    reference"). Only the call's opening is written again; its prompt stays as it is."""
    import mc_plus_macros

    for call in reversed(calls(text)):
        inputs = call.get("inputs") or {}
        if not (inputs.get("first") or inputs.get("last")) or inputs.get("picture") == NO_PICTURE:
            # A frame beside picture="none" was put there on purpose.
            continue
        record = resolve(call["name"], every)
        if record is None or record["kind"] != mc_plus_macros.REF_VIDEO:
            continue
        kept = inputs.get("picture") or inputs.get("first") or inputs.get("last")
        start, _ = call["span"]
        tag = TAG.match(text, start)
        if tag is None:
            continue
        attrs = re.sub(r"""\s+(?:picture|first|last)\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'<>]+)""", "",
                       tag.group("attrs"), flags=re.IGNORECASE).rstrip()
        text = (text[:start] + f'<macro{attrs} picture="{kept}"' + (tag.group("closing") or "") + ">"
                + text[tag.end():])
        notes.append(f"the call of @{logged(record['name'])} gave a picture a place in the video, "
                     "which your messages do not ask for: it is the reference")
    return text


def _apart(each, refs) -> list:
    """The pictures a call :func:`settle` adds is written as one call each for: ``each``'s
    ``unnamed`` when the call names none, or names only ``each``'s pictures."""
    try:
        pictures, unnamed = each
    except (TypeError, ValueError):
        return []
    unnamed = [str(word) for word in unnamed or () if str(word).strip()]
    wanted = {str(word).lower() for word in pictures or ()}
    if len(unnamed) < 2 or any(ref.lower() not in wanted for ref in refs or ()):
        return []
    return unnamed


def _one_each(text: str, each, every, notes: list) -> str:
    """``text`` with each call that should be one a picture written as several
    (:func:`settle`'s ``each``)."""
    import mc_plus_macros
    import mc_plus_tools

    try:
        pictures, unnamed = each
    except (TypeError, ValueError):
        return text
    wanted = {str(word).lower() for word in pictures or ()}
    unnamed = [str(word) for word in unnamed or () if str(word).strip()]
    for call in reversed(calls(text)):
        if call["form"] == "open":
            continue
        record = resolve(call["name"], every)
        if record is None or not mc_plus_macros.takes_pictures(record) or record["name"] == "concatenate":
            # @concatenate is one call for them all.
            continue
        inputs = dict(call.get("inputs") or {})
        named = picture_refs(inputs.get("picture") or "")
        if len(named) >= 2 and all(ref.lower() in wanted for ref in named):
            parts = named
        elif (not inputs.get("picture") and not inputs.get("first") and not inputs.get("last")
              and len(unnamed) >= 2):
            parts = unnamed
        elif mc_plus_tools.is_one(record) and len(named) >= 2 and "@step." not in text.lower():
            parts = named
        else:
            continue
        start, end = call["span"]
        pieces = [written(call["name"], call["prompt"], {**inputs, "picture": ref}, call["fixed"],
                          call.get("settings")) for ref in parts]
        text = text[:start] + "\n\n".join(pieces) + text[end:]
        notes.append(f"a call of @{logged(record['name'])} for {len(parts)} pictures to work from "
                     f"one by one was written as {len(parts)} calls")
    return text


def settable_keys(record: dict) -> list:
    """The settings a call may change on ``record``: those ticked, its size only while it
    offers sizes (a WanGP macro whose sizes WanGP has not said offers none)."""
    import mc_plus_size

    return [key for key in record.get("editable") or []
            if key != "size" or mc_plus_size.model_line(record)]


def macro_note(record: dict) -> str:
    """A macro's note: one line the system prompt lists it by, so the model knows what
    there is and can choose among the macros not in use -- its name, what it makes, its
    model and the user's description of it, and whether it runs a fixed prompt, how many
    pictures it reads or that it needs one. Taken from the macro as it is saved each time
    the list is made, never written by the model, so every macro has one and it is never
    out of date.

    2026-12-22: "Just a high level of what it is (model type, image, edit, or video) etc,
    then the greater detail could be pulled from the reference only when we need to create
    content"; "The macro notes should not be written by the LLM, it just needs to be
    extracted content from the full macro". How to prompt it, its settings, sizes, seed and
    LoRAs are its reference (:func:`guide_block`): with the message while it is in use, and
    the moment a call of it opens."""
    import mc_plus_macros

    kind = record.get("kind")
    words = [mc_plus_macros.KIND_WORDS.get(kind) or str(kind or ""),
             mc_plus_macros.FAMILIES.get(record.get("family"), str(record.get("family") or ""))]
    label = " ".join(str(record.get("label") or "").split())
    if label:
        words.append(f'"{label}"')
    if kind == mc_plus_macros.EDIT:
        limit = mc_plus_macros.picture_limit(record)
        words.append(f"up to {limit} pictures" if limit > 1 else "1 picture")
    elif kind == mc_plus_macros.REF:
        words.append('needs that picture, as picture="@image.N"')
    elif kind == mc_plus_macros.FRAME_VIDEO:
        words.append("needs a picture")
    elif kind == mc_plus_macros.REF_VIDEO:
        words.append('takes that one picture, as picture="@image.N", or picture="none" when the '
                     "user wants none")
    if (record.get("prompt") or {}).get("mode") == mc_plus_macros.FIXED:
        words.append("fixed prompt")
    return f"@{record['name']}: " + ", ".join(word for word in words if word)


def macros_lines(catalog) -> list:
    """The list of the user's macros in a Conversation+ system prompt: a note each
    (:func:`macro_note`), by kind in the order of :data:`mc_plus_macros.KINDS`."""
    import mc_plus_macros

    order = {kind: at for at, kind in enumerate(mc_plus_macros.KINDS)}
    ranked = sorted(catalog, key=lambda record: order.get(record.get("kind"), len(order)))
    return ["- " + macro_note(record) for record in ranked] or ["- none yet"]


LOOKUP_LINE = (
    "What you noted of a picture you saw, what you found looking closer, what you saw in a "
    "video and the prompt a macro made one from come with the user's message while it is "
    "in play: what their message carries or names, the user's last attachments, and the "
    "last exchange -- the message your last reply answered and the pictures that reply "
    "made. Any other picture or video is only its number. To read your notes of one, write "
    '<notes of="@image.N"/> or <notes of="@video.N"/> in your reply where you need them: '
    "they follow it, and you go on from there. Look one up only when you need it.")
"""How a Conversation+ thread's model reads a picture's notes that are not in play
(:func:`mc_llm_picture_notes.in_play`, ``mc_llm_conversation_ops._with_lookups``)."""


OBJECTS_LINE = (
    "[Objects]\n"
    "A message may hand you a file from the user's objects folder, or the settings a picture "
    "or video was made with, by @object.FILE, @object.info.FILE, @object.info.attach.NAME, "
    "@image.N.info or @video.N.info: how each works comes with the message that has one. A "
    "macro such a message names, such as object.info.FILE, may be called later as it was "
    "then.")
"""What a Conversation+ system prompt says of ``@object`` (2026-12-11: "This @object tool
should be defined somewhere teh same as the other in the hidden system prompt"): that it
is there, the whole of it (:data:`mc_plus_objects.NOTE`) going with a message that uses
it (:func:`message_rules`)."""

WILDCARD_RULE = (
    "A [wildcard NAME: ...] in a message is a line drawn from the user's wildcard file "
    "NAME for what is made now: use it in what you make. Where it says the line is put "
    "in front of or at the end of your prompt or caption for you, do not write it again, "
    "and do not contradict it.")
"""What goes with a message that draws a wildcard (2026-12-11: "@wildcard.kangles tells the
LLM a wildcard is in play")."""

SIZE_RULE = (
    'A size is written size="WIDTHxHEIGHT", the two numbers alone, and is one of its sizes '
    "here. Pick the one that matches what the user asks for -- bigger or smaller, wider or "
    "taller, a shape such as 16:9 or portrait -- from the size it is at now, which comes "
    "with a message that asks about a size.")
"""What a macro's reference says of its size while the model may set it (2026-12-12: "our
LLM should be left to decide from whast is recommmended... which is a subset table")."""

SIZE_OF_REFERENCE = (
    "The video takes its reference's shape by itself, so leave size out unless the user asks "
    "for another shape, or for a bigger or a smaller video. For bigger or smaller alone, only "
    "how many pixels the size has counts: the shape stays the reference's.")
"""What a reference to video's rules add to :data:`SIZE_RULE` (2026-12-26)."""


def follows_reference(record: dict) -> bool:
    """Whether a macro's video takes its reference's shape: a reference to video, unless a
    size was set for it by hand to run at as it is."""
    import mc_plus_macros

    return (record.get("kind") == mc_plus_macros.REF_VIDEO
            and (record.get("size") or {}).get("mode") != mc_plus_macros.SIZE_FIXED)


SEED_RULE = (
    "Each run draws a new seed until a call fixes one: seed=\"same\" fixes the seed the "
    "macro last used here, seed=\"@image.N\" or \"@video.N\" the seed that picture or video "
    "was made with, and a number that number. A fixed seed stays for every later run of that "
    "macro in this conversation, until a call gives seed=\"new\": a new one each run again. "
    "Fix one when the user wants to keep a picture's look or names a seed, and give "
    "seed=\"new\" when they want something different again.")
"""What a macro's reference says of its seed while the model may set it (2026-12-12: "lets
give llm the ability to fix or set a seed instead if random")."""


def plus_note(key) -> str:
    """What a Conversation+ thread's system prompt ends with, or ``""`` for any other.

    The rules that hold for every message, and a note of each macro (:func:`macro_note`):
    never a macro's reference, its settings or sizes, and nothing of the thread's BBox, so
    llama-server's cache of the conversation holds from one message to the next however
    a macro's guide, settings or sizes change and whenever BBox is turned on or off. A
    macro's reference goes with the message while it is in use and the moment a call of
    it opens; the rules of BBox, of a wildcard and of ``@object`` with the message they are
    for (:func:`message_rules`).

    2026-12-22: "we dont need all that sitting in the cache! Just like how images have
    notes, i expected macro to have notes"."""
    if not is_plus(key):
        return ""
    import mc_plus_macros

    catalog = mc_plus_macros.catalog()
    # Said plainly (2026-12-09): "write a plain description" alone read as "describe
    # the picture in words", and four replies on the user's machine called nothing.
    example = next((record["name"] for record in catalog if record["kind"] == mc_plus_macros.IMAGE
                    and record["prompt"]["mode"] != mc_plus_macros.FIXED), "")
    lines = [
        "[Pictures and videos]",
        "In this conversation you can make pictures and videos with the user's macros. "
        "Nothing is made unless your reply calls a macro: describing a picture in words "
        "makes nothing. A call is written exactly like this, in your reply:",
        '<macro name="NAME">the prompt for its model</macro>',
    ]
    if example:
        lines.append(f'For example: <macro name="{example}">A red fox asleep in fresh snow at '
                     'dawn, soft light.</macro>')
    lines.append('A macro marked fixed prompt runs its own prompt: call it as <macro name="NAME"/>.')
    # Nothing is ticked until the user ticks it (2026-12-09: a call ran at 20 steps where
    # the snapshot said 12, "I didn't enable that yet"); which are is the macro's
    # reference's to say (settings_lines).
    lines.append(
        "A macro runs at the settings it was saved with: a call carries its name, its prompt "
        "and its pictures, and a setting only where the macro's reference says you may change "
        "it and the user asks for a different one. Never change a setting the user did not "
        "ask for.")
    # 2026-12-20: "If the model chooses the macro, i want it to use the how to prompt from
    # that macro as well"; 2026-12-22: "if the model is looking at any of the images that I
    # attached, or I'm telling it to look at images that it created within the thread,
    # that it can grab those macro without having to look at its notes".
    lines += [
        "Each macro below is a note of what it is. Its reference -- how to prompt it, what "
        "you may change, its sizes -- comes with the user's message when they name it, or "
        "when a picture or video it made is in play; and the moment you write "
        '<macro name="NAME" when you choose one yourself: read it, then finish the call '
        "with a prompt written that way. Either way the prompt in your call is the final "
        "one: nothing rewrites it. Rules for this message alone -- BBox's layouts, a "
        "wildcard, an object -- come with it too.",
        "Pictures in this conversation are marked [@image.N]; a message of several marks "
        "each with its place, [picture 1: @image.N], in the order the user attached them, "
        "so \"image 1\" or \"the second picture\" is that one. @output.last is the newest "
        "picture a macro made. A macro that changes pictures takes them in order as "
        'picture="@image.N", or several as picture="@image.3 @image.5", up to its limit, '
        "and runs with none too; a video from a first frame starts from first=\"@image.N\" "
        '(and may end at last="@image.N"). ' + _reference_line(catalog) + 'Several calls in one reply run in order, and a '
        "later call can use an earlier one's picture as picture=\"@step.1\".",
        # 2026-12-19: "notes before that need to be pulled in by reference".
        LOOKUP_LINE,
        "The user's macros: its name, what it makes, its model, and the user's description:",
    ]
    lines += macros_lines(catalog)
    lines.append(
        "When no macro fits what is asked, say so in a sentence and suggest making one: "
        "Snapshot as macro, in the Forge Assistant's menu on Txt2Img, Img2Img or WanGP. "
        "Never invent a macro or call one that is not listed. When a macro needs a picture "
        "and none was given or named, ask for one instead of calling it. Otherwise reply "
        "as you always do.")
    import mc_plus_loras

    lines.append(OBJECTS_LINE)
    # 2026-12-11: "lets say i have a macro @krea.realism I should be to specify lora for it
    # by @forge.lora".
    lines.append(mc_plus_loras.NOTE)
    return "\n".join(lines)


def _reference_line(catalog) -> str:
    """What the system prompt says of a reference to video's pictures, while you have such
    a macro: which is the reference and when a frame is one."""
    import mc_plus_macros

    if not any(record.get("kind") == mc_plus_macros.REF_VIDEO for record in catalog):
        return ""
    return ('A video of who or what a reference picture shows takes that one picture as '
            'picture="@image.N"; it takes first="@image.N" or last="@image.N" as well only '
            "when the user says which picture the video starts or ends on. When they say there "
            "is no picture, or to make it from the prompt or the text alone, call it with "
            'picture="none" and ask for no picture. ')


def message_rules(key, message, bbox: bool, drawn=(), history=None) -> list:
    """The rules that go with ``message``, the one being answered, for that request alone,
    never in the system prompt: BBox's while any macro takes a layout
    (:func:`mc_plus_layout.bbox_note`) -- on, or off in a thread whose ``history`` has a
    reply that wrote a layout (:func:`wrote_layouts`), so it writes no more; a wildcard's,
    when the message draws one; and ``@object``'s, when it names one
    (:data:`mc_plus_objects.NOTE`).

    2026-12-22: "can we make the model aware before a reply but not at the top of the
    cache?" -- the reply knows whether BBox is on from its first word, so a message that
    asks for a box for the basketball is read with the rules, and a change of BBox reads
    nothing again."""
    import mc_plus_layout
    import mc_plus_macros

    rules = []
    if bbox or wrote_layouts(history):
        note = mc_plus_layout.bbox_note(bbox, mc_plus_macros.catalog())
        if note:
            rules.append(note)
    text = str(getattr(message, "text", "") or "")
    if drawn or WILDCARD_WORD.search(text):
        rules.append(WILDCARD_RULE)
    try:
        import mc_plus_objects

        if mc_plus_objects.names_in(text):
            rules.append(mc_plus_objects.NOTE)
    except Exception:
        logger.debug("Model Chain: could not read whether a message names an object",
                     exc_info=True)
    return rules


LAYOUT_CALL = re.compile(r"<macro\b[^<>]*>\s*\{", re.IGNORECASE)
"""A call whose prompt is a layout, one line of JSON (:mod:`mc_plus_layout`)."""


def wrote_layouts(history) -> bool:
    """Whether a reply of ``history`` wrote a call as a layout: then, with BBox off, the
    message being answered says to write plain words again."""
    return any(getattr(message, "role", "") == "assistant"
               and LAYOUT_CALL.search(str(getattr(message, "text", "") or ""))
               for message in history or ())


WILDCARD_WORD = re.compile(r"@(?:object\.)?wildcard\b|\[wildcard ", re.IGNORECASE)
"""A message that draws a wildcard by name, or carries one drawn already."""


def setting_value(record: dict, row: dict, key=None) -> str:
    """A setting's value as the model is told it: as a call would write it. A seed is
    the one the runs in ``key``'s thread use: the one a call fixed there, else the
    macro's own; a macro of a picture's own settings says the seed that picture was made
    with beside it. The VAE/TE modules are said by their files' names."""
    import mc_plus_macros

    value = (record.get("saved") or {}).get(row["key"], row.get("value"))
    if row["key"] == "seed":
        here = _fixed_here(key, record)
        if here is not None:
            return "a new one each run" if here < 0 else f"{here} (fixed in this conversation)"
        fixed = mc_plus_macros.seed_of(record)
        said = "a new one each run" if fixed is None else f"{fixed} (fixed)"
        own = row.get("value")
        if (record.get("temporary") and fixed is None and isinstance(own, int)
                and not isinstance(own, bool) and own >= 0):
            said += f" (its picture was made with {own})"
        return said
    if row["key"] == "size":
        if isinstance(record.get("size"), dict):
            value = f"{record['size']['width']}x{record['size']['height']}"
        # What "bigger" or "wider" goes from: the size its newest run here was made at,
        # where a call changed it or a size asked for was moved to one it takes.
        last = _last_size(key, record)
        if last and last != str(value):
            return f'"{value}" (its newest run here was made at {last})'

    if row["key"] == "vae_te" and isinstance(value, str):
        value = ", ".join(re.split(r"[\\/]", part.strip())[-1] for part in value.split(",")
                          if part.strip())
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    return '"' + " ".join(str(value).split())[:120] + '"' if isinstance(value, str) else str(value)


def _last_size(key, record: dict) -> str:
    """``WIDTHxHEIGHT`` the newest run of ``record`` in ``key``'s thread was made at, or
    ``""``. Never raises."""
    if key is None:
        return ""
    try:
        import mc_plus_jobs

        size = (mc_plus_jobs.last_run(key, record.get("id")) or {}).get("size")
        if isinstance(size, dict) and size.get("width") and size.get("height"):
            return f"{int(size['width'])}x{int(size['height'])}"
    except Exception:
        logger.debug("Model Chain: could not read the size a macro's newest run was made at",
                     exc_info=True)
    return ""


def _fixed_here(key, record: dict) -> int | None:
    """The seed ``key``'s thread fixed for ``record`` (:func:`fixed_seed`), where its
    Seed is ticked: an unticked Seed is the macro's own, whatever a call fixed before."""
    import mc_plus_macros

    if "seed" not in mc_plus_macros.allowed_keys(record):
        return None
    try:
        return fixed_seed(key, record.get("id"))
    except Exception:
        # No thread (a guide read without one), or a file that cannot be read: none fixed.
        logger.debug("Model Chain: could not read a thread's fixed seed", exc_info=True)
        return None


ASKED_WORDS = (
    ("seed", r"\bseeds?\b"),
    ("size", r"\b(?:sizes?|resolutions?|width|height|wider|narrower|taller|bigger|smaller|larger"
             r"|portrait|landscape|square|aspect|ratio|megapixels?)\b"
             r"|\b\d{2,5}\s*[x\u00d7]\s*\d{2,5}\b|\b\d{1,2}\s*:\s*\d{1,2}\b"),
    ("steps", r"\bsteps?\b"),
    ("sampler", r"\bsamplers?\b"),
    ("schedule", r"\bschedul(?:e|es|er|ers)\b"),
    ("cfg", r"\b(?:cfg|guidance)\b"),
    ("denoise", r"\bdenois(?:e|ed|es|ing)\b"),
    ("frames", r"\b(?:frames?|duration|longer|shorter)\b"),
    ("negative", r"\bnegative\b"),
    ("loras", r"\b(?:loras?|lycoris)\b"),
    ("checkpoint", r"\b(?:checkpoints?|vae)\b"),
    ("literals", r"\bliterals?\b"),
)
"""What a message of the user's asks to read or change, by the words it uses: each a
setting, or several. A setting's value goes to the model only with a message that asks
about it, for that request alone (2026-12-12: "I don't want the model to store any of its
settings or data in our cache if it's not requested to be changed or read"; "If I don't
ever ask about the seed, the model should never put it into the history of my
conversation"). A line added to a message makes llama-server read the reply after it
again at the next message, so a message that asks nothing is told nothing more."""

ASKED = tuple((name, re.compile(pattern, re.IGNORECASE)) for name, pattern in ASKED_WORDS)
EVERY_SETTING = re.compile(r"\b(?:settings?|info|infotext|parameters?|metadata)\b", re.IGNORECASE)
"""A message that asks about a macro's or a picture's settings as a whole asks about all
of them."""
NOT_A_MACRO = re.compile(r"@(?:image|video|media|object|wildcard|forge)(?:\.\S*)?$", re.IGNORECASE)
"""An ``@`` name that is no macro's: a picture, a video, a file, a wildcard, a LoRA."""
LOOK_AT = re.compile(r"\b(?:look(?:s|ed|ing)?\s+(?:at|over|into)|inspect\w*|examin\w*|review\w*)\b"
                     r"(?!\s+MEDIAREF)", re.IGNORECASE)
NEGATIVE_PROMPT = re.compile(r"\bnegative\s+prompts?\b", re.IGNORECASE)
"""Forge's Negative Prompt, a setting of its own (:data:`ASKED_WORDS`' ``negative``): "what
is in the negative prompt?" asks about that, never about the prompt a macro was made with."""
EDIT_A_MACRO = re.compile(r"\b(?:edit|rewrit|revis|modif|tweak|chang|adjust|updat|improv|rework|alter)\w*"
                          r"\s+(?:(?:the|this|that|my|your)\s+)?(?:MACROREF|macros?\b|its\s+prompt\b)",
                          re.IGNORECASE)
PROMPT_WORD = re.compile(r"\bprompts?\b", re.IGNORECASE)
ABOUT_A_PROMPT = re.compile(r"\b(?:look\w*|see|show\w*|read\w*|view\w*|check\w*|review\w*|what|which|tell"
                            r"|edit\w*|rewrit\w*|revis\w*|modif\w*|tweak\w*|chang\w*|adjust\w*|refin\w*"
                            r"|improv\w*|updat\w*|fix\w*|alter\w*|rework\w*|reus\w*|same|original|made"
                            r"|created|used)\b", re.IGNORECASE)
"""When a message asks about the prompt a macro was made with (2026-12-13: "The LLM should be
able to see it when i ask it to look at it or edit, but otherwise, it should not"): one that
asks to look at something that is no picture or video (:data:`LOOK_AT`: "look at @ltx.walk"),
to edit a macro (:data:`EDIT_A_MACRO`: "edit @ltx.walk so it is night"), or says "prompt"
with a word that reads or changes one (:data:`ABOUT_A_PROMPT`): "what was its prompt",
"change the prompt", "the original prompt". "Make one with this prompt: ..." asks nothing,
nor does "make an edit of @image.3" (an edit of a picture is no edit of a macro), nor "what
is in the negative prompt?" (:data:`NEGATIVE_PROMPT`)."""

ASKED_KEYS = {
    "seed": ("seed",), "size": ("size",), "steps": ("steps", "num_inference_steps"),
    "sampler": ("sampler",), "schedule": ("schedule_type",),
    "cfg": ("cfg_scale", "distilled_cfg_scale", "guidance_scale"),
    "denoise": ("denoising_strength",), "frames": ("video_length",),
    "negative": ("negative_prompt",), "checkpoint": ("model", "vae_te"),
}
"""The settings each thing asked about is, by Forge's and WanGP's keys."""


TOKEN_TOOL = re.compile(r"(?<![\w@./-])@tokens?(?![\w.])", re.IGNORECASE)
"""``@token`` in a Conversation+ message (2026-12-17: "Please introduce a tool that does token
count @token. I can imagine a use case where I @token an image or a video"): count the
prompts of the pictures and videos the message names or carries."""
TOKENS_ASKED = re.compile(
    r"\btokens?\b|\bword\s+counts?\b|\bhow\s+many\s+words\b|\bprompt\s+lengths?\b"
    r"|\blength\s+of\s+(?:the|its|this|that|my|your|a)\s+prompts?\b"
    r"|\bhow\s+long\s+(?:is|was|are|were)\s+(?:the|its|this|that|my|your|these|those)\s+prompts?\b",
    re.IGNORECASE)
"""A message that asks about tokens or a prompt's length without ``@token`` asks the same
("I would also like the LLM to be capable of using this tool without me telling it
directly"): the counts go with it, for that request alone. A count is no setting, so a
message that asks about the settings as a whole is not counted unless it says so."""


def asked_in(text) -> frozenset:
    """What ``text`` asks to read or change (:data:`ASKED_WORDS`): ``all`` with them all
    for a message that asks about the settings as a whole; ``prompt`` for one that asks to
    look at a macro or edit it, or about its prompt (:data:`ABOUT_A_PROMPT`); ``tokens`` for
    one that says ``@token`` or asks about tokens or a prompt's length (:data:`TOKENS_ASKED`).
    Other names written with an ``@`` -- ``@object.info.cat.png``, ``@image.3`` -- ask
    nothing."""
    words = re.sub(r"@\S+", " ", str(text or ""))
    tokens = ["tokens"] if TOKEN_TOOL.search(str(text or "")) or TOKENS_ASKED.search(words) else []
    if EVERY_SETTING.search(words):
        return frozenset([name for name, _ in ASKED] + ["prompt", "all"] + tokens)
    found = {name for name, pattern in ASKED if pattern.search(words)} | set(tokens)
    # Each @name as a word that says what it names, so "look at @image.3" asks nothing of
    # a macro, and "edit @ltx.walk" is an edit of one.
    marked = re.sub(r"@\S+", lambda name: " MEDIAREF " if NOT_A_MACRO.match(name.group(0)) else " MACROREF ",
                    str(text or ""))
    prompts = NEGATIVE_PROMPT.sub(" ", words)
    if (LOOK_AT.search(marked) or EDIT_A_MACRO.search(marked)
            or (PROMPT_WORD.search(prompts) and ABOUT_A_PROMPT.search(prompts))):
        found.add("prompt")
    return frozenset(found)


def _thread_seeds(key) -> dict:
    """``{macro id: seed}`` that ``key``'s thread fixed (:func:`fix_seed`), read once:
    -1 for a new one each run."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id)) or {}
    seeds = found.get("fixed_seeds") if isinstance(found.get("fixed_seeds"), dict) else {}
    return {str(name): value for name, value in seeds.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= -1}


def seeds_line(key, skip=(), media=()) -> str:
    """What a message of the user's that asks about a seed (:func:`asked_in`) is told of
    the seeds in ``key``'s thread (2026-12-12: "I need the LLM to be able to read the
    current seed of the macro if there's one set"): each macro whose runs use one --
    fixed in this conversation by a call, or the macro's own, saved by ``@NAME.update``
    or a WanGP snapshot's -- but those named in ``skip``, whose guides go with the
    message and say theirs; a macro whose Seed is unticked is said locked. Then the seed
    each picture or video in ``media`` (``(kind, number)``, those the message names or
    carries) was made with, or, with none, the newest a macro made here's. Never raises."""
    import mc_plus_macros

    records = []
    try:
        records = list(mc_plus_macros.catalog())
        import mc_plus_objects

        records += list(mc_plus_objects.temporaries(key))
    except Exception:
        logger.debug("Model Chain: could not read the macros for the seeds set now", exc_info=True)
    try:
        fixed = _thread_seeds(key)
    except Exception:
        logger.debug("Model Chain: could not read a thread's fixed seeds", exc_info=True)
        fixed = {}
    said = []
    for record in records:
        name = record.get("name")
        if not name or name in skip:
            continue
        allowed = "seed" in mc_plus_macros.allowed_keys(record)
        here = fixed.get(str(record.get("id"))) if allowed else None
        if here is not None:
            if here >= 0:
                said.append(f"@{name} {here}, fixed in this conversation")
            continue
        own = mc_plus_macros.seed_of(record)
        if own is not None:
            said.append(f"@{name} {own}, the macro's own" + ("" if allowed else ", locked"))
    if not said:
        line = ("[Seeds now: no macro runs at a fixed seed in this conversation; every run "
                "draws a new one.]")
    else:
        line = "[Seeds now: " + "; ".join(said) + ". Every other macro draws a new seed each run.]"
    made = _seeds_made(key, media)
    return line + ("\n" + made if made else "")


def _seeds_made(key, media) -> str:
    """The seeds the pictures and videos asked about were made with (:func:`seeds_line`):
    ``[Seeds they were made with: @image.3 2210483; @image.4 says none.]``, or the newest
    a macro made, as the room's Last line shows it, when the message names none."""
    try:
        import mc_plus_jobs

        if media:
            said = []
            for kind, number in media:
                seed = mc_plus_jobs.media_seed(key, kind, number)
                said.append(f"@{kind}.{number} " + (str(seed) if seed is not None else "says none"))
            return "[Seeds they were made with: " + "; ".join(said) + ".]"
        newest = mc_plus_jobs.newest_made(key)
        if not newest:
            return ""
        seeds = [output["seed"] for output in newest["outputs"] if output.get("seed") is not None]
        words = made_words(newest["outputs"])
        if not seeds:
            return f"[The newest, {words} by @{newest['macro']}, says no seed.]"
        low, high = min(seeds), max(seeds)
        return (f"[The newest, {words} by @{newest['macro']}, was made with "
                + (f"seed {low}.]" if low == high else f"seeds {low} to {high}.]"))
    except Exception:
        logger.debug("Model Chain: could not read the seeds pictures were made with", exc_info=True)
        return ""


def _size_words(size: dict) -> str:
    return f"{size['width']}x{size['height']}" + (f" ({size['shape']})" if size.get("shape") else "")


def sizes_line(key, media=(), newest: bool = True) -> str:
    """What a message of the user's that asks about a size (:func:`asked_in`) is told of
    the sizes in ``key``'s thread, now that the line after a call says none (2026-12-12:
    "I don't want the model to store any of its settings or data in our cache if it's not
    requested to be changed or read"): the size each picture or video in ``media``
    (``(kind, number)``, those the message names or carries) was made at -- ``[Sizes they
    were made at: @image.3 1344x768 (16:9); @video.2 says none.]`` -- or, with none and
    ``newest``, the newest a macro made here's, so "bigger" has a size to start from. A
    macro the message names says its own in its guide. ``""`` when there is nothing to
    say. Never raises."""
    try:
        import mc_plus_jobs

        if media:
            said = []
            for kind, number in media:
                size = mc_plus_jobs.media_size(key, kind, number)
                said.append(f"@{kind}.{number} " + (_size_words(size) if size else "says none"))
            return "[Sizes they were made at: " + "; ".join(said) + ".]"
        made = mc_plus_jobs.newest_made(key) if newest else None
        if not made or not made.get("size"):
            return ""
        return (f"[The newest, {made_words(made['outputs'])} by @{made['macro']}, was made at "
                f"{_size_words(made['size'])}.]")
    except Exception:
        logger.debug("Model Chain: could not read the sizes pictures were made at", exc_info=True)
        return ""


def tokens_line(key, media=(), records=(), counter=None) -> str:
    """What a message that asks about tokens (:func:`asked_in`'s ``tokens``) is told
    (2026-12-17: "I @token an image or a video, or I ask about an image's metadata, such as
    how many tokens is the prompt for this image"): the prompt each picture or video in
    ``media`` (``(kind, number)``) was made from, counted -- tokens, words, characters --
    else that of each macro in ``records`` (its fixed prompt, or the one its snapshot was
    taken with), else the newest picture a macro made here. Counted by
    the conversation's own model while it runs, estimated when it does not, and said
    which. ``""`` when there is nothing to count. Never raises."""
    try:
        import mc_plus_jobs
        import mc_plus_macros

        targets = [(f"@{kind}.{int(number)}'s prompt", mc_plus_jobs.media_prompt(key, kind, number))
                   for kind, number in media or ()]
        if not targets:
            for record in records or ():
                prompt = record.get("prompt") if isinstance(record.get("prompt"), dict) else {}
                if prompt.get("mode") == mc_plus_macros.FIXED:
                    targets.append((f"@{record['name']}'s fixed prompt", str(prompt.get("text") or "")))
                else:
                    targets.append((f"the prompt @{record['name']} was made with",
                                    mc_plus_macros.made_with(record)))
        if not targets:
            made = mc_plus_jobs.newest_made(key)
            outputs = (made or {}).get("outputs") or []
            if outputs and outputs[0].get("number"):
                kind, number = outputs[0]["kind"], int(outputs[0]["number"])
                targets.append((f"@{kind}.{number}'s prompt", mc_plus_jobs.media_prompt(key, kind, number)))
        if not targets:
            return ""
        if counter is None:
            import mc_llm_tokens

            counter = mc_llm_tokens.for_server()
        said = []
        for word, prompt in targets:
            prompt = str(prompt or "").strip()
            if not prompt:
                said.append(f"{word}: none is kept")
                continue
            said.append(f"{word}: {counter.text(prompt):,} tokens, {len(prompt.split()):,} words, "
                        f"{len(prompt):,} characters")
        how = ("counted by this conversation's model" if getattr(counter, "exact", False)
               else "estimated, since no model is running to count them")
        return (f"[Token counts, as the user asked ({how}; the picture or video model's own "
                "text encoder may count a little differently): " + "; ".join(said) + ".]")
    except Exception:
        logger.debug("Model Chain: could not count a prompt's tokens", exc_info=True)
        return ""


def media_asked(key, message) -> list:
    """``[(kind, number)]`` of the pictures and videos ``message`` names (``@image.N``,
    ``@video.N``) and those it carries -- its own, its objects' -- in that order, once
    each. Never raises."""
    found = []
    try:
        import mc_llm_media

        for ref in mc_llm_media.references(getattr(message, "text", "") or ""):
            found.append((ref["kind"], int(ref["number"])))
        records = list(mc_llm_media.records_in(message))
        records += [str(entry.get("record")) for entry in getattr(message, "objects", None) or ()
                    if isinstance(entry, dict) and entry.get("record")
                    and entry.get("kind") in ("image", "video")]
        for record in records:
            video = mc_llm_media.record_is_video(record)
            found.append(("video" if video else "image", mc_llm_media.number_of(key, record, video)))
    except Exception:
        logger.debug("Model Chain: could not read which pictures a message names", exc_info=True)
    seen, kept = set(), []
    for each in found:
        if each not in seen and each[1] > 0:
            seen.add(each)
            kept.append(each)
    return kept


def main_keys(record: dict) -> tuple:
    """The settings of ``record`` the model is told by name where it may not change them,
    and whose values it is told when a message asks about them all: the ones a picture or
    a video is most often asked about -- its size, seed, steps, guidance, sampler and
    negative prompt, by its generator's keys."""
    import mc_plus_macros

    return mc_plus_macros.FIRST_TICKS["wangp" if record.get("target") == mc_plus_macros.WANGP
                                      else "forge"]


LOCKED_WORDS = ("Only the user can change a locked setting, by ticking it in the macro's "
                "Settings list: when they ask for one, say so and leave it out of the call.")
"""What the model is told after the locked settings of a macro (2026-12-12: "I want the
model to know what it can and cannot edit")."""


def settings_lines(record: dict, key=None, asked=frozenset()) -> list:
    """What the model is told of a macro's settings when it is used (2026-12-12: "I want
    the model to know what it can and cannot edit"): the ones it may change and the main
    ones it may not, by name, and how to change one; and the values of those the user's
    message asks about (:func:`asked_in`) alone, for that request -- "I don't want the
    model to store any of its settings or data in our cache if it's not requested to be
    changed or read" -- the seed as ``key``'s thread has it."""
    import mc_plus_size

    sheet = [row for row in record.get("sheet") or [] if isinstance(row, dict) and row.get("key")]
    settable = settable_keys(record)
    lines = []
    if settable:
        lines.append(f"You may change its {_listed(settable)}, only when the user asks: put the "
                     f'change in the call, as <macro name="{record["name"]}" {settable[0]}="...">'
                     "the prompt</macro>.")
    # Locked: every setting not ticked. One ticked that the model still cannot set (a
    # WanGP size whose sizes WanGP has not said) is neither the model's nor locked.
    ticked = set(record.get("editable") or [])
    locked = [row for row in sheet if row["key"] not in ticked]
    if locked:
        main = [row["key"] for row in locked if row["key"] in main_keys(record)]
        rest = len(locked) - len(main)
        if main:
            lines.append("Locked: " + ", ".join(main) + (f", and {rest} more" if rest else "") + ".")
        else:
            lines.append(("Every other setting it has is locked" if settable
                          else "Every setting it has is locked") + f" ({rest}).")
        lines.append(LOCKED_WORDS)
    rows, more = _asked_rows(record, sheet, asked)
    if rows:
        # A choice it may change says what it may be changed to.
        said = [f"{row['key']}={setting_value(record, row, key)}"
                + (f" ({row['hint']})" if row.get("hint") else "")
                + (" (one of: " + ", ".join(str(each) for each in row.get("choices") or [])[:400] + ")"
                   if row.get("type") == "choice" and row["key"] in settable and row.get("choices")
                   else "")
                for row in rows]
        lines.append("As the user asked, as they are now: " + "; ".join(said)
                     + (f"; and {more} more" if more else "") + ".")
    if "size" in asked and "size" in settable:
        lines.append("Its sizes, by area: " + mc_plus_size.model_line(record) + ".")
    return lines


def _listed(names) -> str:
    names = [str(name) for name in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _asked_rows(record: dict, sheet: list, asked) -> tuple:
    """The rows of ``sheet`` the user's message asks about, and how many more there are
    when it asks about them all: then its main ones and its model are said, the rest
    counted."""
    if not asked:
        return [], 0
    if "all" in asked:
        wanted = set(main_keys(record)) | set(ASKED_KEYS["checkpoint"])
        rows = [row for row in sheet if row["key"] in wanted]
        return rows, len(sheet) - len(rows)
    wanted = set()
    for name in asked:
        wanted.update(ASKED_KEYS.get(name, ()))
    return [row for row in sheet if row["key"] in wanted], 0


def data_lines(record: dict, key=None, asked=frozenset(), history=None) -> list:
    """The LoRAs and literals of a macro, for a message that asks about them: the LoRAs
    it runs with in ``key``'s thread -- those chosen for it there, else its own, with those
    the thread's ``@forge.lora`` added -- and the words it puts in front of the prompt and after it; and the prompt it
    was made with (:func:`mc_plus_macros.made_with`), for one that asks to look at it or edit
    it -- a macro of an object says its prompt in its guide always, and here never again."""
    import mc_plus_macros

    lines = []
    if "loras" in asked:
        loras = [lora for lora in record.get("loras") or [] if isinstance(lora, dict)]
        if key is not None and history is not None and record.get("target") in FORGE_TARGETS:
            try:
                import mc_plus_loras

                loras = mc_plus_loras.running(key, record, history)
            except Exception:
                logger.debug("Model Chain: could not read a thread's added LoRAs", exc_info=True)
        said = [f"{lora.get('name')} at {lora.get('multiplier') or lora.get('weight')}" for lora in loras]
        lines.append("Its LoRAs: " + ("; ".join(said) if said else "none") + ".")
    if "literals" in asked:
        literals = mc_plus_macros.literals_of(record) or {}
        front = " ".join(str(literals.get("positive") or "").split())
        after = " ".join(str(literals.get("negative") or "").split())
        lines.append(f"Its literals: in front of the prompt you write, {front or 'nothing'}; "
                     f"after it, {after or 'nothing'}.")
    if "prompt" in asked and not record.get("temporary"):
        made = mc_plus_macros.made_with(record)
        lines.append("As the user asked, the prompt it was made with:\n" + made if made
                     else "It was made with no prompt.")
    return lines


def guide_block(record: dict, settings: bool = True, key=None, asked=frozenset(),
                history=None, bbox: bool = False) -> str:
    """A macro's reference, as it goes with your message for one request: its guide and,
    with ``settings``, what it lets the model change (:func:`settings_lines`), how a size
    and a seed are written while it may set them, with its sizes (:func:`setting_rules`),
    and the values and LoRAs your message ``asked`` about, as ``key``'s thread has them;
    with ``bbox``, for a macro whose model reads a layout, that its prompt is one
    (:func:`mc_plus_layout.reminder`)."""
    import mc_plus_layout
    import mc_plus_macros
    import mc_plus_tools

    if mc_plus_tools.is_one(record):
        return mc_plus_tools.guide(record["name"], key)
    kind = mc_plus_macros.KIND_LABELS[record["kind"]].lower()
    family = mc_plus_macros.FAMILIES[record["family"]]
    fixed = record["prompt"]["mode"] == mc_plus_macros.FIXED
    lines = [f"[How to prompt @{record['name']} ({family}, {kind})]",
             "It runs its own prompt: write none." if fixed else record["guide"].strip()]
    if settings:
        lines += settings_lines(record, key, asked)
        lines += setting_rules(record, asked)
        lines += data_lines(record, key, asked, history)
    if bbox and mc_plus_layout.takes_layout(record):
        lines.append(mc_plus_layout.reminder(record))
    if record["kind"] == mc_plus_macros.REF:
        lines.append(f'Call it in your reply as <macro name="{record["name"]}" picture="@image.N">the '
                     "prompt</macro>, @image.N being the reference picture. For more pictures of the "
                     "same character name that same picture again, not one the macro made.")
    elif record["kind"] == mc_plus_macros.REF_VIDEO:
        lines += reference_rules(record)
    else:
        lines.append(f'Call it in your reply as <macro name="{record["name"]}">the prompt</macro>.')
    return "\n".join(line for line in lines if line)


def reference_rules(record: dict) -> list:
    """How a call of a reference to video names its pictures, and how its prompt labels
    them: part of its reference, whatever its guide says. Its last line is the call, as
    every macro's is (:data:`_HOW_TO`)."""
    import mc_plus_macros

    name = record["name"]
    fixed = record["prompt"]["mode"] == mc_plus_macros.FIXED
    lines = [
        "It takes one reference picture: who or what the video shows, never its first or last "
        "frame. A picture the user gives without saying what it is for is the reference. When "
        "they give several and do not say which, choose the one that shows best what the video "
        "is of, name that one alone, and say which you chose.",
        'Only when the user says that a picture starts or ends the video, name it as '
        'first="@image.N" or last="@image.N" too: "use image 1 as the reference and make image '
        '2 the last image" is the first picture as picture and the second as last.',
        'It works from a reference unless the user says otherwise. When they say there is no '
        'picture or no reference, or "prompt only" or "text only", write picture="none": the '
        'video is made with no reference, and with no picture at all unless you name a first or '
        'a last frame too: "start on image 1, no reference" is picture="none" '
        'first="@image.1". Never write picture="none" because a picture is missing: ask.',
    ]
    if fixed:
        return lines + [f'Call it in your reply as <macro name="{name}" picture="@image.N"/>.']
    return lines + [
        "In its prompt the pictures are numbered with the frames first: the reference alone is "
        "<Picture 1>; with a first or a last frame that frame is <Picture 1> and the reference "
        "<Picture 2>; with both, the first frame is <Picture 1>, the last <Picture 2> and the "
        "reference <Picture 3>. Say what a frame's picture is there: \"The video ends on "
        "<Picture 1>.\" With picture=\"none\" there is no <Subject 1>, and no <Picture 1> "
        "but a frame's: say in words who or what is in the video and how they look.",
        f'Call it in your reply as <macro name="{name}" picture="@image.N">the prompt</macro>.']


def setting_rules(record: dict, asked=frozenset()) -> list:
    """How the size and the seed of a macro that lets the model set them are written, and
    its sizes (:data:`SIZE_RULE`, :data:`SEED_RULE`): in its reference since 2026-12-22,
    never in the system prompt ("having every width and height possible for a macro in the
    cache is a waste!"). Its sizes are said once: :func:`settings_lines` says them for a
    message that asks about a size."""
    import mc_plus_size

    settable = settable_keys(record)
    lines = []
    if "size" in settable:
        lines.append(SIZE_RULE)
        if follows_reference(record):
            lines.append(SIZE_OF_REFERENCE)
        if "size" not in asked:
            lines.append("Its sizes, by area: " + mc_plus_size.model_line(record) + ".")
    if "seed" in settable:
        lines.append(SEED_RULE)
    return lines


OPENING = re.compile(r"""<macro\s+name\s*=\s*(?:"(?P<double>[^"<>\n]{1,200})"|'(?P<single>[^'<>\n]{1,200})')""",
                     re.IGNORECASE)
"""The start of a call, up to the end of its name: where a reply that chose a macro is
given its guide (:func:`chosen_guide`)."""
_OPENING_START = re.compile(r"""<(?:m(?:a(?:c(?:r(?:o(?:\s+(?:n(?:a(?:m(?:e(?:\s*(?:=\s*(?:["'][^"'<>\n]*)?)?)?)?)?)?)?)?)?)?)?)?)?\Z""",
                            re.IGNORECASE)
"""The end of a text that may be the start of :data:`OPENING`, its name not ended yet."""

CHOSEN_GUIDES_MOST = 8
"""The most macros one reply is given the guide of as it chooses them; a call of a ninth
is written without its guide, and runs as written."""


def opening_name(match) -> str:
    """The name an :data:`OPENING` match calls."""
    return str(match.group("double") or match.group("single") or "").strip()


def opening_held(text) -> str:
    """``text`` without its end when that end may still become the start of a call whose
    name is not written yet (:data:`_OPENING_START`): the page is given a call's start
    once its name is known, so a reply stopped there for a guide has shown nothing past
    it."""
    text = str(text or "")
    at = text.rfind("<")
    if at >= 0 and _OPENING_START.match(text, at):
        return text[:at]
    return text


def chosen_guide(key, name, history=None, bbox: bool = False) -> str:
    """What goes on a reply's wire the moment it opens a call of ``name`` that no guide
    came with: the macro's guide, as a message that names it brings (:func:`guide_block`,
    with the values the message asks about), and, for a macro whose model reads a layout
    while ``bbox`` is on, that its prompt is one. ``""`` for a name that is no macro, and
    for a macro with a fixed prompt, which takes none.

    2026-12-20: "If the model chooses the macro, i want it to use the how to prompt from
    that macro as well" -- the reply goes on with the guide in front of it, so the prompt
    it writes is the final one and no pass of the model comes after it (docs/28 §90)."""
    import mc_plus_macros

    record = macro_record(key, name)
    if record is None or record["prompt"]["mode"] == mc_plus_macros.FIXED:
        return ""
    last = history[-1] if history else None
    asked = (asked_in(getattr(last, "text", "") or "")
             if last is not None and getattr(last, "role", "") == "user" else frozenset())
    block = guide_block(record, key=key, asked=asked, history=history, bbox=bbox)
    # Its call follows at once: the line that says how to write one is the call itself.
    block = block.rsplit("\n", 1)[0]
    return wire_guide(record["name"], block)


def macro_record(key, name):
    """The macro ``name`` calls in ``key``'s thread: one of the user's, or a macro of an
    object the thread holds (:func:`mc_plus_objects.temporary`); ``None`` when it is
    neither. Never raises."""
    import mc_plus_macros

    name = str(name or "").strip().lstrip("@")
    if not name:
        return None
    try:
        record = mc_plus_macros.get(name) or resolve(name)
    except Exception:
        logger.debug("Model Chain: the macros could not be read", exc_info=True)
        record = None
    if record is None:
        try:
            import mc_plus_objects

            record = mc_plus_objects.temporary(key, name)
        except Exception:
            logger.debug("Model Chain: a thread's macros of objects could not be read",
                         exc_info=True)
            record = None
    return record


GUIDE_SAID = ("This is put here for you as you begin its call. It is not part of your reply, "
              "and you never write a guide yourself: go on with the call.")
"""The first line of a chosen macro's guide on a reply's wire (:func:`wire_guide`)."""


def wire_guide(name: str, block: str) -> str:
    """A chosen macro's guide as it goes in the reply's own words, in a tag of its own
    that says it is not theirs.

    2026-12-21: "i am seeing my "how to prompt" system prompt show up in replies more
    often!" -- put in the reply's words as they were, the guide was a thing the reply had
    written, and the model wrote one of its own before its next call, which the page
    showed. In the tag, with :data:`GUIDE_SAID`, it is not; and one the model writes all
    the same is never shown or kept (:func:`without_guides`)."""
    return f'<guide of="@{name}">\n{GUIDE_SAID}\n{str(block or "").strip()}\n</guide>'


_GUIDE_BLOCK = re.compile(r"<guide\b[^<>\n]{0,200}>[\s\S]*?(?:</guide[ \t]*>[ \t]*\n{0,2}|\Z)",
                          re.IGNORECASE)
"""A guide in its tag (:func:`wire_guide`) that the model wrote itself, to its close or to
the end of what it has written."""

_GUIDE_CLOSE = re.compile(r"</guide[ \t]*>[ \t]*\n{0,2}", re.IGNORECASE)

_HOW_TO = re.compile(r"\[How to prompt @[^\]\n]{1,200}\][\s\S]*?"
                     r"(?:^[ \t]*Call it in your reply as <macro\b[^\n]*(?:\n{1,2}|\Z)"
                     r"|(?=^[ \t]*<macro\b)|\Z)", re.IGNORECASE | re.MULTILINE)
"""A guide as a message brings one (:func:`guide_block`), written by the model in its
reply: from its heading to the line that says how to call the macro, to a call that
starts a line, or to the end of what it has written."""


def without_guides(text: str) -> str:
    """``text``, a reply, without any guide the model wrote in it itself -- in a tag of
    :func:`wire_guide`'s or as a message brings one -- which it was given, never asked
    to write: what the page shows and the thread keeps."""
    text = _GUIDE_BLOCK.sub("", str(text or ""))
    return _GUIDE_CLOSE.sub("", _HOW_TO.sub("", text))


def guides_held(text: str) -> str:
    """A reply being written as the page is given it: :func:`without_guides`, and without
    an end that may still become the start of one, so the text shown only ever grows."""
    text = without_guides(text)
    for mark, word in (("[", "[how to prompt @"), ("<", "<guide")):
        at = text.rfind(mark)
        if at < 0:
            continue
        tail = text[at:].lower()
        if "\n" in tail:
            continue
        if word.startswith(tail) or (tail.startswith(word) and (mark == "<" or "]" not in tail)):
            text = text[:at]
    return text


def in_guide(text: str, at: int) -> bool:
    """Whether ``at`` in ``text`` is inside a guide the model wrote itself: a call opened
    there is the guide's example, never one to give a guide to."""
    text = str(text or "")
    for pattern in (_GUIDE_BLOCK, _HOW_TO):
        for match in pattern.finditer(text):
            if match.start() <= at < match.end():
                return True
    return False


def guided_prefill(key, prefill, named=(), history=None, bbox: bool = False, calling=()) -> str:
    """A re-rolled call's prefill -- the reply's words up to the call (:func:`before_call`)
    -- with each chosen macro's guide where the reply's own wire had it: before the first
    call of each macro the reply called that ``named`` (the message's) does not hold
    (:func:`chosen_guide`; ``mc_llm_conversation_ops._with_lookups``). ``calling``: the
    macros of the calls written again; one not called before the last call of the prefill
    has its guide put before that call. At most :data:`CHOSEN_GUIDES_MOST`, as a reply.

    2026-12-20: a re-roll goes on from the reply's words, and without this read none of
    the guides the reply was written with -- the message's own went with the message
    alone, and a chosen macro's only on that reply's wire."""
    prefill = str(prefill or "")
    found = calls(prefill)
    if not found:
        return prefill
    seen = {str(name).lstrip("@").lower() for name in named or ()}
    inserts = []

    def guide_at(name, at):
        name = str(name or "").lstrip("@").lower()
        if not name or name in seen or len(inserts) >= CHOSEN_GUIDES_MOST:
            return
        seen.add(name)
        try:
            guide = chosen_guide(key, name, history, bbox=bbox)
        except Exception:
            logger.debug("Model Chain: a chosen macro's guide could not be read", exc_info=True)
            guide = ""
        if guide:
            inserts.append((at, guide))

    for call in found:
        guide_at(call["name"], call["span"][0])
    last = found[-1]["span"][0]
    for name in calling or ():
        guide_at(name, last)
    for at, guide in sorted(inserts, key=lambda item: item[0], reverse=True):
        before = prefill[:at]
        joint = "\n" if before and not before.endswith("\n") else ""
        prefill = before + joint + guide + "\n\n" + prefill[at:]
    return prefill


def refine_instruction(record: dict, draft: str, layout: bool = False) -> str:
    """The refine pass's question: the macro's guide, and the prompt drafted without it.
    ``layout``: the thread's BBox is on and the macro takes a layout, which is asked for."""
    question = (guide_block(record, settings=False).rsplit("\n", 1)[0]
                + "\n\nYour first draft of its prompt was:\n" + str(draft or "").strip()
                + "\n\nWrite the final prompt for @" + record["name"] + ", following that guide. ")
    if layout:
        import mc_plus_layout

        return question + mc_plus_layout.refine(record)
    return question + "Reply with the prompt alone: no call, no quotes, nothing before or after it."


# --------------------------------------------------------------- asked again --

CHECK_TOKENS = 4096
"""The most the check's answer may take: a macro's name and what to make -- a prompt, a
layout with it -- 4,096 tokens since 2026-12-12 (400 until then, short of a layout)."""

CHECK_MARK = "[Conversation+ check]"


def check_question(catalog=()) -> str:
    """What the model is asked when a Conversation+ reply to a message of yours called no
    macro: whether that message asked for something to be made, and by which macro.

    Added on 2026-12-09, after the user's second run: asked in plain words for a picture
    of MOSS-Image's, the model said twice that it was making one and wrote no call, so
    nothing was made and nothing said why. A model that skips a call in its reply still
    answers a question put to it alone, and llama-server holds the answer to
    :func:`check_schema`. The question goes after the reply, so llama-server reads only
    it; it is never part of the thread. ``catalog``: your macros, a reference to video's
    frames asked for only when there is one."""
    frames = _reference_line(catalog)
    return "\n".join(line for line in [
        CHECK_MARK,
        "Your reply called no macro, so nothing was made. Read again the message you just "
        "answered. Does it ask for a picture or a video to be made now: a new one, a "
        "picture changed, or a video made from a picture?",
        "Answer with JSON alone, in one of these forms:",
        '{"make": false} when it asks for nothing to be made;',
        '{"make": true, "macro": "NAME", "prompt": "what to make, in plain words"} when one '
        "of the macros in your instructions makes it, NAME being that macro. A macro that "
        'changes a picture, or makes a video from one, also takes "picture": "@image.N".',
        ('A video of who or what a reference picture shows also takes "first": "@image.N" or '
         '"last": "@image.N", only when the user says which picture it starts or ends on, and '
         '"picture": "none" when they want it made with no reference picture or from the prompt alone.')
        if frames else "",
        '{"make": true, "fits": false} when it asks for something none of the macros makes.',
    ] if line)


def check_schema(catalog=None) -> dict:
    """The answers :func:`check_question` allows: nothing asked; a macro, by its name,
    with what to make; or something asked that no macro makes."""
    import mc_plus_macros

    every = mc_plus_macros.catalog() if catalog is None else catalog
    names = [record["name"] for record in every]
    frames = ({"first": {"type": "string"}, "last": {"type": "string"}}
              if any(record.get("kind") == mc_plus_macros.REF_VIDEO for record in every) else {})
    forms = [{"type": "object", "properties": {"make": {"const": False}},
              "required": ["make"], "additionalProperties": False}]
    if names:
        forms.append({"type": "object",
                      "properties": {"make": {"const": True},
                                     "macro": {"type": "string", "enum": names},
                                     "prompt": {"type": "string"},
                                     "picture": {"type": "string"}, **frames},
                      "required": ["make", "macro"], "additionalProperties": False})
    forms.append({"type": "object",
                  "properties": {"make": {"const": True}, "fits": {"const": False}},
                  "required": ["make", "fits"], "additionalProperties": False})
    return {"anyOf": forms}


def check_format(catalog=None) -> dict:
    """The fields that hold the check's answer to :func:`check_schema`: llama-server's
    ``response_format``, which it makes a grammar of."""
    return {"response_format": {"type": "json_schema",
                                "json_schema": {"name": "conversation_plus_check",
                                                "schema": check_schema(catalog)}}}


def read_check(text, catalog=None) -> dict:
    """The check's answer: ``{"make", "macro", "prompt", "picture"}``, and ``"frames"``,
    the ``first`` and ``last`` a reference to video was given.

    ``make`` is True, False, or None for an answer that cannot be read; ``macro`` is the
    record of the macro chosen, or None -- something asked that no macro makes, or a
    name that is none of them. Read as a server that ignored the schema may answer too:
    the first object that says ``make``, wherever it is, or a call written as a reply
    writes one."""
    import mc_plus_macros

    every = mc_plus_macros.catalog() if catalog is None else catalog
    answer = {"make": None, "macro": None, "prompt": "", "picture": "", "frames": {}}
    text = str(text or "")
    data = None
    for opening in re.finditer(r"\{", text):
        try:
            found, _ = json.JSONDecoder().raw_decode(text, opening.start())
        except ValueError:
            continue
        if isinstance(found, dict) and "make" in found:
            data = found
            break
    if data is None:
        for call in calls(text):
            record = resolve(call["name"], every)
            if record is not None:
                inputs = call["inputs"]
                return {"make": True, "macro": record, "prompt": call["prompt"],
                        "picture": inputs.get("picture") or inputs.get("first") or "",
                        "frames": {slot: inputs[slot] for slot in ("first", "last")
                                   if inputs.get(slot)}}
        return answer
    make = data.get("make")
    if isinstance(make, str):
        make = {"true": True, "yes": True, "false": False, "no": False}.get(make.strip().lower())
    if not isinstance(make, bool):
        return answer
    answer["make"] = make
    if make and data.get("fits", True) is not False:
        answer["macro"] = resolve(str(data.get("macro") or ""), every)
        answer["prompt"] = str(data.get("prompt") or "").strip()[:6000]
        answer["picture"] = inputs_of(data).get("picture", "")
        answer["frames"] = {slot: ref for slot, ref in inputs_of(data).items() if slot != "picture"}
    return answer


def decide(key, history, target_kind: str) -> dict:
    """What a Conversation+ thread does with the message ``history`` ends on.

    ``named``: the macros it names, or the pinned one; ``guided``: those in use besides
    (:func:`in_use`); ``guides``: what goes with the message for this request alone --
    the rules for it (:func:`message_rules`) and the reference of each macro named or in
    use; ``canned``: the reply when every macro named has a fixed prompt (D, no
    model); ``refine`` and ``propose``: what a call in the reply does (B, C).
    ``compare``: it asks for two macros' LoRAs side by side, or for a picture's boxes
    (``boxes``), and its reply runs nothing.
    ``mentioned``, ``words`` and ``picture``: the macros the message itself names, its
    words and the ``@image.N`` it carries -- what :func:`settle` calls a named macro
    the reply did not call with; ``pinned``: the thread's pin when the message names
    none, called the same way. ``check``: the message names no macro and the thread
    pins none, so the choice is the model's -- and when its reply calls nothing, the
    model is asked whether the message wanted something made (:func:`check_question`).
    """
    import mc_plus_chain
    import mc_plus_macros
    import mc_plus_tools
    import mc_plus_upscale

    found = {"plus": False, "named": [], "guided": [], "guides": "", "canned": None, "refine": False,
             "propose": False, "mentioned": [], "pinned": "", "words": "", "picture": "",
             "check": False, "wildcards": [], "bbox": False, "refer": {}, "compare": False,
             "frames": True}
    if not is_plus(key):
        return found
    settings = state(key)
    found["plus"] = True
    found["bbox"] = bool(settings["bbox"])
    last = history[-1] if history else None
    if last is None or getattr(last, "role", "") != "user":
        found["refine"] = True
        found["propose"] = settings["ask_first"]
        # A reply carried on: BBox's rules with the message it answers, as its first
        # part had them.
        asked = next((message for message in reversed(history or [])
                      if getattr(message, "role", "") == "user"), None)
        if asked is not None and getattr(asked, "compare", None):
            import mc_plus_compare

            found.update(compare=True, guides=mc_plus_compare.block(asked.compare))
        elif asked is not None and getattr(asked, "boxes", None):
            import mc_plus_boxes

            found.update(compare=True, boxes=True, guides=mc_plus_boxes.block(asked.boxes))
        elif asked is not None and _inspects(asked):
            found.update(_inspected(key, list(history), list(history).index(asked)), canned=None)
        elif asked is not None:
            found["guides"] = "\n\n".join(message_rules(key, asked, found["bbox"],
                                                         history=history))
        return found
    compared = getattr(last, "compare", None)
    if compared:
        # @lora.compare: the macros it names are looked at and never run, and the reply is
        # words, the choosing under them (mc_plus_compare).
        import mc_plus_compare

        found.update(compare=True, guides=mc_plus_compare.block(compared))
        return found
    import mc_plus_boxes

    opened = getattr(last, "boxes", None)
    if opened:
        # @bbox: a picture's boxes under the reply, moved there by hand (mc_plus_boxes). A
        # message that is nothing but names needs no model.
        found.update(compare=True, boxes=True, guides=mc_plus_boxes.block(opened))
        if mc_plus_boxes.bare(last.text):
            found["canned"] = mc_plus_boxes.canned(opened)
        return found
    if _inspects(last):
        found.update(_inspected(key, list(history), len(history) - 1))
        return found
    # Boxes moved by hand and applied: this message works from them, as a layout, whatever
    # the thread's BBox says.
    applied = mc_plus_boxes.applied_block(key, history)
    if applied:
        found["bbox"] = True
    named = mentions(last.text)
    found["frames"] = frames_asked(history)
    found["shaped"] = shape_asked(history)
    picture = ""
    if getattr(last, "image_path", "") and not _is_video_record(last.image_path):
        # Every picture the message carries, in the order attached.
        records = [record for record in _records_of(last) if not _is_video_record(record)]
        numbers = number_pictures(key, records)
        picture = " ".join("@image.%d" % numbers[record] for record in records if record in numbers)
    # The pictures its words name -- *my last image*, *2 messages ago* -- after its own,
    # and when it names none what it may work from (mc_plus_refer, 2026-12-19).
    found["refer"] = _referred(key, history)
    named_pictures = found["refer"].get("pictures") or []
    if named_pictures:
        own = picture_refs(picture)
        picture = " ".join(own + [word for word in named_pictures if word not in own])
    drawn = message_wildcards(last)
    found.update(mentioned=list(named), words=your_words(spoken(last.text, drawn)),
                 picture=picture, wildcards=drawn)
    # A macro of an object the message names (@object.info, mc_plus_objects) is one the
    # user asked for, as a saved macro it names is: a call of it runs at once, one the
    # reply does not make is made with your words, the model is told how to prompt it,
    # and the thread's pin stands aside for it.
    objects_named = _object_macros_named(key, last.text, getattr(last, "objects", None))
    if not named and not objects_named:
        # @forge.lora.moss with no macro named asks for the MOSS-Image macro its LoRA went
        # to, as if it had named it: the thread's own model is what it overrides.
        objects_named = _macros_of_loras(key, last)
    # @edit, @mask and @concatenate (mc_plus_chain): a message that says all there is to know is its calls,
    # in its order, and the model is asked only for the prompts of the macros among them.
    chained = _chained(key, last, picture, drawn, (found["refer"].get("default") or {}).get("results") or ())
    if chained is not None:
        names = list(dict.fromkeys([record["name"] for record in mc_plus_tools.records()] + chained["macros"]))
        found.update(named=names, mentioned=[], canned="\n".join(chained["calls"]), chained=True)
        return found
    objects_named = list(objects_named) + [mc_plus_tools.record(name) for name in mc_plus_chain.named(last.text)]
    # @upscale (mc_plus_upscale): the pictures it is written with are its own, and the whole
    # message's when it names nothing else.
    upscales = mc_plus_upscale.names_in(last.text)
    if upscales:
        said = mc_plus_upscale.pictures_in(last.text)
        if said and not named and not objects_named:
            picture = " ".join(picture_refs(picture) + [ref for ref in said
                                                        if ref not in picture_refs(picture)])
            found["picture"] = picture
        objects_named = list(objects_named) + [mc_plus_upscale.record()]
    if (not named and not objects_named and settings["pin"]
            and mc_plus_macros.get(settings["pin"]) is not None):
        named = [settings["pin"]]
        found["pinned"] = settings["pin"]
    records = [mc_plus_macros.get(name) for name in named]
    records = [record for record in records if record is not None]
    records += [record for record in objects_named
                if record["name"] not in {each["name"] for each in records}]
    found["mentioned"] += [record["name"] for record in objects_named
                           if record["name"] not in found["mentioned"]]
    found["named"] = [record["name"] for record in records]
    # What the message asks to read or change (2026-12-12: "I don't want the model to store
    # any of its settings or data in our cache if it's not requested to be changed or
    # read"): only those values go with it; one that asks about a seed is told the seeds
    # in use, and one that asks about a size the sizes made, the guide of a macro it names
    # saying that macro's own.
    asked = asked_in(getattr(last, "text", "") or "")
    media = media_asked(key, last) if asked & {"seed", "size", "tokens"} else []
    bbox = found["bbox"]
    # The rules for this message alone, then the reference of every macro in use: those
    # it names, then those whose pictures or videos are in play (in_use).
    rules = message_rules(key, last, bbox, drawn, history) + ([applied] if applied else [])
    using = in_use(key, history, found["refer"], skip=[record["name"] for record in records])
    found["guided"] = [record["name"] for record in using]
    if not records:
        found["refine"] = True
        found["propose"] = settings["ask_first"]
        found["check"] = True
        told = [seeds_line(key, media=media) if "seed" in asked else "",
                sizes_line(key, media=media) if "size" in asked else "",
                tokens_line(key, media=media) if "tokens" in asked else ""]
        blocks = rules + [guide_block(record, key=key, asked=asked, history=history, bbox=bbox)
                          for record in using]
        blocks.append("\n".join(line for line in told if line))
        found["guides"] = "\n\n".join(block for block in blocks if block)
        return found
    # A reference to video given several pictures, spoken of with a frame, or asked for with
    # no picture is called by the model whatever its prompt: that is in your words.
    refs = picture_refs(picture)
    roles = [record for record in records if record["kind"] == mc_plus_macros.REF_VIDEO
             and (refs and (len(refs) > 1 or found["frames"]) or no_picture_asked(last.text))]
    if upscales and not (refs and mc_plus_upscale.bare(last.text)):
        # Words with it, or no picture said: the model answers them, or chooses the picture.
        roles += [record for record in records if mc_plus_upscale.is_one(record)]
    # What the chain could not read of @edit and @mask is the model's to read.
    roles += [record for record in records if record["name"] in mc_plus_tools.WORDED]
    if not roles and all(record["prompt"]["mode"] == mc_plus_macros.FIXED for record in records):
        lines = []
        for record in records:
            if mc_plus_upscale.is_one(record):
                lines += [f'<macro name="{record["name"]}" picture="{ref}"/>' for ref in refs]
                continue
            given = ""
            if refs and mc_plus_macros.needs_picture(record):
                given = f' first="{refs[0]}"'
            elif refs and record["kind"] in mc_plus_macros.WORKS_FROM_PICTURES:
                given = f' picture="{" ".join(refs)}"'

            lines.append(f'<macro name="{record["name"]}"{given}/>')
        found["canned"] = "\n".join(lines)
        return found
    guided = [record for record in records if record["prompt"]["mode"] != mc_plus_macros.FIXED
              or record in roles]
    guided += using
    found["guided"] = [record["name"] for record in guided]
    blocks = rules + [mc_plus_upscale.guide(mc_plus_upscale.pictures_in(last.text) or refs)
                      if mc_plus_upscale.is_one(record) else
                      guide_block(record, key=key, asked=asked, history=history, bbox=bbox)
                      for record in guided]
    if "seed" in asked:
        blocks.append(seeds_line(key, skip={record["name"] for record in guided}, media=media))
    if "size" in asked:
        blocks.append(sizes_line(key, media=media, newest=False))
    if "tokens" in asked:
        blocks.append(tokens_line(key, media=media, records=guided))
    found["guides"] = "\n\n".join(block for block in blocks if block)
    return found


def _chained(key, message, picture: str, drawn, row=()) -> dict | None:
    """The calls a message of Conversation+'s own tools is (:func:`mc_plus_chain.read`), or None for
    the model to answer it. ``row``: what the last reply made. Never raises: what cannot go was said
    at Send."""
    import mc_plus_chain

    if not mc_plus_chain.names_in(getattr(message, "text", "")):
        return None
    try:
        import mc_plus_jobs
        import mc_plus_loras
        import mc_plus_upscale

        text = spoken(message.text, drawn)
        if mc_plus_loras.names_in(text):
            text = mc_plus_loras.without(text)
        kept = mc_plus_jobs.masks(key)
        found = mc_plus_chain.read(text, picture_refs(picture), mc_plus_upscale.newest(key),
                                   lambda number: (kept.get(number) or {}).get("of") or "", row=row)
    except mc_plus_chain.ChainRefused:
        return None
    except Exception:
        logger.warning("Model Chain: a message of @edit and @mask could not be read as its calls; the model "
                       "answers it", exc_info=True)
        return None
    if found is not None:
        logger.info("Model Chain: Conversation+: the message says its %d call(s) exactly; they were written "
                    "without the model", len(found["calls"]))
    return found


def next_guides(key, history) -> str:
    """The guides a message with no names in it would bring, ``history`` ending on a
    stand-in for it: the pinned macro's, those in use (:func:`in_use`) and the message's
    rules. What the window makes room for after a reply
    (``mc_llm_conversation_ops._next_carries``); nothing about it is logged."""
    import mc_plus_macros
    import mc_plus_refer

    settings = state(key)
    bbox = bool(settings["bbox"])
    pinned = mc_plus_macros.get(settings["pin"]) if settings["pin"] else None
    records = [pinned] if pinned is not None else []
    records += in_use(key, history, mc_plus_refer.read(key, history),
                      skip=[record["name"] for record in records])
    blocks = message_rules(key, history[-1], bbox, history=history)
    blocks += [guide_block(record, key=key, history=history, bbox=bbox) for record in records
               if record["prompt"]["mode"] != mc_plus_macros.FIXED]
    return "\n\n".join(block for block in blocks if block)


def in_use(key, history, referred=None, skip=()) -> list:
    """The macros in use for the message ``history`` ends on, other than those it names:
    each that made a picture or video in play -- one the message carries or names, your
    last attachments, those its words name, the message the last reply answered and what
    that reply made (:func:`mc_llm_picture_notes.in_play`), and the videos the message
    carries or names and the last reply made -- first seen first, each once, those with a
    fixed prompt left out (they take no prompt). ``skip``: names already given. Never
    raises.

    2026-12-22: "if i mention macro(s) or attach an image(s) created by a macro, I'd like
    its full content handed to the LLM before it replies"; "if the model is looking at any
    of the images that I attached, or I'm telling it to look at images that it created
    within the thread, that it can grab those macro without having to look at its notes"
    -- their references go with the message (:func:`decide`), and a call of one is not
    given its reference again."""
    import mc_plus_macros

    if not history or getattr(history[-1], "role", "") != "user":
        return []
    try:
        import mc_llm_media
        import mc_llm_picture_notes as notes

        last = history[-1]
        words = [word for word, _ in notes.in_play(key, list(history), len(history) - 1,
                                                    referred=referred)]
        for record in mc_llm_media.records_given(last):
            if mc_llm_media.record_is_video(record):
                words.append("@video.%d" % mc_llm_media.number_of(key, record, True))
        reply = next((message for message in reversed(list(history)[:-1])
                      if getattr(message, "role", "") == "assistant"), None)
        for text in (getattr(last, "text", "") or "", getattr(reply, "text", "") or ""):
            words += [ref["word"].split(".again")[0] for ref in mc_llm_media.references(text)
                      if ref["kind"] == mc_llm_media.VIDEO]
    except Exception:
        logger.debug("Model Chain: could not read which pictures are in play", exc_info=True)
        return []
    seen = {str(name).lstrip("@").lower() for name in skip or ()}
    found = []
    for word in dict.fromkeys(words):
        match = re.match(r"@(image|video)\.(\d{1,4})$", str(word), re.IGNORECASE)
        if not match:
            continue
        try:
            made = mc_llm_media.made_by(key, match.group(1).lower(), int(match.group(2)))
        except Exception:
            logger.debug("Model Chain: could not read what made a picture", exc_info=True)
            made = None
        name = str((made or {}).get("macro") or "").strip().lstrip("@")
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        record = macro_record(key, name)
        if record is None or record["prompt"]["mode"] == mc_plus_macros.FIXED:
            continue
        found.append(record)
    return found


def _referred(key, history) -> dict:
    """What the last message of ``history`` names in words (:func:`mc_plus_refer.read`),
    said in the log in counts. Never raises."""
    try:
        import mc_plus_refer

        found = mc_plus_refer.read(key, history)
    except Exception:
        logger.debug("Model Chain: could not read which pictures a message names", exc_info=True)
        return {}
    if found.get("named") or found.get("default"):
        logger.info("Model Chain: Conversation+: the message's words: %s", mc_plus_refer.counts(found))
    return found


def _macros_of_loras(key, message) -> list:
    """The macros a message asks for by the model it names for a LoRA
    (:func:`mc_plus_loras.macros_asked_for`). Never raises."""
    if not getattr(message, "loras", None):
        return []
    try:
        import mc_plus_loras
        import mc_plus_macros
        import mc_plus_objects

        return mc_plus_loras.macros_asked_for(
            message, mc_plus_macros.catalog() + mc_plus_objects.temporaries(key))
    except Exception:
        logger.debug("Model Chain: could not read the macros a message's LoRAs are for",
                     exc_info=True)
        return []


def _object_macros_named(key, text, objects=None) -> list:
    """The thread's macros of the objects ``text`` names with ``@object.info`` and
    ``@object.info.attach`` (:func:`mc_plus_objects.named_macros`; ``objects``, the
    message's record of them), as kept when the message was sent. Never raises."""
    try:
        import mc_plus_objects

        found = [mc_plus_objects.temporary(key, name)
                 for name in mc_plus_objects.named_macros(text, objects)]
    except Exception:
        logger.debug("Model Chain: could not read the objects a message names", exc_info=True)
        return []
    return [record for record in found if record is not None]


def with_guides(wire: list, guides: str) -> list:
    """``wire`` with ``guides`` after the text of its last message of yours."""
    if not guides:
        return wire
    for at in range(len(wire) - 1, -1, -1):
        message = wire[at]
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            wire[at] = dict(message, content=(content + "\n\n" + guides).strip())
        elif isinstance(content, list):
            parts = list(content)
            for index in range(len(parts) - 1, -1, -1):
                part = parts[index]
                if isinstance(part, dict) and part.get("type") == "text":
                    parts[index] = dict(part, text=(str(part.get("text") or "") + "\n\n" + guides).strip())
                    break
            else:
                parts.append({"type": "text", "text": guides})
            wire[at] = dict(message, content=parts)
        return wire
    return wire


# --------------------------------------------------------- a reply's jobs --


def digest(text) -> str:
    return hashlib.sha1(str(text or "").strip().encode("utf-8")).hexdigest()[:16]


def kept_jobs(conversation) -> dict:
    extra = getattr(conversation, "extra", None)
    found = extra.get(JOBS_KEY) if isinstance(extra, dict) else None
    return {key: [str(item) for item in value if isinstance(item, str)]
            for key, value in found.items() if isinstance(key, str) and isinstance(value, list)} \
        if isinstance(found, dict) else {}


_INHERITED_SECONDS = 10.0
_inherited: dict = {}
_inherited_lock = threading.Lock()


def _jobs_elsewhere(character: str, skip: str) -> dict:
    """``{reply digest: [job ids]}`` kept by every other conversation of ``character``:
    where a branch made before 2026-12-14, which did not carry its replies' jobs, finds
    the cards of the replies it copied. Read at most once every ten seconds a character.
    Never raises."""
    now = time.monotonic()
    with _inherited_lock:
        held = _inherited.get(character)
        if held and now - held[0] < _INHERITED_SECONDS:
            found = held[1]
        else:
            found = None
    if found is None:
        found = {}
        try:
            import mc_llm_conversation_service as service
            import mc_llm_conversation_store as store_module

            for thread in service.chats().listing(character):
                try:
                    conversation, _ = store_module.read(
                        service.chats(), store_module.Key(character=character,
                                                          thread_id=thread.identifier))
                except Exception:
                    continue
                for digest_of, ids in kept_jobs(conversation).items():
                    found.setdefault(digest_of, {}).setdefault(thread.identifier, list(ids))
        except Exception:
            logger.debug("Model Chain: could not read where a reply's jobs are kept", exc_info=True)
        with _inherited_lock:
            _inherited[character] = (now, found)
    merged = {}
    for digest_of, by_thread in found.items():
        for thread_id, ids in by_thread.items():
            if thread_id == skip:
                continue
            kept = merged.setdefault(digest_of, [])
            kept.extend(item for item in ids if item not in kept)
    return merged


def keepers(character: str, skip: str, shown=None) -> dict:
    """``{job id: thread id}``: a thread other than ``skip`` whose replies show each job --
    those it keeps, and for a reply of its that keeps none, those ``shown`` (what
    ``skip``'s replies showed, read before it was deleted) has for the same reply: a
    branch made before 2026-12-14 copied its replies without their jobs. For a thread
    deleted: what its jobs made stays while another thread still shows it. Never raises."""
    shown = {str(key): [str(item) for item in value] for key, value in (shown or {}).items()
             if isinstance(value, list)}
    found = {}
    try:
        import mc_llm_conversation_service as service
        import mc_llm_conversation_store as store_module

        for thread in service.chats().listing(character):
            if thread.identifier == skip:
                continue
            try:
                conversation, _ = store_module.read(
                    service.chats(), store_module.Key(character=character,
                                                      thread_id=thread.identifier))
            except Exception:
                continue
            own = kept_jobs(conversation)
            for ids in own.values():
                for item in ids:
                    found.setdefault(item, thread.identifier)
            for message in getattr(conversation, "messages", None) or ():
                if getattr(message, "role", "") != "assistant":
                    continue
                for version in getattr(message, "versions", None) or ():
                    if digest(version) in own:
                        continue
                    for item in shown.get(digest(version)) or ():
                        found.setdefault(item, thread.identifier)
    except Exception:
        logger.debug("Model Chain: could not read which threads show a thread's jobs", exc_info=True)
    forget_inherited()
    return found


def forget_inherited() -> None:
    """Read every conversation's kept jobs afresh next time (a write moved them)."""
    with _inherited_lock:
        _inherited.clear()


def reply_jobs(conversation) -> dict:
    """``{reply digest: [job ids]}`` for every reply of ``conversation``: those it keeps,
    and for a reply it keeps none for, those another conversation of its character keeps
    for the same reply -- a branch copies its replies, and one made before 2026-12-14
    copied them without their cards (2026-12-14: "when I load a thread on a different
    browser or start a new thread in the same session, not all of the media loads").
    Never raises."""
    found = kept_jobs(conversation)
    try:
        # Only a reply that calls a macro and keeps no jobs is looked for elsewhere:
        # every other reading costs nothing.
        missing = set()
        for message in getattr(conversation, "messages", None) or ():
            if getattr(message, "role", "") != "assistant":
                continue
            for version in getattr(message, "versions", None) or ():
                if digest(version) not in found and "<" in str(version or "") and calls(version):
                    missing.add(digest(version))
        if not missing:
            return found
        character = str(getattr(conversation, "character", "") or "")
        if not character:
            return found
        elsewhere = _jobs_elsewhere(character, str(getattr(conversation, "identifier", "") or ""))
        for item in missing:
            if elsewhere.get(item):
                found[item] = list(elsewhere[item])
    except Exception:
        logger.debug("Model Chain: could not read a branch's cards", exc_info=True)
    return found


def carry_replies(source, target) -> None:
    """A branch keeps the cards -- the jobs -- of the replies it copies, and why one made
    nothing, so what its replies made shows in it as in the thread it came from."""
    source_extra = getattr(source, "extra", None)
    target_extra = getattr(target, "extra", None)
    if not isinstance(source_extra, dict) or not isinstance(target_extra, dict):
        return
    live = _live(target)
    jobs = {key: list(value) for key, value in reply_jobs(source).items() if key in live and value}
    notes = {key: value for key, value in kept_notes(source).items() if key in live}
    if jobs:
        target_extra[JOBS_KEY] = jobs
    if notes:
        target_extra[NOTES_KEY] = notes


def adopt_jobs(conversation) -> None:
    """Keep with ``conversation`` the jobs its replies show from the thread it was
    branched from (:func:`reply_jobs`), before a write adds to them: Again on a card a
    branch copied adds its run beside the runs it shows."""
    extra = getattr(conversation, "extra", None)
    if not isinstance(extra, dict):
        return
    found = reply_jobs(conversation)
    if found and found != kept_jobs(conversation):
        extra[JOBS_KEY] = {key: list(value) for key, value in found.items() if value}


def keep_jobs(conversation, text, job_ids, replace: str = "") -> None:
    """Keep ``job_ids`` with the reply ``text``, in the write that saves it; ``replace``
    is the reply's text before this write, whose jobs move with it. Drops what no
    reply has any more."""
    extra = getattr(conversation, "extra", None)
    if not isinstance(extra, dict):
        return
    found = kept_jobs(conversation)
    ids = list(found.pop(digest(replace), [])) if replace else []
    ids += [item for item in found.get(digest(text), []) if item not in ids]
    # New ones after those the reply has: a card drawn for Again comes last.
    ids += [str(item) for item in job_ids or [] if str(item) not in ids]
    if ids:
        found[digest(text)] = ids
    live = _live(conversation)
    found = {key: value for key, value in found.items() if key in live and value}
    if found:
        extra[JOBS_KEY] = found
    else:
        extra.pop(JOBS_KEY, None)


def _live(conversation) -> set:
    """The digests of every reply the conversation holds, each version of it."""
    live = set()
    for message in getattr(conversation, "messages", None) or ():
        if getattr(message, "role", "") == "assistant":
            for version in getattr(message, "versions", None) or ():
                live.add(digest(version))
    return live


def kept_notes(conversation) -> dict:
    extra = getattr(conversation, "extra", None)
    found = extra.get(NOTES_KEY) if isinstance(extra, dict) else None
    return {key: str(value) for key, value in found.items()
            if isinstance(key, str) and isinstance(value, str) and value} \
        if isinstance(found, dict) else {}


def keep_note(conversation, text, note: str) -> None:
    """Keep ``note`` -- why the reply ``text`` made nothing, though something was asked
    of it -- with the reply, in the write that saves it. Drops what no reply has any
    more."""
    extra = getattr(conversation, "extra", None)
    if not isinstance(extra, dict):
        return
    found = kept_notes(conversation)
    if note:
        found[digest(text)] = " ".join(str(note).split())[:400]
    live = _live(conversation)
    found = {key: value for key, value in found.items() if key in live}
    if found:
        extra[NOTES_KEY] = found
    else:
        extra.pop(NOTES_KEY, None)


def with_jobs(views: list, conversation) -> None:
    """Each reply's jobs beside it (``plus_jobs``), for the page's cards, and why one
    made nothing when something was asked of it (``plus_note``). Never fails."""
    try:
        found = reply_jobs(conversation)
        notes = kept_notes(conversation)
        if not found and not notes:
            return
        for view in views:
            if view.get("role") == "assistant":
                ids = found.get(digest(view.get("text")))
                if ids:
                    view["plus_jobs"] = list(ids)
                # Each version's own, for a page that turns to one without a write: the
                # versions of a reply being written again.
                versions = view.get("versions") or []
                if len(versions) > 1:
                    each = [list(found.get(digest(words)) or ()) for words in versions]
                    if any(each):
                        view["version_jobs"] = each
                note = notes.get(digest(view.get("text")))
                if note:
                    view["plus_note"] = note
    except Exception:
        logger.debug("Model Chain: could not read a conversation's jobs", exc_info=True)


# ------------------------------------------------------ your pictures, whole --

ORIGINALS_DIRNAME = "plus-originals"
"""Where a Conversation+ thread keeps each picture you send at the size you sent it.

A conversation keeps its pictures as the model is shown them -- JPEG, 640 pixels on
the long side (``prompt_master.imaging.preprocess``) -- which is no picture to edit.
A Conversation+ thread keeps the whole picture beside it, as PNG, named by its record,
so a macro that edits ``@image.N`` is handed what you sent."""


def originals_root() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / ORIGINALS_DIRNAME


def _original_path(record: str) -> Path:
    return originals_root() / (hashlib.sha256(str(record).encode("utf-8")).hexdigest()[:32] + ".png")


def keep_original(record: str, picture) -> None:
    """Keep ``picture`` whole beside the conversation's copy ``record``. Never fails
    the message: a picture kept only as the model sees it is still the picture.

    Every conversation keeps its pictures as they were attached since 2026-12-15
    (``mc_llm_attachments.keep_original``), which is where this keeps them now; the
    folder above is read for what a thread kept before."""
    if not record or picture is None:
        return
    try:
        import mc_llm_attachments

        if mc_llm_attachments.keep_original(record, picture):
            return
    except Exception:
        logger.debug("Model Chain: could not keep a picture with the conversation's "
                     "originals", exc_info=True)
    try:
        destination = _original_path(record)
        if destination.is_file():
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        image = picture
        if getattr(image, "mode", "RGB") not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in getattr(image, "mode", "") else "RGB")
        image.save(partial, "PNG")
        partial.replace(destination)
    except Exception:
        logger.warning("Model Chain: a Conversation+ picture could not be kept at its own "
                       "size; macros are given the conversation's copy of it")


def picture_file(record: str):
    """The file a picture of the thread is read from for a macro: the whole picture
    kept beside it, else the conversation's copy, else None."""
    if not record:
        return None
    import mc_llm_attachments

    return mc_llm_attachments.original(record) or mc_llm_attachments.locate(record)


# ------------------------------------------------------- results in the reply --

RESULT = re.compile(r"\[(?:@image\.\d+|@video\.\d+|@[a-z0-9][a-z0-9._-]*)\b[^\]\n]{0,400}\]")


def result_line(job: dict) -> str:
    """What the reply says a job did, on a line of its own after its call: what the
    model reads back from then on."""
    name = "@" + str(job.get("macro") or "macro")
    state_ = job.get("state")
    if state_ == "done":
        made = made_words(job.get("outputs") or [])
        # Brackets in a value would end the line early where it is read back (RESULT).
        changed = ", ".join(f"{key}={_attribute(value)[:40]}".replace("[", "(").replace("]", ")")
                            for key, value in list((job.get("changes") or {}).items())[:8]
                            if key not in ("size", "seed"))
        with_ = f" with {changed}" if changed else ""
        mask = job.get("mask") if isinstance(job.get("mask"), dict) else None
        if mask:
            # @mask.N, usable by its number from then on (mc_plus_mask).
            made = ", ".join(part for part in (made, f"@mask.{mask.get('number')}") if part)
            with_ = f" of {mask['of']}" if mask.get("of") else ""
        if made:
            return f"[{made} made by {name}{with_}]"
        return f"[{name} made nothing]"
    said = " ".join(str(job.get("error") or job.get("status") or "").split())[:300].rstrip(".")
    said = said.replace("[", "(").replace("]", ")")
    if state_ == "failed":
        return f"[{name} did not run: {said}]" if said else f"[{name} did not run]"
    if state_ == "cancelled":
        return f"[{name} was cancelled]"
    if state_ == "dismissed":
        return f"[{name} was not run]"
    if state_ == "not_started":
        return f"[{name} was not started: {said}]" if said else f"[{name} was not started]"
    return ""


SPECS_SAID = re.compile(r"\s+at\s+\d{1,5}x\d{1,5}(?:\s+\([^()\[\]\n]{0,160}\))?"
                        r"|,\s*seeds?\s+\d{1,20}(?:\s+to\s+\d{1,20})?(?:\s+\(fixed\))?")
"""A run's size and seed as a result line said them until 2026-12-12: `` at 1344x768
(16:9)``, ``, seed 2210483 (fixed)``, ``, seeds 2210483 to 2210486``."""


def without_specs(key, history) -> list:
    """``history`` as every prompt of a Conversation+ thread sends it: each reply's result
    lines without the size and the seed a run was made at, which replies saved before
    2026-12-12 said (:data:`SPECS_SAID`) -- "If I don't ever ask about the seed, the model
    should never put it into the history of my conversation". The thread's own messages
    are never changed: copies. Never raises."""
    history = list(history or ())
    try:
        if not history or not is_plus(key):
            return history
    except Exception:
        return history
    shown = []
    for message in history:
        text = str(getattr(message, "text", "") or "")
        if getattr(message, "role", "") != "assistant" or " made by @" not in text:
            shown.append(message)
            continue
        plain = RESULT.sub(lambda match: (SPECS_SAID.sub("", match.group(0))
                                          if " made by @" in match.group(0) else match.group(0)), text)
        if plain == text:
            shown.append(message)
            continue
        try:
            copied = copy.copy(message)
            copied.versions = list(message.versions)
            copied.text = plain
            shown.append(copied)
        except Exception:
            logger.debug("Model Chain: a reply's result lines were not read without their seeds",
                         exc_info=True)
            shown.append(message)
    return shown


MADE_WORDS = 200
"""The most a result line spends on what a job made; a batch's hundred pictures are
one range (:func:`made_words`), and the line stays one RESULT reads back."""


def made_words(outputs) -> str:
    """What a job made, as its result line says it: ``@image.5``; ``@image.5, @image.6``;
    a run of three or more numbers as one range, ``@image.5 to @image.104`` -- a batch of
    a Forge macro's is numbered in a row. Longer than :data:`MADE_WORDS` -- numbers
    interleaved with others' -- it is the first and the last, and how many."""
    numbers = []
    for output in outputs or []:
        noun = "video" if output.get("kind") == "video" else "image"
        try:
            numbers.append((noun, int(output.get("number") or 0)))
        except (TypeError, ValueError):
            numbers.append((noun, 0))
    if not numbers:
        return ""
    pieces = []
    start = 0
    for at in range(1, len(numbers) + 1):
        ended = at == len(numbers) or numbers[at][0] != numbers[at - 1][0] \
            or numbers[at][1] != numbers[at - 1][1] + 1
        if not ended:
            continue
        run = numbers[start:at]
        noun = run[0][0]
        if len(run) >= 3:
            pieces.append(f"@{noun}.{run[0][1]} to @{noun}.{run[-1][1]}")
        else:
            pieces.extend(f"@{noun}.{number}" for _, number in run)
        start = at
    words = ", ".join(pieces)
    if len(words) <= MADE_WORDS:
        return words
    noun = "videos" if numbers[0][0] == "video" else "pictures"
    return (f"@{numbers[0][0]}.{numbers[0][1]} to @{numbers[-1][0]}.{numbers[-1][1]} "
            f"({len(numbers)} {noun})")


_H3_LABEL = re.compile(r"<(?:(?:Subject|Picture|Video|Audio) \d{1,2}|/?d|scenetrans|cutoff)>")
"""MiniMax H3's own labels in a prompt: ``<Subject 1>`` is what its model reads, and no
part of a call."""


def _safe_prompt(prompt: str) -> str:
    """A prompt as a call written again holds it: nothing in it that could read as a tag,
    H3's labels left as they are."""
    kept, at = [], 0
    text = str(prompt or "")
    for match in _H3_LABEL.finditer(text):
        kept += [text[at:match.start()].replace("<", "‹").replace(">", "›"), match.group(0)]
        at = match.end()
    return ("".join(kept) + text[at:].replace("<", "‹").replace(">", "›")).strip()


def with_result(text: str, step: int, line: str, prompt: str = "") -> str:
    """``text`` with call ``step`` (1-based) given ``prompt`` as its words, when one
    was written for it, and ``line`` after it, after any result lines it has already.
    ``text`` unchanged when the reply has no such call."""
    found = calls(text)
    if not 1 <= int(step) <= len(found):
        return text
    call = found[int(step) - 1]
    start, end = call["span"]
    piece = text[start:end]
    if prompt and not call["fixed"]:
        tag = TAG.match(piece)
        if call["form"] == "macro" and tag is not None:
            piece = f"<macro{tag.group('attrs').rstrip()}>{_safe_prompt(prompt)}</macro>"
        else:
            piece = written(call["name"], prompt, call["inputs"], settings=call.get("settings"))
    elif call["form"] != "macro":
        # A call written otherwise is written as asked, so the line after it is read.
        piece = written(call["name"], call["prompt"], call["inputs"], call["fixed"], call.get("settings"))
    rest = text[end:]
    taken = 0
    while True:
        gap = re.match(r"[ \t]*\n?[ \t]*", rest[taken:])
        following = RESULT.match(rest, taken + (gap.end() if gap else 0))
        if not following:
            break
        taken = following.end()
    kept, after = rest[:taken], rest[taken:]
    if not line:
        return text[:start] + piece + rest
    joined = (kept.rstrip() + "\n" if kept.strip() else "\n") + line
    if after and not after.startswith("\n"):
        joined += "\n"
    return text[:start] + piece + joined + after


def before_call(text, step) -> str | None:
    """A reply's words up to its ``step``-th call's prompt, the call's opening tag
    included, as the model wrote them: the result lines written after earlier calls
    (:data:`RESULT`) taken out, which it had not seen when it wrote this call. What a
    re-rolled prompt (``mc_plus_jobs``) continues from, to write the call's prompt
    again. None for a reply without that call, or a call with no prompt between its
    tags."""
    text = str(text or "")
    found = calls(text)
    try:
        step = int(step)
    except (TypeError, ValueError):
        return None
    if not 1 <= step <= len(found):
        return None
    call = found[step - 1]
    if call["fixed"] or call["form"] != "macro":
        return None
    # A call written as asked starts with its opening tag (:func:`calls`).
    tag = TAG.match(text, call["span"][0])
    pieces, at = [], 0
    for earlier in found[:step - 1]:
        end = earlier["span"][1]
        pieces.append(text[at:end])
        taken = end
        while True:
            gap = re.match(r"[ \t]*\n?[ \t]*", text[taken:])
            following = RESULT.match(text, taken + (gap.end() if gap else 0))
            if not following:
                break
            taken = following.end()
        at = taken
    pieces.append(text[at:tag.end()])
    return "".join(pieces)


# --------------------------------------------------------- what is spoken --


class _Unspoken:
    """A reply's text as it is read aloud: its calls left out, as they arrive."""

    def __init__(self):
        self.held = ""
        self.inside = False

    def feed(self, text: str) -> str:
        self.held += str(text or "")
        said = []
        while self.held:
            if self.inside:
                close = re.search(r"</macro\s*>|/>", self.held, re.IGNORECASE)
                if close is None:
                    # Keep only what could still be the end of the call.
                    self.held = self.held[-12:]
                    return "".join(said)
                self.held = self.held[close.end():]
                self.inside = False
                continue
            at = self.held.lower().find("<macro")
            if at < 0:
                cut = self.held.rfind("<")
                if cut >= 0 and "<macro".startswith(self.held[cut:].lower()[:6]) \
                        and len(self.held) - cut < 6:
                    said.append(self.held[:cut])
                    self.held = self.held[cut:]
                    return "".join(said)
                said.append(self.held)
                self.held = ""
                break
            said.append(self.held[:at])
            self.held = self.held[at:]
            opened = re.match(r"<macro\b[^<>]*?(/>|>)", self.held, re.IGNORECASE)
            if opened is None:
                if len(self.held) > 2000:
                    said.append(self.held)
                    self.held = ""
                return "".join(said)
            self.held = self.held[opened.end():]
            self.inside = opened.group(1) == ">"
        return "".join(said)


def unspoken(text: str) -> str:
    """``text`` with its calls and result lines taken out: what is read aloud."""
    return RESULT.sub("", CALL.sub("", str(text or "")))


class QuietCalls:
    """A reply's speech turn that does not read its calls aloud. Everything else is
    the turn's own (its id, its cancel)."""

    def __init__(self, turn):
        self._turn = turn
        self._filter = _Unspoken()

    def add_text(self, delta: str) -> None:
        said = self._filter.feed(delta)
        if said:
            self._turn.add_text(said)

    def complete(self, whole: str = None) -> None:
        self._turn.complete(None if whole is None else unspoken(whole))

    def __getattr__(self, name):
        return getattr(self._turn, name)
