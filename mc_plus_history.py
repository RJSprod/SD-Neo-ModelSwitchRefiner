"""What the @ list offers first: the names your Conversation+ messages used last.

Asked on 2026-12-15: "everything from the @ symbol, I would like there to be some sort of
history where it pulls up the most likely result. I should be able to erase that history
in the settings menu ... if I type @d and I've been using layout over and over, it should be
the first result closest to the input field in order. This goes for images as well ... The
images should be per thread, whereas the tools should be across all conversations"; and of
how it ranks, "I like it to be a rolling window. Let's make it within the last 50 calls."

Every message a Conversation+ thread sends -- and every message of saves alone
(``mc_plus_new``) -- is read for the @ names it uses (:func:`used`):

- **tools**, kept across every conversation: your macros (and their ``.update`` and
  ``.new``), ``@deepvision`` and its tools, ``@wildcard.NAME``, ``@forge.lora.NAME`` --
  one LoRA however it was written, ``@.NAME`` or with a model before it -- and
  ``@object.FILE``;
- **pictures and videos**, kept per thread: ``@image.N`` and ``@video.N`` (their
  ``.again`` and ``.info`` count as the picture or video).

Each list keeps the last :data:`WINDOW` names used, oldest first. A name's rank
(:func:`ranks`) is how often it is in its window, the most recent use breaking a tie: the
page puts the highest nearest the box it is typed in.

Kept in the LLM data folder (``plus-history.json``), never a path or a file's name in the
log: the names are the user's.
"""

from __future__ import annotations

import logging
import re
import threading

logger = logging.getLogger("model_chain")

FILE_NAME = "plus-history.json"
WINDOW = 50
"""How many uses each list keeps: the last 50, oldest out first."""

TOOL_WORDS = ("deepvision", "wildcard", "forge", "object", "token", "upscale", "inspect", "edit", "mask",
              "concatenate")
"""First parts that are tools of their own, not your macros'."""
MEDIA_WORDS = ("image", "video")
TOOL_NAMES = ("lora.compare", "bbox")
"""Tools named whole: a macro of yours may be called ``lora.`` something else."""

# An @ name: dotted parts, a part either a word or a quoted name with spaces (a LoRA's, an
# attachment's), never inside a word or an address.
NAME = re.compile(r'(?<![\w@./-])@((?:"[^"\n]{1,160}"|[A-Za-z0-9_][\w\-]*)'
                  r'(?:\.(?:"[^"\n]{1,160}"|[\w\-]+))*)')

_lock = threading.Lock()


def path():
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def _blank() -> dict:
    return {"tools": [], "threads": {}}


def _read() -> dict:
    where = path()
    if not where.is_file():
        return _blank()
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: Conversation+'s @ history could not be read")
        return _blank()
    tools = [str(name) for name in data.get("tools") or [] if isinstance(name, str)]
    threads = data.get("threads") if isinstance(data.get("threads"), dict) else {}
    return {"tools": tools[-WINDOW:],
            "threads": {str(name): [str(item) for item in items if isinstance(item, str)][-WINDOW:]
                        for name, items in threads.items() if isinstance(items, list)}}


def _write(data: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"tools": data["tools"], "threads": data["threads"]})


def _thread(key) -> str:
    import mc_plus

    return mc_plus.thread_key(key.character, key.thread_id)


def _macro_names() -> set:
    try:
        import mc_plus_macros

        return {str(record["name"]).lower() for record in mc_plus_macros.catalog()}
    except Exception:
        return set()


def used(text, macros=None) -> tuple:
    """``(tools, media)``: the @ names ``text`` uses, in order, as the @ list names them,
    lowered. A macro's counts only when it is one of yours (``macros``, the lowered names;
    read when not given): ``@someone`` in a sentence is no tool."""
    tools, media = [], []
    known = None if macros is None else {str(name).lower() for name in macros}
    import mc_plus_loras

    for match in NAME.finditer(mc_plus_loras.long_form(text)):
        name = match.group(1).lower()
        parts = name.split(".")
        first = parts[0]
        if first in MEDIA_WORDS:
            if len(parts) > 1 and parts[1].isdigit():
                media.append(f"{first}.{int(parts[1])}")
            continue
        if first in TOOL_WORDS or name in TOOL_NAMES:
            if first == "forge" and (len(parts) < 3 or parts[1] != "lora"):
                continue
            if first in ("upscale", "inspect"):
                # Its picture is a thread's own: the list keeps the tool.
                name = first
            if first == "mask" and len(parts) > 1 and parts[1].isdigit():
                # A mask is a thread's own too.
                name = first
            if first in ("wildcard", "object") and len(parts) < 2:
                continue
            tools.append(name)
            continue
        if known is None:
            known = _macro_names()
        if name in known or (len(parts) > 1 and ".".join(parts[:-1]) in known
                             and parts[-1] in ("update", "new")):
            tools.append(name)
    return tools, media


def record(key, text, macros=None) -> None:
    """Keep what a Conversation+ message of ``key``'s thread used. Never raises."""
    try:
        tools, media = used(text, macros)
        if not tools and not media:
            return
        with _lock:
            data = _read()
            data["tools"] = (data["tools"] + tools)[-WINDOW:]
            if media and key is not None and getattr(key, "valid", True):
                name = _thread(key)
                data["threads"][name] = (data["threads"].get(name, []) + media)[-WINDOW:]
            _write(data)
    except Exception:
        logger.debug("Model Chain: a message's @ names could not be kept", exc_info=True)


def _ranked(window: list) -> dict:
    """``{name: rank}``: how often in the window, then how recently; higher first."""
    found = {}
    for at, name in enumerate(window):
        count, _last = found.get(name, (0, -1))
        found[name] = (count + 1, at)
    return {name: count * (WINDOW + 1) + last + 1 for name, (count, last) in found.items()}


def ranks(key=None) -> dict:
    """``{"tools": {name: rank}, "media": {name: rank}}``: the tools across every
    conversation, the pictures and videos of ``key``'s thread."""
    with _lock:
        data = _read()
    media = data["threads"].get(_thread(key), []) if key is not None else []
    return {"tools": _ranked(data["tools"]), "media": _ranked(media)}


def clear() -> None:
    """Erase every list: the tools and every thread's pictures and videos."""
    with _lock:
        _write(_blank())
    logger.info("Model Chain: Conversation+'s @ history was cleared")


def forget(key) -> None:
    """A thread deleted: its pictures and videos go with it."""
    with _lock:
        data = _read()
        if data["threads"].pop(_thread(key), None) is not None:
            _write(data)


def carry(source, target) -> None:
    """A branch keeps its thread's list, as it keeps its numbers."""
    with _lock:
        data = _read()
        found = data["threads"].get(_thread(source))
        if found:
            data["threads"][_thread(target)] = list(found)
            _write(data)


__all__ = ["FILE_NAME", "MEDIA_WORDS", "NAME", "TOOL_WORDS", "WINDOW", "carry", "clear",
           "forget", "path", "ranks", "record", "used"]
