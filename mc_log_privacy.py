"""Nothing this extension logs names a path on this machine or a file of the user's.

The rule, the user's and now a standing convention of this repository: a log
line never carries a path on this machine, the name of a file or folder the
user made or chose -- an image, a render, a sample, an attachment, a
conversation, the folder a save goes to -- or the user's own text. A log is
shared when something goes wrong, and what it says about the machine it came
from should be nothing. A checkpoint is named, because a log that cannot say
which model was loaded explains nothing; presets, profiles and layouts are
named, because they are choices from a list; counts, sizes and durations are
what the lines are made of. A LoRA is not named (2026-12-30: "lora names are
appearing in my logs. This is violation of PII"): it is a count, or a tag
(``lora-3f2a``, :func:`lora_tag`), and :func:`unlora` puts the tag in place of
any name a record carries anyway.
A model is named by its file alone, never the folders it sits in under the
models folder (2026-12-21: "remove the checkpoint folder from that log line"):
``kroma-v0.3.1-turbo.safetensors``, not ``Krea\\kroma-v0.3.1-turbo.safetensors``
(:func:`model_file` where a line is written, :func:`unfolder` on every record).

Two layers hold it. The lines themselves: every logger call in the extension
was read and the ones that carried a path or a user's file were rewritten
(``tests/test_log_privacy.py`` holds the ones that used to). And this filter,
on the ``model_chain`` logger every module logs through: any absolute path
that reaches a record anyway -- in the message, in an argument, in a
traceback -- is replaced by ``<path>`` before any handler sees it, so a line
written next year cannot leak one either. The placeholder keeps the sentence
readable and says that something was removed. The same filter keeps a library's
line that a speech worker forwarded only up to its first opening quotation mark
(:func:`unquote`): such a line is not this extension's to vouch for, and
PocketTTS's own quotes the reply it is reading.

A path is recognised by its shape, not by a list of this machine's folders:
a drive letter and a separator (``C:\\...``), a UNC share (``\\\\host\\...``),
a POSIX path under one of the roots a user's files or an installation live
in (``/home``, ``/Users``, ``/mnt``, ...), a home-relative path (``~/...``)
and a ``file:`` URL. A route of this extension's own (``/model-chain/...``)
is not one, a checkpoint's name under the models folder (``Krea\\x.safetensors``)
is not one -- its folder is dropped by :func:`unfolder` instead -- and a clock
(``13:35:43``) is not one.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
import time
import traceback
from functools import lru_cache

PLACEHOLDER = "<path>"

_TAIL = ".,;:!?)]}"
"""Punctuation a path at the end of a sentence is followed by; given back."""

_PATTERNS = (
    # A file URL, first: its path would otherwise be taken by the pattern
    # below and leave the scheme standing in front of the placeholder.
    re.compile(r"\bfile:/{2,3}[^\s\"'<>|]*"),
    # A drive letter, a separator, then anything up to a space or a quote.
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>|*?]*"),
    # A UNC share.
    re.compile(r"(?<![\w\\])\\\\[^\s\\\"'<>|]+\\[^\s\"'<>|]*"),
    # A POSIX path under a root a user's files or an installation live in.
    re.compile(
        r"(?<![\w./:\\-])/(?:home|Users|root|mnt|media|tmp|var|opt|srv|data|usr|etc|run|"
        r"private|Volumes|workspace|content)(?=$|[/\s\"'<>|.,;:!?)\]}])(?:/[^\s\"'<>|]*)?"
    ),
    # A home-relative path.
    re.compile(r"(?<![\w])~[\\/][^\s\"'<>|]*"),
)


def _swap(match: re.Match) -> str:
    found = match.group(0)
    tail = ""
    while found and found[-1] in _TAIL:
        tail = found[-1] + tail
        found = found[:-1]
    return PLACEHOLDER + tail


def redact(text: str) -> str:
    """``text`` with every path in it replaced by :data:`PLACEHOLDER`."""
    if not text:
        return text
    for pattern in _PATTERNS:
        text = pattern.sub(_swap, text)
    return text


FORWARDED = re.compile(r"\b(?:DEBUG|INFO|WARNING|ERROR|CRITICAL):[A-Za-z_][\w.]*:")
"""A line a worker's library wrote through Python's logging, in logging's
default shape (``WARNING:pocket_tts.models.text_chunking:...``), which the
worker's stderr carries into this log. Every speech worker's stderr is logged
here, a line at a time."""

_OPENING = re.compile(r"(?<![^\s(\[{:=,])[\"'“‘«]")
"""A quotation mark that opens: at the start or after a space, a bracket, a
colon, an equals sign or a comma -- never an apostrophe inside a word."""

QUOTED = "…"


def unquote(text: str) -> str:
    """``text`` without what a library line forwarded from a worker quotes.

    The worker's own lines say no word of anything spoken, and a library's are
    not this extension's to vouch for: PocketTTS warns about a long chunk by
    quoting it -- the start of the reply being read aloud, in the user's log
    seven times in a day (2026-11-09). So a forwarded library line is kept up to
    its first opening quotation mark, and what follows is :data:`QUOTED`. To the
    end of the line, not to a closing mark, because the words quoted may hold
    one of their own. Any other line is left exactly as it was.
    """
    if not text:
        return text
    found = FORWARDED.search(text)
    if found is None:
        return text
    mark = _OPENING.search(text, found.end())
    if mark is None:
        return text
    return text[:mark.start()] + QUOTED


MODEL_FILES = ("safetensors", "ckpt", "gguf", "sft", "pt", "pth", "bin", "onnx")
"""What a model's file ends in: the folders before one are dropped."""

_IN_FOLDER = re.compile(
    r"(?<![\w\\/.:~-])(?:[^\s\\/\"'<>|:*?]+[\\/])+"
    r"(?=[^\s\\/\"'<>|:*?]+\.(?:" + "|".join(MODEL_FILES) + r")\b)",
    re.IGNORECASE)
"""The folders before a model's file -- ``Krea\\`` in ``Krea\\x.safetensors`` -- where
they do not start inside a URL or a path already taken out."""


def model_file(name) -> str:
    """A checkpoint as a log line names it: its file -- and Forge's hash after
    it, if the name has one -- without the folders it is in under the models folder.
    Forge's own name for a checkpoint (``sd_model_checkpoint``) carries them."""
    text = str(name or "")
    return re.split(r"[\\/]", text)[-1]


def unfolder(text: str) -> str:
    """``text`` with the folders before every model's file taken out (:func:`model_file`
    for the lines that know they name one): the backstop on every record."""
    if not text or ("\\" not in text and "/" not in text):
        return text
    return _IN_FOLDER.sub("", text)


_SALT = os.urandom(16)
"""New at every start, so a tag says which lines are about one macro without saying
which: the same name in another log is another tag, and a short name cannot be
looked up from its tag."""

NOT_MACROS = ("image", "video", "output", "step", "media", "wildcard", "object", "forge", "upscale",
              "edit", "mask", "concatenate", "macro-")
"""First parts of an ``@`` name that are no macro's: the conversation's pictures and
videos, the wildcards, the objects, ``@forge.lora`` -- and a tag already given."""

_AT_NAME = re.compile(r"(?<![\w@.])@([a-z0-9][a-z0-9._-]{0,63})(?![\w-])", re.IGNORECASE)

_OBJECT_FILE = re.compile(r"\bobject\.info\.(?:attach\.)?[a-z0-9._-]*[a-z0-9_]", re.IGNORECASE)


def macro_tag(name) -> str:
    """A macro as a log line names it (2026-12-14: "we need to remove the real name of
    the macros out, that's leaking PII"): ``macro-3f2a``, the same for the same name
    until Forge starts again. ``object.info`` and ``upscale`` stay as they are."""
    text = str(name or "").strip().lstrip("@").lower()
    if not text:
        return ""
    if text.startswith("object.info"):
        return "object.info"
    if text in ("upscale", "edit", "mask", "concatenate"):
        # Conversation+'s own tool (mc_plus_tools), no macro of anybody's.
        return text
    digest = hashlib.blake2b(text.encode("utf-8"), key=_SALT, digest_size=2).hexdigest()
    return "macro-" + digest


def _masked(match: re.Match) -> str:
    name = match.group(1)
    tail = ""
    while name and name[-1] in ".-_":
        tail = name[-1] + tail
        name = name[:-1]
    first = name.split(".", 1)[0].lower()
    if any(first == word or first.startswith(word) for word in NOT_MACROS if word.endswith("-")) \
            or first in NOT_MACROS:
        return "@" + name + tail
    return "@" + macro_tag(name) + tail


def unmacro(text: str) -> str:
    """``text`` with every macro's ``@`` name replaced by its tag (:func:`macro_tag`),
    and every macro of an object's settings named ``object.info``, never the file: the
    backstop for a line that names a macro without asking ``mc_plus.logged``."""
    if not text or ("@" not in text and "object.info." not in text.lower()):
        return text
    return _OBJECT_FILE.sub("object.info", _AT_NAME.sub(_masked, text))


_LORA_TAG = re.compile(r"lora-[0-9a-f]{4}")

_LORA_FILE = r"(?:\.(?:safetensors?|" + "|".join(each for each in MODEL_FILES if each != "safetensors") + r"))"

_NO_LORA = frozenset({"", "name", "none", "krea", "moss"})
"""What stands where a LoRA's name would and is none: the placeholder of a sentence
that shows how a tag is written (``<lora:name:weight>``), and the models
``@forge.lora.`` can name (``mc_plus_loras.MODEL_WORDS``)."""

_NETWORK = re.compile(r"(<\s*(?:lora|lyco|hypernet)\s*:\s*)([^<>:\n]+)", re.IGNORECASE)
"""An extra network's tag, as a prompt has it."""

_AT_LORA = re.compile(
    r"((?<![\w@./-])@(?:forge\.lora\.|\.(?=[\w\"])(?!\d))(?:(?:krea|moss)\.(?=[^\s@<>.,;:!?]))?)"
    r"(\"[^\"\n]+\"(?:\.\w+)?|[^\s@\"<>]+)", re.IGNORECASE)
"""A LoRA in a Conversation+ message: ``@forge.lora.NAME``, ``@.NAME``."""

KNOWN_SECONDS = 30.0
"""How long the names Forge has for its LoRAs are kept before they are read again,
when their number has not changed."""

_known: tuple = (None, 0.0, ())
"""``(how many Forge had, when they were read, the names)``."""


def lora_tag(name) -> str:
    """A LoRA as a log line names it: ``lora-3f2a``, the same for the same LoRA, by its
    name or its file, until Forge starts again (:data:`_SALT`)."""
    text = re.split(r"[\\/]", str(name or "").strip().strip('"'))[-1].casefold()
    text = re.sub(r"\"?" + _LORA_FILE + r"$", "", text).strip()
    if text in _NO_LORA or _LORA_TAG.fullmatch(text):
        return text
    return "lora-" + hashlib.blake2b(text.encode("utf-8"), key=_SALT, digest_size=2).hexdigest()


def _known_loras() -> tuple:
    """The names Forge has for its LoRAs -- each one's own, its alias and its file's --
    folded, the longest first. Read from the host's module only when it is loaded."""
    global _known

    module = sys.modules.get("networks")
    networks = getattr(module, "available_networks", None)
    if not isinstance(networks, dict):
        return ()
    aliases = getattr(module, "available_network_aliases", None)
    aliases = aliases if isinstance(aliases, dict) else {}
    count, now = (id(networks), len(networks), len(aliases)), time.monotonic()
    if _known[0] == count and now - _known[1] < KNOWN_SECONDS:
        return _known[2]
    names = {str(name) for name in [*list(networks), *list(aliases)]}
    for entry in list(networks.values()):
        file = re.split(r"[\\/]", str(getattr(entry, "filename", "") or ""))[-1]
        names.add(os.path.splitext(file)[0])
    found = {name.strip(): None for name in names if name.strip().casefold() not in _NO_LORA}
    _known = (count, now, tuple(sorted(found, key=len, reverse=True)))
    return _known[2]


@lru_cache(maxsize=1024)
def _named(name: str) -> re.Pattern:
    """Where a line names the LoRA ``name``. One that could not be an ordinary word --
    four characters or more, with a digit, a mark, a space or a capital inside -- wherever it
    stands; one that could (``portrait``) only as a file or between quotation marks,
    or every line with that word in it would lose it."""
    word = r"(?<![\w.-])" + re.escape(name)
    distinct = len(name) >= 4 and re.search(r"[\W\d_]|[^\W\d_][A-Z]", name) and not name.isupper()
    if distinct:
        return re.compile(word + _LORA_FILE + r"?(?![\w-]|\.\w)", re.IGNORECASE)
    return re.compile(word + _LORA_FILE + r"(?![\w-]|\.\w)|(?<=[\"'\u201c\u2018\u00ab])"
                      + re.escape(name) + r"(?=[\"'\u201d\u2019\u00bb])", re.IGNORECASE)


def _tagged(match: re.Match) -> str:
    name = match.group(2)
    kept = name.rstrip(".,;:!?)]}'*`")
    if kept.casefold() in _NO_LORA:
        return match.group(0)
    return match.group(1) + lora_tag(kept) + name[len(kept):]


def unlora(text: str) -> str:
    """``text`` with every LoRA's name replaced by its tag (:func:`lora_tag`): in a
    prompt's ``<lora:...>``, in a message's ``@forge.lora...``, and any name Forge has
    for one of its LoRAs, with its file's ending or without."""
    if not text:
        return text
    if "<" in text:
        text = _NETWORK.sub(_tagged, text)
    if "@" in text:
        text = _AT_LORA.sub(_tagged, text)
    try:
        folded = text.casefold()
        for name in _known_loras():
            if name.casefold() in folded:
                text = _named(name).sub(lora_tag(name), text)
    except Exception:
        # Forge reading its folders again meanwhile: what the shapes above say stands.
        pass
    return text


def clean(text: str) -> str:
    """``text`` as any record may carry it. The LoRAs first: a file's name with a space
    in it is whole only until its path is taken out."""
    return unmacro(unfolder(redact(unlora(text))))


def _format_exception(exc_info) -> str:
    return "".join(traceback.format_exception(*exc_info)).rstrip("\n")


class NoPaths(logging.Filter):
    """The filter on the logger. Never refuses a record; rewrites it."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
            cleaned = clean(unquote(message))
            if cleaned != message or record.args:
                record.msg = cleaned
                record.args = ()
            if record.exc_text:
                record.exc_text = clean(record.exc_text)
            elif record.exc_info and record.exc_info != (None, None, None):
                # Cached on the record, which is what every handler's formatter
                # reads before it would format the traceback itself.
                record.exc_text = clean(_format_exception(record.exc_info))
            if record.stack_info:
                record.stack_info = clean(record.stack_info)
        except Exception:
            # A filter that raises takes the caller with it, usually in the
            # middle of a generation. An unredacted line is the lesser harm.
            pass
        return True


def installed(logger: logging.Logger) -> bool:
    return any(isinstance(existing, NoPaths) for existing in logger.filters)


def install(logger: logging.Logger) -> None:
    """Put the filter on ``logger`` once."""
    if not installed(logger):
        logger.addFilter(NoPaths())
