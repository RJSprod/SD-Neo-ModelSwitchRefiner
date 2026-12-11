"""Wildcards: ``__name__`` in a prompt, filled from a line of ``wildcards/name.txt``.

The engine that takes the place of the sd-dynamic-prompts extension for what the user
used it for: a line of a text file, drawn for each picture from the picture's seed. It
draws exactly as Dynamic Prompts 0.31.0 draws -- the version sd-dynamic-prompts pins --
so a prompt and a seed that picked a line there pick the same line here, from the same
file:

* the wildcard files are every ``.txt`` file under the folder, each named by its path
  without the extension, ``/`` between folders; a folder whose name starts with a dot
  is not read;
* a file's lines are read as UTF-8 (bytes that do not decode are dropped), each line
  stripped; an empty line, or one that starts with ``#``, is no line;
* a name is matched against those names as a glob (``fnmatch``, which compares names
  the platform's way: without regard to case on Windows), every file it matches is
  pooled, and a name that matches nothing is tried again as ``**/name`` -- a file of
  that name in any folder; the pool loses its repeats and is sorted by code point;
* a picture's draws come from one ``random.Random(seed)``, left to right, and a line's
  own wildcards are drawn where the line goes (depth first): ``rng.choice(lines)``;
* a wildcard with no lines stays as written, and draws nothing;
* ``#`` starts a comment to the end of its line, and so do ``//`` and ``/* */`` where a
  wildcard has just ended or the text begins (white space before them allowed): a
  wildcard in a comment is not drawn, because Dynamic Prompts' parser never reaches it.
  The comment itself is left for Forge's own *Remove Comments from Prompts*.

Only ``__name__`` is read. ``{a|b}``, ``${...}`` and the rest of Dynamic Prompts' syntax
are left as they are written -- which is what lets a wildcard sit in a layout's JSON,
where Dynamic Prompts refused the whole prompt at its first brace.

Nothing here imports Forge. The folder is this extension's own ``wildcards`` folder
(:func:`folder`); tests point :data:`FOLDER` elsewhere.
"""

from __future__ import annotations

import fnmatch
import os
import random
import re
import threading
from pathlib import Path

WRAP = "__"
SUFFIX = ".txt"
FOLDER_NAME = "wildcards"
FOLDER = Path(__file__).resolve().parent / FOLDER_NAME
"""This extension's wildcard folder, where the user puts their files."""

MAX_DEPTH = 32
"""How deep a line's own wildcards are followed. A line that names its own file, or a
ring of files, stops here and the wildcard stays as written; Dynamic Prompts recursed
until Python gave up and the prompt was left unfilled."""

_TOKEN = re.compile(r"__(?=\S)((?:(?!__)[^(${}#])+?)(?<=\S)__")
"""A wildcard where one starts: the wrap, a name of characters other than ``( $ { } #``
that never holds the wrap and does not start or end with white space, then the wrap.
Dynamic Prompts' own path pattern is ``((?!__)[^(${}#])+``; a name with white space at
an end matched no file there either."""

_SPACE = " \t\r\n"


def folder() -> Path:
    """The wildcard folder: this extension's ``wildcards``."""
    return Path(FOLDER)


def clean(name) -> str | None:
    """A wildcard's name as Dynamic Prompts cleans it before a lookup: the wrap off,
    runs of ``/`` and ``\\`` made one ``/``, ``/`` off both ends. ``None`` for a name
    holding ``..``, which never matches."""
    text = str(name or "")
    if text.startswith(WRAP):
        text = text[len(WRAP):]
    if text.endswith(WRAP):
        text = text[:-len(WRAP)]
    text = re.sub(r"[\\/]+", "/", text).strip("/")
    if ".." in text or "\\" in text:
        return None
    return text


def _comment_end(text: str, at: int) -> int | None:
    """Where a comment that starts at ``at`` (after white space) ends, or None when
    none starts there: ``//`` and ``#`` run to the end of the line, ``/* */`` to its
    close (an unclosed ``/*`` is text)."""
    start = at
    while start < len(text) and text[start] in _SPACE:
        start += 1
    if text.startswith("//", start) or text.startswith("#", start):
        stop = text.find("\n", start)
        return len(text) if stop < 0 else stop
    if text.startswith("/*", start):
        stop = text.find("*/", start + 2)
        if stop >= 0:
            return stop + 2
    return None


def spans(text: str) -> list:
    """The wildcards Dynamic Prompts would draw in ``text``, in its order:
    ``[(start, end, name)]``. A wildcard in a comment is not one."""
    found = []
    text = str(text or "")
    at, end = 0, len(text)
    boundary = True
    while at < end:
        if boundary:
            past = _comment_end(text, at)
            if past is not None:
                at = past
                continue
            boundary = False
        if text[at] == "#":
            stop = text.find("\n", at)
            at = end if stop < 0 else stop
            boundary = True
            continue
        if text.startswith(WRAP, at):
            match = _TOKEN.match(text, at)
            if match:
                found.append((match.start(), match.end(), match.group(1)))
                at = match.end()
                boundary = True
                continue
            at += len(WRAP)
            continue
        at += 1
    return found


def names_in(text: str) -> list:
    """The names of the wildcards in ``text`` that would be drawn, in order."""
    return [name for _start, _end, name in spans(text)]


def _read_lines(path: Path) -> list:
    with open(path, encoding="utf-8", errors="ignore") as handle:
        lines = []
        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                lines.append(stripped)
        return lines


_FILES: dict = {}
_FILES_LOCK = threading.Lock()


def _lines(path: Path) -> list:
    """A file's lines, read again only when the file changed."""
    try:
        stat = path.stat()
    except OSError:
        return []
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _FILES_LOCK:
        held = _FILES.get(str(path))
        if held is not None and held[0] == key:
            return held[1]
    try:
        lines = _read_lines(path)
    except OSError:
        return []
    with _FILES_LOCK:
        _FILES[str(path)] = (key, lines)
    return lines


def refresh() -> None:
    """Forget every file read, so the next draw reads the folder afresh."""
    with _FILES_LOCK:
        _FILES.clear()


def tree(root=None) -> dict:
    """Every wildcard file under ``root`` (the wildcard folder when None): ``{name:
    path}``, walked as Dynamic Prompts walks it -- links followed (each folder once),
    folders that start with a dot left out, ``.txt`` files only."""
    root = Path(root) if root is not None else folder()
    found: dict = {}
    if not root.is_dir():
        return found
    seen = set()
    for dirname, dirnames, filenames in os.walk(root, followlinks=True):
        try:
            real = os.path.realpath(dirname)
        except OSError:
            real = dirname
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames[:] = [name for name in dirnames if not name.startswith(".")]
        for filename in filenames:
            path = Path(dirname) / filename
            if path.suffix != SUFFIX:
                continue
            name = str(path.relative_to(root).with_suffix("")).replace(os.sep, "/")
            found[name] = path
    return found


class Library:
    """The wildcard files as one generation reads them: the folder walked once and each
    file's lines pooled once, however many pictures draw from them."""

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else folder()
        self._tree: dict | None = None
        self._values: dict = {}

    def tree(self) -> dict:
        if self._tree is None:
            self._tree = tree(self.root)
        return self._tree

    def names(self) -> list:
        return sorted(self.tree(), key=str)

    def _pool(self, pattern: str) -> list:
        cleaned = clean(pattern)
        if cleaned is None:
            return []
        pooled = []
        for name, path in self.tree().items():
            if fnmatch.fnmatch(name, cleaned):
                pooled.extend(_lines(path))
        return pooled

    def values(self, name) -> list:
        """The lines a wildcard draws from, in the order a draw indexes them."""
        key = str(name or "")
        if key in self._values:
            return self._values[key]
        pooled = self._pool(key)
        if not pooled and not key.startswith("**"):
            pooled = self._pool(f"**/{key}")
        found = sorted(dict.fromkeys(pooled), key=str)
        self._values[key] = found
        return found

    def expand(self, text, rng: random.Random, depth: int = 0) -> str:
        """``text`` with every wildcard drawn from ``rng``, in Dynamic Prompts' order."""
        text = str(text or "")
        found = spans(text)
        if not found:
            return text
        out, last = [], 0
        for start, end, name in found:
            out.append(text[last:start])
            lines = self.values(name) if depth < MAX_DEPTH else []
            if lines:
                out.append(self.expand(rng.choice(lines), rng, depth + 1))
            else:
                out.append(text[start:end])
            last = end
        out.append(text[last:])
        return "".join(out)

    def draw(self, name, rng: random.Random) -> str | None:
        """One line of ``name`` with its own wildcards drawn, or None when ``name`` has
        no lines: what ``__name__`` alone would become."""
        lines = self.values(name)
        if not lines:
            return None
        return self.expand(rng.choice(lines), rng, 1)

    def fill(self, prompts, seeds) -> list:
        """Each prompt filled from its own seed: picture ``i``'s draws from
        ``random.Random(seeds[i])``, as Dynamic Prompts drew them."""
        return [self.expand(text, random.Random(int(seed)))
                for text, seed in zip(prompts, seeds)]


def names(root=None) -> list:
    """Every wildcard's name, sorted."""
    return Library(root).names()


def values(name, root=None) -> list:
    return Library(root).values(name)


def exists(name, root=None) -> bool:
    return bool(Library(root).values(name))


def expand(text, seed: int, root=None) -> str:
    """``text`` filled as one picture of ``seed`` fills it."""
    return Library(root).expand(text, random.Random(int(seed)))
