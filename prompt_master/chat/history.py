"""Chat history: the messages, the versions of each, and the chats themselves.

Two ideas hold everything the chat view can do.

*A message keeps its versions.* Regenerating a reply does not overwrite it — it
appends, and the message remembers which version is showing. That is what makes
"redo" reversible: the reply you liked two attempts ago is still there to page
back to, and only the showing version is ever sent to the model or saved as the
conversation's text.

*A branch is a copy.* Branching at a message writes a new chat holding
everything up to that point, which is oobabooga's own semantics and the only
kind that survives being reloaded: the two conversations then diverge as
ordinary chats with no shared state, rather than as a tree that every operation
afterwards has to understand.

Chats are JSON under ``<install root>/chats/<character>/``, one file each,
written through ``atomic_write_json`` so a crash mid-save cannot leave a
half-written conversation behind.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from prompt_master.core.config import atomic_write_json, read_json

from .characters import safe_stem

USER = "user"
ASSISTANT = "assistant"
SHOWN_AS = ("look", "again", "description")
"""How a turn's video may have reached the model: see :attr:`Message.shown_as`."""

MAX_PICTURES = 8
"""The most pictures one message carries: its first and :attr:`Message.more_images`."""

# What a chat is called before anything has been said in it.
UNTITLED = "New chat"

# How much of the first message becomes the chat's name.
TITLE_LENGTH = 48


@dataclass
class Message:
    """One turn, and every text it has had."""

    role: str
    versions: list[str] = field(default_factory=lambda: [""])
    active: int = 0
    image_path: str = ""
    """Where this turn's still is kept, relative to the attachment folder.

    A reference and not the bytes, which is the opposite of what this held
    before and for a reason that only appears in use: the transcript is
    re-sent to the browser on every token of a reply, so a photograph inside a
    message is re-sent on every token. The picture lives in a folder beside
    the chats -- see :mod:`mc_llm_attachments` -- and what travels is a path.

    Still not a reference to *the user's own file*, which is what the note
    below was guarding against. The bytes are copied into a folder this
    application owns, so moving or deleting the original changes nothing.
    """
    image: str = ""
    """The still as an inline data URL: a chat written before there was a folder.

    Kept so those conversations keep working exactly as they did, and moved
    onto disk the first time one is opened -- see
    :func:`mc_llm_attachments.adopt`. A message never has both.
    """
    image_name: str = ""
    shown_as: str = ""
    """How this turn's video reached the model, chosen when it was sent (the
    extension's ``mc_llm_media``): ``"look"`` -- the video itself, nobody had
    described it yet; ``"again"`` -- the video itself, asked for by ``.again``
    over a description there was; ``"description"`` -- what the character wrote
    down about it last time, in its place. Empty for a turn with no video, and
    for one sent before there was a choice, which was shown the video.

    Kept with the turn so that its own reply, regenerated or continued, is shown
    what the first one was: a description written after the first reply must not
    turn a regenerate of it into a reply about the description."""
    made_from: dict | None = None
    """When this turn's picture or video is one a macro made: ``{word, macro,
    prompt}`` -- its name in the thread (``@image.3``), the macro's, and the
    prompt the model wrote for it, without the macro's literals (the extension's
    ``mc_llm_media.made_by``). Kept with the turn when it is sent, so every prompt
    the thread builds says the same about it; ``None`` for anything else."""
    drawn: list = field(default_factory=list)
    """The lines this turn's ``@wildcard.NAME`` names drew when it was sent:
    ``{name, place, line}`` each, in the order the names stand in its words --
    ``place`` ``""`` for a line the model is given, ``"before"`` or ``"after"`` for
    one put in front of or after the prompt (the extension's ``mc_plus``). Kept with
    the turn, so every prompt the thread builds reads the same line where the name
    stands; empty for a turn that names none."""
    objects: list = field(default_factory=list)
    """The files of the user's objects folder this turn names (``@object.NAME``, the
    extension's ``mc_plus_objects``): ``{kind, name, info, digest, tokens, record,
    macro}`` each, in the order they stand in its words. Read for this turn's own reply
    alone: every later prompt carries a line saying each was shown. Kept as the turn
    is sent, so every prompt the thread builds says the same about it."""
    more_images: list = field(default_factory=list)
    """This turn's second and later pictures, in the order they were attached:
    ``{path, name}`` each -- and ``made_from`` when a macro made it -- kept on disk
    as the first is (:attr:`image_path`). Only a turn whose first picture is a still
    on disk has more: a video goes alone, and an old chat's inline picture is one.
    At most :data:`MAX_PICTURES` with the first."""
    more_urls: list = field(default_factory=list, repr=False, compare=False)
    """The second and later pictures read back for a request, as :attr:`image` is
    for the first: never written."""
    loras: list = field(default_factory=list)
    """The Forge LoRAs this turn's ``@forge.lora`` add to the thread's macros, read when
    it was sent (the extension's ``mc_plus_loras``): ``{name, file, weight, macro,
    macro_id}`` each -- the name a ``<lora:...>`` tag gives it, its file's name, its
    strength, and the macro it goes to, by name and id -- in the order written. Every
    run of that macro in the thread uses them until a turn names the macro again."""
    infos: list = field(default_factory=list)
    """The pictures and videos this turn attached that carry the settings they were
    made with (``@object.info.attach``, the extension's ``mc_plus_attached``):
    ``{record, name, kind, settings, file}`` each -- the picture's record, the name it
    was attached under, ``image`` or ``video``, ``forge`` or ``wangp``, and the file
    those settings are kept in. Never the picture as it was attached: its settings
    alone."""

    compare: dict | None = None
    """What this turn's ``@lora.compare`` compares, read when it was sent (the
    extension's ``mc_plus_compare``): ``{id, family, a, b, rows}`` -- the two sides, each
    ``{kind, word, macro, macro_id, what, record, job}``, and every LoRA either has,
    ``{name, file, a, b, words}`` each, its strength on a side None where that side has
    it not. The reply to this turn shows it for you to choose from."""

    boxes: dict | None = None
    """The boxes this turn's ``@bbox`` opens, read when it was sent (the extension's
    ``mc_plus_boxes``): ``{id, word, record, job, macro, macro_id, family, width, height,
    layout}`` -- the picture, the macro that runs them, and the layout the picture was made
    from. The reply to this turn shows them for you to move."""

    @property
    def text(self) -> str:
        return self.versions[self.active] if self.versions else ""

    @text.setter
    def text(self, value: str) -> None:
        if not self.versions:
            self.versions = [""]
        self.versions[self.active] = value

    def add_version(self, text: str = "") -> None:
        """Start a new version and show it — what a regenerate produces."""
        self.versions.append(text)
        self.active = len(self.versions) - 1

    def drop_version(self) -> None:
        """Discard the showing version, unless it is the only one."""
        if len(self.versions) > 1:
            self.versions.pop(self.active)
            self.active = min(self.active, len(self.versions) - 1)

    def show(self, index: int) -> None:
        if self.versions:
            self.active = max(0, min(index, len(self.versions) - 1))

    @property
    def attached(self) -> bool:
        """Whether this turn carries a still, wherever it is being kept."""
        return bool(self.image_path or self.image)

    @property
    def records(self) -> list:
        """Every picture this turn keeps on disk, first to last: :attr:`image_path`,
        then :attr:`more_images`'."""
        if not self.image_path:
            return []
        return [self.image_path] + [entry["path"] for entry in self.more_images]

    @property
    def picture_count(self) -> int:
        """How many pictures this turn carries, wherever they are kept."""
        return (1 + len(self.more_images)) if self.attached else 0

    def to_dict(self) -> dict:
        written = {"role": self.role, "versions": list(self.versions), "active": self.active,
                   "image_name": self.image_name}
        # One or the other and never both. Writing the inline copy beside the
        # path would keep every migrated chat exactly as large as it was, which
        # is the thing moving the pictures out was for.
        if self.image_path:
            written["image_path"] = self.image_path
        elif self.image:
            written["image"] = self.image
        # Written only when there is one, so a chat without videos keeps the
        # exact shape it had.
        if self.shown_as:
            written["shown_as"] = self.shown_as
        made = made_from_of(self.made_from)
        if made is not None:
            written["made_from"] = made
        # Written only when there are more, so a chat of one picture a message keeps
        # the exact shape it had -- and an older extension reads its first picture.
        more = more_images_of(self.more_images) if self.image_path else []
        if more:
            written["more_images"] = more
        drawn = drawn_of(self.drawn)
        if drawn:
            written["drawn"] = drawn
        objects = objects_of(self.objects)
        if objects:
            written["objects"] = objects
        loras = loras_of(self.loras)
        if loras:
            written["loras"] = loras
        infos = infos_of(self.infos)
        if infos:
            written["infos"] = infos
        compared = compare_of(self.compare)
        if compared is not None:
            written["compare"] = compared
        boxes = boxes_of(self.boxes)
        if boxes is not None:
            written["boxes"] = boxes
        return written

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        versions = data.get("versions")
        if not isinstance(versions, list) or not versions:
            # An older or hand-written file may carry a single "content".
            versions = [str(data.get("content", ""))]
        versions = [str(version) for version in versions]
        active = data.get("active", 0)
        active = active if isinstance(active, int) and 0 <= active < len(versions) else 0
        role = ASSISTANT if str(data.get("role")) == ASSISTANT else USER
        shown_as = str(data.get("shown_as", "") or "")
        image_path = str(data.get("image_path", ""))
        return cls(role=role, versions=versions, active=active,
                   image_path=image_path,
                   image=str(data.get("image", "")),
                   image_name=str(data.get("image_name", "")),
                   shown_as=shown_as if shown_as in SHOWN_AS else "",
                   made_from=made_from_of(data.get("made_from")),
                   more_images=more_images_of(data.get("more_images")) if image_path else [],
                   drawn=drawn_of(data.get("drawn")),
                   objects=objects_of(data.get("objects")),
                   loras=loras_of(data.get("loras")),
                   infos=infos_of(data.get("infos")),
                   compare=compare_of(data.get("compare")),
                   boxes=boxes_of(data.get("boxes")))


MADE_FROM_PROMPT = 6000
"""The longest prompt a turn keeps of what made its picture: a job's own limit."""


def made_from_of(value) -> dict | None:
    """``value`` as :attr:`Message.made_from` keeps it -- ``{word, macro, prompt}``,
    each a string, the prompt not empty -- or ``None``."""
    if not isinstance(value, dict):
        return None
    prompt = value.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    word = value.get("word")
    macro = value.get("macro")
    return {"word": word[:24] if isinstance(word, str) else "",
            "macro": macro[:64] if isinstance(macro, str) else "",
            "prompt": prompt.strip()[:MADE_FROM_PROMPT]}


MAX_DRAWN = 8
"""The most ``@wildcard`` names one turn keeps lines for."""

DRAWN_PLACES = ("", "before", "after")

DRAWN_LINE = 2000
"""The longest line a turn keeps of what a wildcard drew."""


MAX_OBJECTS = 16
OBJECT_KINDS = ("text", "image", "video")


def objects_of(value) -> list:
    """``value`` as :attr:`Message.objects` keeps it: each entry with a known kind and a
    name, its other keys plain text and whole numbers, at most :data:`MAX_OBJECTS`."""
    if not isinstance(value, list):
        return []
    kept = []
    for entry in value:
        if not isinstance(entry, dict) or entry.get("kind") not in OBJECT_KINDS:
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        tokens = entry.get("tokens")
        kept.append({"kind": entry["kind"], "name": name.strip()[:400],
                     "written": str(entry.get("written") or "")[:420],
                     "info": bool(entry.get("info")),
                     "digest": str(entry.get("digest") or "")[:64],
                     "tokens": int(tokens) if isinstance(tokens, int) and tokens >= 0 else 0,
                     "record": str(entry.get("record") or "")[:400],
                     "macro": str(entry.get("macro") or "")[:120],
                     "about": str(entry.get("about") or "")[:4000]})
        # An attachment's (``@object.info.attach``): ``here`` or ``earlier``; ``media`` for
        # a picture's or video's of the conversation (``@image.N.info``). Written only
        # for one, so a file's entry keeps the shape it had.
        if entry.get("attach") in ("here", "earlier", "media"):
            kept[-1]["attach"] = entry["attach"]
        if len(kept) >= MAX_OBJECTS:
            break
    return kept


LORA_NAME = 200


def loras_of(value) -> list:
    """``value`` as :attr:`Message.loras` keeps it: each entry with a name, a macro's id
    and a strength from -10 to 10, as many as the message named (2026-12-18: "No
    limit!")."""
    if not isinstance(value, list):
        return []
    kept = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        name, macro_id, weight = entry.get("name"), entry.get("macro_id"), entry.get("weight")
        if not isinstance(name, str) or not name.strip() or not isinstance(macro_id, str) \
                or not macro_id.strip():
            continue
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) \
                or not -10.0 <= float(weight) <= 10.0:
            continue
        file = entry.get("file")
        macro = entry.get("macro")
        kept.append({"name": name.strip()[:LORA_NAME],
                     "file": (file.strip() if isinstance(file, str) and file.strip()
                              else name.strip())[:LORA_NAME],
                     "weight": round(float(weight), 3),
                     "macro": macro.strip()[:96] if isinstance(macro, str) else "",
                     "macro_id": macro_id.strip()[:64]})
    return kept


MAX_INFOS = 8
INFO_KINDS = ("image", "video")
INFO_SETTINGS = ("forge", "wangp")
INFO_FILE = re.compile(r"[0-9a-f]{32}\.(?:txt|png)")


def infos_of(value) -> list:
    """``value`` as :attr:`Message.infos` keeps it: each entry with a known kind and
    settings, a name and a kept file's name of the store's own shape, at most
    :data:`MAX_INFOS`."""
    if not isinstance(value, list):
        return []
    kept = []
    for entry in value:
        if not isinstance(entry, dict) or entry.get("kind") not in INFO_KINDS \
                or entry.get("settings") not in INFO_SETTINGS:
            continue
        name, file = entry.get("name"), entry.get("file")
        if not isinstance(name, str) or not name.strip() or not isinstance(file, str) \
                or not INFO_FILE.fullmatch(file):
            continue
        record = entry.get("record")
        kept.append({"record": record[:400] if isinstance(record, str) else "",
                     "name": name.strip()[:200], "kind": entry["kind"],
                     "settings": entry["settings"], "file": file})
        if len(kept) >= MAX_INFOS:
            break
    return kept


COMPARE_ID = re.compile(r"c[0-9a-f]{12}")
COMPARE_SIDES = ("macro", "picture")
COMPARE_WORDS = 6
"""The most trigger words a compared LoRA is kept with."""


def compare_of(value) -> dict | None:
    """``value`` as :attr:`Message.compare` keeps it, or ``None``: an id of its own shape,
    two sides of a known kind each with a macro's id, and rows with a name and a strength
    from -10 to 10 on at least one side."""
    if not isinstance(value, dict) or not isinstance(value.get("id"), str) \
            or not COMPARE_ID.fullmatch(value["id"]):
        return None
    sides = {}
    for letter in ("a", "b"):
        side = value.get(letter)
        if not isinstance(side, dict) or side.get("kind") not in COMPARE_SIDES:
            return None
        sides[letter] = {"kind": side["kind"],
                         **{name: str(side.get(name) or "")[:most] for name, most in (
                             ("word", 140), ("macro", 120), ("macro_id", 64), ("what", 160),
                             ("record", 400), ("job", 40))}}
        if not sides[letter]["macro_id"]:
            return None
    rows = []
    for row in value.get("rows") or ():
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"].strip():
            continue
        held = {letter: _compare_weight(row.get(letter)) for letter in ("a", "b")}
        if held["a"] is None and held["b"] is None:
            continue
        file = row.get("file")
        rows.append({"name": row["name"].strip()[:LORA_NAME],
                     "file": (file.strip() if isinstance(file, str) and file.strip()
                              else row["name"].strip())[:LORA_NAME],
                     **held,
                     "words": [str(word)[:80] for word in row.get("words") or ()
                               if isinstance(word, str) and word.strip()][:COMPARE_WORDS]})
    return {"id": value["id"], "family": str(value.get("family") or "")[:24], **sides, "rows": rows}


def _compare_weight(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not -10.0 <= float(value) <= 10.0:
        return None
    return round(float(value), 3)


BOXES_ID = re.compile(r"x[0-9a-f]{12}")
BOXES_MOST = 24
BOX_LABELS = ("object", "character", "text")
BOX_WORDS = 1600


def boxes_of(value) -> dict | None:
    """``value`` as :attr:`Message.boxes` keeps it, or ``None``: an id of its own shape, a
    macro's id, a picture's size, and a layout with at least one box -- four whole numbers
    from 0 to 1000 with an area, and words."""
    if not isinstance(value, dict) or not isinstance(value.get("id"), str) \
            or not BOXES_ID.fullmatch(value["id"]) or not value.get("macro_id"):
        return None
    layout = value.get("layout")
    if not isinstance(layout, dict):
        return None
    items = []
    for item in layout.get("items") or ():
        box = item.get("box") if isinstance(item, dict) else None
        if not isinstance(box, list) or len(box) != 4 \
                or not all(type(side) is int and 0 <= side <= 1000 for side in box) \
                or box[0] >= box[2] or box[1] >= box[3] or item.get("label") not in BOX_LABELS:
            continue
        kept = {"label": item["label"], "caption": str(item.get("caption") or "")[:BOX_WORDS],
                "box": list(box)}
        for name in ("text", "part"):
            if isinstance(item.get(name), str) and item[name]:
                kept[name] = item[name][:BOX_WORDS]
        if type(item.get("person")) is int and item["person"] > 0:
            kept["person"] = item["person"]
        items.append(kept)
    if not items:
        return None
    sides = {name: value.get(name) if type(value.get(name)) is int and 0 < value[name] <= 16384 else 0
             for name in ("width", "height")}
    return {"id": value["id"],
            **{name: str(value.get(name) or "")[:most] for name, most in (
                ("word", 140), ("record", 400), ("job", 40), ("macro", 120), ("macro_id", 64),
                ("family", 24))}, **sides,
            "layout": {"caption": str(layout.get("caption") or "")[:BOX_WORDS],
                       "background": str(layout.get("background") or "")[:BOX_WORDS],
                       "items": items[:BOXES_MOST]}}


def drawn_of(value) -> list:
    """``value`` as :attr:`Message.drawn` keeps it: ``{name, place, line}`` for each
    entry with a name, a known place and a line, at most :data:`MAX_DRAWN`."""
    if not isinstance(value, list):
        return []
    kept = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        name, place, line = entry.get("name"), entry.get("place", ""), entry.get("line")
        if not isinstance(name, str) or not name.strip() or place not in DRAWN_PLACES:
            continue
        if not isinstance(line, str):
            continue
        kept.append({"name": name.strip()[:120], "place": place, "line": line[:DRAWN_LINE]})
        if len(kept) >= MAX_DRAWN:
            break
    return kept


def more_images_of(value) -> list:
    """``value`` as :attr:`Message.more_images` keeps it: ``{path, name}`` -- and
    ``made_from`` when there is one -- for each entry with a path, at most
    :data:`MAX_PICTURES` less one, the first picture's."""
    if not isinstance(value, list):
        return []
    kept = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path")
        if not isinstance(path, str) or not path.strip():
            continue
        name = entry.get("name")
        item = {"path": path, "name": name if isinstance(name, str) else ""}
        made = made_from_of(entry.get("made_from"))
        if made is not None:
            item["made_from"] = made
        kept.append(item)
        if len(kept) >= MAX_PICTURES - 1:
            break
    return kept


def _revision_of(data: dict) -> tuple[int, bool]:
    """``(revision, damaged)`` for one parsed chat file.

    Absent is 0 and is not damage: that is every chat written before revisions
    existed. Present and not a nonnegative integer *is* damage, and is reported
    rather than corrected -- a counter reset to zero by a well-meaning reader is
    a counter two windows can then both win against.

    ``bool`` is excluded explicitly because ``True`` is an ``int`` in Python and
    would otherwise read as revision 1, which is the one wrong answer that looks
    entirely plausible in a file listing.
    """
    if "revision" not in data:
        return 0, False
    value = data.get("revision")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0, True
    return value, False


def fingerprint(raw: bytes) -> str:
    """The comparison token for a file that has no revision yet.

    A revision-0 file is one nothing guarded has ever written, so there is no
    counter to compare -- but the bytes on disk are still a fact about what the
    client last saw. SHA-256 of them is that fact in a form a browser can hold
    and hand back. It stops being needed the moment the first guarded write
    lands, because that write makes the file revision 1.
    """
    return "sha256:" + hashlib.sha256(raw).hexdigest()


class RevisionMismatch(Exception):
    """A guarded write whose file no longer carries the token it expected."""

    def __init__(self, current, message: str = ""):
        super().__init__(message or "This conversation changed in another window.")
        self.current = current


@dataclass
class Conversation:
    identifier: str
    character: str
    title: str = UNTITLED
    created: float = 0.0
    updated: float = 0.0
    messages: list[Message] = field(default_factory=list)
    # The opening every reply in this chat is made to start with. It belongs to
    # the chat rather than to the character or to the app: two conversations
    # with the same character are two different things to be steering, and a
    # start written in one of them has no business turning up in the other.
    # Nothing but writing over it takes it away — not sending, not regenerating,
    # not reopening the chat a week later.
    response_prefix: str = ""

    revision: int = 0
    """How many guarded writes this conversation has had. Zero means none.

    The comparison token every mutation is validated against -- see
    :mod:`mc_llm_conversation_store`. A file written before there was such a
    thing reads as 0 and is *not* rewritten to say so: reading never writes,
    and the first guarded write is what makes it 1. A conversation that has
    never been through the guarded store therefore looks exactly as it always
    did, which is what makes an older copy of this extension able to open a
    file a newer one wrote.
    """

    extra: dict = field(default_factory=dict)
    """The ``v2`` namespace: receipts, and anything later versions add.

    Kept out of the named fields because it is not conversation content. It
    round-trips so that a write by this version does not drop what another
    wrote, and :meth:`from_dict` already tolerates unknown keys, so an older
    extension reading one of these files simply drops it on the next save --
    which is why the release notes say downgrade is not write-interoperable.
    """

    comparison: object = None
    """What this copy compares as, if it was read through the guarded store.

    A revision integer once anything guarded has written the file, the byte
    fingerprint before that, and ``None`` for a conversation that was built
    rather than read. Not serialised: it is a fact about the *read*, and
    writing it into the file would be writing down what the file used to be.

    It is here so that a panel which has just loaded a thread can say which
    revision the person is looking at without reading the file a second time --
    and every mutation from that panel carries it.
    """

    damaged: bool = False
    """Whether this file's revision could not be read as a revision.

    Not serialised, and deliberately not a refusal to *load*: a conversation
    whose metadata is wrong is still a conversation somebody wants to read.
    What it is, is a conversation nothing may write -- see
    :func:`mc_llm_conversation_store.transaction`, which raises rather than
    silently resetting a counter it does not understand.
    """

    # ── editing ──────────────────────────────────────────────────────────────

    def append(self, role: str, text: str = "", image: str = "", image_name: str = "",
               image_path: str = "", shown_as: str = "", made_from=None,
               more_images=None, drawn=None, objects=None, loras=None,
               infos=None, compare=None, boxes=None) -> Message:
        message = Message(role=role, versions=[text], image=image, image_name=image_name,
                          image_path=image_path,
                          shown_as=shown_as if shown_as in SHOWN_AS else "",
                          made_from=made_from_of(made_from),
                          more_images=more_images_of(more_images) if image_path else [],
                          drawn=drawn_of(drawn), objects=objects_of(objects),
                          loras=loras_of(loras), infos=infos_of(infos),
                          compare=compare_of(compare), boxes=boxes_of(boxes))
        self.messages.append(message)
        self.retitle()
        return message

    def delete(self, index: int) -> None:
        if 0 <= index < len(self.messages):
            del self.messages[index]

    def delete_from(self, index: int) -> None:
        """This message and everything after it."""
        if 0 <= index < len(self.messages):
            del self.messages[index:]

    def truncate_after(self, index: int) -> None:
        """Everything after this message — what regenerating from it needs."""
        if 0 <= index < len(self.messages):
            del self.messages[index + 1:]

    def last_index(self, role: str | None = None) -> int:
        for index in range(len(self.messages) - 1, -1, -1):
            if role is None or self.messages[index].role == role:
                return index
        return -1

    def retitle(self) -> None:
        """Name an untitled chat after the first thing said in it."""
        if self.title != UNTITLED:
            return
        for message in self.messages:
            if message.role == USER and message.text.strip():
                line = " ".join(message.text.split())
                self.title = line[:TITLE_LENGTH].rstrip() + ("…" if len(line) > TITLE_LENGTH else "")
                return

    def branch(self, index: int, identifier: str) -> "Conversation":
        """A new chat holding everything up to and including ``index``."""
        now = time.time()
        kept = [Message.from_dict(message.to_dict()) for message in self.messages[:index + 1]]
        title = self.title if self.title != UNTITLED else UNTITLED
        return Conversation(identifier=identifier, character=self.character,
                            title=f"{title} (branch)" if title != UNTITLED else UNTITLED,
                            created=now, updated=now, messages=kept,
                            # A branch carries on from here, and the start the
                            # replies were being given is part of what "here" is.
                            response_prefix=self.response_prefix)

    # ── storage ──────────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        written = {"id": self.identifier, "character": self.character, "title": self.title,
                   "created": self.created, "updated": self.updated,
                   "response_prefix": self.response_prefix,
                   "messages": [message.to_dict() for message in self.messages]}
        # Written only once there is one. A chat that has never been through
        # the guarded store keeps the exact shape it had, so upgrading this
        # extension does not rewrite every file in the folder.
        if self.revision:
            written["revision"] = int(self.revision)
        if self.extra:
            written["v2"] = self.extra
        return written

    @classmethod
    def from_dict(cls, data: dict) -> "Conversation":
        messages = data.get("messages")
        revision, damaged = _revision_of(data)
        extra = data.get("v2")
        return cls(
            revision=revision,
            damaged=damaged,
            extra=dict(extra) if isinstance(extra, dict) else {},
            identifier=str(data.get("id", "")),
            character=str(data.get("character", "")),
            title=str(data.get("title") or UNTITLED),
            created=float(data.get("created", 0.0) or 0.0),
            updated=float(data.get("updated", 0.0) or 0.0),
            # A chat written before there was such a thing simply has none.
            response_prefix=str(data.get("response_prefix") or ""),
            messages=[Message.from_dict(item) for item in messages if isinstance(item, dict)]
            if isinstance(messages, list) else [],
        )


@dataclass(frozen=True)
class ChatInfo:
    """One row of the past-chats list."""

    identifier: str
    title: str
    updated: float
    pinned: bool = False
    """Pinned as a favourite: listed before every thread that is not."""


class FileMemo:
    """What was read out of a file, kept until the file changes.

    A thread list asks two or three small facts of every chat, and parsing every chat
    whole for them, each time the list is drawn, is what it waited for (2026-12-23). A
    file is known by its time, size and number on disk. One written in the last
    :data:`SETTLED` seconds is read again rather than kept: two writes can share a
    time on a coarse clock, and a chat being talked in is one small read.
    """

    SETTLED = 3.0
    MOST = 4096

    def __init__(self):
        self._kept: dict = {}
        self._lock = threading.Lock()

    def get(self, path: Path, read):
        """``read()``, or what it last answered for this very file. A file that is not
        there raises ``FileNotFoundError``; what ``read`` raises is raised and not kept."""
        name = str(path)
        # Before the reading: a file replaced during it is kept under its old stamp,
        # which the next look does not match.
        about = os.stat(path)
        stamp = (about.st_mtime_ns, about.st_size, about.st_ino)
        with self._lock:
            held = self._kept.get(name)
        if held is not None and held[0] == stamp:
            return held[1]
        found = read()
        with self._lock:
            self._kept.pop(name, None)
            if time.time() - about.st_mtime > self.SETTLED:
                while len(self._kept) >= self.MOST:
                    self._kept.pop(next(iter(self._kept)))
                self._kept[name] = (stamp, found)
        return found


_listed = FileMemo()
"""Each chat's id, title and time, for :meth:`ChatStore.listing`."""


class ChatStore:
    """Every saved conversation, filed under the character it belongs to."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    @classmethod
    def from_paths(cls, paths) -> "ChatStore":
        return cls(paths.chats)

    def folder(self, character: str) -> Path:
        return self.directory / safe_stem(character or "unnamed")

    def path_for(self, character: str, identifier: str) -> Path:
        return self.folder(character) / f"{safe_stem(identifier)}.json"

    def new(self, character: str) -> Conversation:
        now = time.time()
        return Conversation(identifier=self._identifier(character), character=character,
                            created=now, updated=now)

    UNCHECKED = object()
    """What ``expected`` holds when a caller is not comparing anything.

    The default, and therefore the behaviour every existing caller keeps: last
    writer wins. It is named rather than ``None`` because ``None`` is a real
    token -- it is what a caller that has never seen this file would send.
    """

    def save(self, conversation: Conversation, expected=UNCHECKED) -> Path:
        """Write one conversation. With ``expected``, only if it has not moved.

        The comparison is the guarded store's (see
        :mod:`mc_llm_conversation_store`), and lives here because this is the
        only function that knows both the path and the bytes about to replace
        what is at it. ``expected`` is a revision integer, or the string
        :func:`fingerprint` returned for a revision-0 file, and a mismatch
        raises :class:`RevisionMismatch` having written nothing.

        Without it the write is exactly what it always was, because fifteen
        callers in this repository and an unknown number outside it rely on
        that -- the guard is opt-in at this level and mandatory one level up.
        """
        path = self.path_for(conversation.character, conversation.identifier)
        if expected is not ChatStore.UNCHECKED:
            current = self.token(conversation.character, conversation.identifier)
            if current != expected:
                raise RevisionMismatch(current)
        conversation.updated = time.time()
        atomic_write_json(path, conversation.to_dict())
        return path

    def token(self, character: str, identifier: str):
        """What this file's revision compares as, right now. ``None`` if absent.

        An integer once anything guarded has written it, the byte fingerprint
        before that. Read and never written: a caller asking what the token is
        must not be the reason a file changes.
        """
        path = self.path_for(character, identifier)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            raise
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return fingerprint(raw)
        if not isinstance(data, dict):
            return fingerprint(raw)
        revision, damaged = _revision_of(data)
        if damaged:
            raise RevisionMismatch(None, "Conversation metadata needs repair")
        return revision if revision else fingerprint(raw)

    def load(self, character: str, identifier: str) -> Conversation:
        path = self.path_for(character, identifier)
        if not path.is_file():
            raise FileNotFoundError(f"No chat {identifier}")
        try:
            raw = path.read_bytes()
        except OSError:
            raw = b""
        conversation = Conversation.from_dict(read_json(path))
        # What this copy compares as, worked out from the bytes that were
        # actually read rather than from a second read a moment later. Two
        # reads would be two different files if something landed between them,
        # which is the whole class of bug the token exists to catch.
        conversation.comparison = (conversation.revision
                                   if conversation.revision else fingerprint(raw))
        return conversation

    def listing(self, character: str) -> list[ChatInfo]:
        """The character's chats: the pinned ones first, then the rest, each most recently used first.

        A file whose name starts with a dot is the folder's own record, never a
        chat: :data:`TOMBSTONES` and :data:`PINS` live beside the chats, and
        ``glob("*.json")`` matches a dotfile -- so until 2026-11-06 every
        folder a thread had been deleted from listed a phantom *New chat*
        (``.tombstones``) among its threads.
        """
        pins = set(self.pinned(character))
        rows = []
        for path in self.folder(character).glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                identifier, title, updated = _listed.get(path, lambda: self._row(path))
            except (OSError, ValueError):
                continue          # one unreadable chat must not hide the rest
            rows.append(ChatInfo(identifier=identifier, title=title, updated=updated,
                                 pinned=identifier in pins))
        return sorted(rows, key=lambda row: (not row.pinned, -row.updated))

    @staticmethod
    def _row(path: Path) -> tuple:
        """``(id, title, updated)`` of one chat, read from its file."""
        data = read_json(path)
        return (str(data.get("id") or path.stem), str(data.get("title") or UNTITLED),
                float(data.get("updated", 0.0) or 0.0))

    # -- pins ------------------------------------------------------------- #

    PINS = ".pins.json"
    """The character's pinned threads, by id: "I am able to PIN a thread as
    favorite" (2026-11-06). Beside the chats rather than inside them, so
    pinning writes no conversation -- a guarded write would bump its revision
    and its recency, and refuse while a reply is being written -- and a folder
    an older build of this extension opens is a folder of chats as it always
    was."""

    def pinned(self, character: str) -> list[str]:
        """The ids pinned for ``character``, most recently pinned first."""
        try:
            data = read_json(self.folder(character) / self.PINS)
        except (OSError, ValueError):
            return []
        found = data.get("pinned") if isinstance(data, dict) else None
        if not isinstance(found, list):
            return []
        return [str(item) for item in found if isinstance(item, str) and item]

    def set_pinned(self, character: str, identifier: str, on: bool) -> bool:
        """Pin or unpin one thread. What it is now."""
        wanted = str(identifier or "")
        if not wanted:
            raise ValueError("No thread to pin.")
        kept = [item for item in self.pinned(character) if item != wanted]
        if on:
            kept.insert(0, wanted)
        folder = self.folder(character)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_write_json(folder / self.PINS, {"pinned": kept})
        return bool(on)

    def toggle_pinned(self, character: str, identifier: str) -> bool:
        """Pin a thread that is not pinned, unpin one that is. What it is now."""
        return self.set_pinned(character, identifier,
                               str(identifier or "") not in self.pinned(character))

    def favourites(self, character: str) -> list[ChatInfo]:
        """The character's pinned threads that are still there, one file read each.

        What LLM Studio's Favourites lists for every character at once
        (2026-11-06): a pin is read beside the chats and only the pinned
        threads are opened, so a character with a long history costs no more
        than one with two threads. A pin to a thread that has gone is skipped.
        """
        rows = []
        for identifier in self.pinned(character):
            path = self.path_for(character, identifier)
            # Asked first: read_json answers a missing file with {}, which
            # would list a pin to nothing as an untitled thread.
            if not path.is_file():
                continue
            try:
                data = read_json(path)
            except (OSError, ValueError):
                continue          # one unreadable chat must not hide the rest
            rows.append(ChatInfo(identifier=identifier,
                                 title=str(data.get("title") or UNTITLED),
                                 updated=float(data.get("updated", 0.0) or 0.0),
                                 pinned=True))
        return rows

    def delete(self, character: str, identifier: str) -> None:
        """Remove one chat, and write down that this id has been used.

        The tombstone is the half that is new, and it is what makes
        :meth:`_identifier`'s promise hold in the other direction. Reserving a
        name stops two pages inventing the same one *at the same time*; a
        tombstone stops a name coming back round after the file at it has gone,
        which is how a reply still in flight when its thread was deleted would
        otherwise be saved into a thread somebody else has since created.
        """
        path = self.path_for(character, identifier)
        final = None
        try:
            final = self.token(character, identifier)
        except (OSError, RevisionMismatch):
            final = None
        path.unlink(missing_ok=True)
        self._entomb(character, identifier, final if isinstance(final, int) else 0)
        if str(identifier) in self.pinned(character):
            try:
                self.set_pinned(character, identifier, False)
            except OSError:
                pass   # a pin to nothing is never listed: the listing reads the chats

    # -- tombstones ------------------------------------------------------- #

    TOMBSTONES = ".tombstones.json"
    """Where a character's spent identifiers are written down.

    A dotfile so ``listing()``'s ``*.json`` glob never sees it, beside the
    chats rather than in a database because everything else about this store is
    a file in that folder and a second storage mechanism for one list would be
    one more thing to keep in step.
    """

    MAX_TOMBSTONES = 4096
    """How many spent ids are remembered per character, newest kept.

    Bounded because it is a file that only ever grows, and a chat folder with
    four thousand deletions in it has long since stopped being able to produce
    a timestamp collision with any of them by chance: the ids carry six random
    characters as well as a second.
    """

    def tombstones(self, character: str) -> dict:
        try:
            data = read_json(self.folder(character) / self.TOMBSTONES)
        except (OSError, ValueError):
            return {}
        found = data.get("deleted")
        return found if isinstance(found, dict) else {}

    def entombed(self, character: str, identifier: str) -> bool:
        """Whether this identifier names a chat that has been deleted."""
        return str(identifier) in self.tombstones(character)

    def _entomb(self, character: str, identifier: str, final_revision: int) -> None:
        kept = self.tombstones(character)
        kept[str(identifier)] = {"final_revision": int(final_revision or 0),
                                 "deleted_at": time.time()}
        if len(kept) > self.MAX_TOMBSTONES:
            oldest = sorted(kept.items(), key=lambda row: row[1].get("deleted_at", 0.0))
            for key, _ in oldest[:len(kept) - self.MAX_TOMBSTONES]:
                kept.pop(key, None)
        try:
            atomic_write_json(self.folder(character) / self.TOMBSTONES, {"deleted": kept})
        except OSError:
            # A tombstone that cannot be written is a smaller problem than a
            # deletion that does not happen, and the file is already gone by
            # here. The id simply stays reusable, which is where it was before
            # this existed.
            pass

    def branch(self, conversation: Conversation, index: int) -> Conversation:
        branched = conversation.branch(index, self._identifier(conversation.character))
        self.save(branched)
        return branched

    ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"
    """Base32's digits, lower-cased: a name that is a file name on every host.

    No uppercase, so a case-insensitive filesystem cannot fold two ids into
    one; no ``0``/``1``, so nothing here has to be read back off a screen and
    guessed at.
    """

    def _identifier(self, character: str) -> str:
        """A file name that sorts by time and cannot collide at all.

        It used to be a timestamp with ``-2`` appended if a file was already
        there, which is a check and a create with a gap between them: two pages
        opening a thread in the same second both looked, both saw nothing, and
        both wrote the same file -- the second one over the first one's
        conversation.

        So the name carries six random characters as well as the second, and
        the file at it is *created here*, exclusively, rather than looked for.
        ``O_CREAT|O_EXCL`` is the operating system answering "was I first?" in
        the same breath as asking, which is the only way two processes can both
        ask and only one be told yes. The empty file it leaves is replaced by
        the first save; ``listing()`` already skips a chat it cannot parse, so
        one that is never saved is invisible rather than broken.
        """
        stamp = time.strftime("%Y%m%d-%H%M%S")
        spent = self.tombstones(character)
        for _ in range(64):
            suffix = "".join(secrets.choice(self.ALPHABET) for _ in range(6))
            candidate = f"{stamp}-{suffix}"
            if candidate in spent:
                continue
            path = self.path_for(character, candidate)
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
            except FileExistsError:
                continue
            except OSError as exc:
                if exc.errno == errno.EEXIST:
                    continue
                # A folder that cannot be written to is not a naming problem
                # and must not be answered with sixty-four more attempts.
                raise
            return candidate
        raise OSError("Could not reserve a name for a new conversation")
