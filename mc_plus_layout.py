"""Conversation+'s BBox: a layout the model writes, made into the image model's own.

With a thread's BBox switch on, a reply calls a Krea 2 or MOSS-Image macro with a
layout as its prompt instead of plain words -- one line of JSON, the same for both
models, which is all the model has to learn::

    {"caption": "the whole picture", "background": "what is behind",
     "items": [{"label": "character", "person": 1, "caption": "who is in this box",
                "box": [left, top, right, bottom]},
               {"label": "character", "person": 1, "part": "head",
                "caption": "how their head looks", "box": [left, top, right, bottom]},
               {"label": "text", "caption": "how the words look", "text": "EXPLORE",
                "box": [left, top, right, bottom]}]}

-- each box four whole numbers from 0 to 1000 across and down the picture. Every person
is a ``character`` item with ``"person"``, numbered from the left, and has a box of its own
for each of :data:`PARTS` in the picture -- head, body and each arm and leg -- with the
same ``"person"`` and a ``"part"`` (2026-12-18: "mandate a box for the head, body, and
limbs for the bbox prompt, thats for both the notes and when i want to generate a bbox
prompt"; "If there are no legs in the image, there doesnt need to be a bbox for it"). This module reads what the model wrote (leniently: a model's JSON), keeps only
boxes with an area inside the picture, and writes the prompt the image model reads:

* **Krea 2**: the Spatial Layout the Txt2Img editor makes, through the same composer
  (``prompt_master.krea.spatial``: :func:`spatial.parse` validates the regions,
  :func:`spatial.compose` writes the compact JSON with its position hints);
* **MOSS-Image**: the model-facing layout OpenMOSS documents for MOSS-Image
  (its USERGUIDE's *Layout Prompts* and its ``compile_prompt.py``, Apache-2.0): the
  boxes in pixels of the picture's own size, the canvas's centre as origin, ``yxyx``;
  a fractional edge enclosed (top and left floored, bottom and right raised) before the
  centre is taken off; ``summary`` then ``items`` then the coordinate space and the box
  order, written compactly. Layouts are text to image only there, so an edit macro of
  MOSS-Image is never asked for one; a MOSS Ref macro is (:data:`REF_RULE`).

The words a roll draws for ``@wildcard.NAME.before`` and ``.after``, and a macro's own
literals, go into the layout's description -- its ``caption`` -- word for word, never
round the JSON: a literal in front of a layout would make it no layout.
"""

from __future__ import annotations

import json
import math
import re

KREA2 = "krea2"
MOSS = "moss"
IMAGE = "image"
EDIT = "edit"
REF = "ref"

LAYOUT_KINDS = {KREA2: (IMAGE, EDIT), MOSS: (IMAGE, REF)}
"""Which macros a layout is written for: a family and the kinds of its macros that read
one. MOSS-Image reads layouts in text to image alone (OpenMOSS: "experimental and text
to image only"), which a MOSS Ref is: its reference is read apart from the prompt, and on
the real model the person and the things went where their boxes said (docs/31 §8). Krea 2
reads its own in a picture made from a reference too, as the Txt2Img Spatial Layout beside
ImageStitch does."""

LABELS = ("object", "character", "text")
LABEL_WORDS = {"person": "character", "people": "character", "subject": "character",
               "figure": "character", "human": "character", "words": "text", "title": "text",
               "caption": "text", "thing": "object", "item": "object", "prop": "object"}
MAX_ITEMS = 24
"""The most boxes a layout keeps: Krea 2's Spatial Layout takes no more regions
(``prompt_master.krea.spatial.MAX_REGIONS``), and a person is seven of them."""
SCALE = 1000
CAPTION = 1600
"""The longest description a layout keeps: of the whole, and of each box."""

PARTS = ("head", "body", "left arm", "right arm", "left leg", "right leg")
"""The boxes every person in a layout has besides their own, in this order: the body is
the torso, neck to hips; left and right are the person's own."""
PART_WORDS = {"torso": "body", "chest": "body", "trunk": "body", "upper body": "body",
              "face": "head", "l arm": "left arm", "r arm": "right arm", "l leg": "left leg",
              "r leg": "right leg", "arm left": "left arm", "arm right": "right arm",
              "leg left": "left leg", "leg right": "right leg"}


def takes_layout(record) -> bool:
    """Whether a macro's calls are written as layouts when its thread's BBox is on."""
    if not isinstance(record, dict):
        return False
    return record.get("kind") in LAYOUT_KINDS.get(str(record.get("family") or ""), ())


def _json_object(text: str):
    """The first JSON object in ``text``: inside a code fence, or between its first
    ``{`` and the ``}`` that closes it; None when there is none that reads."""
    text = str(text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    if start < 0:
        return None
    depth, quoted, escaped = 0, False, False
    for at in range(start, len(text)):
        char = text[at]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                piece = text[start:at + 1]
                try:
                    return json.loads(piece)
                except ValueError:
                    # A model's trailing comma before a closing bracket.
                    try:
                        return json.loads(re.sub(r",\s*([}\]])", r"\1", piece))
                    except ValueError:
                        return None
    return None


def _words(value, limit: int = CAPTION) -> str:
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(part) for part in value if str(part).strip())
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return ""
    return " ".join(str(value).split())[:limit]


def _first(entry: dict, *keys) -> str:
    for key in keys:
        found = _words(entry.get(key))
        if found:
            return found
    return ""


def _box(value) -> list | None:
    """``[left, top, right, bottom]`` from 0 to :data:`SCALE`, whole numbers, ordered;
    None when it is not four numbers or has no area."""
    if isinstance(value, dict):
        value = [value.get(name) for name in ("left", "top", "right", "bottom")]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    found = []
    for number in value:
        if isinstance(number, bool):
            return None
        try:
            number = float(number)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        found.append(int(round(min(max(number, 0.0), float(SCALE)))))
    left, top, right, bottom = found
    left, right = min(left, right), max(left, right)
    top, bottom = min(top, bottom), max(top, bottom)
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


def _person(value) -> int:
    """A person's number, 1 or more, from ``1``, ``"1"`` or ``"person 1"``; 0 for none."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        number = value
    else:
        found = re.search(r"\d+", str(value or ""))
        number = int(found.group(0)) if found else 0
    try:
        number = int(number)
    except (TypeError, ValueError, OverflowError):
        return 0
    return number if 1 <= number <= 999 else 0


def _part(value) -> str:
    """One of :data:`PARTS`, read leniently (*torso* is the body, ``left_arm`` the left
    arm); ``""`` for anything else."""
    if not isinstance(value, str):
        return ""
    word = " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())
    word = PART_WORDS.get(word, word)
    return word if word in PARTS else ""


def _parted(items: list) -> None:
    """The people's parts made whole, in place: a part that names no person is the only
    person's, or no part. A part missing is not asked for: one that is not in the
    picture has no box (2026-12-18: "If there are no legs in the image, there doesnt
    need to be a bbox for it")."""
    people = sorted({item["person"] for item in items if item.get("person")})
    for item in items:
        if item.get("part") and not item.get("person"):
            if len(people) <= 1:
                item["person"] = people[0] if people else 1
            else:
                item.pop("part")


def read(prompt) -> dict | None:
    """The layout a call's prompt holds: ``{caption, background, items, notes}``, each
    item ``{label, caption, text, box}`` and, for a person, ``person`` and ``part``;
    None when the prompt holds none -- plain words, or JSON with no box that can be
    drawn and no description."""
    raw = _json_object(prompt)
    if not isinstance(raw, dict):
        return None
    caption = _first(raw, "caption", "description", "scene", "summary", "prompt")
    if not caption and isinstance(raw.get("summary"), dict):
        caption = _first(raw["summary"], "caption", "description")
    background = _first(raw, "background", "setting")
    listed = raw.get("items")
    if not isinstance(listed, list):
        listed = raw.get("elements") if isinstance(raw.get("elements"), list) else raw.get("boxes")
    listed = listed if isinstance(listed, list) else []
    items, notes = [], []
    for position, entry in enumerate(listed):
        if not isinstance(entry, dict):
            notes.append(f"item {position + 1} was not an object and was left out")
            continue
        box = _box(entry.get("box", entry.get("bbox", entry.get("rect"))))
        if box is None:
            notes.append(f"item {position + 1} had no box with an area and was left out")
            continue
        label = str(entry.get("label") or entry.get("type") or "object").strip().lower()
        label = LABEL_WORDS.get(label, label)
        if label not in LABELS:
            label = "object"
        text = _first(entry, "text", "words")
        if label == "text" and not text:
            label = "object"
        described = _first(entry, "caption", "description", "desc", "prompt", "name")
        if not described:
            described = text if label == "text" else ""
        if not described:
            notes.append(f"item {position + 1} said nothing about what is in it and was left out")
            continue
        item = {"label": label, "caption": described, "box": box}
        if label == "text":
            item["text"] = text
        person, part = _person(entry.get("person")), _part(entry.get("part"))
        if part:
            item["label"] = "character"
            item.pop("text", None)
        if person and item["label"] == "character":
            item["person"] = person
        if part:
            item["part"] = part
        items.append(item)
        if len(items) >= MAX_ITEMS:
            if len(listed) > position + 1:
                notes.append(f"only the first {MAX_ITEMS} boxes were kept")
            break
    _parted(items)
    if not items and not caption:
        return None
    if not caption:
        caption = "; ".join(item["caption"] for item in items)[:CAPTION]
    return {"caption": caption, "background": background, "items": items, "notes": notes}


NAMED = re.compile(r"^person (\d{1,3})(?:'s (" + "|".join(PARTS) + r"))?(?::\s*(.*))?$", re.IGNORECASE | re.DOTALL)
"""An item's words as :func:`item_words` wrote them: whose box it is, then its caption."""


def _unnamed(item: dict, words: str) -> dict:
    """``item`` with what :func:`item_words` put into its words read back out of them."""
    found = NAMED.match(words.strip())
    if found is None:
        return dict(item, caption=words.strip())
    named = dict(item, label="character", person=int(found.group(1)),
                 caption=(found.group(3) or "").strip() or words.strip())
    if found.group(2):
        named["part"] = found.group(2).lower()
    return named


def _from_krea(raw: dict) -> dict | None:
    """The layout a finished Krea 2 Spatial Layout prompt was composed from
    (``prompt_master.krea.spatial.compose``), the position and size words its composer
    added to each box taken off again; None for any other JSON."""
    from prompt_master.krea import spatial

    whole = raw.get("compositional_deconstruction")
    if not isinstance(whole, dict) or not isinstance(whole.get("elements"), list):
        return None
    items = []
    for element in whole["elements"]:
        box = _box(element.get("bbox")) if isinstance(element, dict) else None
        if box is None:
            continue
        added = {spatial.position_hint(box), spatial.size_hint(box)}
        words = ", ".join(part for part in _words(element.get("desc")).split(", ") if part not in added)
        text = _words(element.get("text")) if element.get("type") == spatial.TEXT else ""
        item = {"label": "text" if text else "object", "box": box}
        if text:
            items.append(dict(item, text=text, caption=words or text))
        elif words:
            items.append(_unnamed(item, words))
    return {"caption": _words(raw.get("high_level_description")),
            "background": _words(whole.get("background")), "items": items}


def _from_moss(raw: dict, width: int, height: int) -> dict | None:
    """The layout a finished MOSS-Image prompt was written from (:func:`moss_prompt`), its
    boxes read back from pixels of a ``width`` x ``height`` picture; None for any other."""
    if raw.get("bbox_coord_space") != "abs_centralized" or not isinstance(raw.get("items"), list):
        return None
    if not width or not height:
        return None
    items = []
    for entry in raw["items"]:
        box = entry.get("bbox") if isinstance(entry, dict) else None
        if not isinstance(box, list) or len(box) != 4 \
                or not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in box):
            continue
        top, left, bottom, right = box
        box = _box([(left + width // 2) * SCALE / width, (top + height // 2) * SCALE / height,
                    (right + width // 2) * SCALE / width, (bottom + height // 2) * SCALE / height])
        words = _words(entry.get("caption"))
        if box is None or not words:
            continue
        label = entry.get("label") if entry.get("label") in LABELS else "object"
        item = {"label": label, "box": box}
        if label == "text":
            items.append(dict(item, caption=words, text=_words(entry.get("text"))))
        else:
            items.append(_unnamed(item, words))
    summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
    caption, _, background = _words(summary.get("caption")).partition(" Background: ")
    return {"caption": caption, "background": background, "items": items}


def made(prompt, width: int = 0, height: int = 0) -> dict | None:
    """The layout a picture was made from: :func:`read`'s own shape, as a reply writes one,
    or the finished prompt an image model was given, as a picture's settings keep it.
    ``width`` and ``height``: the picture's, which MOSS-Image's boxes are pixels of. None
    where ``prompt`` is no layout, or one with no box."""
    raw = _json_object(prompt)
    found = None
    if isinstance(raw, dict):
        if "bbox_coord_space" in raw:
            found = _from_moss(raw, int(width or 0), int(height or 0))
        elif "compositional_deconstruction" in raw:
            found = _from_krea(raw)
        else:
            found = read(prompt)
    if not found or not found["items"]:
        return None
    return {"caption": found["caption"], "background": found["background"],
            "items": found["items"][:MAX_ITEMS]}


SHORTENED = ("caption", "background")
"""What :func:`fitted_words` shortens: the whole's description, its background, and each
box's description. A box's ``text`` -- words drawn in the picture -- is never shortened."""


def _shortened(words, most: int) -> str:
    """``words`` in at most ``most`` characters, cut after a whole word and marked ``…``."""
    words = str(words or "")
    if len(words) <= most:
        return words
    if most < 2:
        return ""
    cut = words[:most - 1]
    whole = cut.rsplit(" ", 1)[0] if " " in cut else cut
    return whole.rstrip(" ,;:") + "…"


def _capped(layout: dict, most: int) -> dict:
    capped = dict(layout)
    for field in SHORTENED:
        if isinstance(capped.get(field), str):
            capped[field] = _shortened(capped[field], most)
    items = []
    for item in layout.get("items") or ():
        item = dict(item) if isinstance(item, dict) else item
        if isinstance(item, dict) and isinstance(item.get("caption"), str):
            item["caption"] = _shortened(item["caption"], most)
        items.append(item)
    capped["items"] = items
    return capped


def fitted_words(layout: dict, most: int) -> str:
    """``layout`` as one line of JSON in at most ``most`` characters, still JSON
    (2026-12-19): when it is longer, every description is held to the longest length
    that lets it fit -- the longest ones shortened, a word at a time -- and only if it
    cannot fit with none, the last boxes left out. Before, a note cut a long layout
    (two people, at 2,000 characters) in the middle of its JSON. ``""`` when not even a
    layout with no boxes fits."""
    def words(shape) -> str:
        return json.dumps(shape, ensure_ascii=False)

    whole = words(layout)
    if len(whole) <= most:
        return whole
    lengths = [len(str(layout.get(field) or "")) for field in SHORTENED]
    lengths += [len(str(item.get("caption") or "")) for item in layout.get("items") or ()
                if isinstance(item, dict)]
    low, high, best = 0, max(lengths or [0]), None
    while low <= high:
        middle = (low + high) // 2
        trial = words(_capped(layout, middle))
        if len(trial) <= most:
            best, low = trial, middle + 1
        else:
            high = middle - 1
    if best is not None:
        return best
    bare = _capped(layout, 0)
    items = list(bare.get("items") or ())
    while items:
        items.pop()
        trial = words({**bare, "items": items})
        if len(trial) <= most:
            return trial
    return ""


def described(draft: dict, before=(), after=(), literals=None) -> str:
    """A layout's description with the words that must stand in it, each as written:
    the macro's Positive Literal, the lines drawn for ``.before``, the model's own
    description, those drawn for ``.after``, the Negative Literal."""
    literals = literals if isinstance(literals, dict) else {}
    parts = [str(literals.get("positive") or "").strip()]
    parts += [str(line or "").strip() for line in before or ()]
    parts.append(str(draft.get("caption") or "").strip())
    parts += [str(line or "").strip() for line in after or ()]
    parts.append(str(literals.get("negative") or "").strip())
    joined = ", ".join(part.rstrip(" ,") for part in parts if part.strip(" ,"))
    return joined


def item_words(item: dict) -> str:
    """What an item says to the image model: its caption, a person's and a part's named
    in front of it (*person 1's left arm: raised, holding a torch*), so a part's box is
    read as that part of that person."""
    caption = str(item.get("caption") or "").strip()
    number, part = item.get("person"), item.get("part")
    if not number:
        return caption
    named = f"person {number}'s {part}" if part else f"person {number}"
    if not caption or caption.lower() in (part or "", named.lower()):
        return named
    if caption.lower().startswith(named.lower() + ":"):
        return caption
    return f"{named}: {caption}"


def drawn(items: list) -> list:
    """``items`` in the order they are drawn: each person's parts right after the person,
    so a part lies over its person; everything else as written."""
    wholes = {}
    for index, item in enumerate(items):
        if item.get("person") and not item.get("part"):
            wholes.setdefault(item["person"], index)

    def order(entry):
        index, item = entry
        if item.get("part") and item.get("person") in wholes:
            return (wholes[item["person"]], 1, index)
        return (index, 0, index)

    return [item for _index, item in sorted(enumerate(items), key=order)]


def krea_prompt(draft: dict, width: int, height: int, caption: str) -> str:
    """Krea 2's Spatial Layout prompt for ``draft``: its boxes as the editor's regions,
    composed by the editor's own composer."""
    from prompt_master.krea import spatial

    regions = []
    for index, item in enumerate(drawn(draft.get("items") or [])):
        words = item_words(item)
        region = {"id": f"r{index + 1}", "name": words[:40], "type": spatial.OBJECT,
                  "bbox": list(item["box"]), "prompt": words, "z": index}
        if item["label"] == "text":
            region.update(type=spatial.TEXT, text=item.get("text") or "")
        regions.append(region)
    state = {"version": spatial.VERSION,
             "canvas": {"width": int(width or 0), "height": int(height or 0), "grid": "thirds"},
             "compose_mode": spatial.DIRECT, "auto_position_hint": True, "regions": regions}
    layout = spatial.parse(json.dumps(state), width=width, height=height)
    ratio = spatial.aspect_ratio(width, height) if width and height else ""
    return spatial.compose(layout, caption, draft.get("background") or "", ratio)


def moss_box(box, width: int, height: int) -> list:
    """A 0-1000 box as MOSS-Image's model reads it: pixels of a ``width`` x ``height``
    picture, the top and left floored and the bottom and right raised, then the centre
    (half the width and height, rounded down) taken off, ``[y_min, x_min, y_max,
    x_max]`` -- OpenMOSS's compiler's arithmetic."""
    left, top, right, bottom = (float(value) for value in box)
    x1, x2 = left * width / SCALE, right * width / SCALE
    y1, y2 = top * height / SCALE, bottom * height / SCALE
    return [math.floor(round(y1, 9)) - height // 2, math.floor(round(x1, 9)) - width // 2,
            math.ceil(round(y2, 9)) - height // 2, math.ceil(round(x2, 9)) - width // 2]


def moss_prompt(draft: dict, width: int, height: int, caption: str) -> str:
    """MOSS-Image's model-facing layout for ``draft`` at ``width`` x ``height``: one
    compact line, as OpenMOSS's compiler writes it."""
    width, height = int(width or 1024), int(height or 1024)
    background = str(draft.get("background") or "").strip()
    summary_caption = caption
    if background:
        summary_caption = (f"{caption.rstrip(' .')}. Background: {background}" if caption.strip(" .")
                           else background)
    items = []
    for item in drawn(draft.get("items") or []):
        written = {"label": item["label"], "caption": item_words(item)}
        if item["label"] == "text":
            written["text"] = item.get("text") or ""
        written["bbox"] = moss_box(item["box"], width, height)
        items.append(written)
    result = {"summary": {"caption": summary_caption or "An image."}, "items": items,
              "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def prompt_for(family: str, draft: dict, width: int, height: int, *, before=(), after=(),
               literals=None) -> str:
    """The prompt a run of ``family`` reads for ``draft``: Krea 2's Spatial Layout or
    MOSS-Image's layout, with the words that must stand in its description."""
    caption = described(draft, before, after, literals)
    if family == MOSS:
        return moss_prompt(draft, width, height, caption)
    return krea_prompt(draft, width, height, caption)


SHAPE = ('{"caption": "the whole picture: subject, setting, style, light and camera", '
         '"background": "what is behind", "items": [{"label": "character", "person": 1, '
         '"caption": "who they are, how they look and what they do", "box": [left, top, '
         'right, bottom]}, {"label": "character", "person": 1, "part": "head", "caption": '
         '"how the head looks: face, hair, expression, where it turns", "box": [left, top, '
         'right, bottom]}, {"label": "object", "caption": "a thing and how it looks", "box": '
         '[left, top, right, bottom]}]}')
"""The layout's shape, as the model is shown it."""

PARTS_WORDS = ", ".join(PARTS[:-1]) + " and " + PARTS[-1]

BOXES = ("A box is four whole numbers from 0 to 1000: left and right across the picture, top "
         "and bottom down it. label is object, character or text; a text item also has "
         '"text", the exact words to show. Every person must have a character item with '
         '"person", numbered 1, 2 and on from the left, and also one item for each of their '
         'parts that is in the picture, with the same "person" and a "part": '
         f"{PARTS_WORDS} -- the body is the torso, neck to hips; left and right are the "
         "person's own. Each part's box goes round that part alone, inside the person's box, "
         "and its caption says how that part looks and what it does. A part that is not in "
         "the picture -- outside it, or hidden entirely -- has no box: a portrait cut at the "
         "chest has no leg boxes. Give every other thing that matters a box too, at most "
         f"{MAX_ITEMS} boxes in all (with too many people for that, the people nearest the "
         "front get their parts first); boxes may overlap. Place them to suit the camera the "
         "request describes, and keep the caption a full description of the picture: the "
         "boxes only say where.")

NOTE = ("[Layouts]\n"
        "BBox is on: every call of a macro that takes a layout -- one the user names or one "
        "you choose -- has a layout as its prompt, never plain words: one line of JSON between "
        "its tags, written in your reply:\n"
        f'<macro name="NAME">{SHAPE}</macro>\n' + BOXES)
"""What goes with the message being answered while its thread's BBox is on
(:func:`bbox_note`), with the macros whose models read a layout (:data:`LAYOUT_KINDS`),
which nothing the user saved in the macro says. Since 2026-12-20 the reply writes the
layout whoever chose the macro ("When BBOX is turned, thats when the model should be
instructed to build BBOX prompts"); a call left as words is the exception, written as a
layout ahead of its run (``mc_plus_jobs._write_ahead``). Since 2026-12-22 it is never in
the system prompt ("i would be okay with it being there before the reply starts, can we
make the model aware before a reply but not at the top of the cache?")."""

OFF_NOTE = ("[Layouts]\n"
            "BBox is off: write every call's prompt in plain words, never a layout, even "
            "where an earlier reply wrote one.")
"""What goes with the message being answered while its thread's BBox is off and a macro
takes a layout (:func:`bbox_note`): "when turned off, the model should instructed create
normal prompts" (2026-12-22)."""


def bbox_note(on: bool, catalog) -> str:
    """BBox's rules for the message being answered: :data:`NOTE` and the macros that take a
    layout while ``on`` -- a macro with a fixed prompt takes none -- :data:`OFF_NOTE` while
    not; ``""`` when no macro of ``catalog`` takes one, so BBox has nothing to say."""
    names = [str(record.get("name") or "") for record in catalog or () if takes_layout(record)
             and (record.get("prompt") or {}).get("mode") != "fixed"]
    names = [name for name in names if name]
    if not names:
        return ""
    if not on:
        return OFF_NOTE
    return NOTE + "\nThe macros that take a layout: " + ", ".join("@" + name for name in names) + "."


LAYOUT_REMINDER = "BBox is on: this call's prompt is a layout, one line of JSON as [Layouts] shows."
"""What ends a macro's guide when its model reads a layout and the thread's BBox is on:
on the reply's wire when the reply chose it (``mc_llm_conversation_ops._with_lookups``),
and with the message that named it or whose pictures it made (``mc_plus.decide``)."""

REF_RULE = ("The person comes from this macro's reference picture, so its layout never says how "
            "they look: the captions of the person and of each part say only the pose, the "
            "expression and the gaze (\"raised straight up, hand open\"), never the face, hair, "
            "body or clothes, except what the user wants different. The layout's caption is the "
            "guide's line of tags. Every other thing that matters has a box of its own and is "
            "described fully. Make the person's box large: a small person loses their likeness.")
"""What a MOSS Ref macro's layout does otherwise than :data:`BOXES` asks: those captions say
how a person looks, and on the real model a described outfit took the reference's place
(docs/31 §8; the user, 2026-12-22, of BBox with this mode: "Yes add both")."""


def rule_for(record) -> str:
    """What ``record``'s layouts do otherwise than every layout: :data:`REF_RULE` for a
    MOSS Ref macro, ``""`` for any other."""
    return REF_RULE if takes_layout(record) and record.get("kind") == REF else ""


def reminder(record) -> str:
    """:data:`LAYOUT_REMINDER` as ``record``'s guide ends with it, its own rule after it."""
    return " ".join(part for part in (LAYOUT_REMINDER, rule_for(record)) if part)


JSON_ALONE = "Reply with the JSON alone."
REFINE = f"Write it as a layout, one line of JSON: {SHAPE}\n{BOXES}\n{JSON_ALONE}"
"""What the refine pass asks for a macro that takes a layout, after its guide."""


def refine(record) -> str:
    """:data:`REFINE` for ``record``, its own rule after the ones it amends."""
    rule = rule_for(record)
    return REFINE if not rule else f"{REFINE[:-len(JSON_ALONE)]}{rule}\n{JSON_ALONE}"
