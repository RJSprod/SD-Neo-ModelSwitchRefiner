"""Conversation+'s BBox: a layout the model writes, made into the image model's own.

With a thread's BBox switch on, a reply calls a Krea 2 or MOSS-Image macro with a
layout as its prompt instead of plain words -- one line of JSON, the same for both
models, which is all the model has to learn::

    {"caption": "the whole picture", "background": "what is behind",
     "items": [{"label": "character", "caption": "what is in this box",
                "box": [left, top, right, bottom]},
               {"label": "text", "caption": "how the words look", "text": "EXPLORE",
                "box": [left, top, right, bottom]}]}

-- each box four whole numbers from 0 to 1000 across and down the picture. This module
reads what the model wrote (leniently: a model's JSON), keeps only boxes with an area
inside the picture, and writes the prompt the image model reads:

* **Krea 2**: the Spatial Layout the Txt2Img editor makes, through the same composer
  (``prompt_master.krea.spatial``: :func:`spatial.parse` validates the regions,
  :func:`spatial.compose` writes the compact JSON with its position hints);
* **MOSS-Image**: the model-facing layout OpenMOSS documents for MOSS-Image
  (its USERGUIDE's *Layout Prompts* and its ``compile_prompt.py``, Apache-2.0): the
  boxes in pixels of the picture's own size, the canvas's centre as origin, ``yxyx``;
  a fractional edge enclosed (top and left floored, bottom and right raised) before the
  centre is taken off; ``summary`` then ``items`` then the coordinate space and the box
  order, written compactly. Layouts are text to image only there, so an edit macro of
  MOSS-Image is never asked for one.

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

LAYOUT_KINDS = {KREA2: (IMAGE, EDIT), MOSS: (IMAGE,)}
"""Which macros a layout is written for: a family and the kinds of its macros that read
one. MOSS-Image reads layouts in text to image alone (OpenMOSS: "experimental and text
to image only"); Krea 2 reads its own in a picture made from a reference too, as the
Txt2Img Spatial Layout beside ImageStitch does."""

LABELS = ("object", "character", "text")
LABEL_WORDS = {"person": "character", "people": "character", "subject": "character",
               "figure": "character", "human": "character", "words": "text", "title": "text",
               "caption": "text", "thing": "object", "item": "object", "prop": "object"}
MAX_ITEMS = 12
SCALE = 1000
CAPTION = 1600
"""The longest description a layout keeps: of the whole, and of each box."""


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


def read(prompt) -> dict | None:
    """The layout a call's prompt holds: ``{caption, background, items, notes}``, each
    item ``{label, caption, text, box}``; None when the prompt holds none -- plain
    words, or JSON with no box that can be drawn and no description."""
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
        items.append(item)
        if len(items) >= MAX_ITEMS:
            if len(listed) > position + 1:
                notes.append(f"only the first {MAX_ITEMS} boxes were kept")
            break
    if not items and not caption:
        return None
    if not caption:
        caption = "; ".join(item["caption"] for item in items)[:CAPTION]
    return {"caption": caption, "background": background, "items": items, "notes": notes}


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


def krea_prompt(draft: dict, width: int, height: int, caption: str) -> str:
    """Krea 2's Spatial Layout prompt for ``draft``: its boxes as the editor's regions,
    composed by the editor's own composer."""
    from prompt_master.krea import spatial

    regions = []
    for index, item in enumerate(draft.get("items") or []):
        region = {"id": f"r{index + 1}", "name": item["caption"][:40], "type": spatial.OBJECT,
                  "bbox": list(item["box"]), "prompt": item["caption"], "z": index}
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
    for item in draft.get("items") or []:
        written = {"label": item["label"], "caption": item["caption"]}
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
         '"background": "what is behind", "items": [{"label": "character", "caption": '
         '"who or what is in this box, and how they look", "box": [left, top, right, bottom]}]}')
"""The layout's shape, as the model is shown it."""

BOXES = ("A box is four whole numbers from 0 to 1000: left and right across the picture, top "
         "and bottom down it. label is object, character or text; a text item also has "
         '"text", the exact words to show. Give each person or thing that matters a box, at '
         f"most {MAX_ITEMS}; boxes may overlap. Place them to suit the camera the request "
         "describes, and keep the caption a full description of the picture: the boxes only "
         "say where.")

NOTE = ("[Layouts]\n"
        "BBox is on: a macro marked layout is called with a layout as its prompt instead of "
        "plain words, one line of JSON between its tags:\n"
        f'<macro name="NAME">{SHAPE}</macro>\n' + BOXES)
"""What the model is told while its thread's BBox is on (:func:`mc_plus.plus_note`)."""

REFINE = f"Write it as a layout, one line of JSON: {SHAPE}\n{BOXES}\nReply with the JSON alone."
"""What the refine pass asks for a macro that takes a layout, after its guide."""
