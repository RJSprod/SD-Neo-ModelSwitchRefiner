"""``@mask`` in Conversation+: a part of a picture, outlined, for an edit or a macro to keep to.

Asked for on 2026-12-31: "I was thinking about segment anything (SAM2), could you? I could use that
as a mask?", and the plan the user approved: "``@edit.blur 30% outside @mask.1`` (background only);
``@mask.cutout`` ...; also invert, grow, soften"; "``@krea.edit make it red leather @mask the
jacket`` runs the macro as usual, then keeps only the masked area and restores the original pixels
everywhere else".

* **Found** in two steps. SAM2 needs a box, not words, so the vision model of the conversation is
  shown the picture and asked where the thing is (:func:`boxes_of`); SAM2 traces what each box
  holds (:mod:`mc_sam2`), on a graphics card it waits for as an upscale does.
* **Called** as a macro is, what to look for in its call and anything done to the mask after it:
  ``<macro name="mask" picture="@image.3">the jacket; grow 10</macro>`` (:func:`options`).
* **Kept** with its job, never as one of the conversation's pictures: ``@mask.1`` is its number,
  nothing takes it for the newest picture, and its card shows the picture with everything else
  dimmed (:func:`shown`). ``cutout`` also makes a picture, of the thing alone.
* **Used** as ``mask="@mask.1"`` in a call of ``@edit`` or of a macro that edits a picture, whose
  result is put back into the picture it was given (:func:`put_back`).

Nothing here logs a picture's name or a word of yours.
"""

from __future__ import annotations

import copy
import json
import logging
import re

logger = logging.getLogger("model_chain")

WORD = "mask"
TARGET = "mask"
SCALE = 1000
MOST_BOXES = 12
BOX_TOKENS = 1024
MAIN = "the main subject"
OPTIONS = ("cutout", "invert", "grow", "shrink", "soften")
EDGE = 0.004
"""How far past a mask a macro's change is kept, and how soft its edge is, as shares of the
picture's shorter side: enough for a model that moved the edge by a pixel or two."""
SHAPE_OFF = 0.08
"""How different the shape of a macro's picture may be from the one it was given."""
EMPTY = 0.0002

REFERENCE = re.compile(r"^@mask\.(\d{1,3})$", re.IGNORECASE)

NOT_READY = ("SAM2, which @mask runs, is not downloaded yet. Download it once under Settings, Model Chain: "
             "MOSS Ref Fast.")
NOT_HERE = "There is no @mask.{number} in this conversation."
NO_TOOL = "There is no @mask.{name}. There are @mask, @mask.1 and so on, " + ", ".join(
    f"@mask.{name}" for name in OPTIONS) + "."
NOT_SEEN = "The model did not find that in the picture. Say it another way, or name something larger."
NOT_ASKED = "The model could not be asked where that is: {why}"
NOTHING = "Nothing could be outlined there. Say it another way, or name something larger."
UNREAD = "\"{step}\" could not be read. After what to look for: " + ", ".join(OPTIONS) + "."
GONE = "@mask.{number} is no longer on disk."
OTHER_SHAPE = ("The macro's picture came back in another shape than the one it was given, so it is shown whole "
               "and the mask was not used.")
ONLY_EDITS = "@{name} makes new pictures or videos: a mask goes with a macro that edits a picture."
OTHER_PICTURE = "That mask is of a picture of another shape."

_RECORD = {
    "id": WORD, "name": WORD, "label": "", "kind": "edit", "family": WORD, "target": TARGET,
    "stitch": False, "guide": "", "prompt": {"mode": "fixed", "text": ""}, "size": None, "loras": [],
    "settings": {}, "sheet": [], "editable": [], "literals": None, "sizes_off": [],
    "resolutions": None, "saved": {}, "created": 0.0, "updated": 0.0}


class MaskRefused(ValueError):
    """A mask that cannot be made or used: the card's sentence."""


def record() -> dict:
    return copy.deepcopy(_RECORD)


# --------------------------------------------------------------- its call as words --

_OPTION = re.compile(r"^(?:(cut\s?-?out)(?:\s+(?:on\s+)?(white|transparent|black|gray|grey))?|(invert(?:ed)?)|"
                     r"(grow|expand|shrink|soften|feather)(?:\s+by)?(?:\s+(\d{1,4}(?:\.\d)?)\s*(%|px|pixels)?)?)"
                     r"[\s.]*$", re.IGNORECASE)
_NOT = re.compile(r"^(?:everything|all)\s+(?:except|but|outside|around)\s+(?P<thing>.+)$", re.IGNORECASE)
_BACKGROUND = re.compile(r"^(?:the\s+)?(?:whole\s+)?(?:background|backdrop)$", re.IGNORECASE)


def option(words) -> dict | None:
    """One thing done to a mask, or None for words that are none."""
    found = _OPTION.match(" ".join(str(words or "").split()))
    if found is None:
        return None
    if found[1]:
        return {"do": "cutout", "colour": (found[2] or "white").lower().replace("grey", "gray")}
    if found[3]:
        return {"do": "invert"}
    name = {"expand": "grow", "feather": "soften"}.get(found[4].lower(), found[4].lower())
    return {"do": name, "by": float(found[5] or 10), "share": found[6] == "%"}


def options(text) -> tuple:
    """``(what to look for, [what is done to its mask])`` from a call's words."""
    looked, done = [], []
    for part in re.split(r"[;\n]+", str(text or "")):
        words = " ".join(part.split())
        if not words:
            continue
        one = option(words)
        if one is not None:
            done.append(one)
        elif done or looked:
            raise MaskRefused(UNREAD.format(step=words[:60]))
        else:
            looked.append(words[:200])
    return (looked[0] if looked else ""), done


def said(one: dict) -> str:
    """An option as its call says it."""
    if one["do"] == "cutout":
        return f"cutout {one['colour']}"
    if one["do"] == "invert":
        return "invert"
    return f"{one['do']} {one['by']:g}{'%' if one['share'] else ''}"


def sought(words: str) -> tuple:
    """``(thing, inverted)``: the background is all but the main subject, which has an outline."""
    words = " ".join(str(words or "").split()).strip(" .!?")
    if not words:
        return MAIN, False
    if _BACKGROUND.match(words):
        return MAIN, True
    found = _NOT.match(words)
    return (found["thing"], True) if found else (words, False)


# --------------------------------------------------------------- where it is --

def question(thing: str) -> str:
    return (f"Look at this picture and find: {json.dumps(thing, ensure_ascii=False)}. Answer with the box round "
            "each one it means, tight to its edges and with all of it inside. A box is four whole numbers from 0 "
            "to 1000, [left, top, right, bottom], where 0,0 is the picture's top left corner and 1000,1000 its "
            'bottom right. Answer with JSON alone: {"boxes": [[left, top, right, bottom]]}. Several things take a '
            'box each. When it is not in the picture: {"boxes": []}.')


def answer_format() -> dict:
    side = {"type": "integer", "minimum": 0, "maximum": SCALE}
    return {"response_format": {"type": "json_schema", "json_schema": {"name": "boxes", "schema": {
        "type": "object", "additionalProperties": False, "required": ["boxes"], "properties": {
            "boxes": {"type": "array", "maxItems": MOST_BOXES,
                      "items": {"type": "array", "minItems": 4, "maxItems": 4, "items": side}}}}}}}


def read_boxes(text) -> list | None:
    """The boxes an answer gives, 0 to 1000; None for one that is no answer."""
    text = str(text or "")
    for start in (at.start() for at in re.finditer(r"[{\[]", text)):
        try:
            data, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(data, dict):
            data = data.get("boxes", data.get("box", data.get("bbox_2d")))
        if not isinstance(data, list):
            continue
        if len(data) == 4 and all(isinstance(side, (int, float)) for side in data):
            data = [data]
        found = []
        for one in data[:MOST_BOXES]:
            if isinstance(one, dict):
                one = next((one[key] for key in ("box", "bbox_2d", "bbox") if key in one), None)
            if (not isinstance(one, list) or len(one) != 4
                    or not all(isinstance(side, (int, float)) and not isinstance(side, bool) for side in one)):
                return None
            left, right = sorted(max(0.0, min(float(SCALE), float(one[at]))) for at in (0, 2))
            top, bottom = sorted(max(0.0, min(float(SCALE), float(one[at]))) for at in (1, 3))
            if right - left >= 2 and bottom - top >= 2:
                found.append([left, top, right, bottom])
        return found
    return None


def boxes_of(key, picture, thing: str, token) -> list:
    """Where ``thing`` is in ``picture``, in its pixels: asked of the conversation's own model with
    the picture itself, as what the macros made is noted. Raises :class:`MaskRefused`."""
    import dataclasses
    import io

    import mc_llm_conversation_ops as ops
    import mc_llm_thinking
    import mc_llm_vision
    import mc_moss_ref_upscale as pictures
    import mc_plus_jobs as jobs
    from prompt_master.imaging.preprocess import as_data_url

    held = io.BytesIO()
    pictures.capped(pictures.on_white(picture)).save(held, "PNG")
    url = as_data_url(mc_llm_vision.for_model(held.getvalue(), mc_llm_vision.picture_detail()))
    parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": question(thing)}]
    why = ""
    # Asked again without the schema where a server refuses it, or answers something else.
    for shaped in (True, False):
        def build():
            request = ops.plus_request(key, parts, BOX_TOKENS)
            if request is None:
                return None
            thinking = mc_llm_thinking.silent(request.thinking)
            return dataclasses.replace(
                request, temperature=0.0, thinking=thinking,
                max_tokens=ops._reply_budget(BOX_TOKENS, thinking, ops._context_of(key)),
                fields=answer_format() if shaped else {})

        try:
            text, why, full = jobs._refined(build, {"kind": "edit"}, token)
        except jobs.Refused as refused:
            raise MaskRefused(str(refused))
        if token.is_set():
            raise MaskRefused(NOT_ASKED.format(why=str(why or "it was stopped").rstrip(".") + "."))
        found = read_boxes(text) if text else None
        if found is not None:
            if not found:
                raise MaskRefused(NOT_SEEN)
            width, height = picture.size
            return [[left * width / SCALE, top * height / SCALE, right * width / SCALE, bottom * height / SCALE]
                    for left, top, right, bottom in found]
        if full:
            break
        why = why or "its answer could not be read"
    raise MaskRefused(NOT_ASKED.format(why=str(why).rstrip(".") + "."))


def around(boxes: list) -> tuple:
    """The one box that holds them all: what ``crop to the face`` keeps."""
    return (min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes))


# ------------------------------------------------------------------ the mask --

def _grown(mask, pixels: float):
    """``mask`` larger by ``pixels`` all round, or smaller where that is less than 0. Many pixels
    are grown on a smaller copy: as quick for sixty as for six."""
    from PIL import Image, ImageChops, ImageFilter

    whole = round(abs(pixels))
    if whole < 1:
        return mask
    held = ImageChops.invert(mask) if pixels < 0 else mask
    times = max(1, whole // 6)
    if times > 1:
        held = held.resize(tuple(max(1, round(side / times)) for side in mask.size), Image.BOX)
    held = held.filter(ImageFilter.MaxFilter(2 * max(1, round(whole / times)) + 1))
    if times > 1:
        held = held.resize(mask.size, Image.BILINEAR)
    return ImageChops.invert(held) if pixels < 0 else held


def worked(mask, done: list):
    """``mask`` with its options done, first to last; ``cutout`` is for :func:`cut_out`."""
    from PIL import ImageChops, ImageFilter

    for one in done:
        if one["do"] == "invert":
            mask = ImageChops.invert(mask)
        elif one["do"] in ("grow", "shrink", "soften"):
            by = one["by"] * (min(mask.size) / 100 if one["share"] else 1)
            by = min(by, min(mask.size) / 4)
            mask = (mask.filter(ImageFilter.GaussianBlur(by)) if one["do"] == "soften" else
                    _grown(mask, by if one["do"] == "grow" else -by))
    return mask


def share(mask) -> float:
    """How much of the picture a mask holds, 0 to 1."""
    counts = mask.histogram()
    return sum(value * count for value, count in enumerate(counts)) / (255 * max(1, sum(counts)))


def cut_out(picture, mask, colour: str):
    """What the mask holds, alone: on ``colour``, or on nothing."""
    from PIL import Image, ImageChops

    import mc_plus_edit

    if colour == "transparent":
        made = picture.convert("RGBA")
        made.putalpha(ImageChops.multiply(made.getchannel("A"), mask))
        return made
    ground = Image.new("RGB", picture.size, mc_plus_edit.COLOURS[colour])
    alpha = ImageChops.multiply(picture.getchannel("A"), mask) if "A" in picture.getbands() else mask
    ground.paste(picture.convert("RGB"), (0, 0), alpha)
    return ground


def shown(picture, mask):
    """The picture as a mask's card shows it: what it holds as it is, the rest dimmed, a line
    between them."""
    from PIL import Image, ImageChops, ImageEnhance, ImageFilter

    import mc_moss_ref_upscale as pictures

    plain = pictures.on_white(picture)
    dim = ImageEnhance.Brightness(ImageEnhance.Color(plain).enhance(0.25)).enhance(0.35)
    made = Image.composite(plain, dim, mask)
    wide = 2 * max(1, round(min(picture.size) / 700)) + 1
    hard = mask.point(lambda value: 255 if value > 127 else 0)
    line = ImageChops.subtract(hard.filter(ImageFilter.MaxFilter(wide)), hard)
    made.paste((255, 196, 0), (0, 0), line)
    return made


def fitted(mask, picture):
    """``mask`` at ``picture``'s size; refused for one of another shape, which is another's."""
    from PIL import Image

    if mask.size == picture.size:
        return mask
    if abs(mask.width * picture.height / (mask.height * picture.width) - 1) > 0.02:
        raise MaskRefused(OTHER_PICTURE)
    return mask.resize(picture.size, Image.LANCZOS)


def put_back(original, made, mask) -> tuple:
    """``(picture, note)``: what a macro ``made`` of ``original``, kept where the mask is and the
    original's own pixels everywhere else, at the original's size. A picture of another shape is not
    the same picture any more: it is answered whole, with the note that says so."""
    from PIL import Image, ImageFilter

    if abs(made.width * original.height / (made.height * original.width) - 1) > SHAPE_OFF:
        return made, OTHER_SHAPE
    edge = min(original.size) * EDGE
    soft = _grown(mask, edge).filter(ImageFilter.GaussianBlur(edge))
    plain = made.convert("RGB")
    if plain.size != original.size:
        plain = plain.resize(original.size, Image.LANCZOS)
    kept = Image.composite(plain, original.convert("RGB"), soft)
    if original.mode == "RGBA":
        kept.putalpha(original.getchannel("A"))
    # What it was made with, which its card and Forge read off the picture.
    kept.info.update({name: value for name, value in (getattr(made, "info", None) or {}).items()
                      if name == "parameters"})
    return kept, ""


# ------------------------------------------------------------------ what the model reads --

def guide(refs=(), masks=()) -> str:
    """What the model is told with a message that names it. ``masks``: ``(number, picture)`` of each
    the conversation has."""
    which = (f"The user named {' '.join(refs)}. " if refs else
             "Choose the picture the user means; when nothing says which, the newest one. ")
    lines = [
        "[@mask]",
        "It outlines a part of a picture, for a later call of this reply to keep to. " + which
        + "Say what to outline in a few words, as it looks in the picture:",
        '<macro name="mask" picture="@image.N">the jacket</macro>',
        'Then give that call as mask="@step.1", its place among this reply\'s calls, together with the same '
        "picture, to @edit, whose steps can end with inside or outside, or to a macro that edits pictures: only "
        "what the mask holds is changed, and the rest of the picture stays exactly as it was. "
        '<macro name="edit" picture="@image.N" mask="@step.1">blur 30% outside</macro> blurs all but the jacket.',
        "After what to outline, with semicolons between: cutout white or cutout transparent makes a picture of it "
        "alone, which a later call can use as its picture; invert; grow 10, shrink 10 or soften 10, in pixels."]
    if masks:
        lines.append("Masks this conversation has, usable by number: " + "; ".join(
            f"@mask.{number} of {of}" for number, of in list(masks)[-8:]) + ".")
    return "\n".join(lines)


__all__ = ["MaskRefused", "NOT_READY", "TARGET", "WORD", "around", "boxes_of", "cut_out", "fitted", "guide",
           "option", "options", "put_back", "record", "said", "share", "shown", "sought", "worked"]
