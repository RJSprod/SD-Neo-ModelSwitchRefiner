"""``@edit`` in Conversation+: quick, exact changes to a picture, with no model.

Asked for on 2026-12-31: "@edit could be used to denote a couple tools that are like very basic
functions, such as resize (by scale), add blur, add noise, flip horizontal or vertical, maybe more.
So I could say @edit.scale by 50% to reduce the image but keep the aspect ratio. Or @edit.noise 20%
to add noise. That edited image could be output or sent directly into an @upscale or even other
macro!"

* **Written** ``@edit.scale 50% @edit.noise 10%``, each step on the picture the one before made. A
  message whose amounts can be read runs as written, no model asked (:mod:`mc_plus_chain`); one in
  plain words (*a bit brighter*) is answered by the model, which writes the steps (:func:`guide`).
* **Called** as a macro is, its steps in the call: ``<macro name="edit" picture="@image.3">scale
  50%; noise 10%</macro>``. A run of steps is one call, so one card and one picture.
* **Runs** here, with Pillow and NumPy, in a moment. ``crop to the face`` asks the vision model where
  that is (:mod:`mc_plus_mask`). ``inside`` or ``outside`` after a step keeps it to a mask, which
  goes through the steps that change the picture's shape with it.

Nothing here logs a picture's name or a word of yours.
"""

from __future__ import annotations

import copy
import re

WORD = "edit"
TARGET = "edit"

SHAPES = ("scale", "crop", "rotate", "flip", "pad")
"""The steps that change the picture's size or shape: they take the whole picture and its mask."""
AMOUNTS = {"blur": 20, "sharpen": 40, "noise": 10}
"""The steps of 0 to 100, and what each does when no amount is said."""
SIGNED = {"brightness": 20, "contrast": 20, "saturation": 20, "warmth": 20}
"""The steps that go up or down, -100 to 100."""
TOOLS = SHAPES + tuple(AMOUNTS) + tuple(SIGNED) + ("grayscale",)
ALSO = {"resize": "scale", "size": "scale", "border": "pad", "greyscale": "grayscale", "gray": "grayscale",
        "grey": "grayscale", "sharp": "sharpen", "bright": "brightness", "warm": "warmth", "mirror": "flip"}
COLOURS = {"white": (255, 255, 255), "black": (0, 0, 0), "gray": (128, 128, 128), "grey": (128, 128, 128)}

MOST_PIXELS = 64 * 1024 * 1024
MOST_SIDE = 16384
MOST_STEPS = 24
BLUR_SHARE = 0.05
"""Blur 100% is this share of the picture's shorter side."""
ROOM = 0.12
"""The room left round what ``crop to the face`` finds, as a share of it."""

UNREAD = ("The step \"{step}\" could not be read. The steps are " + ", ".join(TOOLS)
          + ", such as scale 50%, scale to 0.5mp, crop 16:9, flip horizontal or brightness +10%.")
NO_STEPS = "No step was written for it, such as scale 50%."
NO_TOOL = "There is no @edit.{name}. There are " + ", ".join(f"@edit.{name}" for name in TOOLS) + "."
NO_PICTURE = "There is no picture in this conversation to work on yet."
NO_MASK = "Inside and outside need a mask, such as @edit.blur 30% outside @mask the jacket."
TOO_LARGE = "That would make a picture of {width} by {height}, more than 64 megapixels."
NOTHING_LEFT = "That crop would leave nothing of the picture."

_RECORD = {
    "id": WORD, "name": WORD, "label": "", "kind": "edit", "family": WORD, "target": TARGET,
    "stitch": False, "guide": "", "prompt": {"mode": "fixed", "text": ""}, "size": None, "loras": [],
    "settings": {}, "sheet": [], "editable": [], "literals": None, "sizes_off": [],
    "resolutions": None, "saved": {}, "created": 0.0, "updated": 0.0}


class EditRefused(ValueError):
    """Steps that cannot be done: the card's sentence."""


def record() -> dict:
    return copy.deepcopy(_RECORD)


# --------------------------------------------------------------- the steps as words --

_N = r"(\d{1,5}(?:\.\d{1,3})?|\.\d{1,3})"
_LEAD = re.compile(r"^(?:\s|by\b|to\b|at\b|of\b|about\b|around\b|roughly\b|[=:])+", re.IGNORECASE)
_WHERE = re.compile(r"^\s*,?\s*(?:only\s+|but\s+only\s+)?(inside|outside|within)\b(?:\s+of\b)?"
                    r"(?:\s+(?:it|the\s+mask)\b)?", re.IGNORECASE)
_WORDS_END = re.compile(r"[,;\n]|\.(?=\s|$)|\s+(?:and\s+)?then\b", re.IGNORECASE)


def _match(pattern: str, words: str):
    return re.match(pattern + r"(?![\w%])" if not pattern.endswith("%") else pattern, words, re.IGNORECASE)


def _between(value, low, high):
    return max(low, min(high, value))


def _said(value) -> str:
    return f"{float(value):g}"


_SIZE_LEAD = re.compile(
    r"^(?:[\s,:=]|\b(?:at\s+most|at\s+max(?:imum)?|max(?:imum)?(?:\s+of)?|under|below|no\s+(?:more|larger|bigger)\s+than|"
    r"it|this|that|the|picture|image|photo|up|down|to|by|at|of|about|around|roughly|a\s+(?:size|total|target)\s+of)\b)+",
    re.IGNORECASE)
_AT_MOST = re.compile(r"\b(?:at\s+most|max(?:imum)?|under|below|no\s+(?:more|larger|bigger)\s+than)\b", re.IGNORECASE)
_UP_OR_DOWN = re.compile(r"\b(?:up|down)\b(?!\s+to\b)", re.IGNORECASE)


def _scale(words: str):
    """A size: a share of the picture's own, a side, or how many megapixels, as in *it to 0.5mp*."""
    lead = _SIZE_LEAD.match(words)
    said_first = lead[0] if lead else ""
    plain = words[len(said_first):]
    most = {"most": True} if _AT_MOST.search(said_first) else {}
    found = _match(_N + r"\s*x\s*" + _N + r"(?:\s*(?:px|pixels))?", plain)
    if found:
        return {"wide": int(float(found[1])), "high": int(float(found[2])), **most}, plain[found.end():]
    found = _match(_N + r"\s*(k\s*(?:px|pixels?)|mpx?|mpix(?:els?)?|mega\s*-?\s*pix(?:els?)?|million\s+pixels?)"
                   r"(?:\s+(?:in\s+)?(?:total|size))?", plain)
    if found and float(found[1]) > 0:
        amount = float(found[1]) / (1000 if found[2].lower().startswith("k") else 1)
        return {"megapixels": amount, "most": bool(most)}, plain[found.end():]
    found = _match(_N + r"\s*(?:px|pixels)?\s*(wide|width|across|tall|high|height)", plain)
    if found:
        side = "wide" if found[2].lower() in ("wide", "width", "across") else "high"
        return {side: int(float(found[1])), **most}, plain[found.end():]
    if most:
        return None, words
    for name, factor in (("half", 0.5), ("double", 2.0), ("twice", 2.0), ("a\\s+quarter", 0.25), ("quarter", 0.25)):
        found = _match(name + r"(?:\s+(?:the|its)(?:\s+own)?(?:\s+size)?)?", plain)
        if found:
            return {"factor": factor}, plain[found.end():]
    found = _match(_N + r"\s*%", plain)
    if found and not _UP_OR_DOWN.search(said_first):
        # "up 50%" and "down 30%" say how much more or less, not how much of it.
        return {"factor": float(found[1]) / 100}, plain[found.end():]
    found = _match(_N + r"\s*(?:x|times)", plain)
    if found and not re.search(r"\bdown\b", said_first, re.IGNORECASE):
        return {"factor": float(found[1])}, plain[found.end():]
    return None, words


def _crop(words: str):
    plain = _LEAD.sub("", words)
    found = _match(_N + r"\s*x\s*" + _N, plain)
    if found:
        return {"wide": int(float(found[1])), "high": int(float(found[2]))}, plain[found.end():]
    found = _match(_N + r"\s*:\s*" + _N, plain)
    if found:
        return {"shape": [float(found[1]), float(found[2])]}, plain[found.end():]
    found = _match(r"(?:a\s+)?square", plain)
    if found:
        return {"shape": [1.0, 1.0]}, plain[found.end():]
    found = _match(_N + r"\s*%(?:\s+(?:off|from)\s+(?:each|every)\s+side)?", plain)
    if found:
        return {"off": _between(float(found[1]), 0, 49)}, plain[found.end():]
    found = _match(r"(?:the\s+)?(left|right|top|bottom)\s+(half|third|quarter)", plain)
    if found:
        return {"side": found[1].lower(), "share": found[2].lower()}, plain[found.end():]
    found = _match(r"(?:the\s+)?mask", plain)
    if found or not plain.strip() and re.search(r"\bto\s*$", words, re.IGNORECASE):
        return {"mask": True}, plain[found.end():] if found else ""
    end = _WORDS_END.search(plain)
    said = (plain[:end.start()] if end else plain).strip().rstrip(".!?")
    # "crop to 1024 wide" names a size, not something in the picture.
    if re.match(_N + r"\s*(?:px|pixels?|wide|high|tall|mp|megapixels?)\b", said, re.IGNORECASE):
        return None, words
    if re.search(r"[a-z]{2}", said, re.IGNORECASE) and len(said) <= 120:
        return {"find": " ".join(said.split())}, plain[end.start():] if end else ""
    return None, words


def _rotate(words: str):
    plain = _LEAD.sub("", words)
    turn = r"(clockwise|counter\s?-?clockwise|anti\s?-?clockwise|(?:to\s+the\s+)?left|(?:to\s+the\s+)?right)"
    found = _match(_N + r"\s*(?:°|degrees?|deg)?(?:\s+" + turn + ")?", plain)
    if found:
        degrees, way = float(found[1]), (found[2] or "").lower()
    else:
        found = _match(turn, plain) or _match("upside\\s+down", plain)
        if not found:
            return None, words
        degrees = 180.0 if found[0].lower().startswith("upside") else 90.0
        way = found[0].lower()
    back = "left" in way or way.startswith(("counter", "anti"))
    return {"degrees": round((-degrees if back else degrees) % 360, 2)}, plain[found.end():]


def _flip(words: str):
    plain = _LEAD.sub("", words)
    found = _match(r"(horizontal(?:ly)?|vertical(?:ly)?|sideways|upside\s+down)", plain)
    if not found:
        return {"way": "horizontal"}, plain
    way = "vertical" if found[1].lower().startswith(("vert", "upside")) else "horizontal"
    return {"way": way}, plain[found.end():]


def _pad(words: str):
    plain = _LEAD.sub("", words)
    step = None
    for pattern, read in ((_N + r"\s*:\s*" + _N, lambda f: {"shape": [float(f[1]), float(f[2])]}),
                          (r"(?:a\s+)?square", lambda f: {"shape": [1.0, 1.0]}),
                          (_N + r"\s*%", lambda f: {"share": _between(float(f[1]), 0, 200)}),
                          (_N + r"\s*(?:px|pixels)", lambda f: {"pixels": int(float(f[1]))})):
        found = _match(pattern, plain)
        if found:
            step, plain = read(found), plain[found.end():]
            break
    if step is None:
        step = {"share": 10.0}
    found = _match(r"\s*,?\s*(?:in\s+|of\s+|with\s+)?(white|black|gray|grey|transparent)(?:\s+borders?)?", plain)
    step["colour"] = found[1].lower().replace("grey", "gray") if found else "white"
    return step, plain[found.end():] if found else plain


def _amount(tool: str, words: str):
    plain = _LEAD.sub("", words)
    found = _match(_N + r"\s*%", plain) or _match(_N, plain)
    if not found:
        return {"by": float(AMOUNTS[tool])}, plain
    return {"by": _between(float(found[1]), 0, 100)}, plain[found.end():]


def _signed(tool: str, words: str):
    to = re.match(r"^\s*to\s+" + _N + r"\s*%", words, re.IGNORECASE)
    if to:
        return {"by": _between(float(to[1]) - 100, -100, 100)}, words[to.end():]
    plain = _LEAD.sub("", words)
    up, down = r"up|more|plus|raise|increase", r"down|less|minus|lower|reduce|decrease"
    # Its own words alone: "@edit.brightness 20% warmer" asks for two things.
    above, below = {"brightness": ("|brighter|lighter", "|darker|dimmer"),
                    "warmth": ("|warmer", "|cooler|colder")}.get(tool, ("", ""))
    found = re.match(rf"^(?:({up}|\+)|({down}|[-−–]))?\s*(?:by\s+)?{_N}\s*%?"
                     rf"(?:\s*({up}{above})\b|\s*({down}{below})\b)?", plain,
                     re.IGNORECASE)
    if not found:
        return {"by": float(SIGNED[tool])}, plain
    by = _between(float(found[3]), 0, 100)
    return {"by": -by if found[2] or found[5] else by}, plain[found.end():]


def read(tool: str, words: str) -> tuple:
    """``(step, rest)``: the step ``tool`` is with the amount ``words`` start with, and the words
    after it; ``(None, words)`` when they start with none it takes."""
    tool = str(tool or "").strip().lower()
    tool = ALSO.get(tool, tool)
    words = str(words or "")
    if tool not in TOOLS:
        return None, words
    if tool in SHAPES:
        step, rest = {"scale": _scale, "crop": _crop, "rotate": _rotate, "flip": _flip, "pad": _pad}[tool](words)
        return ({"do": tool, **step}, rest) if step else (None, words)
    if tool == "grayscale":
        step, rest = {"by": 100.0}, words
    else:
        step, rest = (_amount if tool in AMOUNTS else _signed)(tool, words)
    where = _WHERE.match(rest)
    if where:
        step["where"] = "outside" if where[1].lower() == "outside" else "inside"
        rest = rest[where.end():]
    return {"do": tool, **step}, rest


def said(step: dict) -> str:
    """A step as its call and its card say it: what :func:`steps` reads back."""
    tool = step["do"]
    if tool == "scale":
        if step.get("megapixels"):
            words = f"to {'at most ' if step.get('most') else ''}{_said(step['megapixels'])}mp"
        elif step.get("wide") and step.get("high"):
            words = f"to {'at most ' if step.get('most') else ''}{step['wide']}x{step['high']}"
        elif step.get("wide") or step.get("high"):
            words = f"to {'at most ' if step.get('most') else ''}{step.get('wide') or step.get('high')} {'wide' if step.get('wide') else 'tall'}"
        else:
            words = f"{_said(round(step['factor'] * 100, 2))}%"
    elif tool == "crop":
        words = (f"to {step['find']}" if step.get("find") else "to mask" if step.get("mask") else
                 f"{step['wide']}x{step['high']}" if step.get("wide") else
                 ":".join(_said(side) for side in step["shape"]) if step.get("shape") else
                 f"{step['side']} {step['share']}" if step.get("side") else f"{_said(step['off'])}%")
    elif tool == "rotate":
        turned = step["degrees"]
        words = f"{_said(360 - turned)} left" if turned > 180 else f"{_said(turned)} right"
    elif tool == "flip":
        words = step["way"]
    elif tool == "pad":
        words = (":".join(_said(side) for side in step["shape"]) if step.get("shape") else
                 f"{step['pixels']}px" if step.get("pixels") else f"{_said(step['share'])}%") + " " + step["colour"]
    elif tool in SIGNED:
        words = f"{'-' if step['by'] < 0 else '+'}{_said(abs(step['by']))}%"
    else:
        words = "" if tool == "grayscale" and step["by"] == 100 else f"{_said(step['by'])}%"
    return " ".join(part for part in (tool, words, step.get("where") or "") if part)


def written(found: list) -> str:
    return "; ".join(said(step) for step in found)


_STEP = re.compile(r"^\s*(?:@edit\.|\d+[.)]\s*|[-*]\s+)?([a-z]+)\b(?:\s|\.(?!\d))*", re.IGNORECASE)


def _one(words: str) -> dict | None:
    name = _STEP.match(words)
    step, rest = read(name[1], words[name.end():]) if name else (None, words)
    return step if step is not None and not re.sub(r"[\s.,!]+", "", rest) else None


def steps(text) -> list:
    """The steps a call's words are, in order. Raises :class:`EditRefused`."""
    found = []
    for part in re.split(r"[;\n]+", str(text or "")):
        if not part.strip():
            continue
        whole = _one(part)
        smaller = [each for each in re.split(r",|\bthen\b", part) if each.strip()]
        read_ = [_one(each) for each in smaller]
        # "crop to the face, blur 10%" is two steps, though a crop's own words could hold both.
        if len(smaller) > 1 and all(read_):
            found += read_
        elif whole is not None:
            found.append(whole)
        else:
            wrong = next((each for each, step in zip(smaller, read_) if step is None), part)
            raise EditRefused(UNREAD.format(step=" ".join(wrong.split())[:60]))
    if not found:
        raise EditRefused(NO_STEPS)
    return found[:MOST_STEPS]


def before_upscale(text: str) -> str:
    """A call's steps for a picture ``@upscale`` takes next: brought down to its megapixel before
    noise is added, which shrinking afterwards would wash out."""
    try:
        found = steps(text)
    except EditRefused:
        return text
    at = next((place for place, step in enumerate(found) if step["do"] == "noise"), None)
    if at is None or any(step.get("most") for step in found[:at]):
        return text
    return written(found[:at] + [{"do": "scale", "megapixels": 1.0, "most": True}] + found[at:])


# ------------------------------------------------------------------ on the picture --


def scaled_size(size, step: dict) -> tuple:
    """The ``(width, height)`` a ``scale`` step makes of a picture of ``size``, however large."""
    width, height = size
    if step.get("megapixels"):
        factor = (step["megapixels"] * 1024 * 1024 / (width * height)) ** 0.5
    elif step.get("wide") or step.get("high"):
        factor = min(side / own for side, own in ((step.get("wide"), width), (step.get("high"), height)) if side)
    else:
        factor = step["factor"]
    if factor <= 0:
        raise EditRefused(UNREAD.format(step=said(step)))
    if step.get("most"):
        # Down, never up: rounding may not take it over.
        return (width, height) if factor >= 1 else (max(1, int(width * factor)), max(1, int(height * factor)))
    return max(1, round(width * factor)), max(1, round(height * factor))


def fits(size) -> tuple:
    """``size``, refused where it is more than a picture may be."""
    if size[0] * size[1] > MOST_PIXELS or max(size) > MOST_SIDE:
        raise EditRefused(TOO_LARGE.format(width=size[0], height=size[1]))
    return size


def _scaled(picture, step: dict):
    from PIL import Image

    size = fits(scaled_size(picture.size, step))
    return picture if size == picture.size else picture.resize(size, Image.LANCZOS)


def _boxed(picture, step: dict, mask, find) -> tuple:
    """What a crop keeps, in pixels."""
    width, height = picture.size
    if step.get("mask") or step.get("find"):
        if step.get("mask"):
            found = mask.point(lambda value: 255 if value > 127 else 0).getbbox() if mask is not None else None
            if mask is None:
                raise EditRefused(NO_MASK)
        else:
            found = find(picture, step["find"])
        if not found:
            raise EditRefused(NOTHING_LEFT)
        left, top, right, bottom = found
        across, down = (right - left) * ROOM, (bottom - top) * ROOM
        return left - across, top - down, right + across, bottom + down
    if step.get("side"):
        share = {"half": 1 / 2, "third": 1 / 3, "quarter": 1 / 4}[step["share"]]
        return {"left": (0, 0, width * share, height), "right": (width * (1 - share), 0, width, height),
                "top": (0, 0, width, height * share), "bottom": (0, height * (1 - share), width, height)}[step["side"]]
    if step.get("off") is not None:
        across, down = width * step["off"] / 100, height * step["off"] / 100
        return across, down, width - across, height - down
    if step.get("shape"):
        shape = step["shape"][0] / step["shape"][1] if step["shape"][0] and step["shape"][1] else 1
        wide, high = min(width, height * shape), min(height, width / shape)
    else:
        wide, high = min(width, step["wide"]), min(height, step["high"])
    return (width - wide) / 2, (height - high) / 2, (width + wide) / 2, (height + high) / 2


def _padded(picture, step: dict, fill):
    from PIL import Image

    width, height = picture.size
    if step.get("shape"):
        shape = step["shape"][0] / step["shape"][1] if step["shape"][0] and step["shape"][1] else 1
        wide, high = max(width, round(height * shape)), max(height, round(width / shape))
    else:
        room = step["pixels"] if step.get("pixels") else round(min(width, height) * step["share"] / 100)
        wide, high = width + 2 * room, height + 2 * room
    fits((wide, high))
    made = Image.new(picture.mode, (wide, high), fill)
    made.paste(picture, ((wide - width) // 2, (high - height) // 2))
    return made


def _shaped(picture, mask, step: dict, find) -> tuple:
    """A step that changes the picture's shape, done to it and to its mask alike."""
    from PIL import Image, ImageOps

    tool = step["do"]
    if tool == "scale":
        made = _scaled(picture, step)
        return made, mask.resize(made.size, Image.LANCZOS) if mask is not None else None
    if tool == "crop":
        left, top, right, bottom = _boxed(picture, step, mask, find)
        box = (max(0, round(left)), max(0, round(top)), min(picture.width, round(right)),
               min(picture.height, round(bottom)))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise EditRefused(NOTHING_LEFT)
        return picture.crop(box), mask.crop(box) if mask is not None else None
    if tool == "flip":
        turn = ImageOps.flip if step["way"] == "vertical" else ImageOps.mirror
        return turn(picture), turn(mask) if mask is not None else None
    if tool == "pad":
        if step["colour"] == "transparent":
            picture = picture.convert("RGBA")
            fill = (0, 0, 0, 0)
        else:
            fill = COLOURS[step["colour"]] + ((255,) if picture.mode == "RGBA" else ())
        return _padded(picture, step, fill), _padded(mask, step, 0) if mask is not None else None
    quarters = {90: Image.ROTATE_270, 180: Image.ROTATE_180, 270: Image.ROTATE_90}
    if step["degrees"] == 0:
        return picture, mask
    if step["degrees"] in quarters:
        way = quarters[step["degrees"]]
        return picture.transpose(way), mask.transpose(way) if mask is not None else None
    white = (255,) * len(picture.getbands())
    return (picture.rotate(-step["degrees"], Image.BICUBIC, expand=True, fillcolor=white),
            mask.rotate(-step["degrees"], Image.BICUBIC, expand=True, fillcolor=0) if mask is not None else None)


def _changed(picture, step: dict, seed=None):
    """A step on what the picture looks like: RGB in, RGB out, the same size."""
    from PIL import Image, ImageChops, ImageEnhance, ImageFilter

    tool, by = step["do"], step["by"]
    if tool == "blur":
        return picture.filter(ImageFilter.GaussianBlur(min(picture.size) * BLUR_SHARE * by / 100))
    if tool == "sharpen":
        return picture.filter(ImageFilter.UnsharpMask(radius=2, percent=round(by * 3), threshold=0))
    if tool == "noise":
        import numpy

        drawn = numpy.random.default_rng(seed).normal(0, 255 * by / 100, (picture.height, picture.width, 3))
        return Image.fromarray((numpy.asarray(picture, dtype=numpy.float32) + drawn.astype(numpy.float32))
                               .round().clip(0, 255).astype(numpy.uint8))
    if tool == "grayscale":
        return ImageChops.blend(picture, picture.convert("L").convert("RGB"), by / 100)
    if tool == "warmth":
        red, green, blue = picture.split()
        lift = 1 + 0.3 * by / 100
        return Image.merge("RGB", (red.point(lambda value: min(255, round(value * lift))), green,
                                   blue.point(lambda value: min(255, round(value * (2 - lift))))))
    kind = {"brightness": ImageEnhance.Brightness, "contrast": ImageEnhance.Contrast,
            "saturation": ImageEnhance.Color}[tool]
    return kind(picture).enhance(1 + by / 100)


def edited(picture, found: list, mask=None, find=None, tick=None, seed=None):
    """``picture`` with the steps ``found`` done, first to last. ``mask`` (``L``, its size) is what
    ``inside`` and ``outside`` go by; ``find(picture, words)`` answers a box in pixels; ``tick(done,
    steps)`` is told how far it is and may raise."""
    from PIL import Image, ImageChops

    if any(step.get("where") or step.get("mask") for step in found) and mask is None:
        raise EditRefused(NO_MASK)
    if picture.mode not in ("RGB", "RGBA"):
        picture = picture.convert("RGB")
    if mask is not None and mask.size != picture.size:
        mask = mask.resize(picture.size, Image.LANCZOS)
    for place, step in enumerate(found):
        if tick is not None:
            tick(place, len(found))
        if step["do"] in SHAPES:
            picture, mask = _shaped(picture, mask, step, find)
            continue
        plain = picture.convert("RGB")
        made = _changed(plain, step, seed)
        if step.get("where"):
            made = Image.composite(made, plain, ImageChops.invert(mask) if step["where"] == "outside" else mask)
        if picture.mode == "RGBA":
            made.putalpha(picture.getchannel("A"))
        picture = made
    return picture


# ------------------------------------------------------------------ what the model reads --


def guide(refs=()) -> str:
    """What the model is told with a message that names it."""
    which = (f"The user named {' '.join(refs)}. " if refs else
             "Choose the picture the user means; when nothing says which, the newest one. ")
    return "\n".join([
        "[@edit]",
        "It changes a picture of this conversation exactly as its steps say, with no image model: use it for "
        "what these steps can do and a macro for anything drawn anew. " + which + "One call a picture, all its "
        "steps in that call, in the order to do them, with semicolons between:",
        '<macro name="edit" picture="@image.N">scale 50%; noise 10%</macro>',
        "The steps: scale 50% (half its width and height), scale to 1024 wide, scale to 0.5mp (how many megapixels it "
        "is to have, its shape kept), scale to at most 1mp; crop to the face "
        "(anything you can name), crop 16:9, crop 10% (off each side), crop left half; rotate 90 right; flip "
        "horizontal, flip vertical; pad 10% white (a border), pad 1:1 black; blur 30%; sharpen 40%; noise 10%; "
        "brightness +10%; contrast -10%; saturation +10%; warmth +10%; grayscale. Write amounts as numbers: a bit "
        "is about 10%, a lot about 40%.",
        "A later call can work from it as picture=\"@step.1\", its place among this reply's calls. "
        "blur, sharpen, noise and the colours can end with inside or outside, for a call that also has a mask: "
        'mask="@mask.N", or mask="@step.1" for one made earlier in this reply.'])


__all__ = ["EditRefused", "TARGET", "TOOLS", "WORD", "before_upscale", "edited", "fits", "guide", "read", "record",
           "said", "scaled_size", "steps", "written"]
