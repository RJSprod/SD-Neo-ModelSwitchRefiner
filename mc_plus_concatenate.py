"""``@concatenate`` in Conversation+: two or more pictures joined into one, side by side or stacked.

Asked for on 2026-12-31: "I also want a new @concatenate option where i can pass in two or more
images and tell it to stack horizontally or stack vertically ... concatenate horizontal would scale
image 2 up to the height of image one so that it can neatly be concatenated to the right!"; "auto
upscale rale than pure scale, so how about @concatenate.upscale"; "My plan is to concatenate the cut
out images to a sheet!"

* **Written** ``@concatenate.horizontal``, ``.vertical``, ``.upscale``, or with words after it:
  ``@concatenate.upscale vertical with a 10px gap to 4mp`` (:func:`read`). The pictures are those named
  or attached, in their order; after cutouts in the same message, all of those
  (:mod:`mc_plus_chain`); with none, the pictures the last reply made.
* **Called** as a macro is: ``<macro name="concatenate" picture="@image.1 @image.2">horizontal;
  upscale</macro>``.
* **Sized** by the first picture: the others are made its height (side by side) or its width
  (stacked), in shape. ``to 1024 tall``, ``to 1024 wide`` or ``to 4mp``, the whole sheet's, sizes them
  all instead (:func:`sizes`).
* **With upscale**, a picture that has to grow is made that size by SeedVR2
  (:func:`mc_plus_upscale.upscaled`), its see-through part kept; the others are scaled as ever.

Nothing here logs a picture's name or a word of yours.
"""

from __future__ import annotations

import copy
import re

import mc_plus_edit as edits

WORD = "concatenate"
TARGET = "concatenate"
ACROSS, DOWN = "horizontal", "vertical"
MOST = 24
"""The most pictures one call joins."""
SLIGHT = 1.05
"""A picture that grows by less than this is scaled plainly whatever is asked: nothing would be seen."""
MOST_GAP = 1000

UNREAD = ("\"{words}\" could not be read. Say horizontal or vertical, then what you want of: upscale, gap 10px, "
          "to 1024 tall, to 1024 wide or to 4mp.")
NO_TOOL = "There is no @concatenate.{name}. There are @concatenate.horizontal, @concatenate.vertical and @concatenate.upscale."
TOO_FEW = ("It needs two pictures or more: attach them, or name them, as in "
           "@concatenate.horizontal @image.1 @image.2.")

_RECORD = {
    "id": WORD, "name": WORD, "label": "", "kind": "edit", "family": WORD, "target": TARGET,
    "stitch": False, "guide": "", "prompt": {"mode": "fixed", "text": ""}, "size": None, "loras": [],
    "settings": {}, "sheet": [], "editable": [], "literals": None, "sizes_off": [],
    "resolutions": None, "saved": {}, "created": 0.0, "updated": 0.0}


def record() -> dict:
    return copy.deepcopy(_RECORD)


# --------------------------------------------------------------- its call as words --

NAMED = re.compile(r"(?<![\w@./-])@concatenate(?:\.([a-z]+))?(?:\.([a-z]+))?(?![\w-])", re.IGNORECASE)
# "the vertical one" is a picture, not a way to stand.
_A_PICTURE = re.compile(r"\b(?:the|an?|one|this|that)\s+(?:vertical|horizontal)\b", re.IGNORECASE)
_COLOUR = r"(white|black|gray|grey|transparent)"
_OPTIONS = (
    ("way", re.compile(r"(?:horizontal(?:ly)?|side\s+by\s+side|left\s+to\s+right|(?:in\s+)?(?:a\s+|one\s+)?row|"
                       r"next\s+to\s+(?:each\s+other|one\s+another))\b", re.IGNORECASE), ACROSS),
    ("way", re.compile(r"(?:vertical(?:ly)?|top\s+to\s+bottom|(?:in\s+)?(?:a\s+|one\s+)?column|"
                       r"on\s+top\s+of\s+(?:each\s+other|one\s+another))\b", re.IGNORECASE), DOWN),
    ("upscale", re.compile(r"(?:with\s+)?upscal(?:e|ed|ing)\b", re.IGNORECASE), True))
_GAPS = (re.compile(rf"(?:with\s+)?(?:an?\s+)?gaps?\s+(?:of\s+)?(\d{{1,4}})\s*(?:px|pixels?)?(?:\s*,?\s*{_COLOUR})?(?![\w%])",
                    re.IGNORECASE),
         re.compile(rf"(?:with\s+)?(?:an?\s+)?(\d{{1,4}})\s*(?:px|pixels?)?\s*(?:{_COLOUR}\s+)?"
                    r"(?:gaps?|spac(?:e|ing))\b(?:\s+between(?:\s+(?:them|each))?)?", re.IGNORECASE))
_ON = re.compile(rf"on\s+(?:an?\s+)?{_COLOUR}\b(?:\s+background)?", re.IGNORECASE)
JOINS = re.compile(r"(?:[\s,.;:+&-]|\b(?:and|then|stack(?:ed)?|join(?:ed)?|put|them|these|those|all|both|the|images?|"
                   r"pictures?|photos?|cut\s?-?outs?|together|into|a|one|sheet|please|as|with|of|by)\b)+", re.IGNORECASE)


def read(words, ways=(), way: str = ACROSS) -> tuple:
    """``(options, rest)``: ``{"way", "upscale", "gap", "colour", "size"}`` from the words after it and
    the names it was written with (``ways``: ``upscale``, ``vertical``), and what is left of the words. ``way`` is how they stand where neither says."""
    found = {"way": way, "upscale": False, "gap": 0, "colour": "", "size": None}
    for name in ways:
        hit = next((one for one in _OPTIONS if one[1].fullmatch(name)), None)
        if hit is None:
            return None, words
        found[hit[0]] = hit[2]
    rest = str(words or "")
    while rest:
        joined = JOINS.match(rest)
        hit = next((one for one in _OPTIONS if one[1].match(rest)), None)
        gap = next((match for match in (each.match(rest) for each in _GAPS) if match), None)
        ground = _ON.match(rest)
        if hit is not None:
            found[hit[0]], rest = hit[2], rest[hit[1].match(rest).end():]
        elif gap:
            found["gap"] = min(MOST_GAP, int(gap[1]))
            found["colour"] = (gap[2] or found["colour"]).lower().replace("grey", "gray")
            rest = rest[gap.end():]
        elif ground:
            found["colour"], rest = ground[1].lower().replace("grey", "gray"), rest[ground.end():]
        elif re.match(r"(?:to\b|at\b|under\b|\d)", rest, re.IGNORECASE):
            step, after = edits.read("scale", rest)
            if step is None or step.get("factor") or step.get("wide") and step.get("high"):
                break
            found["size"], rest = {key: value for key, value in step.items() if key != "do"}, after
        elif joined:
            rest = rest[joined.end():]
        else:
            break
    return found, rest


def asked(message) -> list:
    """``(way, upscale)`` for each ``@concatenate`` a message names, first to last: ``way`` is empty where
    neither its name nor the words after it say one."""
    text, said_there = str(message or ""), []
    for match in NAMED.finditer(text):
        found, _ = read(_A_PICTURE.split(text[match.end():].split("@", 1)[0], maxsplit=1)[0], [name for name in match.groups() if name], way="")
        said_there.append((found["way"], found["upscale"]) if found else ("", False))
    return said_there


def as_asked(prompts: list, message) -> list:
    """The words of a reply's calls, with the way and the upscale ``message`` names in the tool's own
    name or right after it: ``@concatenate.vertical`` stacks them, whatever the model wrote for it. One
    named for each call, or the same for all of them; a call that cannot be read is left as it is."""
    wanted = asked(message)
    if len(wanted) != len(prompts):
        wanted = wanted[:1] * len(prompts) if len(set(wanted)) == 1 else []
    kept = list(prompts)
    for place, (way, upscale) in enumerate(wanted):
        try:
            found = options(prompts[place])
        except edits.EditRefused:
            continue
        held = {**found, "way": way or found["way"], "upscale": upscale or found["upscale"]}
        if held != found or not str(prompts[place] or "").strip():
            kept[place] = said(held)
    return kept


def options(text) -> dict:
    """The options a call's words are. Raises :class:`mc_plus_edit.EditRefused`."""
    found, rest = read(str(text or "").replace("\n", " "))
    if rest.strip():
        raise edits.EditRefused(UNREAD.format(words=" ".join(rest.split())[:60]))
    return found


def said(found: dict) -> str:
    """Options as a call says them: what :func:`options` reads back."""
    parts = [found["way"], "upscale" if found["upscale"] else "",
             f"gap {found['gap']}px {found['colour']}".strip() if found["gap"] else
             f"on {found['colour']}" if found["colour"] else "",
             edits.said({"do": "scale", **found["size"]})[len("scale "):] if found["size"] else ""]
    return "; ".join(part for part in parts if part)


def upscales(text) -> bool:
    """Whether a call's words ask for SeedVR2, so it waits for a graphics card."""
    try:
        return bool(options(text)["upscale"])
    except edits.EditRefused:
        return False


# --------------------------------------------------------------- the pictures joined --


def sizes(given: list, found: dict) -> list:
    """The size of each picture of ``given`` (``(width, height)`` each) in the sheet."""
    across = found["way"] == ACROSS
    size, gaps = found["size"] or {}, found["gap"] * (len(given) - 1)
    side = given[0][1 if across else 0]
    # How long the row is for each pixel of the side the pictures share.
    length = sum(width / height if across else height / width for width, height in given)
    whole = None
    if size.get("megapixels"):
        # side * (side * length + gaps) is the sheet's pixels.
        pixels = size["megapixels"] * 1024 * 1024
        whole = ((gaps * gaps + 4 * length * pixels) ** 0.5 - gaps) / (2 * length)
    elif size.get("high" if across else "wide"):
        whole = size["high" if across else "wide"]
    elif size:
        # The side they do not share is the whole row's.
        whole = max(1, (size["wide" if across else "high"] - gaps) / length)
    if whole:
        side = min(side, int(whole)) if size.get("most") else round(whole)
    side = max(1, side)
    return [(max(1, round(width * side / height)), side) if across else (side, max(1, round(height * side / width)))
            for width, height in given]


def joined(pictures: list, found: dict, enlarge=None, tick=None):
    """``pictures`` as one, first to last. ``enlarge(picture, size, place)`` makes an RGB one larger where
    ``upscale`` is asked; ``tick(done, steps)`` is told how far it is and may raise."""
    from PIL import Image

    import mc_moss_ref_upscale

    wanted = sizes([picture.size for picture in pictures], found)
    across, gap = found["way"] == ACROSS, found["gap"]
    gaps = gap * (len(pictures) - 1)
    whole = edits.fits((sum(size[0] for size in wanted) + gaps, wanted[0][1]) if across else
                       (wanted[0][0], sum(size[1] for size in wanted) + gaps))
    clear = found["colour"] == "transparent" or not found["colour"] and any(
        picture.mode == "RGBA" and picture.getchannel("A").getextrema()[0] < 255 for picture in pictures)
    ground = (0, 0, 0, 0) if clear else edits.COLOURS[found["colour"] or "white"]
    made = Image.new("RGBA" if clear else "RGB", whole, ground)
    at = 0
    for place, (picture, size) in enumerate(zip(pictures, wanted)):
        if tick is not None:
            tick(place, len(pictures))
        see = picture.getchannel("A") if picture.mode == "RGBA" else None
        if picture.size == size:
            part = picture
        elif found["upscale"] and enlarge is not None and size[0] > picture.width * SLIGHT:
            part = enlarge(mc_moss_ref_upscale.on_white(picture), size, place).convert("RGB")
            if see is not None:
                part.putalpha(see.resize(size, Image.LANCZOS))
        else:
            part = picture.resize(size, Image.LANCZOS)
        where = (at, 0) if across else (0, at)
        if clear:
            made.paste(part.convert("RGBA"), where)
        else:
            made.paste(part.convert("RGB"), where, part.getchannel("A") if part.mode == "RGBA" else None)
        at += size[0 if across else 1] + gap
    return made


# ------------------------------------------------------------------ what the model reads --


def guide(refs=()) -> str:
    """What the model is told with a message that names it."""
    which = (f"The user named {' '.join(refs)}, in that order unless they say another. " if len(refs) > 1 else
             "Choose the pictures the user means, in the order they are to stand. ")
    return "\n".join([
        "[@concatenate]",
        "It joins two or more pictures of this conversation into one, exactly, with no image model. " + which
        + "One call for them all, every picture in it, first to last:",
        '<macro name="concatenate" picture="@image.1 @image.2">horizontal</macro>',
        "horizontal puts them side by side, each at the first one's height; vertical stacks them, each at the first "
        "one's width. After it, with semicolons between, what the user asks for: upscale (one that has to grow is made "
        "larger and sharp, not stretched); gap 10px white; to 1024 tall, to 1024 wide or to 4mp, the size the whole "
        "of it is to have.",
        'Pictures earlier calls of this same reply make go in by their place: picture="@step.1 @step.2".'])


__all__ = ["MOST", "TARGET", "WORD", "as_asked", "asked", "guide", "joined", "options", "read", "record", "said", "sizes", "upscales"]
