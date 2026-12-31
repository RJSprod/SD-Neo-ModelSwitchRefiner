"""A message of ``@edit``, ``@mask``, ``@concatenate`` and an ``@upscale`` to a size, and of macros
beside them, read as the calls it asks for, first to last.

"@edit.scale 50% @edit.noise 10% @upscale.image2" and "@edit.crop to the face, then @krea.edit make
her smile" say everything there is to know: what to do, in which order, to which picture. So the
server writes the calls itself, each on the picture the one before made, and no model is asked to
copy them out. A macro's prompt is still the model's: your words are its draft, written with its
guide when its turn comes (``mc_plus_jobs._refine``).

* **One picture goes through.** The one named anywhere in the message, else the ones attached, else
  the newest here. Several attached go through one by one, and a macro after them is given them all.
* **A run of @edit steps is one call**, one card and one picture.
* **@mask the jacket** beside a macro or an edit is what that keeps to; alone it is a mask for later.
* **@concatenate** takes every picture made before it in the message and not used since, in order, and
  those named beside it. Cutouts one after another are each of the picture they began with, not of
  one another, so "@mask.cutout.fit the lamp, @mask.cutout.fit the chair, then @concatenate" is a sheet.
* **A picture named between a tool and its words** is as one named after them: "@edit.scale @image.3
  to 0.5mp".
* **Anything not wholly read** -- a bit brighter, a question beside it -- is the model's to answer,
  with the tools' guides (:func:`read` is None).

Nothing here logs a word of yours.
"""

from __future__ import annotations

import re

import mc_plus_concatenate as sheets
import mc_plus_edit as edits
import mc_plus_mask as masks
import mc_plus_tools as tools

AT = re.compile(r"(?<![\w@./-])@(edit|mask|concatenate)(?:\.([a-z0-9]+))?(?:\.([a-z]+))?(?![\w-])", re.IGNORECASE)
MOST_CALLS = 24

# Words that join one step to the next and say nothing more.
_JOINS = re.compile(r"(?:[\s,.;:!+&>→-]|\b(?:then|and|now|next|also|after|that|please|can|could|you|just|first|finally|"
                    r"on|of|for|from|in|into|to|with|by|it|this|the|picture|image|photo|result|do|run|use|apply|"
                    r"add|make|give|me|a|an)\b)*", re.IGNORECASE)
# Why a step is asked for, which changes nothing about it: "50% to reduce the image but keep ...".
_WHY = re.compile(r"^\s*,?\s*(?:in\s+order\s+to\s+\w+|to\s+(?!(?:the|a|an|my|her|his|its|their|this|that)\b)[a-z]+|so\b|"
                  r"because\b|but\s+keep\b|keeping\b|and\s+keep\b)[^@]*$", re.IGNORECASE)
_THING_END = re.compile(r"[,;:\n]|\.(?=\s|$)|\s+(?:and\s+)?then\b", re.IGNORECASE)
# Words after a mask's that ask for more than an outline.
_AND_DO = re.compile(r"\b(?:make|change|turn|recolou?r|replace|remove|swap)\b|\band\s+(?:put|blur|give|add|set|let|crop|"
                     r"scale|have|sharpen|darken|brighten|lighten|keep)\b|\band\s+\w+\s+(?:it|them|her|him|that|this)\b",
                     re.IGNORECASE)
# A macro's words that go on in the mask's: "make @mask the jacket red leather".
_UNSAID = re.compile(r"(?:^\W*|\b(?:the|a|an|his|its|their|my|of|on|in|with|to|for|from|and|or|make|turn|change|give|"
                     r"put|paint|replace|remove|recolou?r|colou?r|only|just)\s*)$", re.IGNORECASE)
# The room round a crop that fits: "20px the girl", "the girl with a 20px margin".
_MARGIN = re.compile(r"^\s*(?:with\s+)?(\d{1,4})\s*(?:px|pixels?)\b(?:\s+(?:of\s+)?(?:margin|border|room|space|padding))?|"
                     r"\s*,?\s*\b(?:with|and)?\s*(?:an?\s+)?(\d{1,4})\s*(?:px|pixels?)(?:\s+(?:of\s+)?(?:margin|border|"
                     r"(?:white\s+)?(?:room|space)|padding))?(?:\s+(?:around|round)(?:\s+(?:it|them|her|him))?)?\s*$",
                     re.IGNORECASE)
# "@mask.cutout to fit the girl"; "@mask.cutout fit" alone is no thing to look for either.
_TO_FIT = re.compile(r"^\s*(?:to\s+fit\b|fit\s*(?:$|\d|(?:to|the|a|an|on|with)\b))", re.IGNORECASE)
_LEFT_OVER = re.compile(r"\s+(?:on|in|from|of|at)$", re.IGNORECASE)
_TRAILING = re.compile(r"(?:[\s,;:.→>-]|\b(?:and|then|next|now|please)\b)+$", re.IGNORECASE)


class ChainRefused(ValueError):
    """A message that names a tool, a mask or a picture there is none of: the page's sentence."""


def names_in(text) -> bool:
    """Whether a message names ``@edit``, ``@mask`` or ``@concatenate``, or ``@upscale`` with a size."""
    import mc_plus_upscale

    text = str(text or "")
    return AT.search(text) is not None or mc_plus_upscale.names_in(text) and bool(mc_plus_upscale.sized(text))


def named(text) -> list:
    """Which of :data:`mc_plus_tools.WORDED` a message names."""
    found = {match[1].lower() for match in AT.finditer(str(text or ""))}
    return [name for name in tools.WORDED if name in found]


def _joins(words) -> bool:
    return _JOINS.fullmatch(str(words or "")) is not None


def _pieces(text: str, resolve) -> list | None:
    """The message as its names and the words after each: ``[(kind, value, words)]``, the first of
    kind "" for the words before any. None for one that names something no chain runs."""
    import mc_plus
    import mc_plus_upscale

    pieces, at, held = [], 0, ("", None)
    for match in mc_plus.MENTION.finditer(text):
        name = match.group(1).lower()
        end = match.end() - (len(name) - len(name.rstrip(".")))
        name = name.rstrip(".")
        first = name.split(".", 1)[0]
        if first in tools.WORDED:
            found = AT.match(text, match.start())
            if found is None or found.end() != end:
                raise ChainRefused({"edit": edits, "mask": masks, "concatenate": sheets}[first].NO_TOOL
                                   .format(name=name.split(".", 1)[1][:40]))
            this = (first, (found[2] or "").lower(), (found[3] or "").lower())
        elif first == "upscale":
            found = mc_plus_upscale.AT.match(text, match.start())
            if found is None:
                return None
            this = ("upscale", int(found["number"]) if found["number"] else 0)
        elif re.fullmatch(r"image\.\d{1,4}", name):
            this = ("image", f"@image.{int(name[6:])}")
        elif name == "output.last":
            this = ("image", "@output.last")
        else:
            record = resolve(name)
            if record is None:
                return None
            this = ("macro", record)
        pieces.append((*held, text[at:match.start()]))
        held, at = (this[0], this[1:] if len(this) > 2 else this[1]), end
    pieces.append((*held, text[at:]))
    return _names_last(pieces)


def _names_last(pieces: list) -> list:
    """The words after a tool's pictures given to the tool, where it has none of its own."""
    for place, (kind, value, words) in enumerate(pieces):
        if kind not in ("edit", "mask", "upscale", "concatenate") or not _joins(words):
            continue
        after = place + 1
        while after < len(pieces) and pieces[after][0] == "image":
            after += 1
        said = "".join(piece[2] for piece in pieces[place + 1:after])
        if after > place + 1 and not _joins(said) and not (kind == "mask" and value[0].isdigit()):
            pieces[place] = (kind, value, words + said)
            pieces[place + 1:after] = [(*piece[:2], " ") for piece in pieces[place + 1:after]]
    return pieces


def _edit_steps(name: str, way: str, words: str) -> tuple:
    """``(steps, rest)`` of one ``@edit.NAME``, or of a bare ``@edit`` with its steps written out;
    ``(None, words)`` where they are not said exactly."""
    if not name:
        whole = _TRAILING.sub("", words)
        try:
            return edits.steps(re.sub(r"^\s*[:,]?\s*", "", whole)), ""
        except edits.EditRefused:
            return None, words
    if edits.ALSO.get(name, name) not in edits.TOOLS:
        raise ChainRefused(edits.NO_TOOL.format(name=name[:40]))
    step, rest = edits.read(name, f"{way} {words}" if way else words)
    if step is not None and step.get("find"):
        step["find"] = _LEFT_OVER.sub("", step["find"])
    return ([step], rest) if step is not None else (None, words)


def _units(pieces: list) -> list | None:
    """What the message asks for, each as one thing to run, with the pictures and the mask written
    beside it; None where some of it is not exact."""
    import mc_plus_upscale

    lead = pieces[0][2]
    if not _joins(lead):
        return None
    units, pictures = [], []

    def last():
        return units[-1] if units else None

    for kind, value, words in pieces[1:]:
        held = last()
        if kind == "image":
            (held["pictures"] if held is not None else pictures).append(value)
            if held is not None and held["kind"] == "macro":
                held["words"] += f" {value}{words}"
            elif not _joins(words) and not _WHY.match(words):
                return None
        elif kind == "edit":
            steps, rest = _edit_steps(value[0], value[1], words)
            if steps is None or not (_joins(rest) or _WHY.match(rest)):
                return None
            units.append({"kind": "edit", "steps": steps, "pictures": [], "mask": None})
        elif kind == "upscale":
            size = ""
            if not _joins(words) and not _WHY.match(words):
                step, rest = mc_plus_upscale.size_in(words)
                if step is None or not (_joins(rest) or _WHY.match(rest)):
                    return None
                size = mc_plus_upscale.size_said(step)
            units.append({"kind": "upscale", "size": size, "pictures": [f"@image.{value}"] if value else [], "mask": None})
        elif kind == "concatenate":
            ways = [way for way in value if way]
            options, rest = sheets.read(words, ways)
            if options is None:
                raise ChainRefused(sheets.NO_TOOL.format(name=".".join(ways)[:40]))
            if not (_joins(rest) or _WHY.match(rest)):
                return None
            units.append({"kind": "concatenate", "words": sheets.said(options), "pictures": [], "mask": None})
        elif kind == "macro":
            units.append({"kind": "macro", "record": value, "words": words, "pictures": [], "mask": None})
        elif value[0].isdigit():
            number = int(value[0])
            rest = words
            if held is not None and held["kind"] == "mask" and held["looks"] is None and held["base"] is None:
                held["base"] = number
            elif held is not None and _keeps_to(held):
                held["mask"] = number
                if held["kind"] == "macro":
                    held["words"], rest = held["words"] + words, ""
            else:
                units.append({"kind": "mask", "looks": None, "base": number, "done": [], "pictures": [], "mask": None,
                              "alone": True})
            if not _joins(rest):
                return None
        else:
            made = _mask_unit(value[0], value[1], words, held)
            if made is None or (held is not None and held["kind"] == "macro" and not value[0]
                                and held["words"].strip() and _UNSAID.search(held["words"])):
                return None
            unit, rest = made
            if unit is not None:
                units.append(unit)
            if not _joins(rest):
                return None
    if any(unit["kind"] == "mask" and unit["alone"] and unit["looks"] is None and unit["base"] is None
           for unit in units) and any(unit["kind"] == "macro" for unit in units):
        # "... that square green. Use @mask": what to look for is in the macro's words.
        return None
    return _joined(_masked(units), pictures)


def _mask_unit(name: str, way: str, words: str, held) -> tuple | None:
    """``(unit, rest)`` of one ``@mask`` or ``@mask.NAME``; the unit is None where it is done to
    the mask just before it."""
    if name and name not in masks.OPTIONS or way and (way != "fit" or name not in ("crop", "cutout")):
        raise ChainRefused(masks.NO_TOOL.format(name=".".join(part for part in (name, way) if part)[:40]))
    end = _THING_END.search(words)
    said, rest = (words[:end.start()], words[end.start():]) if end else (words, "")
    done = []
    if name in ("grow", "shrink", "soften"):
        amount = re.match(r"\s*(?:by\s+)?(\d{1,4}(?:\.\d)?\s*(?:%|px\b|pixels\b)?)?", said, re.IGNORECASE)
        done = [masks.option(f"{name} {amount[1] or ''}")]
        said = said[amount.end():]
    elif name == "invert":
        done = [masks.option("invert")]
    elif name in ("cutout", "crop"):
        fitted, room = name == "crop" or way == "fit" or bool(_TO_FIT.match(said)), ""

        def room_round(said, room) -> tuple:
            margin = _MARGIN.search(_TRAILING.sub("", said)) if fitted and not room else None
            return (said[:margin.start()] + " " + said[margin.end():], f" {margin[1] or margin[2]}px") if margin else (
                said, room)

        if fitted:
            # "@mask.cutout to fit the girl on black with 20px round it"
            said = re.sub(r"^\s*(?:to\s+)?fit\b(?=\s*\S)(?:\s+to\b)?", "", said, flags=re.IGNORECASE)
        said, room = room_round(said, room)
        ground = re.search(r"\s*\b(?:on|with|in)?\s*(?:a\s+)?\b(white|transparent|black|gray|grey)\b(?:\s+background)?\s*$",
                           _TRAILING.sub("", said), re.IGNORECASE)
        said, room = room_round(said[:ground.start()] if ground else said, room)
        done = [masks.option(f"{'cutout fit' if fitted else 'cutout'} {ground[1] if ground else 'white'}{room}")]
    said = _TRAILING.sub("", said)
    if _AND_DO.search(said):
        return None
    said = " ".join(re.sub(r"^\s*(?:of|on|to|for)\b", "", said).split()).strip(" ,:.!?")
    said = _LEFT_OVER.sub("", said)  # "the jacket on @image.2"
    if name and not said and held is not None and held["kind"] == "mask":
        held["done"] += done
        return None, rest
    if _joins(said) or said.lower() in ("that", "them", "all"):
        said = ""
    return {"kind": "mask", "looks": said[:200] or None, "base": None, "done": done, "pictures": [], "mask": None,
            "alone": not name, "rest": rest}, "" if held is not None and held["kind"] == "macro" and _keeps_to(held) else rest


def _is_edit_macro(record: dict) -> bool:
    import mc_plus
    import mc_plus_macros

    return record.get("kind") == mc_plus_macros.EDIT and record.get("target") in mc_plus.FORGE_TARGETS


def _keeps_to(unit: dict) -> bool:
    """Whether a mask written right after ``unit`` is what it keeps to."""
    if unit["mask"] is not None:
        return False
    if unit["kind"] == "macro":
        return True
    if unit["kind"] != "edit":
        return False
    step = unit["steps"][-1]
    return step["do"] not in edits.SHAPES or bool(step.get("mask"))


def _masked(units: list) -> list:
    """Every plain ``@mask`` given to what it stands beside: what comes before it, else after it."""
    kept, waiting = [], None
    for place, unit in enumerate(units):
        if unit["kind"] == "mask" and unit["alone"]:
            before = kept[-1] if kept else None
            after = units[place + 1] if place + 1 < len(units) else None
            # "@mask the moon and @edit.brightness 30% inside it" is the one after's.
            wanted = after is not None and after["kind"] == "edit" and after["mask"] is None and any(
                step.get("where") or step.get("mask") for step in after["steps"])
            if waiting is None and before is not None and _keeps_to(before) and not wanted:
                before["mask"] = unit
                if before["kind"] == "macro":
                    before["words"] += unit.pop("rest", "")
                before["pictures"] += unit["pictures"]
                continue
            waiting = unit
            kept.append(unit)
            continue
        if waiting is not None:
            takes = unit["kind"] == "macro" or unit["kind"] == "edit" and (
                unit["steps"][0]["do"] not in edits.SHAPES or unit["steps"][0].get("mask"))
            if takes and unit["mask"] is None:
                kept.remove(waiting)
                unit["mask"] = waiting
                unit["pictures"] = waiting["pictures"] + unit["pictures"]
            waiting = None
        kept.append(unit)
    for unit in kept:
        if unit["kind"] == "macro" and unit["mask"] is not None and not _is_edit_macro(unit["record"]):
            raise ChainRefused(masks.ONLY_EDITS.format(name=unit["record"]["name"]))
        if unit["kind"] == "edit":
            if unit["mask"] is not None:
                for step in unit["steps"][-1:]:
                    if step["do"] not in edits.SHAPES:
                        step.setdefault("where", "inside")
            elif any(step.get("where") or step.get("mask") for step in unit["steps"]):
                raise ChainRefused(edits.NO_MASK)
    return kept


def _joined(units: list, pictures: list) -> list:
    """Edits one after another made one, where they keep to one mask at most."""
    made = []
    for unit in units:
        before = made[-1] if made else None
        if (unit["kind"] == "edit" and before is not None and before["kind"] == "edit" and not unit["pictures"]
                and (unit["mask"] is None or before["mask"] is None or unit["mask"] == before["mask"])):
            before["steps"] += unit["steps"]
            before["mask"] = before["mask"] if before["mask"] is not None else unit["mask"]
            continue
        made.append(unit)
    if made and pictures:
        made[0]["pictures"] = pictures + made[0]["pictures"]
    return made


def _cuts(unit) -> bool:
    return unit["kind"] == "mask" and any(one["do"] == "cutout" for one in unit["done"])


def _written(units: list, attached: list, newest: str, mask_of, row=()) -> list:
    """The calls, as a reply writes them: each on the picture the one before made."""
    import mc_plus
    import mc_plus_macros

    calls = []

    def call(name, words="", **inputs) -> str:
        calls.append(mc_plus.written(name, words, inputs, not words))
        return f"@step.{len(calls)}"

    def pictures_of(unit) -> list:
        found = list(unit["pictures"])
        for one in (unit["mask"], unit.get("base")):
            one = one.get("base") if isinstance(one, dict) else one
            if isinstance(one, int):
                of = mask_of(one)
                if not of:
                    raise ChainRefused(masks.NOT_HERE.format(number=one))
                found = found or [of]
        return found

    def mask_for(unit, picture) -> dict:
        one = unit["mask"]
        if one is None:
            return {}
        return {"mask": f"@mask.{one}" if isinstance(one, int) else masked(one, picture)}

    def masked(unit, picture) -> str:
        words = "; ".join(([unit["looks"] or masks.MAIN] if unit["base"] is None else [])
                          + [masks.said(one) for one in unit["done"]])
        if unit["base"] is not None:
            if not words:
                return f"@mask.{unit['base']}"
            return call("mask", words, picture=picture, mask=f"@mask.{unit['base']}")
        return call("mask", words, picture=picture)

    said = list(dict.fromkeys(ref for place, unit in enumerate(units) for ref in pictures_of(unit)
                              if not place or unit["kind"] != "concatenate"))
    # Named beside a sheet that something is made for first: the sheet's, not what that is made of,
    # unless it is the only one there is.
    beside = [ref for unit in units[1:] if unit["kind"] == "concatenate" for ref in unit["pictures"] if ref not in said]
    if beside and not said and all(ref in beside for ref in attached):
        said = beside[:1] if len(beside) == 1 else []
    attached = [ref for ref in attached if ref not in beside]
    if len(said) == 1 and not attached and units[0]["kind"] != "macro" and any(
            said[0] in unit["pictures"] for unit in units) and all(
            unit["kind"] == "macro" for unit in units if said[0] in unit["pictures"]):
        # "@edit.noise 20% then @krea.edit a painting of @image.3 beside her": which one the edit
        # is for is not said.
        return []
    # One picture named anywhere is the one it all begins with, "@upscale.image2" at the end too.
    several = len(set(said) | set(attached)) > 1
    now = [ref for ref in attached if ref not in said] or attached if several else said or attached
    began, loose, before, cut_from = False, [], None, []
    for unit in units:
        own = pictures_of(unit) if several else []
        if unit["kind"] == "concatenate":
            given = list(dict.fromkeys((loose or now if began else [ref for ref in attached if ref not in unit["pictures"]])
                                       + unit["pictures"]))
            if len(given) < 2 and not began and not given and len(row) > 1:
                given = [str(ref) for ref in row]
            if len(given) < 2:
                # Which pictures it is for is not said.
                return []
            now = loose = [call("concatenate", unit["words"], picture=" ".join(given))]
            began, before = True, unit
            continue
        if unit["kind"] == "macro":
            record, inputs = unit["record"], {}
            given = list(dict.fromkeys((now if began or not own else []) + own))
            if not given and (unit["mask"] is not None or _is_edit_macro(record)):
                given = [newest] if newest else []
            if mc_plus_macros.needs_picture(record):
                given = given or ([newest] if newest else [])
                if given:
                    inputs["first"] = given[0]
            elif mc_plus_macros.takes_pictures(record) and given:
                inputs["picture"] = " ".join(given)
            if unit["mask"] is not None:
                if not given:
                    raise ChainRefused(edits.NO_PICTURE)
                inputs.update(mask_for(unit, given[0]))
            fixed = record["prompt"]["mode"] == mc_plus_macros.FIXED
            words = " ".join(_TRAILING.sub("", unit["words"]).split()).lstrip(" ,:;.-")
            now, began = [call(record["name"], "" if fixed else words, **inputs)], True
            loose, before = [ref for ref in loose if ref not in given] + now, unit
            continue
        # Cutouts one after another: each of what the first was given.
        earlier = now if before is not None and _cuts(before) and _cuts(unit) else []
        now = own or (cut_from if earlier else now) or ([newest] if newest else [])
        cut_from = now
        if not now:
            raise ChainRefused(edits.NO_PICTURE)
        made = []
        for picture in now:
            if unit["kind"] == "mask":
                step = masked(unit, picture)
                made.append(step if any(one["do"] == "cutout" for one in unit["done"]) else picture)
            elif unit["kind"] == "edit":
                inputs = {"picture": picture, **mask_for(unit, picture)}
                made.append(call("edit", edits.written(unit["steps"]), **inputs))
            else:
                made.append(call("upscale", unit["size"], picture=picture))
        loose = [ref for ref in loose if ref not in now or ref in made] + [
            ref for ref in made if ref.startswith("@step.") and ref not in loose]
        now, began, before = earlier + made, True, unit
    return calls


def read(text, attached=(), newest: str = "", mask_of=None, resolve=None, row=()) -> dict | None:
    """What a message asks for, as ``{calls, macros}``: the calls as a reply writes them, and the
    names of the macros among them. None for one that names none of the tools, or says more than its
    calls do. ``attached``: the pictures it carries or names in words; ``newest``: the newest of the
    conversation; ``mask_of(number)``: the picture a mask is of; ``row``: the pictures the last reply
    made, which an ``@concatenate`` with none named joins. Raises :class:`ChainRefused`."""
    import mc_plus

    text = str(text or "")
    if not names_in(text):
        return None
    pieces = _pieces(text, resolve or mc_plus.resolve)
    units = _units(pieces) if pieces is not None else None
    if not units:
        return None
    calls = _written(units, [str(ref) for ref in attached or ()], str(newest or ""), mask_of or (lambda number: ""),
                     list(row or ()))
    if not calls or len(calls) > MOST_CALLS:
        return None
    return {"calls": calls, "macros": [unit["record"]["name"] for unit in units if unit["kind"] == "macro"]}


def refusal(key, text, carries: bool = False) -> str:
    """Why a message that names them cannot go, or ``""``: a tool, a picture or a mask there is none
    of, or SAM2 not downloaded. ``carries``: it brings a picture of its own."""
    if not names_in(text):
        return ""
    import mc_moss_ref_upscale
    import mc_plus
    import mc_plus_jobs
    import mc_plus_upscale
    import mc_sam2

    text = str(text)
    if any(match[1].lower() == "mask" and not (match[2] or "").isdigit() for match in AT.finditer(text)) \
            and not mc_sam2.ready() and not _only_works_on(text):
        return masks.NOT_READY
    kept = mc_plus_jobs.masks(key)
    for match in AT.finditer(text):
        if match[1].lower() == "mask" and (match[2] or "").isdigit() and int(match[2]) not in kept:
            return masks.NOT_HERE.format(number=int(match[2]))
    for number in re.findall(r"(?<![\w@./-])@image\.(\d{1,4})(?![\w-])", text, re.IGNORECASE):
        if not mc_plus.picture_record(key, int(number)):
            return mc_plus_upscale.NOT_HERE.format(number=int(number))
    try:
        found = read(text, ["@image.1"] if carries else [], mc_plus_upscale.newest(key),
                     lambda number: (kept.get(number) or {}).get("of") or "")
    except ChainRefused as said:
        return str(said)
    if found and not mc_moss_ref_upscale.ready() and any(
            call["name"] == "concatenate" and sheets.upscales(call["prompt"])
            for call in mc_plus.calls("\n".join(found["calls"]))):
        return mc_plus_upscale.NOT_READY
    return ""


def _only_works_on(text: str) -> bool:
    """Whether every ``@mask`` of a message is a kept one or something done to one, which SAM2 has
    no part in."""
    return bool(re.search(r"@mask\.\d", text)) and all(
        (match[2] or "").isdigit() or (match[2] or "").lower() in masks.OPTIONS for match in AT.finditer(text)
        if match[1].lower() == "mask")


__all__ = ["ChainRefused", "named", "names_in", "read", "refusal"]
