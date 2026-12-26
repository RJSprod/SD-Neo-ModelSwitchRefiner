"""A macro's sizes: what its generator allows, and the recommended ones the model picks from.

Asked for on 2026-12-12, first as words turned into sizes by fixed math ("the user ask for
a new size or aspect ratio in word, that gets translated based on predecided fixed math"),
then, before that was built, as tables: "the resolution needs to be based on what the
generator deems acceptable ... for an image, the allowed settings are only those i could
have set myself in forge neo, and same with video, has to be one of wan2gp allowable
resolution ... the macro should have a 'allowable resolutions table' ... from that list of
allowable, our LLM should be left to decide from what is recommended... which is a subset
table".

**Allowed** (:func:`fit`): nothing else ever runs.

* A Forge macro: what Generate's Width and Height sliders take -- 64 to 4096 a side on
  Txt2Img and 64 to 2048 on Img2Img, in steps of Settings -> Resolution Step (64 unless it
  was changed), each side the slider's minimum and a whole number of steps -- read off the
  sliders themselves (``mc_plus_forge.size_limits``), else off the size row the macro's
  snapshot recorded them on, else Forge Neo's own (:data:`FORGE_LIMITS`).
* A WanGP macro: the sizes WanGP's Resolution list offers for its model, which Mini Paint
  NEO's bridge 1.24.0 hands over with the snapshot (the macro's ``resolutions``). A macro
  taken before has no list: no call changes its size (:class:`Unknown`).

**Recommended** (:func:`table`): the rows the model is told and picks from, by what the
user asks for -- "wider", "small", "portrait" -- each of them allowed.

* Forge: the common shapes -- 1:1, 4:3, 3:2, 16:9, 21:9, each also upright -- at 1, 1.5
  and 2 megapixels, on the macro's grid. MOSS-Image's own guidance ("We recommend outputs
  with 1M, 1.5M, or 2M total pixels"), and Krea 2's until it says otherwise.
* WanGP: the sizes of its list WanGP itself calls recommended for the model (those within
  its pixel budget), with WanGP's own names for their shapes.

A row can be unticked on the macro (``sizes_off``): the model is not told it. A size off the
allowed table moves to the nearest allowed one, and its card says so.
"""

from __future__ import annotations

import math
import re

MEGAPIXEL = 1024 * 1024
"""A megapixel as these tables count it: the square of 1024, the side every model here
calls its own."""

SHAPES = (("1:1", 1, 1), ("4:3", 4, 3), ("3:4", 3, 4), ("3:2", 3, 2), ("2:3", 2, 3),
          ("16:9", 16, 9), ("9:16", 9, 16), ("21:9", 21, 9), ("9:21", 9, 21))
"""The shapes a Forge macro's table offers, each with its upright twin."""

AREAS = (("1 MP", 1.0), ("1.5 MP", 1.5), ("2 MP", 2.0))
"""The areas it offers them at: MOSS-Image's recommended 1, 1.5 and 2 megapixels."""

FAMILY_AREAS = {"sdxl": (("1 MP", 1.0),)}
"""A family's own areas, where they are not :data:`AREAS`: SDXL was trained at about one
megapixel and draws doubled subjects much past it."""

COMMON = SHAPES + (("5:4", 5, 4), ("4:5", 4, 5), ("2:1", 2, 1), ("1:2", 1, 2),
                   ("7:4", 7, 4), ("4:7", 4, 7), ("8:3", 8, 3), ("3:8", 3, 8),
                   ("4:1", 4, 1), ("1:4", 1, 4))
"""Shapes a size of any table may be named by (:func:`shape_of`): WanGP's aspect ratios
are among them."""

FORGE_LIMITS = {"txt2img": {"min": 64, "max": 4096, "step": 64},
                "img2img": {"min": 64, "max": 2048, "step": 64}}
"""Forge Neo's own Width and Height sliders, at its default Resolution Step: what a Forge
macro is held to where neither the sliders nor its snapshot can say."""

VIDEO_GROUPS = ((448 * 256, "256p"), (448 * 448, "320p"), (512 * 512, "384p"),
                (832 * 624, "480p"), (960 * 544, "540p"), (1024 * 1024, "720p"),
                (1920 * 1088, "1080p"), (2560 * 1440, "1440p"), (3840 * 2176, "2160p"))
"""The groups WanGP's list is sorted into, by pixels: each the largest size it holds."""

MAX_SIZES_OFF = 200
SIZE = re.compile(r"^\s*(\d{2,5})\s*(?:px)?\s*[x×*,]\s*(\d{2,5})\s*(?:px)?\s*"
                  r"(?:\((?:[^()\n]|\([^()\n]{0,20}\)){1,40}\)|\d{1,2}\s*:\s*\d{1,2})?\s*$", re.IGNORECASE)
"""A size as a call may write it: two numbers, and the shape the model was shown it with
after them, which is passed over -- ``1920x1088 (16:9)`` and ``1920x1088 (1080p (16:9))``
are ``1920x1088`` (2026-12-21: "the macro are not able to properly grab what the LLM wants
for resolution": the sizes are listed to the model as ``1920x1088 (16:9)``, and a call that
copied one was refused and ran at the macro's own size)."""
WANGP = "wangp"


class Unknown(ValueError):
    """The macro's generator has said nothing of its sizes: a WanGP macro taken before
    Mini Paint NEO's bridge 1.24.0."""


UNKNOWN = ("WanGP has not said which sizes @{name} can make: reinstall the bridge from the "
           "WanGP tab, then Retake snapshot on the macro. It ran at its own size.")


def parse(value) -> tuple | None:
    """``(width, height)`` of a size written ``WxH`` (``1344x768``, ``1344×768``, ``1344x768
    (16:9)``), or None."""
    found = SIZE.match(str(value if value is not None else ""))
    if not found:
        return None
    return int(found.group(1)), int(found.group(2))


def text(width, height) -> str:
    """A size as a call writes it: ``1344x768``."""
    return f"{int(width)}x{int(height)}"


# ------------------------------------------------------------------ Forge's grid --


def _size_row(record: dict) -> dict:
    for row in record.get("sheet") or []:
        if isinstance(row, dict) and row.get("key") == "size":
            return row
    return {}


def limits(record: dict) -> dict:
    """``{min, max, step}`` of a Forge macro's sides: its tab's Width slider now, else
    what its snapshot recorded of it, else Forge Neo's own (:data:`FORGE_LIMITS`)."""
    target = str(record.get("target") or "")
    try:
        import mc_plus_forge

        found = mc_plus_forge.size_limits(target)
    except Exception:
        found = None
    if found:
        return found
    row = _size_row(record)
    held = [row.get(field) for field in ("min", "max", "step")]
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in held):
        low, high, step = (int(value) for value in held)
        if 1 <= low <= high and step >= 1:
            return {"min": low, "max": high, "step": step}
    return dict(FORGE_LIMITS.get(target) or FORGE_LIMITS["txt2img"])


def snap(value, held: dict) -> int:
    """``value`` as a slider of ``held`` takes it: its minimum and a whole number of steps,
    the nearest one, within its range."""
    low, high, step = int(held["min"]), int(held["max"]), max(1, int(held["step"]))
    top = low + ((high - low) // step) * step
    placed = low + math.floor((float(value) - low) / step + 0.5) * step
    return int(min(max(placed, low), top))


def on_grid(width: int, height: int, held: dict) -> bool:
    return snap(width, held) == int(width) and snap(height, held) == int(height)


def forge_table(held: dict, family: str = "") -> list:
    """A Forge macro's recommended sizes: every shape of :data:`SHAPES` at every area of
    :data:`AREAS` (``family``'s own in :data:`FAMILY_AREAS`), each side put on the grid
    ``held``; a size twice is one row."""
    rows, seen = [], set()
    for group, megapixels in FAMILY_AREAS.get(family, AREAS):
        area = megapixels * MEGAPIXEL
        for label, across, down in SHAPES:
            ratio = across / down
            width, height = snap(math.sqrt(area * ratio), held), snap(math.sqrt(area / ratio), held)
            value = text(width, height)
            if value in seen:
                continue
            seen.add(value)
            rows.append({"value": value, "width": width, "height": height, "label": label, "group": group})
    return rows


# --------------------------------------------------------------------- WanGP's --


def resolutions_of(record: dict) -> dict | None:
    """What WanGP said of a WanGP macro's sizes at its snapshot, or None."""
    found = record.get("resolutions")
    if not isinstance(found, dict) or not presets_of(found):
        return None
    return found


def presets_of(resolutions) -> list:
    """``[(width, height, label, recommended)]`` of WanGP's list, in its order."""
    rows = []
    listed = resolutions.get("presets") if isinstance(resolutions, dict) else None
    for preset in listed if isinstance(listed, list) else []:
        if not isinstance(preset, dict):
            continue
        size = parse(preset.get("value"))
        if size is None:
            continue
        rows.append((size[0], size[1], str(preset.get("label") or ""), preset.get("recommended") is True))
    return rows


def video_group(pixels: int) -> str:
    for limit, name in VIDEO_GROUPS:
        if pixels <= limit:
            return name
    return "larger"


def _group_index(pixels: int) -> int:
    for at, (limit, _) in enumerate(VIDEO_GROUPS):
        if pixels <= limit:
            return at
    return len(VIDEO_GROUPS)


def _group_limit(index: int) -> float:
    return VIDEO_GROUPS[index][0] if index < len(VIDEO_GROUPS) else math.inf


def _named_shape(label: str) -> str:
    found = re.search(r"\((\d{1,2}:\d{1,2})\)", label or "")
    return found.group(1) if found else ""


def wangp_table(resolutions) -> list:
    """A WanGP macro's recommended sizes: the ones of its list WanGP calls recommended,
    in WanGP's order, each named by WanGP's own shape for it."""
    rows = []
    for width, height, label, recommended in presets_of(resolutions):
        if not recommended:
            continue
        rows.append({"value": text(width, height), "width": width, "height": height,
                     "label": _named_shape(label) or shape_of(width, height, block_of(resolutions)),
                     "group": video_group(width * height)})
    return rows


def block_of(resolutions) -> int:
    value = (resolutions or {}).get("block") if isinstance(resolutions, dict) else None
    return int(value) if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 16


def closest(sizes: list, width: int, height: int) -> tuple:
    """The size of ``sizes`` -- ``(width, height)`` pairs -- WanGP would take for ``width`` x
    ``height``: in the nearest group of WanGP's list, the nearest shape, then the nearest
    area (as WanGP's own ``closest_resolution`` does)."""
    ratio, pixels = width / float(height), float(width * height)
    target = _group_index(width * height)
    groups = {}
    for size in sizes:
        groups.setdefault(_group_index(size[0] * size[1]), []).append(size)
    chosen = min(groups, key=lambda index: (abs(index - target),
                                            abs(_group_limit(index) - _group_limit(target))))
    return min(groups[chosen], key=lambda size: (abs(math.log((size[0] / size[1]) / ratio)),
                                                 abs(size[0] * size[1] - pixels) / pixels))


def in_shape_of(record: dict, width: int, height: int, across: int, down: int) -> tuple:
    """The size WanGP makes of a picture ``across`` x ``down`` it takes the video's size
    from, with ``width`` x ``height`` as the pixels to spend: the picture's own shape, on
    the model's block and within its longest sides (WanGP's ``calculate_new_dimensions``,
    where dimensions are a pixel budget, as they are unless its configuration says else)."""
    found = record.get("resolutions") if isinstance(record.get("resolutions"), dict) else {}
    block = block_of(found)
    across, down = max(int(across), 1), max(int(down), 1)
    scale = math.sqrt(int(width) * int(height) / float(across * down))
    for limit, side in ((found.get("max_width"), across), (found.get("max_height"), down)):
        if isinstance(limit, int) and not isinstance(limit, bool) and limit >= block:
            scale = min(scale, (limit // block * block) / float(side))
    return (max(block, round(across * scale / block) * block),
            max(block, round(down * scale / block) * block))


# ------------------------------------------------------------------- the tables --


def is_wangp(record: dict) -> bool:
    return record.get("target") == WANGP


def table(record: dict) -> list:
    """The macro's recommended sizes, ``[{value, width, height, label, group, on}]``:
    ``on`` false for one unticked on the macro. Empty for a WanGP macro whose sizes are
    not known."""
    if is_wangp(record):
        rows = wangp_table(resolutions_of(record))
    else:
        rows = forge_table(limits(record), str(record.get("family") or ""))
    off = set(clean_sizes_off(record.get("sizes_off")))
    for row in rows:
        row["on"] = row["value"] not in off
    return rows


def offered(record: dict) -> list:
    """The recommended sizes the model is told of: those still ticked."""
    return [row for row in table(record) if row["on"]]


def clean_sizes_off(raw) -> list:
    """The sizes of a macro's table unticked, each ``WxH``, once, in order."""
    kept, seen = [], set()
    for item in raw if isinstance(raw, (list, tuple)) else []:
        size = parse(item)
        if size is None:
            continue
        value = text(*size)
        if value not in seen:
            seen.add(value)
            kept.append(value)
        if len(kept) >= MAX_SIZES_OFF:
            break
    return kept


def allowed_words(record: dict) -> str:
    """What the macro's generator allows, as its form says it."""
    if is_wangp(record):
        found = resolutions_of(record)
        if found is None:
            return ("Not known yet: reinstall the bridge from the WanGP tab, then Retake snapshot. "
                    "Until then it runs at its own size.")
        count = len(presets_of(found))
        return f"The {count} size{'' if count == 1 else 's'} WanGP's Resolution list offers for this model."
    held = limits(record)
    return f"What Forge's sliders take: {held['min']} to {held['max']} a side, in steps of {held['step']}."


def model_line(record: dict, separator: str = "; ") -> str:
    """The sizes the macro offers, as the model is told them -- ``1 MP: 1024x1024 (1:1),
    1344x768 (16:9); 1.5 MP: ...``, a group an area -- or ``""`` when it offers none."""
    groups = {}
    for row in offered(record):
        groups.setdefault(row["group"], []).append(f"{row['value']} ({row['label']})")
    return separator.join(f"{group}: " + ", ".join(items) for group, items in groups.items())


def fit(record: dict, width: int, height: int) -> tuple:
    """``(width, height, note)``: the allowed size for ``width`` x ``height`` on ``record``
    -- itself when allowed -- and a sentence for its card when it is another. Raises
    :class:`Unknown` for a WanGP macro whose sizes WanGP has not said."""
    width, height = int(width), int(height)
    asked = text(width, height)
    if is_wangp(record):
        found = resolutions_of(record)
        if found is None:
            raise Unknown(UNKNOWN.format(name=record.get("name") or "macro"))
        sizes = [(size[0], size[1]) for size in presets_of(found)]
        if (width, height) in sizes:
            return width, height, ""
        near = closest(sizes, width, height)
        return near[0], near[1], (f"{asked} is not a size WanGP offers for this model: it ran at "
                                  f"{text(*near)}, the nearest.")
    held = limits(record)
    near = (snap(width, held), snap(height, held))
    if near == (width, height):
        return width, height, ""
    return near[0], near[1], (f"{asked} is not a size Forge's sliders take ({held['min']} to "
                              f"{held['max']}, in steps of {held['step']}): it ran at {text(*near)}.")


def shape_of(width: int, height: int, step: int = 16) -> str:
    """The shape of ``width`` x ``height`` as a table names it: a common shape its sides,
    each rounded to ``step``, can be (half a step either way), else its own ratio."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        return ""
    half = max(1, int(step)) / 2.0
    ratio = width / float(height)
    low = (width - half) / (height + half)
    high = (width + half) / max(height - half, 1.0)
    near = [(label, across / down) for label, across, down in COMMON if low <= across / down <= high]
    if near:
        return min(near, key=lambda item: abs(math.log(ratio / item[1])))[0]
    divisor = math.gcd(width, height)
    across, down = width // divisor, height // divisor
    if across <= 32 and down <= 32:
        return f"{across}:{down}"
    return f"{ratio:.2f}:1" if ratio >= 1 else f"1:{1 / ratio:.2f}"


def named(record: dict, width: int, height: int) -> str:
    """The shape a size of ``record`` is named by: its table's row's, else :func:`shape_of`
    on the macro's grid."""
    value = text(width, height)
    if is_wangp(record):
        found = resolutions_of(record)
        for preset_width, preset_height, label, _ in presets_of(found):
            if text(preset_width, preset_height) == value and _named_shape(label):
                return _named_shape(label)
        return shape_of(width, height, block_of(found))
    for row in forge_table(limits(record), str(record.get("family") or "")):
        if row["value"] == value:
            return row["label"]
    return shape_of(width, height, limits(record)["step"])
