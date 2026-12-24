"""@deepvision: the model looks harder at a picture before it answers.

Asked on 2026-12-15: "what if there is image of a guy wearing a red hat. The first pass
doesnt see it's design well, so i say "@deepvision tell me about that red hat", would
that work? ... I want the LLM to decide what tool to use, which could be multiple";
"build a new prompt that matches this image layout @deepvision"; and, of what the user
sees, "1. hidden 2. I dont need the grid labels, i will never speak to the model in grid
lables, i will only name the objects or areas of image im interested in".

A message that says ``@deepvision`` -- anywhere, or ``@deepvision.zoom`` and the rest to
choose the tool -- has the model look before it answers. Since 2026-12-23 ("going back and
forth between the LLM is slow ... bundle the other ones into a single context and then
allow the model to choose where it wants to zoom") it is asked once, not once a look:

1. **What can be worked out is**, here, before the model is asked anything: with Enhanced
   deep vision on, each person's pose, the depth and the colours, one short report.
2. **It is asked once** for every look it wants -- none, or up to those its device allows
   (:func:`budget`) -- an answer held to a JSON schema llama-server makes a grammar of
   (:func:`looks_format`): each its tool, the picture and a box in 0--1000.
3. **The looks are made here**, on the pictures as they were attached
   (``mc_llm_attachments``'s original), never the copies the model was shown, and go to it
   together, as one turn: a **zoom** crops the box and shows it at the most detail the
   model is given a picture at, a **scan** cuts the whole picture into tiles each shown at
   that detail, **compare** shows two pictures (or the same box of each) side by side,
   **colors** measures the colours a box holds, and **frame** takes one frame of a video.
4. **The reply is written after them**, on the same wire. ``.check`` looks for what went
   wrong in a made picture (hands, faces, words, edges), and ``.layout`` ends with a BBox
   layout (:mod:`mc_plus_layout`'s form) asked on its own, held to a schema and kept in the
   picture's note; the reply describes the picture in words.
5. **What each look showed is written down once the reply is shown**
   (:func:`saw_question`), for the picture's note, so no reply waits for it.

``.rotate``, and only ``.rotate``, has a person posed anew in 3D ("I don't want the LLM to
call it always, or call it by mistake"): the model says the whole pose once and the answer
is written from it (:meth:`mc_spatial_tools.Session.repose`).

What it looked at is never shown on the page: no crop is kept, and nothing of it
is saved but what the model said it saw, which grows each picture's note
(:func:`mc_llm_picture_notes.add_finding`). Nothing here logs a picture's name, a path
or a word the model wrote.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field

logger = logging.getLogger("model_chain")

NAME = "deepvision"
ZOOM, SCAN, COMPARE, COLORS, FRAME = "zoom", "scan", "compare", "colors", "frame"
CHECK, LAYOUT = "check", "layout"
TOOLS = (ZOOM, SCAN, COMPARE, COLORS, FRAME)
"""The looks the model may choose among."""
RECIPES = (CHECK, LAYOUT)
"""Ways of looking named for what they are for: they may take a scan too."""
ANSWER = "answer"

ROTATE = "rotate"
"""``.rotate``: a person of the picture posed anew in 3D, for the answer or the prompt it
writes (docs/30 §16). Only a message that says it does; it may be said beside another
tool, and is then done first."""
SPATIAL_RECIPES = ("pose", "depth", "spatial")
"""``.pose``, ``.depth`` and ``.spatial``: they bring the pictures' spatial notes up to
date and spend no picture look. Read as a plain ``@deepvision`` while Enhanced deep
vision is off."""

ASK = re.compile(r"(?<![\w@./-])@deepvision(?:\.(zoom|scan|compare|colors|colours|frame|"
                 r"check|layout|pose|depth|spatial|rotate))?(?![\w-])(?!\.\w)", re.IGNORECASE)

SCALE = 1000
MAX_CANDIDATES = 6
MAX_SCAN_TILES = 9
MIN_CROP = 24
"""The smallest side, in pixels of the picture, a zoom crops: below it a box is widened."""
MARGIN = 0.08
"""How much a zoom's box is widened on each side, as a share of the box."""
COLOURS_KEPT = 8
SAW_CHARS = 1_200
STATUS = {ZOOM: "Deep vision: zooming in…", SCAN: "Deep vision: looking over the picture…",
          COMPARE: "Deep vision: comparing…", COLORS: "Deep vision: measuring colours…",
          FRAME: "Deep vision: taking a frame…", ANSWER: "Deep vision: answering…"}
PLANNING = "Deep vision: choosing where to look…"
LOOKING = "Deep vision: looking closer…"
PLAN_TOKENS = 1024


# ------------------------------------------------------------- asking --

def asked(text) -> dict | None:
    """``{"tool": ""}`` for a message that says ``@deepvision``, its tool when it names
    one (``colours`` read as ``colors``), else ``None``. The first tool named, and
    ``"rotate": True`` too for one that says :data:`ROTATE` beside another."""
    found = [(match.group(1) or "").lower() for match in ASK.finditer(str(text or ""))]
    if not found:
        return None
    others = [tool for tool in found if tool and tool != ROTATE]
    if ROTATE in found and not others:
        return {"tool": ROTATE}
    tool = found[0] if found[0] != ROTATE else others[0]
    wanted = {"tool": COLORS if tool == "colours" else tool}
    if ROTATE in found:
        wanted["rotate"] = True
    return wanted


def without(text) -> str:
    """``text`` with every ``@deepvision`` taken out: what the model answers."""
    return re.sub(r"[ \t]{2,}", " ", ASK.sub("", str(text or ""))).strip()


def budget(place: str | None = None) -> int:
    """How many looks a message may take: four on an NVIDIA card, two on the Intel GPU,
    one on the processor -- each look is a picture the model reads."""
    if place is None:
        try:
            import mc_llm_setup_panel

            place = mc_llm_setup_panel.current_place()
        except Exception:
            place = ""
    place = str(place or "")
    if place.startswith("card:"):
        return 4
    if place.startswith("sycl:"):
        return 2
    return 1


# --------------------------------------------------------- the pictures --

@dataclass
class Candidate:
    record: str
    word: str
    note: str = ""
    video: bool = False

    def file(self):
        """The picture as it was attached or made, or ``None``."""
        if self.video:
            try:
                import mc_llm_video

                return mc_llm_video.clip_of(self.record)
            except Exception:
                return None
        if self.record.startswith("plus:"):
            try:
                import mc_plus_jobs

                return mc_plus_jobs.output_file(self.record)
            except Exception:
                return None
        try:
            import mc_llm_attachments

            return mc_llm_attachments.shown_file(self.record)
        except Exception:
            return None


def _word(key, record: str, video: bool) -> str:
    try:
        import mc_llm_media

        return f"@{'video' if video else 'image'}.{mc_llm_media.number_of(key, record, video)}"
    except Exception:
        return ""


def candidates(key, history, message) -> list:
    """The pictures a deep look may choose among, best first: the message's own, then
    every ``@image.N`` or ``@video.N`` it names, else the thread's newest. Each with the
    character's note of it."""
    import mc_llm_media
    import mc_llm_picture_notes as notes

    character = str(getattr(key, "character", "") or "")
    records: list = []

    def take(record, video=None):
        if record and record not in [item[0] for item in records]:
            records.append((record, mc_llm_media.record_is_video(record)
                            if video is None else video))

    for record in mc_llm_media.records_in(message):
        take(record)
    for reference in mc_llm_media.references(getattr(message, "text", "")):
        kind = reference.get("kind") if isinstance(reference, dict) else None
        number = reference.get("number") if isinstance(reference, dict) else None
        if kind and number:
            for record in mc_llm_media.records_of(key, kind, int(number))[-1:]:
                take(record, kind == mc_llm_media.VIDEO)
    if not records:
        for earlier in reversed(list(history or ())):
            for record in reversed(mc_llm_media.records_in(earlier)):
                take(record)
            if len(records) >= MAX_CANDIDATES:
                break
    found = []
    for record, video in records[:MAX_CANDIDATES]:
        note = "" if video else notes.prompt_note(
            notes.entry_of(mc_llm_media.copies(key, record), character))
        candidate = Candidate(record=record, word=_word(key, record, video), note=note,
                              video=video)
        if candidate.file() is not None:
            found.append(candidate)
    return found


# -------------------------------------------------------------- the tools --

def _open(candidate: Candidate):
    from PIL import Image, ImageOps

    picture = Image.open(candidate.file())
    picture = ImageOps.exif_transpose(picture)
    return picture.convert("RGB")


def _jpeg(picture) -> bytes:
    import mc_llm_vision

    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=92)
    return mc_llm_vision.for_model(buffer.getvalue(), mc_llm_vision.DETAIL_HIGH)


def box_of(value) -> list | None:
    """A box the model gave, ``[left, top, right, bottom]`` in 0--1000, put in order and
    inside the picture; ``None`` for none or one with no area."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        left, top, right, bottom = (min(max(float(item), 0.0), float(SCALE)) for item in value)
    except (TypeError, ValueError):
        return None
    left, right = sorted((left, right))
    top, bottom = sorted((top, bottom))
    if right - left < 1 or bottom - top < 1:
        return None
    return [round(left), round(top), round(right), round(bottom)]


def crop_box(box, width: int, height: int) -> tuple:
    """``box`` (0--1000) as a crop of a picture ``width`` by ``height``, widened by
    :data:`MARGIN` each side and to at least :data:`MIN_CROP` pixels, inside it."""
    left, top, right, bottom = (value / SCALE for value in box)
    across, down = (right - left) * MARGIN, (bottom - top) * MARGIN
    left, right = (left - across) * width, (right + across) * width
    top, bottom = (top - down) * height, (bottom + down) * height
    edges = [left, top, right, bottom]
    for first, second, most in ((0, 2, width), (1, 3, height)):
        least = min(MIN_CROP, most)
        if edges[second] - edges[first] < least:
            middle = (edges[first] + edges[second]) / 2
            edges[first], edges[second] = middle - least / 2, middle + least / 2
        if edges[first] < 0:
            edges[second] -= edges[first]
            edges[first] = 0
        if edges[second] > most:
            edges[first] -= edges[second] - most
            edges[second] = most
        edges[first] = max(edges[first], 0)
    return (int(math.floor(edges[0])), int(math.floor(edges[1])),
            int(math.ceil(edges[2])), int(math.ceil(edges[3])))


@dataclass
class Look:
    """What one tool showed the model: pictures and words."""
    tool: str
    pictures: list = field(default_factory=list)
    words: str = ""


def zoom(candidate: Candidate, box) -> Look:
    picture = _open(candidate)
    area = crop_box(box, *picture.size)
    return Look(ZOOM, [_jpeg(picture.crop(area))],
                f"{candidate.word}, the box {list(box)} enlarged.")


def scan_grid(width: int, height: int, most: int = MAX_SCAN_TILES) -> tuple:
    """How many tiles across and down a scan cuts a picture into: square-ish tiles, at
    most ``most`` of them, at least 2."""
    best = (2, 1) if width >= height else (1, 2)
    for across in range(1, 4):
        for down in range(1, 4):
            count = across * down
            if count < 2 or count > most:
                continue
            tile = (width / across) / (height / down)
            score = abs(math.log(tile)) - 0.05 * count
            current = (width / best[0]) / (height / best[1])
            if score < abs(math.log(current)) - 0.05 * best[0] * best[1]:
                best = (across, down)
    return best


def scan(candidate: Candidate, most: int = 4) -> Look:
    picture = _open(candidate)
    across, down = scan_grid(*picture.size, most=max(2, most))
    width, height = picture.size
    pictures, said = [], []
    for row in range(down):
        for column in range(across):
            box = [round(SCALE * column / across), round(SCALE * row / down),
                   round(SCALE * (column + 1) / across), round(SCALE * (row + 1) / down)]
            pictures.append(_jpeg(picture.crop(crop_box(box, width, height))))
            said.append(f"picture {len(pictures)} covers {box}")
    return Look(SCAN, pictures, f"{candidate.word} in {len(pictures)} parts, left to right "
                                f"and top to bottom: " + "; ".join(said) + ".")


def compare(first: Candidate, second: Candidate, box=None) -> Look:
    pictures = []
    for candidate in (first, second):
        picture = _open(candidate)
        if box:
            picture = picture.crop(crop_box(box, *picture.size))
        pictures.append(_jpeg(picture))
    where = f", the box {list(box)} of each" if box else ""
    return Look(COMPARE, pictures, f"{first.word} and then {second.word}{where}.")


COLOUR_NAMES = (("black", (0, 0, 0)), ("white", (255, 255, 255)), ("grey", (128, 128, 128)),
                ("red", (200, 30, 30)), ("dark red", (110, 15, 20)), ("orange", (240, 140, 30)),
                ("yellow", (240, 220, 40)), ("olive", (120, 120, 30)), ("green", (40, 160, 60)),
                ("dark green", (20, 80, 35)), ("teal", (20, 130, 130)), ("cyan", (60, 200, 220)),
                ("blue", (40, 80, 200)), ("navy", (20, 30, 90)), ("purple", (120, 50, 160)),
                ("pink", (240, 130, 180)), ("brown", (120, 75, 40)), ("beige", (220, 200, 160)),
                ("cream", (245, 235, 210)), ("silver", (190, 190, 195)), ("gold", (200, 160, 50)))


def colour_name(rgb) -> str:
    """The nearest of a few plain colour names to ``rgb``."""
    red, green, blue = rgb
    return min(COLOUR_NAMES, key=lambda pair: (pair[1][0] - red) ** 2 * 0.3
               + (pair[1][1] - green) ** 2 * 0.59 + (pair[1][2] - blue) ** 2 * 0.11)[0]


def colours(candidate: Candidate, box=None) -> Look:
    picture = _open(candidate)
    if box:
        picture = picture.crop(crop_box(box, *picture.size))
    small = picture.copy()
    small.thumbnail((200, 200))
    quantized = small.quantize(colors=COLOURS_KEPT, method=1)
    palette = quantized.getpalette() or []
    counts = sorted(quantized.getcolors() or [], reverse=True)
    total = sum(count for count, _ in counts) or 1
    said = []
    for count, index in counts[:COLOURS_KEPT]:
        rgb = tuple(palette[index * 3:index * 3 + 3])
        if len(rgb) != 3:
            continue
        share = 100 * count / total
        if share < 1:
            continue
        said.append(f"{colour_name(rgb)} #{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x} {share:.0f}%")
    where = f" in the box {list(box)}" if box else ""
    return Look(COLORS, [], f"The colours of {candidate.word}{where}, most first: "
                            + ", ".join(said) + ".")


def frame(candidate: Candidate, seconds) -> Look:
    """One frame of a video clip, at ``seconds`` in the video."""
    import mc_llm_video
    from PIL import Image

    path = candidate.file()
    meta = mc_llm_video.meta_of(candidate.record) or {}
    try:
        start = float(meta.get("start") or 0.0)
        at = float(seconds)
    except (TypeError, ValueError):
        start, at = 0.0, 0.0
    import av

    with mc_llm_video.open_to_read(path) as container:
        stream = container.streams.video[0]
        packets = [bytes(packet) for packet in container.demux(stream) if packet.size]
    if not packets:
        return Look(FRAME, [], f"{candidate.word} has no frame to show.")
    index = min(max(int(round((at - start) * 2)), 0), len(packets) - 1)
    picture = Image.open(io.BytesIO(packets[index])).convert("RGB")
    shown = start + index / 2
    return Look(FRAME, [_jpeg(picture)],
                f"{candidate.word} at {mc_llm_video._clock(shown)} in the video.")


# -------------------------------------------------------------- the looks --

def looks_schema(tools, pictures: int, most: int, least: int = 0) -> dict:
    """Every look at once: up to ``most`` of ``tools``, and at least ``least``."""
    whole = {"type": "integer", "minimum": 1, "maximum": max(pictures, 1)}
    fields = {"tool": {"type": "string", "enum": list(tools)}, "picture": whole,
              "box": {"type": "array", "items": {"type": "integer", "minimum": 0,
                                                 "maximum": SCALE},
                      "minItems": 4, "maxItems": 4}}
    if COMPARE in tools:
        fields["other"] = dict(whole)
    if FRAME in tools:
        fields["time"] = {"type": "number", "minimum": 0}
    return {"type": "object", "additionalProperties": False, "required": ["looks"],
            "properties": {"looks": {
                "type": "array", "minItems": least, "maxItems": most,
                "items": {"type": "object", "additionalProperties": False,
                          "required": ["tool", "picture", "box"], "properties": fields}}}}


def looks_format(tools, pictures: int, most: int, least: int = 0) -> dict:
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "deep_vision", "schema": looks_schema(tools, pictures, most, least)}}}


def _nothing_closer(look: dict) -> bool:
    """A zoom of the whole picture, or nearly: the model asked for one beside its real one
    (2026-12-23), a second or more of reading for what it was already shown."""
    box = look["box"] or [0, 0, SCALE, SCALE]
    return look["tool"] == ZOOM and (box[2] - box[0]) * (box[3] - box[1]) >= 0.8 * SCALE ** 2


TOOL_WORDS = {
    ZOOM: "zoom -- the box of the picture, enlarged",
    SCAN: "scan -- the whole picture cut into parts, each shown in full detail",
    COMPARE: "compare -- the same box of two pictures, side by side: give other, the second",
    COLORS: "colors -- the colours measured in the box",
    FRAME: "frame -- one frame of a video: give time, in seconds of the video"}


def looks_question(choices: list, tools, most: int, recipe: str = "",
                   least: int = 0) -> str:
    """What the model is asked before it looks: every look it wants, in one answer."""
    lines = ["[Deep vision] Before you answer, you may look closer at these pictures. You "
             "were shown each at a small size, and a look shows you a part of the picture as "
             "it really is."]
    for number, candidate in enumerate(choices, 1):
        kind = "a video" if candidate.video else "a picture"
        note = f" Your note: {candidate.note}" if candidate.note else ""
        lines.append(f"{number}. {candidate.word or kind} ({kind}).{note}")
    lines.append("Looks:")
    lines.extend(f"- {TOOL_WORDS[tool]}" for tool in tools)
    lines.append("A box is four whole numbers from 0 to 1000: [left, top, right, bottom], "
                 "across and down the picture. Fit it closely to the one thing you want to "
                 "see: a box of most of the picture shows little more than you saw.")
    if recipe == CHECK:
        lines.append("Look for what went wrong in it as a made picture: hands and fingers, "
                     "faces and eyes, words and letters, edges where things meet, anything "
                     "that does not belong.")
    elif recipe == LAYOUT:
        lines.append("Look for where each thing is, how big, and what is behind it: you "
                     "will write its layout.")
    count = "one look" if most == 1 else f"up to {most} looks"
    lines.append(f"Ask for {count}, all of them now: they are made together and shown to you "
                 "once, before you answer. "
                 + ("Choose what the message needs seen." if least else
                    "Ask for one only where the answer needs a detail you could not see; if "
                    "you have seen enough, ask for none."))
    lines.append('Answer with JSON alone: {"looks": [{"tool": "' + tools[0]
                 + '", "picture": 1, "box": [400, 100, 600, 300]}]}'
                 + ("" if least else ', or {"looks": []}'))
    return "\n".join(lines)


def read_looks(text, choices: list, tools, most: int) -> list:
    """The looks a model asked for, each ``{tool, picture, other, box, time}``: those of
    ``tools`` alone, none twice, at most ``most``. Read as a server that ignored the
    schema may answer; ``[]`` for one that cannot be read."""
    text = str(text or "")
    listed = None
    for opening in re.finditer(r"\{", text):
        try:
            found, _ = json.JSONDecoder().raw_decode(text, opening.start())
        except ValueError:
            continue
        if isinstance(found, dict) and isinstance(found.get("looks"), list):
            listed = found["looks"]
            break
    looks: list = []
    for entry in listed or ():
        if not isinstance(entry, dict):
            continue
        tool = str(entry.get("tool") or "").strip().lower()
        tool = COLORS if tool == "colours" else tool
        if tool not in tools:
            continue
        look = {"tool": tool, "box": box_of(entry.get("box"))}
        for name in ("picture", "other"):
            try:
                look[name] = min(max(int(entry.get(name) or 0), 0), max(len(choices), 1))
            except (TypeError, ValueError):
                look[name] = 0
        look["picture"] = look["picture"] or 1
        try:
            look["time"] = max(float(entry.get("time") or 0.0), 0.0)
        except (TypeError, ValueError):
            look["time"] = 0.0
        if look not in looks:
            looks.append(look)
    return looks[:most]


def run_tool(plan: dict, choices: list, scan_tiles: int = 4) -> Look:
    """The look ``plan`` asks for. Raises for one that cannot be made."""
    chosen = choices[plan["picture"] - 1]
    tool = plan["tool"]
    if tool == ZOOM:
        return zoom(chosen, plan["box"] or [0, 0, SCALE, SCALE])
    if tool == SCAN:
        return scan(chosen, scan_tiles)
    if tool == COMPARE:
        other = plan.get("other") or (2 if plan["picture"] == 1 else 1)
        if other > len(choices) or other == plan["picture"]:
            raise ValueError("compare needs a second picture")
        return compare(chosen, choices[other - 1], plan["box"])
    if tool == COLORS:
        return colours(chosen, plan["box"])
    if tool == FRAME:
        if not chosen.video:
            raise ValueError("frame needs a video")
        return frame(chosen, plan["time"])
    raise ValueError("no such tool")


def tools_for(forced: str, choices: list) -> tuple:
    """The looks the model may ask for: the one a message named, else every one its
    pictures allow. A scan is every part of a picture at once, as many pictures as all the
    looks a message has: only a message that names it, or a recipe, may take one."""
    if forced in TOOLS:
        return (forced,)
    return tuple(tool for tool in TOOLS
                 if (tool != SCAN or forced in RECIPES)
                 and (tool != FRAME or any(c.video for c in choices))
                 and (tool != COMPARE or len(choices) > 1))


def looks_turn(looks: list) -> dict:
    """The one turn every look is shown to the model in: each its words, then what it
    shows."""
    import base64

    parts = []
    for number, look in enumerate(looks, 1):
        which = f" {number} of {len(looks)}" if len(looks) > 1 else ""
        parts.append({"type": "text", "text": f"[Deep vision: {look.tool}{which}] {look.words}"})
        parts.extend({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(picture).decode("ascii")}}
            for picture in look.pictures)
    return {"role": "user", "content": parts}


SAW_TOKENS = 2048


def saw_question(count: int) -> str:
    """What the model is asked once its reply is shown: what each look showed it, for the
    picture's note (2026-12-23). Asked between looks until then, it was half of what a
    message with three looks had it write before its reply."""
    which = "the look" if count == 1 else f"each of the {count} looks"
    return (f"Write down what {which} you took closer at the picture showed you, in your own "
            "words, as a note for later: what is there, its shape, colours and details, and "
            "any words written in it. Only what that look showed; a few sentences each. "
            'Answer with JSON alone: {"saw": ["…"]}, one for each look, in the order they '
            "came.")


def saw_format(count: int) -> dict:
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "deep_vision_saw", "schema": {
            "type": "object", "additionalProperties": False, "required": ["saw"],
            "properties": {"saw": {"type": "array", "minItems": count, "maxItems": count,
                                   "items": {"type": "string"}}}}}}}


def read_saw(text, count: int) -> list:
    """What each look showed, ``count`` of them, ``""`` for one not written."""
    text = str(text or "")
    for opening in re.finditer(r"\{", text):
        try:
            found, _ = json.JSONDecoder().raw_decode(text, opening.start())
        except ValueError:
            continue
        if isinstance(found, dict) and isinstance(found.get("saw"), list):
            said = [str(item).strip()[:SAW_CHARS] if isinstance(item, str) else ""
                    for item in found["saw"]]
            return (said + [""] * count)[:count]
    return [""] * count


LAYOUT_TOKENS = 4096
"""What a layout may take: every box's description, as the refine pass is given."""
LAYOUT_STATUS = "Deep vision: writing the layout…"


def layout_schema() -> dict:
    """A layout, held to :mod:`mc_plus_layout`'s shape: a person's items carry their
    number and, for each part, which part it is."""
    import mc_plus_layout

    item = {"type": "object", "required": ["label", "caption", "box"],
            "properties": {"label": {"type": "string", "enum": ["object", "character", "text"]},
                           "person": {"type": "integer", "minimum": 1},
                           "part": {"type": "string", "enum": list(mc_plus_layout.PARTS)},
                           "caption": {"type": "string"}, "text": {"type": "string"},
                           "box": {"type": "array", "items": {"type": "integer", "minimum": 0,
                                                              "maximum": SCALE},
                                   "minItems": 4, "maxItems": 4}}}
    return {"type": "object", "required": ["caption", "items"],
            "properties": {"caption": {"type": "string"}, "background": {"type": "string"},
                           "items": {"type": "array", "items": item}}}


def layout_format() -> dict:
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "deep_vision_layout", "schema": layout_schema()}},
        "max_tokens": LAYOUT_TOKENS}


def _box_words(box) -> str:
    return "[" + ",".join(str(int(round(value))) for value in list(box)[:4]) + "]"


def _person_words(number: int, found) -> str:
    """One person Enhanced deep vision found, as the layout question lists them: their
    box and the boxes of the parts that could be seen."""
    if isinstance(found, dict):
        box, parts = found.get("box") or [], found.get("parts") or {}
    else:
        box, parts = found, {}
    said = f"person {number} {_box_words(box)}"
    if parts:
        said += " (" + "; ".join(f"{part} {_box_words(parts[part])}" for part in parts) + ")"
    return said


def layout_question(macro: str = "", people=(), rule: str = "") -> str:
    """What the model is asked for ``.layout``, after its looks: the layout alone, held
    to a schema. It is kept in the picture's note, never shown in the reply (2026-12-15:
    "i want those details to go into the image notes that are hidden, not in the
    reply"). ``people``: the people Enhanced deep vision found, left to right -- each a
    box, or ``{"box", "parts"}`` with the boxes of the parts the pose could see -- which
    go in as its character items (docs/30 §9). ``rule``: what ``macro``'s layouts do
    otherwise (:func:`mc_plus_layout.rule_for`)."""
    import mc_plus_layout

    what = ("the picture the message asks for: keep from each picture what it asks for -- "
            "the arrangement of one, the subject of another -- and describe in each box what "
            "the message wants there" if macro else
            "the picture you looked at: where each thing is, how big, and what is behind it")
    said = (f"[Deep vision] Now write a layout of {what}. Write it as one line of JSON: "
            f"{mc_plus_layout.SHAPE}\n{mc_plus_layout.BOXES}\n")
    if people:
        listed = "; ".join(_person_words(number, found)
                           for number, found in enumerate(people, 1))
        parted = any(isinstance(found, dict) and found.get("parts") for found in people)
        said += ("The people in the picture were found, left to right"
                 + (", with the boxes of the parts that could be seen" if parted else "")
                 + f": {listed}. Put each in as a character item with that number and exactly "
                 "that box"
                 + (", and each part listed with exactly its box," if parted else "")
                 + " and write only the captions; give any other part of theirs that is in "
                 "the picture a box of your own; the boxes of objects and words are yours.\n")
    if rule:
        said += rule + "\n"
    return said + "Answer with the JSON alone."


CHOOSING_STATUS = "Deep vision: choosing a macro…"
CHOICE_TOKENS = 256


def choice_format(names) -> dict:
    """The macro a ``.layout`` is made into, or ``""``: held to the names offered."""
    schema = {"type": "object", "required": ["make"],
              "properties": {"make": {"type": "string", "enum": [""] + list(names)}}}
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "deep_vision_make", "schema": schema}}, "max_tokens": CHOICE_TOKENS}


def choice_question(macros) -> str:
    """Whether the message asks for a picture to be made from the layout, and with which
    of ``macros`` (``(name, label)``): those of yours that take a layout, in a thread
    whose BBox is on (2026-12-15: "When I use layout, I'm often intending to make an
    image right away, so I would like the context to be passed to the model to look for
    the request to create an image")."""
    listed = "; ".join(f"@{name}" + (f" ({label})" if label else "") for name, label in macros)
    return ("[Deep vision] Does the message above ask for a picture to be made? If it does, "
            f"choose the macro that makes it from this layout: {listed}. If it only asks "
            "about the picture, choose none. Answer with JSON alone: "
            '{"make": "macro name, or empty for none"}')


def read_choice(text, names) -> str:
    """The macro chosen, one of ``names``, or ``""``."""
    try:
        found = json.loads(str(text or "").strip() or "{}")
    except ValueError:
        match = re.search(r"\{.*\}", str(text or ""), re.DOTALL)
        try:
            found = json.loads(match.group(0)) if match else {}
        except ValueError:
            found = {}
    chosen = str((found or {}).get("make") or "").strip().lstrip("@").lower() \
        if isinstance(found, dict) else ""
    by_lower = {str(name).lower(): str(name) for name in names}
    return by_lower.get(chosen, "")


def read_layout(text) -> dict | None:
    """The layout a model answered, ``{caption, background, items}``, or ``None``."""
    import mc_plus_layout

    layout = mc_plus_layout.read(text)
    if layout is None or not layout.get("items"):
        return None
    kept = {"caption": layout["caption"], "items": layout["items"]}
    if layout.get("background"):
        kept["background"] = layout["background"]
    return kept


LAYOUT_LEAD = "Layout: "
"""What a layout's finding starts with, before its JSON."""


def layout_words(layout: dict, most: int | None = None) -> str:
    """A layout as a note keeps it: one line of JSON, which a later prompt can read and
    a macro can be given. ``most``: the characters it may take, its descriptions
    shortened to fit rather than the JSON cut (``mc_plus_layout.fitted_words``)."""
    if most is None:
        return json.dumps(layout, ensure_ascii=False)
    import mc_plus_layout

    return mc_plus_layout.fitted_words(layout, most)


def layout_finding(layout: dict) -> str:
    """A layout as its finding keeps it: :data:`LAYOUT_LEAD` and the layout, whole and
    within a finding's limit (2026-12-19)."""
    import mc_llm_picture_notes as notes

    return LAYOUT_LEAD + layout_words(layout, notes.finding_limit(LAYOUT) - len(LAYOUT_LEAD))


AS_A_REPLY = ("Write it as you write any reply: the JSON was for the questions alone, so put "
              "nothing around it. A call of a macro goes in as <macro name=\"NAME\">its "
              "prompt</macro>, with plain quotes.")
"""What ends a reply's instruction after questions answered in JSON (2026-12-24: the model
went on in JSON, and no call in it could be read)."""


def answer_words(recipe: str, macro: str = "", layout: bool = False,
                 posed: bool = False) -> str:
    """What the model is asked to do once it has looked. ``posed``: a new pose was made
    (:data:`ROTATE`), which what it writes must keep to."""
    # A recipe that keeps its JSON in the notes asks for words itself.
    words = recipe in SPATIAL_RECIPES or recipe == LAYOUT
    plain = "" if words else " " + AS_A_REPLY
    if not posed:
        return _answer_words(recipe, macro, layout) + plain
    kept = ("[Deep vision] The new pose above is the one to use. Wherever you describe this "
            "person or write a prompt of them, give all of it in the same terms: which way the "
            "body and the head face, and where each arm and leg is, left and right as they are "
            "given there. Change none of it, and add nothing that goes against it. ")
    if recipe or macro or layout:
        return kept + _answer_words(recipe, macro, layout) + plain
    return kept + ("Now do what the message above asks, in full: where it asks for a prompt, "
                   "your reply is that prompt, with this pose in it.") + plain


def _answer_words(recipe: str, macro: str = "", layout: bool = False) -> str:
    """What the model is asked to do once it has looked. ``layout``: a ``.layout``'s
    layout was written and kept in the picture's note; the reply is words alone.
    ``macro``: the macro that layout is the prompt of -- it is run with it, the reply
    does not call it (2026-12-15: "With @deepvision, i want the LLM character to describe
    in natural language, but the result of the tool should go into the image notes")."""
    if recipe in SPATIAL_RECIPES:
        return ("[Deep vision] Now answer the message above in your own words, using the "
                "pose and depth worked out above. They are kept in the pictures' notes: do "
                "not write them out again, and write no JSON.")
    if recipe == LAYOUT:
        said = ("Now answer the message in your own words, plainly: what you saw and how the "
                "picture is laid out -- where things are and what is behind them. ")
        if layout:
            said += ("The layout you wrote is kept in the picture's note: do not write it "
                     "again, and write no JSON. ")
        else:
            said += "Write no JSON. "
        if macro and layout:
            said += (f"@{macro} is run with that layout as its prompt: say so in a few words, "
                     "and do not write a call of it.")
        return "[Deep vision] " + said.strip()
    if recipe == CHECK:
        return ("[Deep vision] Now answer the message above: say what went wrong in the "
                "picture and where, plainly, most serious first, or that nothing did.")
    return "[Deep vision] Now answer the message above, using what you saw."


@dataclass
class Record:
    """What a message's deep look found, kept with its reply once saved."""
    findings: list = field(default_factory=list)
    """``(record, word, tool, text)`` each, and ``(record, word, tool, text, mark)`` for
    a spatial one (:func:`mc_llm_picture_notes.add_finding`'s ``spatial``)."""
    looks: int = 0
    shown: list = field(default_factory=list)
    """``(record, word, tool)`` of each look that showed a picture, in order: what the
    model is asked to write down once the reply is shown (:func:`saw_question`)."""
    posed: bool = False
    """Whether ``.rotate`` made a new pose (docs/30 §16)."""
    spatial: bool = False
    """Whether Enhanced deep vision's pose and depth went on the wire."""
    recipe: str = ""
    """The recipe asked for (:data:`CHECK`, :data:`LAYOUT`), or ``""``."""
    layout: dict | None = None
    """``.layout``'s layout (:func:`read_layout`), kept in the first picture's note."""
    macro: str = ""
    """The macro ``.layout``'s layout is made into that the model chose from your
    message (:func:`choice_question`), where your message named none; ``""`` else."""


def keep(record: Record | None, character: str, digest: str, thread=None) -> int:
    """Grow each picture's note with what was found in it: how many findings kept.
    ``thread``: the digests of the thread's replies, where a spatial finding shortens
    the older ones of its kind (:func:`mc_llm_picture_notes.add_finding`)."""
    import mc_llm_picture_notes as notes

    if record is None:
        return 0
    kept = 0
    for found in record.findings:
        picture, word, tool, text = found[:4]
        mark = found[4] if len(found) > 4 else None
        if picture.startswith("plus:") or not text:
            continue
        if mark is None:
            added = notes.add_finding(picture, character, text, word=word, tool=tool,
                                      reply=digest)
        else:
            added = notes.add_finding(picture, character, text, word=word, tool=tool,
                                      reply=digest, spatial=mark, thread=thread)
        if added is not None:
            kept += 1
    if kept:
        logger.info("Model Chain: deep vision — %d finding(s) kept in the pictures' notes",
                    kept)
    return kept


def _with_question(content, question: str):
    """The message's content with ``question`` after it, text or parts."""
    if isinstance(content, list):
        return list(content) + [{"type": "text", "text": question}]
    return f"{content or ''}\n\n{question}"


def rounds(wire: list, choices: list, forced: str, ask, status=None, left: int = 1,
           stopped=lambda: False, macro: str = "", macros=(), spatial=None, rules=None,
           rotate: bool = False) -> tuple:
    """Look, once: ``ask(messages, fields) -> (answer, failure)`` asks the model,
    ``status(words)`` says what it is doing, ``left`` is how many looks it may ask for.
    Answers ``(messages, record)``: the wire the reply is written on, the looks in it, and
    what was found. Never raises.

    ``macro``: the macro your message named that a ``.layout`` is made into. ``macros``
    (``(name, label)``): where it named none, those the model may choose one of, when
    your message asks for a picture to be made (:func:`choice_question`). ``rules``: what
    the layouts of some of them do otherwise, by name (:func:`mc_plus_layout.rule_for`).

    ``spatial``: Enhanced deep vision's :class:`mc_spatial_tools.Session` while its
    switch is on, else ``None``. With one, the pictures' pose, depth and colours go on the
    wire first, and ``.pose``, ``.depth`` and ``.spatial`` are answered from them with
    nothing asked. ``rotate``: a new pose is asked for and made before any look; ``forced``
    :data:`ROTATE` is that and no look."""
    started = time.monotonic()
    spatial_recipe = forced if spatial is not None and forced in SPATIAL_RECIPES else ""
    if forced == ROTATE:
        rotate = True
    looking = not spatial_recipe and not (forced == ROTATE and spatial is not None)
    if forced in SPATIAL_RECIPES or forced == ROTATE:
        forced = ""
    rotate = rotate and spatial is not None
    recipe = forced if forced in RECIPES else ""
    record = Record(recipe=recipe)
    untouched = [dict(message) for message in wire]
    last = len(untouched) - 1
    while last >= 0 and untouched[last].get("role") != "user":
        last -= 1
    if last < 0 or not choices:
        return untouched, record
    talk = _Talk(untouched[:last + 1], ask, status)
    if spatial is not None and not stopped():
        said = _prepare(spatial, spatial_recipe, status, stopped)
        if said:
            if not spatial_recipe:
                said += _colours_of(choices)
            talk.say(said)
            record.spatial = True
        talk.took("report")
    if rotate and not stopped():
        _pose(spatial, talk, record)
        talk.took("new pose")
    if looking and not stopped():
        tools = tools_for(forced, choices)
        # A tool you named is used; a layout may be written of what was seen at once.
        least = 1 if forced and forced != LAYOUT else 0
        if tools == (SCAN,) and len(choices) == 1:
            wanted = [{"tool": SCAN, "picture": 1, "other": 0, "box": None, "time": 0.0}]
        else:
            talk.status(PLANNING)
            answer = talk.ask(looks_question(choices, tools, left, recipe, least),
                              looks_format(tools, len(choices), left, least))
            wanted = [look for look in read_looks(answer, choices, tools, left)
                      if least or not _nothing_closer(look)]
        talk.took("choosing")
        looks = [] if stopped() else _looked(wanted, choices, record, talk.status)
        if looks:
            talk.turn(looks_turn(looks))
            talk.took(f"{len(looks)} look(s)")
    if recipe == LAYOUT and not macro and macros and not stopped():
        # No macro named: whether the message asks for a picture to be made, and with
        # which macro of yours, asked before the layout, which is then written for it.
        talk.status(CHOOSING_STATUS)
        names = [name for name, _label in macros]
        answer = talk.ask(choice_question(macros), choice_format(names),
                          {"max_tokens": CHOICE_TOKENS})
        macro = "" if answer is None else read_choice(answer, names)
        record.macro = macro
    if recipe == LAYOUT and not stopped():
        # The layout, asked on its own and held to a schema: kept in the note of the
        # picture it is of, and handed to the reply as written, so the reply only says it.
        people = _people_boxes(spatial, choices[0]) if spatial is not None else []
        talk.status(LAYOUT_STATUS)
        before = list(talk.messages)
        answer = talk.ask(layout_question(macro, people, (rules or {}).get(macro, "")),
                          layout_format(), {"max_tokens": LAYOUT_TOKENS})
        record.layout = None if answer is None else read_layout(answer)
        if record.layout is None:
            talk.messages = before
        else:
            if people:
                import mc_spatial_tools

                record.layout = mc_spatial_tools.fit_layout(record.layout, people)
            first = choices[0]
            record.findings.append((first.record, first.word, LAYOUT,
                                    layout_finding(record.layout)))
            talk.messages[-1] = {"role": "assistant", "content": layout_words(record.layout)}
        talk.took("layout")
    # With nothing found the reply is written on the wire as it was, its slot kept.
    messages = untouched
    if record.looks or record.spatial or recipe == LAYOUT or rotate:
        if recipe or talk.asked or record.looks or spatial_recipe:
            talk.say(answer_words(spatial_recipe or recipe, macro,
                                  layout=record.layout is not None, posed=record.posed))
        messages = talk.messages
    if spatial is not None:
        record.findings = list(spatial.findings) + record.findings
    logger.info("Model Chain: deep vision — %d look(s)%s, %d finding(s); before the reply "
                "%.1f s: %s", record.looks, ", a new pose" if record.posed else "",
                len(record.findings), time.monotonic() - started,
                ", ".join(f"{step} {seconds:.1f} s" for step, seconds in talk.steps)
                or "nothing")
    return messages, record


class _Talk:
    """The wire as it grows: what is said to the model goes after what it last answered,
    never over it. llama-server resumes a prompt only from a checkpoint it kept -- before
    a picture and over the last few hundred tokens -- so a question ended differently had
    everything from before the picture read again: 7,834 tokens on the user's machine, 9 s
    (2026-12-18)."""

    def __init__(self, messages: list, ask, status=None):
        self.messages = messages
        self.asked = 0
        """How many questions the model answered."""
        self.steps: list = []
        self._ask = ask
        self._status = status
        self._since = time.monotonic()

    def status(self, words: str) -> None:
        if self._status:
            self._status(words)

    def took(self, step: str) -> None:
        now = time.monotonic()
        self.steps.append((step, now - self._since))
        self._since = now

    def turn(self, message: dict) -> None:
        if self.messages[-1].get("role") == "user":
            self.messages[-1] = dict(self.messages[-1], content=_parts(
                self.messages[-1].get("content")) + _parts(message.get("content")))
        else:
            self.messages.append(message)

    def say(self, words: str) -> None:
        if self.messages[-1].get("role") == "user":
            self.messages[-1] = dict(self.messages[-1], content=_with_question(
                self.messages[-1].get("content"), words))
        else:
            self.messages.append({"role": "user", "content": words})

    def ask(self, question: str, fields: dict, plain: dict | None = None):
        """The model's answer to ``question``, now part of the wire, or ``None`` with the
        wire as it was. ``plain``: the fields it is asked again with, when the server
        refuses these."""
        before = list(self.messages)
        self.say(question)
        answer, failure = self._ask(list(self.messages), fields)
        if failure == "failed":
            answer, failure = self._ask(list(self.messages), dict(plain or {}))
        if failure:
            self.messages = before
            return None
        self.asked += 1
        self.messages.append({"role": "assistant", "content": str(answer or "")})
        return str(answer or "")


def _parts(content) -> list:
    if isinstance(content, list):
        return list(content)
    return [{"type": "text", "text": str(content or "")}]


def _looked(wanted: list, choices: list, record: Record, status) -> list:
    """The looks asked for, made. One that cannot be made says so among them, unless none
    could. Never raises."""
    looks, made = [], 0
    if wanted:
        kinds = {look["tool"] for look in wanted}
        status(STATUS[kinds.pop()] if len(kinds) == 1 else LOOKING)
    for asked_for in wanted:
        chosen = choices[asked_for["picture"] - 1]
        try:
            look = run_tool(asked_for, choices)
        except Exception as error:
            logger.info("Model Chain: deep vision — a look could not be made (%s)",
                        type(error).__name__)
            looks.append(Look(asked_for["tool"], [], "This one could not be made."))
            continue
        made += 1
        looks.append(look)
        if look.pictures:
            record.shown.append((chosen.record, chosen.word, look.tool))
        else:
            # Measured, so there is nothing for the model to put in words.
            record.findings.append((chosen.record, chosen.word, look.tool, look.words))
    record.looks = made
    return looks if made else []


def _colours_of(choices: list) -> str:
    """Each picture's colours, for the report. Never raises."""
    said = []
    for choice in choices:
        if choice.video:
            continue
        try:
            said.append(colours(choice).words)
        except Exception as error:
            logger.info("Model Chain: deep vision — a picture's colours could not be "
                        "measured (%s)", type(error).__name__)
    return "\n\n" + "\n".join(said) if said else ""


def _pose(spatial, talk: _Talk, record: Record) -> None:
    """``.rotate``: the new pose asked for, made and said on the wire. Never raises."""
    import mc_spatial_tools

    talk.status(mc_spatial_tools.POSING)
    said, answer = "", None
    try:
        question = spatial.pose_question()
        fields = mc_spatial_tools.pose_format(len(spatial.choices), spatial.poses_before(),
                                              spatial.degrees)
    except mc_spatial_tools.SpatialError as refusal:
        said = f" {refusal}"
    except Exception as error:
        logger.info("Model Chain: deep vision — a new pose could not be asked for (%s)",
                    type(error).__name__)
    else:
        answer = talk.ask(question, fields, {"max_tokens": mc_spatial_tools.POSE_TOKENS})
    if answer is None:
        talk.say(f"[Deep vision: new pose] It could not be worked out.{said} Say so in your "
                 "answer.")
        return
    said, record.posed = spatial.repose(answer)
    talk.say(said)


def _prepare(spatial, recipe: str, status, stopped) -> str:
    """The pictures' pose and depth, for the wire. Never raises."""
    try:
        import mc_spatial_tools

        if status:
            status(mc_spatial_tools.PREPARING)
        return spatial.prepare(recipe, stopped=stopped)
    except Exception:
        logger.warning("Model Chain: deep vision — pose and depth could not be read",
                       exc_info=True)
        return ""


def _people_boxes(spatial, choice) -> list:
    """The people in ``choice`` a ``.layout`` puts in, each ``{"box", "parts"}``. Never
    raises."""
    try:
        return spatial.people_parts(choice) if not choice.video else []
    except Exception:
        logger.info("Model Chain: deep vision — the people's boxes could not be read")
        return []


__all__ = ["ANSWER", "ASK", "CHECK", "CHOOSING_STATUS", "COLORS", "COMPARE", "Candidate",
           "FRAME", "LAYOUT", "LAYOUT_LEAD", "LAYOUT_STATUS", "LAYOUT_TOKENS", "Look", "NAME",
           "RECIPES", "ROTATE", "Record", "SAW_TOKENS", "SCAN", "SPATIAL_RECIPES", "TOOLS",
           "ZOOM", "answer_words", "asked", "box_of", "budget", "candidates", "choice_format",
           "choice_question", "colour_name", "colours", "compare", "crop_box", "frame", "keep",
           "layout_finding", "layout_format", "layout_question", "layout_schema",
           "layout_words", "looks_format", "looks_question", "looks_schema", "looks_turn",
           "read_choice", "read_layout", "read_looks", "read_saw", "rounds", "run_tool",
           "saw_format", "saw_question", "scan", "scan_grid", "tools_for", "without", "zoom"]
