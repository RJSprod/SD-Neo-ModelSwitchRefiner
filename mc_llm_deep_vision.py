"""@deepvision: the model looks harder at a picture before it answers.

Asked on 2026-12-15: "what if there is image of a guy wearing a red hat. The first pass
doesnt see it's design well, so i say "@deepvision tell me about that red hat", would
that work? ... I want the LLM to decide what tool to use, which could be multiple";
"build a new prompt that matches this image layout @deepvision"; and, of what the user
sees, "1. hidden 2. I dont need the grid labels, i will never speak to the model in grid
lables, i will only name the objects or areas of image im interested in".

A message that says ``@deepvision`` -- anywhere, or ``@deepvision.zoom`` and the rest to
choose the tool -- has the model look before it answers, in rounds:

1. It is asked, with the message, the pictures it may look at (the message's own, the
   ``@image.N`` it names, else the thread's newest few, each with its note) and the
   tools, what to look at next -- an answer held to a JSON schema llama-server makes a
   grammar of (:func:`plan_format`): the tool, the picture, a box in 0--1000 for a zoom,
   and what it saw in the last look.
2. The tool runs here, on the picture as it was attached (``mc_llm_attachments``'s
   original), never the copy the model was shown: a **zoom** crops the box and shows it
   at the most detail the model is given a picture at, a **scan** cuts the whole picture
   into tiles each shown at that detail, **compare** shows two pictures (or the same box
   of each) side by side, **colors** measures the colours a box holds, and **frame**
   takes one frame of a video clip at a time. The looks go to the model as the next
   turn, and it is asked again -- up to the rounds its device allows (:func:`budget`).
3. The reply is written after the looks, on the same wire. ``.check`` looks for what
   went wrong in a made picture (hands, faces, words, edges), and ``.layout`` ends with
   a BBox layout (:mod:`mc_plus_layout`'s form) asked on its own, held to a schema
   and kept in the picture's note; the reply describes the picture in words.

What it looked at is never shown on the page: no crop is kept, and nothing of the rounds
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
from dataclasses import dataclass, field

logger = logging.getLogger("model_chain")

NAME = "deepvision"
ZOOM, SCAN, COMPARE, COLORS, FRAME = "zoom", "scan", "compare", "colors", "frame"
CHECK, LAYOUT = "check", "layout"
TOOLS = (ZOOM, SCAN, COMPARE, COLORS, FRAME)
"""The looks the model may choose among."""
RECIPES = (CHECK, LAYOUT)
"""Ways of looking named for what they are for: each starts with a scan."""
ANSWER = "answer"

ASK = re.compile(r"(?<![\w@./-])@deepvision(?:\.(zoom|scan|compare|colors|colours|frame|"
                 r"check|layout))?(?![\w-])(?!\.\w)", re.IGNORECASE)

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
PLAN_TOKENS = 1024


# ------------------------------------------------------------- asking --

def asked(text) -> dict | None:
    """``{"tool": ""}`` for a message that says ``@deepvision``, its tool when it names
    one (``colours`` read as ``colors``), else ``None``."""
    found = ASK.search(str(text or ""))
    if not found:
        return None
    tool = (found.group(1) or "").lower()
    return {"tool": COLORS if tool == "colours" else tool}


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
        note = "" if video else notes.prompt_note(notes.find(record, character))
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


# ------------------------------------------------------------- the rounds --

def plan_schema(tools, pictures: int) -> dict:
    """The answer each round is held to: what was seen in the last look, and the next."""
    return {"type": "object", "additionalProperties": False, "required": ["saw", "next"],
            "properties": {
                "saw": {"type": "string"},
                "next": {"type": "string", "enum": list(tools) + [ANSWER]},
                "picture": {"type": "integer", "minimum": 1, "maximum": max(pictures, 1)},
                "other": {"type": "integer", "minimum": 1, "maximum": max(pictures, 1)},
                "box": {"type": "array", "items": {"type": "integer", "minimum": 0,
                                                   "maximum": SCALE},
                        "minItems": 4, "maxItems": 4},
                "time": {"type": "number", "minimum": 0}}}


def plan_format(tools, pictures: int) -> dict:
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "deep_vision", "schema": plan_schema(tools, pictures)}}}


TOOL_WORDS = {
    ZOOM: "zoom -- a box of one picture, enlarged: give picture and box",
    SCAN: "scan -- one picture cut into parts, each shown in full detail: give picture",
    COMPARE: "compare -- two pictures side by side, or the same box of each: give picture, "
             "other and, if you like, box",
    COLORS: "colors -- the colours measured in a picture or a box of it: give picture and, "
            "if you like, box",
    FRAME: "frame -- one frame of a video at a time in the video: give picture and time in "
           "seconds"}


def plan_question(choices: list, tools, left: int, recipe: str = "", first: bool = True) -> str:
    """What the model is asked before each look."""
    lines = ["[Deep vision] Before you answer, you may look closer at these pictures. You "
             "were shown each at a small size, and the tools show you any part of the "
             "picture as it really is."]
    for number, candidate in enumerate(choices, 1):
        kind = "a video" if candidate.video else "a picture"
        note = f" Your note: {candidate.note}" if candidate.note else ""
        lines.append(f"{number}. {candidate.word or kind} ({kind}).{note}")
    lines.append("Tools:")
    lines.extend(f"- {TOOL_WORDS[tool]}" for tool in tools)
    lines.append(f"- {ANSWER} -- you have seen enough.")
    lines.append("A box is four whole numbers from 0 to 1000: left and right across the "
                 "picture, top and bottom down it.")
    if recipe == CHECK:
        lines.append("Look for what went wrong in it as a made picture: hands and fingers, "
                     "faces and eyes, words and letters, edges where things meet, anything "
                     "that does not belong.")
    elif recipe == LAYOUT:
        lines.append("Look for where each thing is, how big, and what is behind it: you "
                     "will write its layout.")
    lines.append(f"You have {left} look{'s' if left != 1 else ''} left. "
                 + ("Choose the first." if first else
                    "In saw, write what you saw in the last look, in your own words; then "
                    "choose the next, or answer."))
    lines.append('Answer with JSON alone: {"saw": "...", "next": "...", "picture": 1, '
                 '"box": [0, 0, 1000, 1000]}')
    return "\n".join(lines)


def read_plan(text, choices: list, tools) -> dict:
    """A round's answer: ``{saw, next, picture, other, box, time}``, ``next`` ``answer``
    for one that cannot be read. Read as a server that ignored the schema may answer."""
    plan = {"saw": "", "next": ANSWER, "picture": 1, "other": 0, "box": None, "time": 0.0}
    text = str(text or "")
    data = None
    for opening in re.finditer(r"\{", text):
        try:
            found, _ = json.JSONDecoder().raw_decode(text, opening.start())
        except ValueError:
            continue
        if isinstance(found, dict) and ("next" in found or "saw" in found):
            data = found
            break
    if data is None:
        return plan
    plan["saw"] = str(data.get("saw") or "").strip()[:SAW_CHARS]
    wanted = str(data.get("next") or "").strip().lower()
    if wanted == "colours":
        wanted = COLORS
    plan["next"] = wanted if wanted in tools else ANSWER
    count = max(len(choices), 1)
    for name in ("picture", "other"):
        try:
            plan[name] = min(max(int(data.get(name) or 0), 0), count)
        except (TypeError, ValueError):
            plan[name] = 0
    plan["picture"] = plan["picture"] or 1
    plan["box"] = box_of(data.get("box"))
    try:
        plan["time"] = max(float(data.get("time") or 0.0), 0.0)
    except (TypeError, ValueError):
        plan["time"] = 0.0
    return plan


def run_tool(plan: dict, choices: list, scan_tiles: int = 4) -> Look:
    """The look ``plan`` asks for. Raises for one that cannot be made."""
    chosen = choices[plan["picture"] - 1]
    tool = plan["next"]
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
    """The tools a round offers: the one a message named (a recipe's first look is a
    scan), else every tool its pictures allow."""
    if forced in TOOLS:
        return (forced,)
    allowed = [tool for tool in TOOLS
               if (tool != FRAME or any(c.video for c in choices))
               and (tool != COMPARE or len(choices) > 1)]
    return tuple(allowed)


def look_turn(look: Look, last: bool, recipe: str = "") -> dict:
    """The turn a look is shown to the model in."""
    import base64

    parts = [{"type": "image_url",
              "image_url": {"url": "data:image/jpeg;base64,"
                            + base64.b64encode(picture).decode("ascii")}}
             for picture in look.pictures]
    words = f"[Deep vision: {look.tool}] {look.words}"
    if last:
        words += " That was your last look."
    parts.append({"type": "text", "text": words})
    return {"role": "user", "content": parts}


LAYOUT_TOKENS = 4096
"""What a layout may take: every box's description, as the refine pass is given."""
LAYOUT_STATUS = "Deep vision: writing the layout…"


def layout_schema() -> dict:
    """A layout, held to :mod:`mc_plus_layout`'s shape."""
    item = {"type": "object", "required": ["label", "caption", "box"],
            "properties": {"label": {"type": "string", "enum": ["object", "character", "text"]},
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


def layout_question(macro: str = "") -> str:
    """What the model is asked for ``.layout``, after its looks: the layout alone, held
    to a schema. It is kept in the picture's note, never shown in the reply (2026-12-15:
    "i want those details to go into the image notes that are hidden, not in the
    reply")."""
    import mc_plus_layout

    what = ("the picture the message asks for: keep from each picture what it asks for -- "
            "the arrangement of one, the subject of another -- and describe in each box what "
            "the message wants there" if macro else
            "the picture you looked at: where each thing is, how big, and what is behind it")
    return (f"[Deep vision] Now write a layout of {what}. Write it as one line of JSON: "
            f"{mc_plus_layout.SHAPE}\n{mc_plus_layout.BOXES}\nAnswer with the JSON alone.")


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


def layout_words(layout: dict) -> str:
    """A layout as a note keeps it: one line of JSON, which a later prompt can read and
    a macro can be given."""
    return json.dumps(layout, ensure_ascii=False)


def answer_words(recipe: str, macro: str = "", layout: bool = False) -> str:
    """What the model is asked to do once it has looked. ``layout``: a ``.layout``'s
    layout was written and kept in the picture's note; the reply is words alone.
    ``macro``: the macro that layout is the prompt of -- it is run with it, the reply
    does not call it (2026-12-15: "With @deepvision, i want the LLM character to describe
    in natural language, but the result of the tool should go into the image notes")."""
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
    """``(record, word, tool, text)`` each."""
    looks: int = 0
    recipe: str = ""
    """The recipe asked for (:data:`CHECK`, :data:`LAYOUT`), or ``""``."""
    layout: dict | None = None
    """``.layout``'s layout (:func:`read_layout`), kept in the first picture's note."""
    macro: str = ""
    """The macro ``.layout``'s layout is made into that the model chose from your
    message (:func:`choice_question`), where your message named none; ``""`` else."""


def keep(record: Record | None, character: str, digest: str) -> int:
    """Grow each picture's note with what was found in it: how many findings kept."""
    import mc_llm_picture_notes as notes

    if record is None:
        return 0
    kept = 0
    for picture, word, tool, text in record.findings:
        if picture.startswith("plus:") or not text:
            continue
        if notes.add_finding(picture, character, text, word=word, tool=tool,
                             reply=digest) is not None:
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
           stopped=lambda: False, macro: str = "", macros=()) -> tuple:
    """Run the looks: ``ask(messages, fields) -> (answer, failure)`` asks the model,
    ``status(words)`` says what it is doing. Answers ``(messages, record)``: the wire
    the reply is written on, the looks in it, and what was found. Never raises.

    ``macro``: the macro your message named that a ``.layout`` is made into. ``macros``
    (``(name, label)``): where it named none, those the model may choose one of, when
    your message asks for a picture to be made (:func:`choice_question`)."""
    recipe = forced if forced in RECIPES else ""
    record = Record(recipe=recipe)
    messages = [dict(message) for message in wire]
    last = len(messages) - 1
    while last >= 0 and messages[last].get("role") != "user":
        last -= 1
    if last < 0 or not choices:
        return messages, record
    asked_turn = dict(messages[last])
    tools = tools_for(SCAN if recipe else forced, choices)
    previous = None
    first = True
    while left > 0 and not stopped():
        question = plan_question(choices, tools, left, recipe, first=first)
        if first:
            turn = dict(asked_turn, content=_with_question(asked_turn.get("content"), question))
            trial = messages[:last] + [turn]
        else:
            trial = messages[:-1] + [dict(messages[-1], content=_with_question(
                messages[-1].get("content"), question))]
        if status:
            status(PLANNING)
        answer, failure = ask(trial, plan_format(tools, len(choices)))
        if failure == "failed":
            answer, failure = ask(trial, {})
        if failure:
            break
        plan = read_plan(answer, choices, tools)
        if previous is not None and plan["saw"]:
            record.findings.append(previous + (plan["saw"],))
        if plan["next"] == ANSWER:
            previous = None
            break
        try:
            if status:
                status(STATUS.get(plan["next"], PLANNING))
            look = run_tool(plan, choices)
        except Exception as error:
            logger.info("Model Chain: deep vision — a look could not be made (%s)",
                        type(error).__name__)
            previous = None
            break
        left -= 1
        record.looks += 1
        chosen = choices[plan["picture"] - 1]
        messages = list(trial)
        messages.append({"role": "assistant", "content": json.dumps(
            {key: plan[key] for key in ("next", "picture", "box") if plan.get(key)})})
        messages.append(look_turn(look, left == 0, recipe))
        previous = (chosen.record, chosen.word, plan["next"])
        tools = tools_for(forced if forced in TOOLS else "", choices)
        first = False
    if previous is not None and not stopped():
        # The last look's: asked once more, with nothing left but to say.
        question = ("[Deep vision] In saw, write what you saw in the last look, in your own "
                    'words. Answer with JSON alone: {"saw": "...", "next": "answer"}')
        trial = messages[:-1] + [dict(messages[-1], content=_with_question(
            messages[-1].get("content"), question))]
        answer, failure = ask(trial, plan_format((), len(choices)))
        if not failure:
            plan = read_plan(answer, choices, ())
            if plan["saw"]:
                record.findings.append(previous + (plan["saw"],))
    if recipe == LAYOUT and not macro and macros and not stopped():
        # No macro named: whether the message asks for a picture to be made, and with
        # which macro of yours, asked before the layout, which is then written for it.
        place = len(messages) - 1 if record.looks else last
        trial = messages[:place] + [dict(messages[place], content=_with_question(
            messages[place].get("content"), choice_question(macros)))]
        if status:
            status(CHOOSING_STATUS)
        names = [name for name, _label in macros]
        answer, failure = ask(trial, choice_format(names))
        if failure == "failed":
            answer, failure = ask(trial, {"max_tokens": CHOICE_TOKENS})
        macro = "" if failure else read_choice(answer, names)
        record.macro = macro
    if recipe == LAYOUT and not stopped():
        # The layout, asked on its own and held to a schema: kept in the note of the
        # picture it is of, and handed to the reply as written, so the reply only says it.
        place = len(messages) - 1 if record.looks else last
        trial = messages[:place] + [dict(messages[place], content=_with_question(
            messages[place].get("content"), layout_question(macro)))]
        if status:
            status(LAYOUT_STATUS)
        answer, failure = ask(trial, layout_format())
        if failure == "failed":
            answer, failure = ask(trial, {"max_tokens": LAYOUT_TOKENS})
        record.layout = None if failure else read_layout(answer)
        if record.layout is not None:
            first_choice = choices[0]
            record.findings.append((first_choice.record, first_choice.word, LAYOUT,
                                    "Layout: " + layout_words(record.layout)))
            messages = trial + [{"role": "assistant",
                                 "content": layout_words(record.layout)},
                                {"role": "user", "content": answer_words(
                                    recipe, macro, layout=True)}]
    if recipe == LAYOUT and record.layout is None:
        place = len(messages) - 1 if record.looks else last
        messages[place] = dict(messages[place], content=_with_question(
            messages[place].get("content"), answer_words(recipe, macro)))
    elif recipe != LAYOUT and record.looks:
        messages[-1] = dict(messages[-1], content=_with_question(
            messages[-1].get("content"), answer_words(recipe, macro)))
    logger.info("Model Chain: deep vision — %d look(s), %d finding(s)", record.looks,
                len(record.findings))
    return messages, record


__all__ = ["ANSWER", "ASK", "CHECK", "CHOOSING_STATUS", "COLORS", "COMPARE", "Candidate", "FRAME", "LAYOUT",
           "LAYOUT_STATUS", "LAYOUT_TOKENS", "Look", "NAME", "RECIPES", "Record", "SCAN", "TOOLS", "ZOOM", "answer_words",
           "asked", "box_of", "budget", "candidates", "choice_format", "choice_question", "colour_name", "colours", "compare",
           "crop_box", "frame", "keep", "layout_format", "layout_question", "layout_schema",
           "layout_words", "look_turn", "plan_format", "plan_question",
           "plan_schema", "read_choice", "read_layout", "read_plan", "rounds", "run_tool", "scan", "scan_grid",
           "tools_for", "without", "zoom"]
