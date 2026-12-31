"""The detailed reference Learn's conversation answers from, held to the code (docs/28 §43).

The user, 2026-12-12: "I liked your proposal about having a highly detailed guide that
the LLM can read and a simple one for me, the human." ``guides/conversation-plus-reference.md``
is what the character reads when **Ask about this** opens Learn's conversation, so a label,
a sentence or a number it gets wrong is an answer the user is given wrong. Like the guide
(``test_plus_guide``), it is held to the files that draw and say those things:

- every label in bold is drawn or said by a page script or a module of this extension;
- every quotation -- a line starting ``>`` -- is a sentence the extension says, read
  piece by piece around its ``<PLACEHOLDERS>``, in order;
- its limits and other numbers are the code's constants;
- what it writes in backticks reads as the extension's own parsers read it;
- and it names nothing of the code.

What it does not mention fails nothing: a new feature is added to it by hand, in the
same commit (CLAUDE.md's conventions).
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path

import pytest

import mc_llm_attachments
import mc_llm_generation as generation
import mc_llm_conversation_ops as ops
import mc_llm_media
import mc_llm_video
import mc_llm_video_descriptions
import mc_plus
import mc_plus_api
import mc_plus_attached
import mc_plus_jobs
import mc_plus_layout
import mc_plus_learn
import mc_plus_loras
import mc_plus_macros
import mc_plus_objects
import mc_plus_size

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "guides" / "conversation-plus-reference.md"
SKIPPED = {"tests", "docs", "guides", ".git", "node_modules", "__pycache__", "vendor"}
PLACEHOLDER = re.compile(r"<[A-Z][A-Z0-9_ ]*>")


def text() -> str:
    return REFERENCE.read_text(encoding="utf-8")


def _decoded(raw: str) -> str:
    raw = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), raw)
    raw = raw.encode("utf-16", "surrogatepass").decode("utf-16")
    return raw.replace("\\'", "'").replace('\\"', '"')


def _flat(node):
    """A Python string as it is said: f-string holes and joined variables as ``\\x00``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(value.value if isinstance(value, ast.Constant) else "\x00"
                       for value in node.values)
    if isinstance(node, ast.IfExp):
        # One of two endings: the longer is the one a quotation can show.
        body, orelse = _flat(node.body), _flat(node.orelse)
        return body if len(body or "") >= len(orelse or "") else orelse
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _flat(node.left), _flat(node.right)
        if left is None and right is None:
            return None
        return (left if left is not None else "\x00") + (right if right is not None else "\x00")
    return None


@lru_cache(maxsize=1)
def corpus() -> str:
    """What the extension draws and says: every string of its Python, joined as it is
    said, and its page scripts with their strings joined across ``+``."""
    units = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".js"):
            continue
        if any(part in SKIPPED for part in path.relative_to(ROOT).parts):
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".py":
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            units.extend(found for found in map(_flat, ast.walk(tree)) if found)
            units.append(_decoded(source))
        else:
            decoded = _decoded(source)
            joined = re.sub(r'(["\'])\s*\+\s*\n?\s*(["\'])', "", decoded)
            units += [decoded, joined,
                      re.sub(r'(["\'])\s*\+\s*[^"\'\n;]{1,80}?\s*\+\s*(["\'])', "\x00", joined)]
    return "\n\x01\n".join(units)


# ----------------------------------------------------------------- the file --


def test_learn_reads_this_file():
    assert mc_plus_learn.REFERENCE_FILE == REFERENCE
    assert text().startswith("# Conversation+ in detail\n")


def test_it_stays_within_its_words():
    """Read whole with every question; 18,800 words is about 24,500 tokens, on a start of
    Learn's own sized to it. (15,000 until round 108 added Settings, the breakers and where
    Learn runs, 2026-12-12; 16,000 until round 109 added sizes, seeds and saving a whole
    run, the same day; 17,500 until round 111 added what the model is told of a setting
    only when asked, the same day; 18,000 until round 114 added ``.new``, the same day;
    18,500 until round 116 added a picture sent from Mini Paint NEO's Clipboard and the
    reference settings a picture keeps, 2026-12-13; 18,800 until round 117 added the prompt
    a macro was made with, the same day; 19,100 until round 123 added Send here, an edit
    sent again in its own thread, 2026-12-14; 19,200 until round 124 added where media
    lives, each picture once in the Gallery and an edit's Again on your picture, the same
    day; 19,500 until round 128 added ``@image.N.info`` and ``@video.N.info``, the same
    day; 20,200 until round 130 added Flux.2 Klein 9B macros, 2026-12-15; 20,400 until
    round 132 added a picture shown only with its message, its notes, the detail the model
    is sent and ``@deepvision``, the same day; 21,400 until round 134 added the room's top
    bar and ``.layout``'s layout kept in the note, the same day; 21,600 until round 135
    added the @ list's history and a layout made into a picture, the same day; 21,800 until
    round 136 added Qwen-Image 2.1 macros, 2026-12-16; 22,000 until round 137 added the
    Count as replies, the swipe between them and their branches, the strip and the two
    lines of the language model's Full and Shared sizes, 2026-12-17; 23,100 until round 143
    added Reroll's passes beside the Count, the same day; 23,300 until Enhanced deep vision
    added pose and depth, its one-click Set up and the Spatial view, 2026-12-18; 23,800
    until pictures named in words, and what a message that names none works from,
    2026-12-19; 24,300 until the lines of what follows a reply, the line to wait in, the
    read-ahead and Ready, 2026-12-20; 24,400 until one gallery a reply, full screen's zones
    and another thread's work waiting for yours, 2026-12-21; 25,000 until a waiting frame's
    own progress, the same day; 25,100 until MOSS Ref macros, 2026-12-22; 25,400 until how
    one is prompted and its BBox, the same day; 25,600 until ``@lora.compare`` and the Lora
    Viewer in a conversation, the same day; 26,200 until a reference to video, 2026-12-23; 26,900
    until a card said a full context as one, 2026-12-24; 27,100 until a LoRA's strengths by
    phase and step, and saving over a macro, the same day; 27,900 until Switch or Side by
        side on one card, the same day; 28,250 until Branches, 2026-12-25; 28,800 until ``@.``
    and a model named before a LoRA, 2026-12-27; 29,000 until ``@bbox``, and what works while
    a reply is written, 2026-12-28; 30,200 until ``@upscale``, 2026-12-29; 30,500 until every picture
    in the strip, the same day; 30,700 until ``@inspect``, and an upload's own notes, the
    same day.)"""
    # And what loads when, in full screen and the conversation (2026-12-29).
    # And what comes while you look, two rows and the Gallery one conversation at a time (2026-12-30).
    # And @edit and @mask (2026-12-31); 32,700 until @concatenate, the same day.
    assert len(text().split()) <= 33_400


def test_it_names_nothing_of_the_code():
    found = []
    for pattern in (r"\bmc_\w+", r"\w\.py\b", r"\w\.js\b", r"\bdocs/", "§", r"\bjavascript/",
                    r"\blocalStorage\b", r"\b\w+\(\)", "CLAUDE", r"\bllama"):
        found += [match.group(0) for match in re.finditer(pattern, text())]
    found += [word for word in re.findall(r"\b[a-z]+_[a-z0-9_]+\b", text())]
    assert found == []


# ---------------------------------------------------------- labels and words --


def bold_labels() -> list:
    return sorted(set(re.findall(r"\*\*(.+?)\*\*", text())))


def test_every_bold_label_is_one_the_extension_draws():
    """A key, a tab or a Forge setting it names in bold is in the extension's words too:
    where it tells the user to press it."""
    labels = bold_labels()
    assert len(labels) > 100
    assert [label for label in labels if label not in corpus()] == []


def quotations() -> list:
    return [line[1:].strip() for line in text().splitlines() if line.startswith(">")]


def _said_in_order(pieces) -> bool:
    """Whether ``pieces`` are said one after another in one unit, each within 300
    characters of the one before."""
    whole = corpus()
    start = whole.find(pieces[0])
    while start != -1:
        at = start + len(pieces[0])
        for piece in pieces[1:]:
            window = whole[at:at + 300 + len(piece)]
            window = window.split("\x01", 1)[0]
            found = window.find(piece)
            if found == -1:
                break
            at += found + len(piece)
        else:
            return True
        start = whole.find(pieces[0], start + 1)
    return False


def test_there_are_quotations_to_check():
    assert len(quotations()) > 150


@pytest.mark.parametrize("quoted", quotations())
def test_every_quotation_is_a_sentence_the_extension_says(quoted):
    pieces = [piece for piece in PLACEHOLDER.split(quoted) if piece.strip()]
    assert pieces, quoted
    missing = [piece for piece in pieces if piece not in corpus()]
    assert missing == []
    assert len(pieces) == 1 or _said_in_order(pieces), quoted


# --------------------------------------------------------------- the numbers --


def limits() -> dict:
    """The *Limits* table: what, then its limit as written."""
    body = text().split("### Limits", 1)[1].split("\n### ", 1)[0]
    rows = [line.strip("|").split("|") for line in body.splitlines() if line.startswith("| ")]
    return {what.strip(): limit.strip() for what, limit in rows[1:]}


def _n(value) -> str:
    return f"{int(value):,}"


def test_the_limits_table_is_the_codes():
    assert mc_plus_macros.NAME_RE.match("a" * 48) and not mc_plus_macros.NAME_RE.match("a" * 49)
    assert limits() == {
        "Macros": _n(mc_plus_macros.MAX_MACROS),
        "Name": "1 to 48 characters",
        "About": f"{_n(mc_plus_macros.MAX_LABEL)} characters",
        "Fixed prompt": f"{_n(mc_plus_macros.MAX_FIXED)} characters",
        "Guide": f"{_n(mc_plus_macros.MAX_GUIDE)} characters",
        "Each literal": f"{_n(mc_plus_macros.MAX_LITERAL)} characters",
        "LoRAs in a macro": "No limit",
        "A LoRA's name": f"{_n(mc_plus_macros.MAX_LORA_NAME)} characters",
        "A LoRA's strength": f"-{_n(mc_plus_loras.MAX_WEIGHT)} to {_n(mc_plus_loras.MAX_WEIGHT)}",
        "A WanGP schedule": f"{_n(mc_plus_macros.MAX_MULTIPLIER)} characters",
        "Size, each side": f"{mc_plus_macros.MIN_SIDE} to {mc_plus_macros.MAX_SIDE}",
        "Recommended sizes unticked": _n(mc_plus_size.MAX_SIZES_OFF),
        "Settings an update saves": _n(mc_plus_macros.MAX_SAVED),
        "Settings in one call": _n(mc_plus.MAX_SETTINGS),
        "Snapshots waiting": f"{mc_plus_api.MAX_PREVIEWS}, for {int(mc_plus_api.PREVIEW_TTL // 60)} minutes each",
    }


def _script_constant(name: str, script: str = "javascript/forge_assistant_plus.js") -> int:
    found = re.search(r"\bconst " + name + r" = (\d+);", (ROOT / script).read_text(encoding="utf-8"))
    assert found, name
    return int(found.group(1))


def prose():
    """What the reference says in words and the constant that holds it."""
    return [
        (f"The tab's values did not arrive within {int(mc_plus_api.CAPTURE_WAIT)} seconds",
         mc_plus_api.CAPTURE_WAIT == 12.0),
        (f"The snapshot waits {int(mc_plus_api.PREVIEW_TTL // 60)} minutes for", True),
        (f"At most {mc_plus_api.MAX_PREVIEWS} snapshots wait at once", True),
        (f"up to {_n(mc_plus.CHECK_TOKENS)} tokens, within {int(ops.CHECK_LIMIT_SECONDS)} seconds", True),
        (f"It takes up to {int(mc_plus_jobs.REFINE_LIMIT_SECONDS)} seconds and "
         f"{_n(mc_plus_jobs.REFINE_TOKENS)} tokens", True),
        (f"The newest {_n(mc_plus_jobs.MAX_KEPT)} jobs are in one file", True),
        (f"three lists from 1 to {mc_plus.MAX_BATCH}", True),
        (f"**Batch** has three lists from 1 to {mc_plus.MAX_BATCH}", True),
        (f"At most {mc_plus_layout.MAX_ITEMS} boxes are kept. A description is kept up to "
         f"{_n(mc_plus_layout.CAPTION)} characters", True),
        (f"from 0 to {mc_plus_layout.SCALE}", True),
        (f"A message names up to {mc_plus.MAX_WILDCARDS} wildcards", True),
        (f"A message names up to {mc_plus_objects.MAX_PER_MESSAGE} objects", True),
        (f"up to {mc_plus_objects.MAX_DEPTH} folders deep and {_n(mc_plus_objects.MAX_LISTED)} files", True),
        (f"up to {mc_plus_objects.MAX_TEXT_BYTES // (1024 * 1024)} megabytes each", True),
        (f"It starts at {mc_plus_objects.DEFAULT_SHARE}.", True),
        ("A message adds as many LoRAs as it names", True),
        (f"else {mc_plus_loras.DEFAULT_WEIGHT}.", True),
        (f"A message carries up to {ops.MAX_PICTURES} pictures", True),
        (f"at most {mc_llm_attachments.VISION_MAX_SIDE} pixels on its longest side", True),
        (f"from {int(mc_llm_video.MIN_SECONDS)} second to {int(mc_llm_video.MAX_SECONDS) // 60} minute", True),
        (f"It starts on the first {int(mc_llm_video.DEFAULT_SECONDS)} seconds", True),
        (f"Up to {mc_llm_video.MAX_SOURCES} videos wait to be cut at once", True),
        (f"and {mc_llm_video.FRAMES_MOST} spread evenly over a longer one", True),
        (f"A description is kept up to {_n(mc_llm_video_descriptions.MAX_CHARS)} characters", True),
        (f"The room's list shows up to {_script_constant('AT_MOST')} rows at a time", True),
        # Round 108 (docs/28 §44-§47).
        (f"Where nothing names a length, a reply is up to {_n(generation.REPLY_DEFAULT)} tokens",
         True),
        (f"**Reply length** offers {_n(min(generation.REPLY_LENGTHS))} to "
         f"{_n(max(generation.REPLY_LENGTHS))} tokens", True),
        (f"If it has not stopped in {_script_constant('STOP_SEND_MS') // 1000} seconds", True),
        (f"ran out of length ({_n(mc_plus_jobs.REFINE_TOKENS)} tokens)", True),
        # Round 109 (docs/28 §49-§52).
        (f"That is {_limits('txt2img')} a side on Txt2Img and {_limits('img2img')} on Img2Img", True),
        (f"Forge's Resolution Step ({mc_plus_size.FORGE_LIMITS['txt2img']['step']} unless it was changed)",
         mc_plus_size.FORGE_LIMITS["img2img"]["step"] == mc_plus_size.FORGE_LIMITS["txt2img"]["step"]),
        ("nine shapes -- " + ", ".join(label for label, _, _ in mc_plus_size.SHAPES[:-1]) + " and "
         + mc_plus_size.SHAPES[-1][0], len(mc_plus_size.SHAPES) == 9),
        ("at " + ", ".join(_area(area) for _, area in mc_plus_size.AREAS[:-1]) + " and "
         + _area(mc_plus_size.AREAS[-1][1]) + " megapixels, a megapixel being 1024 × 1024",
         mc_plus_size.MEGAPIXEL == 1024 * 1024),
        (f"1 MP gives 1024×1024 for 1:1 and 1344×768 for 16:9: {len(_forge_table())} sizes",
         {"1024x1024": "1:1", "1344x768": "16:9"}.items() <= {
             row["value"]: row["label"] for row in _forge_table()}.items()),
        (f"drawn by Conversation+ from 0 to {mc_plus_jobs.DRAWN_SEED_TOP} and recorded", True),
        (f"0 to {max(mc_plus_jobs.SEED_TOP.values())} for a Forge macro, 0 to "
         f"{min(mc_plus_jobs.SEED_TOP.values())} for a WanGP macro",
         mc_plus_jobs.SEED_TOP[mc_plus_jobs.FORGE] > mc_plus_jobs.SEED_TOP[mc_plus_jobs.WANGP]),
        (f"TOP is {mc_plus_macros.SEED_ROW_TOP}.", True),
        ("a WanGP macro's 64 to 4096 in steps of 16", _form_falls_back_to(64, 4096, 16)),
    ]


def _limits(tab: str) -> str:
    held = mc_plus_size.FORGE_LIMITS[tab]
    return f"{held['min']} to {held['max']}"


def _area(megapixels: float) -> str:
    return f"{megapixels:g}"


def _forge_table() -> list:
    return mc_plus_size.forge_table(mc_plus_size.FORGE_LIMITS["txt2img"])


def _form_falls_back_to(low: int, high: int, step: int) -> bool:
    """A WanGP macro's form has no sliders to read, so its size boxes take these."""
    page = (ROOT / "javascript" / "forge_assistant_plus.js").read_text(encoding="utf-8")
    return all(f"held ? held.{field} : {value})" in page
               for field, value in (("min", low), ("max", high), ("step", step)))


@pytest.mark.parametrize("said, held", prose(), ids=lambda value: str(value)[:48])
def test_its_numbers_are_the_codes(said, held):
    assert held
    assert said in " ".join(text().split()), said


# ---------------------------------------------------------------- the syntax --


def backticked() -> list:
    return re.findall(r"`([^`\n]+)`", text())


def test_its_calls_read_as_a_replys_calls_are_read():
    written = [span for span in backticked() if span.startswith("<macro ")]
    assert written, "the reference shows how a call is written"
    for span in written:
        (call,) = mc_plus.calls(span)
        assert call["form"] == "macro", (span, call["form"])  # the form asked for
    portrait = mc_plus.calls('<macro name="krea.portrait">A red fox asleep in fresh snow at dawn, '
                             'soft light.</macro>')[0]
    assert portrait["name"] == "krea.portrait" and portrait["prompt"].startswith("A red fox")
    edit = mc_plus.calls('<macro name="krea.edit" picture="@image.3">Make it night.</macro>')[0]
    assert edit["inputs"] == {"picture": "@image.3"}
    steps = mc_plus.calls('<macro name="krea.portrait" steps="40">a fox</macro>')[0]
    assert steps["settings"] == {"steps": "40"}
    assert mc_plus.calls('<macro name="krea.poster"/>')[0]["prompt"] == ""


def test_its_macro_names_read_as_a_message_names_them():
    assert [match.group(1) for match in mc_plus.MENTION.finditer(
        "@krea.portrait a fox asleep in the snow")] == ["krea.portrait"]
    assert set(mc_plus_macros.RESERVED) == {"image", "video", "output", "step", "media",
                                            "wildcard", "object", "deepvision", "token", "lora", "bbox", "upscale",
                                            "inspect", "edit", "mask", "concatenate"}
    assert ("`image`, `video`, `output`, `step`, `media`, `wildcard`, `object`, "
            "`deepvision`, `token`, `lora`, `bbox`, `upscale`, `inspect`, `edit` or `mask`") in text()


def test_its_wildcards_read_as_a_message_names_them():
    assert [(ref["name"], ref["place"]) for ref in mc_plus.wildcard_refs(
        "@wildcard.kangles and @wildcard.kangles.before and @wildcard.kangles.after")] == [
        ("kangles", ""), ("kangles", "before"), ("kangles", "after")]
    assert [ref["name"] for ref in mc_plus.wildcard_refs("@object.wildcard.colors.txt")] == ["colors"]


def test_its_loras_read_as_a_message_names_them():
    (one,) = mc_plus_loras.references("@krea.photo @forge.lora.realism.safetensors @-0.5")
    assert (one.name, one.weight) == ("realism.safetensors", -0.5)
    (spaced,) = mc_plus_loras.references('@forge.lora."photo real".safetensors')
    assert spaced.name == "photo real.safetensors"
    (apart,) = mc_plus_loras.references("@forge.lora.detail.safetensors @ 0.8")
    assert (apart.name, apart.weight) == ("detail.safetensors", 0.8)
    assert mc_plus_loras.update_names("@krea.photo.update, @moss.image.update") == [
        "krea.photo", "moss.image"]
    assert mc_plus_loras.only_updates("@krea.photo.update, @moss.image.update")
    assert not mc_plus_loras.only_updates("@krea.photo.update and more")


def test_its_pictures_read_as_a_message_names_them():
    assert [(ref["kind"], ref["number"], ref["again"])
            for ref in mc_llm_media.references("@image.3 then @video.2.again")] == [
        ("image", 3, False), ("video", 2, True)]
    assert [(ref.name, ref.status) for ref in mc_plus_attached.references(
        '@object.info.attach."my photo".png', names=["my photo.png"])] == [
        ("my photo.png", mc_plus_attached.OK)]
    assert [ref.name for ref in mc_plus_attached.references(
        "@object.info.attach.photo.png", names=["photo.png"])] == ["photo.png"]


@pytest.mark.parametrize("schedule", ["0.8", "1;0.5", "1,0.8,0.6", "1,0.8;0.7,0.5"])
def test_its_lora_schedules_are_ones_a_macro_keeps(schedule):
    assert f"`{schedule}`" in text()
    assert mc_plus_macros.clean_multiplier(schedule) == schedule


def test_its_breakers_are_the_rooms_own_buttons():
    """The breakers it explains (docs/28 §46) are the words the room draws on them, not
    words a comment or a card's status happens to hold: the corpus above finds both."""
    page = (ROOT / "javascript" / "forge_assistant_plus.js").read_text(encoding="utf-8")
    for label in ("Stop", "Stop & send", "Stopping…", "Stop all images", "Stop all videos"):
        assert f"**{label}**" in text(), label
        assert f'"{label}"' in page, label


def test_the_compare_it_writes_reads_as_a_message_does():
    """``@lora.compare`` (docs/28 §103): the word, what may stand beside it, and the range."""
    import mc_plus_compare

    said = "@lora.compare @moss.photo @image.7"
    assert f"`{said}`" in text() and mc_plus_compare.names_in(said)
    assert mc_plus_compare.without(said) == "@moss.photo @image.7"
    assert mc_plus_loras.names_in("@forge.lora.a.safetensors") and mc_plus_compare.WORD == "lora.compare"
    assert f"a slider and a box, {mc_plus_loras.MIN_WEIGHT:g} to {mc_plus_loras.MAX_WEIGHT:g}" in text()
    # A macro of the video models has none, and the guides say so.
    guide = (ROOT / "guides" / "conversation-plus.md").read_text(encoding="utf-8")
    assert "WanGP macros can't be compared yet." in guide and f"`{said}`" in guide
