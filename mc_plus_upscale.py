"""``@upscale`` in Conversation+: a picture of the conversation, larger and sharper.

Asked for on 2026-12-29: "I should be able to tell the LLM to upscale an image winky with
@upscale. I can just pass that call to have the LLM upscale an image based on context of
conversation, or I can do something like @upscale.image2 and get a upscaled image returned ...
I would best prefer the upscale to be capped in size, so first scale the image to 1mp and then
perform the upscale."

* **Written** ``@upscale``, the model choosing the picture from what you say, or with one:
  ``@upscale.image2``, ``@upscale.image.2``, ``@upscale.2``, or a picture named or attached
  beside it. A message of nothing but names that says which picture needs no model.
* **With a size** (2026-12-31: "id like to set a target megapixel for @upscale"): ``@upscale to
  4mp``, ``@upscale.image2 to 2048 wide`` (:func:`sized`), kept in its call as its words. Its picture is
  exactly that: what SeedVR2 cannot do of it is scaled plainly, and its card says so.
* **It is called** as a macro is (``<macro name="upscale" picture="@image.2"/>``), so its
  picture has a card, a number, a place in the Gallery and full screen like any other. It is
  none of your macros: nothing lists it, and :func:`record` is what stands for it.
* **It runs** SeedVR2 (:mod:`mc_moss_ref_upscale`) on an NVIDIA card, waiting for one as long as
  that takes, in the one line every upscale waits in (:mod:`mc_seedvr2_queue`). A picture over
  :data:`MOST` pixels is brought down to that first, so none comes back larger than 16 megapixels.
  One too soft for that is made less than four times as large (:mod:`mc_upscale_blur`), and its
  card says so.

Nothing here logs a picture's name or a word of yours.
"""

from __future__ import annotations

import copy
import logging
import re

import mc_moss_ref_upscale as upscale

logger = logging.getLogger("model_chain")

WORD = "upscale"
TARGET = "upscale"
MOST = upscale.MOST

AT = re.compile(r"(?<![\w@./-])@upscale(?:\.(?:@?image\.?)?(?P<number>\d{1,4}))?(?![\w-])", re.IGNORECASE)

NOT_READY = ("The upscaler is not downloaded yet. Download it once under Settings, Model Chain: "
             "MOSS Ref Fast.")
NO_PICTURE = "There is no picture in this conversation to upscale yet."
NOT_HERE = "There is no @image.{number} in this conversation."

_RECORD = {
    "id": WORD, "name": WORD, "label": "", "kind": "edit", "family": WORD, "target": TARGET,
    "stitch": False, "guide": "", "prompt": {"mode": "fixed", "text": ""}, "size": None, "loras": [],
    "settings": {}, "sheet": [], "editable": [], "literals": None, "sizes_off": [],
    "resolutions": None, "saved": {}, "created": 0.0, "updated": 0.0}


def record() -> dict:
    """What stands for it wherever a call's macro is looked up (``mc_plus_macros.get``)."""
    return copy.deepcopy(_RECORD)


def is_one(found) -> bool:
    """Whether a macro's record, or a job, is this."""
    return isinstance(found, dict) and found.get("target") == TARGET


def names_in(text) -> bool:
    return AT.search(str(text or "")) is not None


def size_in(words) -> tuple:
    """``(step, rest)``: the size ``words`` start with, as ``@edit.scale`` reads one; ``(None, words)``
    where they start with none."""
    import mc_plus_edit

    return mc_plus_edit.read("scale", str(words or ""))


def size_said(step: dict) -> str:
    """A size as its call says it."""
    import mc_plus_edit

    return mc_plus_edit.said(step)[len("scale "):]


def sized(text) -> str:
    """The size a message gives with ``@upscale``, or a call's words are, as its call says it; ``""``
    where there is none."""
    text = str(text or "")
    for match in AT.finditer(text) if names_in(text) else ():
        step, _ = size_in(re.sub(r"^(?:\s*,?\s*@image\.\d{1,4}(?![\w-]))+", "", text[match.end():], flags=re.IGNORECASE))
        if step is not None:
            return size_said(step)
    if not names_in(text):
        step, rest = size_in(text)
        if step is not None and not re.sub(r"[\s.,!]+", "", rest):
            return size_said(step)
    return ""


def pictures_in(text) -> list:
    """``@image.N`` for each picture ``text`` names with it, in order, each once."""
    found = []
    for match in AT.finditer(str(text or "")):
        if match.group("number"):
            ref = f"@image.{int(match.group('number'))}"
            if ref not in found:
                found.append(ref)
    return found


def bare(text) -> bool:
    """Whether a message is nothing but names."""
    import mc_plus_boxes

    return mc_plus_boxes.bare(text)


def refusal(key, text) -> str:
    """Why a message that names it cannot go, or ``""``."""
    if not names_in(text):
        return ""
    if not upscale.ready():
        return NOT_READY
    import mc_plus

    for ref in pictures_in(text):
        number = int(ref.rsplit(".", 1)[1])
        if not mc_plus.picture_record(key, number):
            return NOT_HERE.format(number=number)
    return ""


def guide(refs=()) -> str:
    """What the model is told with a message that names it. ``refs``: the pictures the
    message says."""
    which = ("The user named " + " ".join(refs) + ": upscale that." if len(refs) == 1 else
             "The user named " + " ".join(refs) + ": upscale each, one call a picture." if refs else
             "Choose the picture the user means from the conversation; when nothing says which, the "
             "newest one. One call a picture.")
    return "\n".join([
        "[@upscale]",
        "It makes a picture of this conversation larger and sharper and changes nothing in it. It "
        "takes no prompt. " + which,
        'Call it in your reply as <macro name="upscale" picture="@image.N"/>. For a picture an '
        'earlier call of this same reply makes, name that call by its place: picture="@step.1".',
        "It makes it four times as wide and tall. Only when the user says a size, write that and nothing "
        'else in the call: <macro name="upscale" picture="@image.N">to 4mp</macro> (how many megapixels it is '
        "to have), or to 2048 wide, or 2x."])


def newest(key) -> str:
    """The newest picture of ``key``'s thread as ``@image.N``, or ``""``."""
    import mc_plus

    numbers = [int(number) for number in mc_plus.state(key)["pictures"].values()]
    return f"@image.{max(numbers)}" if numbers else ""


def capped(picture):
    """``picture`` on white, brought down to :data:`MOST` pixels when it has more."""
    return upscale.capped(upscale.on_white(picture))


BLURRED = ("It was too blurry to be sharp four times as large, so it was made {0} times: the "
           "upscaler only takes away a narrow blur.")


MOST_MADE = MOST * upscale.TIMES ** 2
TOO_MANY = "An upscale makes 16 megapixels at most, so it was made {0} by {1}."
PLAINLY = "SeedVR2 made it {0} by {1}, as large as it can be sharp; from there it was scaled plainly."


def asked_size(picture, words) -> tuple:
    """``(size, note)``: the size a call's ``words`` ask ``picture`` to be made, None where they ask for
    none, and what its card says of it."""
    import mc_plus_edit

    step, _ = size_in(words)
    if step is None:
        return None, ""
    size = mc_plus_edit.scaled_size(picture.size, step)
    if size[0] * size[1] <= MOST_MADE * 1.001:
        return size, ""
    size = mc_plus_edit.scaled_size(picture.size, {"do": "scale", "megapixels": MOST_MADE / 1024 / 1024})
    return size, TOO_MANY.format(*size)


def upscaled(picture, tick=None, say=None, blurred=None, wanted=None):
    """``picture`` four times as large each way, from :func:`capped`: ``tick`` and ``say`` as
    :func:`mc_moss_ref_upscale.enlarged` calls them. ``blurred(words)`` is told when it was too
    soft for that and is made smaller. ``wanted``: the size it is to be instead, which it then always
    is, the last of the way by a plain resize where SeedVR2 cannot be sharp there. The infotext it was made with goes on with it, with the two
    entries Forge's Extras adds."""
    import mc_upscale_blur

    said = str((getattr(picture, "info", None) or {}).get("parameters") or "").rstrip()
    given = capped(picture)
    whole = tuple(side * upscale.TIMES for side in given.size)
    if wanted is None:
        size = mc_upscale_blur.made_at(given, whole, 1.0)
        if size != whole and blurred is not None:
            blurred(BLURRED.format(f"{size[0] / given.width:.2g}"))
    else:
        wanted = tuple(wanted)
        size = mc_upscale_blur.made_at(given, wanted if wanted[0] <= whole[0] and wanted[1] <= whole[1] else whole, 1.0)
    made = upscale.enlarged(given, size, tick, say=say)
    if wanted is not None and made.size != wanted:
        from PIL import Image

        if wanted[0] > made.width * 1.05 and blurred is not None:
            blurred(PLAINLY.format(*made.size))
        made = made.resize(wanted, Image.LANCZOS)
    if said:
        made.info["parameters"] = (f"{said}, Postprocess upscale by: {made.width / picture.width:.4g}, "
                                   f"Postprocess upscaler: {upscale.NAME}")
    return made
