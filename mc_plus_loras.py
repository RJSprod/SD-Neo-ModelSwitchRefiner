"""``@forge.lora``: a Forge LoRA a Conversation+ message adds to a macro, for the thread.

Asked for on 2026-12-11: "lets say i have a macro @krea.realism I should be to specify
lora for it by @forge.lora. That should render a list of lora just like the othe drop
down ... Once i select a lora, it should be applied at default weight". Settled with the
user that day:

* **Written** ``@forge.lora.NAME`` with the LoRA's file name and its extension --
  ``@forge.lora.realism.safetensors`` -- and a name with a space in quotes, which are
  not part of it: ``@forge.lora."this lora".safetensors`` ("Our extension should
  understand that "" are not apart of the real name, just their to maintain syntax").
  The page's list puts the full name in as it is on disk, whatever was typed
  (:func:`references`, :func:`resolve`).
* **Its strength** after it, ``@-0.5``, with or without a space before it ("The lora
  format is to always be followed by an @ symbol to define strength"); without one, the
  LoRA's own *Preferred weight* from its card ("Lets go with lora preferred"), and 0.5
  for a LoRA whose card names none (:data:`DEFAULT_WEIGHT`).
* **Added to the macro, or its strength changed** where the macro has that LoRA already
  ("adding the lora to, or overwritting values in my macro"): only for this thread, on
  every run of the macro in it (:func:`layer`, :func:`merged`), "until i decide to name
  the macro again by name in the conversation. That would be like resetting the macro
  and removing any additions i made in the conversation". A message that names the
  macro starts it again, with the LoRAs that message itself adds.
* **For a Forge macro** -- Krea 2 or MOSS-Image -- and only one its model can load: "I
  cannot load a krea lora for moss for instance". A message that names no macro adds its
  LoRAs to the thread's pin, or to the Forge macro the thread ran last -- "only if last
  was compatible".
* **Only the LoRAs that macro can load are offered** (2026-12-12: "the forge.lora command
  is not respecting my model preset. I should only see lora for the model i am using via
  last macro, or last temp macro, or temp macro being planned. The list should only
  populate compatible lora! forge neo has this with presets"): the page's list is of the
  LoRAs for the macros the message being written goes to (:func:`offered`), judged as
  Forge's extra networks panel shows LoRAs under that model's UI Preset
  (:func:`misfit`), and Send refuses the rest in a sentence that says why, the message
  kept in its box. A LoRA nothing tells about is offered, as the panel shows a card whose
  Preset is Unknown.
* **``@.`` is ``@forge.lora``, written short** (2026-12-27: "typing "@." should be the same
  as @forge.lora"): ``@.realism.safetensors @0.8``. The page's list opens on it and writes
  the long form.
* **A model named after it** -- ``@forge.lora.moss.NAME``, ``@.krea.NAME``, those two alone
  (:data:`MODEL_WORDS`) -- "gives me the ability to override whatever I'm prompting in to
  build a new prompt by referencing a checkpoint that is not the current": the list is of
  that model's LoRAs, and the LoRA goes to a macro of that model (:func:`targets_of_model`),
  which the message then asks for as if it had named it (:func:`macros_asked_for`).
* ``@NAME.update`` saves the macro's last run in the thread into the macro -- its LoRAs
  ("Yes, just the lora", 2026-12-11), and since 2026-12-12 the size its call asked for,
  the settings it changed and a seed it fixed ("all of the settings should be capable of
  being recorded as default by .update"), WanGP's macros too -- and the thread's additions
  to it are then spent; its answer is a line on the status line, never a message to the
  model: :func:`save_last_run`.

The model is told what each one did, in its place in your message (:func:`as_sent`),
and never writes a LoRA itself (:data:`NOTE`). Nothing here logs a LoRA's name with a
path, a prompt or a word of the user's: a LoRA is named as Forge names it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path

logger = logging.getLogger("model_chain")

WORD = "forge.lora"
"""What a message writes after ``@``: ``@forge.lora.NAME``."""

DEFAULT_WEIGHT = 0.5
"""A LoRA's strength when its message names none and its card has no Preferred weight
("or it just applies it at 0.5 as default")."""

MIN_WEIGHT = -10.0
MAX_WEIGHT = 10.0

MAX_NAME = 200
LIST_MAX = 5000
THUMB_SIDE = 128
STORE_DIRNAME = "plus-loras"

KREA2 = "krea2"
MOSS = "moss"
SDXL = "sdxl"
KLEIN = "klein"
QWEN21 = "qwen21"
OTHER = "other"
FAMILY_WORDS = {KREA2: "a Krea 2 LoRA", MOSS: "a MOSS-Image LoRA", SDXL: "an SDXL LoRA",
                KLEIN: "a Flux.2 Klein 9B LoRA", QWEN21: "a Qwen-Image 2.1 LoRA",
                OTHER: "a LoRA for another model"}
FAMILY_LABELS = {KREA2: "Krea 2", MOSS: "MOSS-Image", SDXL: "SDXL", KLEIN: "Flux.2 Klein 9B",
                 QWEN21: "Qwen-Image 2.1", OTHER: "Other"}

PRESET_FAMILY = {"krea": KREA2, "krea2": KREA2, "moss": MOSS, "xl": SDXL, "sdxl": SDXL,
                 "klein": KLEIN, "qwen21": QWEN21}
"""Forge's UI Presets (``modules_forge.presets.PresetArch``) that are a macro family's
model: a card's *SD version* says one of these, or a preset whose LoRA folders hold it.
Forge's ``klein`` preset holds Klein 4B's LoRAs as well as 9B's: a 4B LoRA there is told
apart only by a base model its own file or Civitai names (:data:`BASE_NAMES`)."""

BASE_NAMES = ((KREA2, "Krea 2"), (MOSS, "MOSS Image"), (SDXL, "SDXL"), (KLEIN, "Flux.2 Klein 9B"),
              (QWEN21, "Qwen-Image 2.1"))
"""How a base model is written for each family, in a LoRA's own metadata or Civitai's,
read loosely (:func:`mc_lora_civitai.matches_base_model`)."""

PREVIEW_SUFFIXES = ("png", "jpg", "jpeg", "webp", "gif")
"""A card's picture beside its file, in Forge's order (``find_preview``), less the kinds
no picture reader here opens."""

MODEL_WORDS = {"krea": KREA2, "moss": MOSS}
"""The models a message can name for a LoRA, ``@forge.lora.moss.NAME`` (2026-12-27: "i want
to support moss and krea only right now"), as the macro families they are."""

# "@forge.lora", or "@." with a name right after it: never "@.5", which is a strength, nor
# an "@." with nothing after it.
AT = re.compile(r"(?<![\w@./-])@(?:forge\.lora(?![\w-])|(?=\.[\w\"])(?!\.\d+\.?(?![\w.-])))",
                re.IGNORECASE)
_MODEL = re.compile(r"(%s)\.(?=[^\s@<>.,;:!?])" % "|".join(MODEL_WORDS), re.IGNORECASE)
_QUOTED = re.compile(r'"([^"\n]{1,%d})"(\.[A-Za-z0-9]{1,16}(?![\w]))?' % MAX_NAME)
_TOKEN = re.compile(r'[^\s@"<>]+')
_TRAILING = re.compile(r"[.,;:!?)\]}'*`]+$")
_WEIGHT = re.compile(r"[ \t]*@[ \t]*([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?!\w|\.\d)")

# A full stop after it ends a sentence; a dot and a word would go on with the name.
UPDATE = re.compile(r"(?<![\w@./-])@([a-z0-9][a-z0-9._-]{0,47}?)\.update(?![\w-]|\.\w)", re.IGNORECASE)
"""``@NAME.update`` in a message: save the LoRAs the macro's last run used into it."""

OK = "ok"
UNFINISHED = "unfinished"


class LoraRefused(ValueError):
    """A message's LoRAs that cannot go, with the page's sentence. ``code``: what kind of
    refusal -- ``unknown_macro`` for a name that is no macro's, which the page then sends
    as words."""

    def __init__(self, message: str = "", code: str = "invalid_input"):
        super().__init__(message)
        self.code = code


UNKNOWN_MACRO = "unknown_macro"
WHICH_MACRO = "which_macro"
"""``code`` where a model was named for a LoRA and several of its macros could be meant."""


def saves(name) -> bool:
    """Whether ``@NAME.update`` names a macro to save -- one of yours, or one of a file's
    settings, which is refused in a sentence -- rather than words that happen to read so."""
    import mc_plus

    wanted = str(name or "").strip().lstrip("@").lower()
    return wanted.startswith(mc_plus.OBJECT_MACRO_PREFIX) or mc_plus.resolve(wanted) is not None


# ------------------------------------------------------------------ reading --


@dataclass
class Ref:
    """One ``@forge.lora`` in a message: where it stands, as written, what it names and
    the strength it gives, None for none. ``model``: the macro family it names before the
    LoRA (:data:`MODEL_WORDS`), or ``""``; ``whole`` is then the name with that word still
    on it, for a file called so (:func:`settled`)."""

    start: int
    end: int
    written: str
    name: str = ""
    weight: float | None = None
    status: str = OK
    weight_text: str = ""
    model: str = ""
    whole: str = ""


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def references(text) -> list:
    """Every ``@forge.lora`` in ``text``, in order (:class:`Ref`). A name in quotes is
    the words inside them, and the extension after the closing one; a name without is
    every character up to a space, an ``@`` or a quote, less a mark that ends a
    sentence. ``unfinished`` for one with no name after it."""
    text = str(text or "")
    found = []
    for match in AT.finditer(text):
        start, after = match.start(), match.end()
        if after >= len(text) or text[after] != ".":
            found.append(Ref(start, after, match.group(0), status=UNFINISHED))
            continue
        at = after + 1
        model = _MODEL.match(text, at)
        if model:
            at = model.end()
        quoted = _QUOTED.match(text, at)
        if quoted:
            name = quoted.group(1).strip() + (quoted.group(2) or "")
            end = quoted.end()
        else:
            token = _TOKEN.match(text, at)
            word = token.group(0) if token else ""
            # A mark that ends a sentence is no part of the name -- and, left where it
            # stands, no strength follows it.
            name = _TRAILING.sub("", word)
            end = at + len(name)
            if not name:
                found.append(Ref(start, at, text[start:at], status=UNFINISHED))
                continue
        weight, weight_text = None, ""
        # A strength stands right after the name: "x.safetensors @-0.5",
        # "x.safetensors@0.8".
        strength = _WEIGHT.match(text, end)
        if strength:
            weight = _number(strength.group(1))
            weight_text = strength.group(1)
            end = strength.end()
        name = name.strip()
        found.append(Ref(start, end, text[start:end], name=name, weight=weight,
                         weight_text=weight_text,
                         model=MODEL_WORDS[model.group(1).lower()] if model else "",
                         whole=(model.group(0) if model else "") + name))
    return found


def names_in(text) -> bool:
    """Whether ``text`` has an ``@forge.lora``, or its short ``@.``, in it at all."""
    return AT.search(str(text or "")) is not None


def long_form(text) -> str:
    """``text`` with each LoRA it names written ``@forge.lora.NAME``, whatever way it was
    written and whatever model it named: how the ``@`` history counts one."""
    text = str(text or "")
    out, last = [], 0
    for ref in references(text):
        if ref.status != OK:
            continue
        name = ref.name
        if re.search(r"\s", name):
            stem, ext = os.path.splitext(name)
            name = f'"{stem}"{ext}'
        out.append(text[last:ref.start] + f"@{WORD}.{name}")
        last = ref.end
    out.append(text[last:])
    return "".join(out)


def update_names(text) -> list:
    """The macros ``text`` asks to save with ``@NAME.update``, each once, as written."""
    found = []
    for match in UPDATE.finditer(str(text or "")):
        name = match.group(1).lower()
        if name not in found:
            found.append(name)
    return found


def only_updates(text) -> bool:
    """Whether ``text`` is ``@NAME.update`` and nothing else: what the page saves without
    sending a message."""
    text = str(text or "")
    return bool(update_names(text)) and not UPDATE.sub("", text).strip(" \t\r\n,;.")


def without(text) -> str:
    """``text`` with every ``@forge.lora`` and its strength taken out: a message as a
    macro's draft, and as the macros it names are read."""
    text = str(text or "")
    refs = references(text)
    if not refs:
        return text
    out, last = [], 0
    for ref in refs:
        out.append(text[last:ref.start])
        last = ref.end
    out.append(text[last:])
    return re.sub(r"[ \t]{2,}", " ", "".join(out))


# ------------------------------------------------------------ Forge's LoRAs --


def _networks():
    import mc_lora_viewer

    return mc_lora_viewer.forge_networks()


def _entries(networks) -> list:
    return list((getattr(networks, "available_networks", None) or {}).items()) if networks else []


def file_name(entry) -> str:
    """A LoRA's file name, with its extension: what the page lists and a message names."""
    return os.path.basename(str(getattr(entry, "filename", "") or ""))


def tag_name(entry, stem: str) -> str:
    """The name a ``<lora:...>`` tag gives the LoRA, as a card press writes it."""
    import mc_lora_viewer

    return mc_lora_viewer.tag_name(entry, stem)


def _exact(name, entries):
    """``(stem, entry)`` of the LoRA whose file, name or alias is ``name`` whole."""
    wanted = str(name or "").strip().strip('"').replace("\\", "/").rsplit("/", 1)[-1].lower()
    if not wanted:
        return None
    for says in (lambda stem, entry: file_name(entry), lambda stem, entry: stem,
                 lambda stem, entry: getattr(entry, "alias", "") or ""):
        for stem, entry in entries:
            if str(says(stem, entry)).lower() == wanted:
                return str(stem), entry
    return None


def settled(ref: Ref, networks=None) -> Ref:
    """``ref`` as Forge's files say it: a LoRA whose own file name begins with a model's
    word (``krea.realism.safetensors``) is that file and names no model, unless the rest
    is a file too; and a model's word with nothing after it is unfinished."""
    entries = _entries(networks if networks is not None else _networks())
    if ref.model and _exact(ref.whole, entries) and not _exact(ref.name, entries):
        return replace(ref, name=ref.whole, model="")
    if ref.status == OK and not ref.model and ref.name.lower() in MODEL_WORDS \
            and not _exact(ref.name, entries):
        return replace(ref, status=UNFINISHED)
    return ref


def resolve(name, networks=None):
    """``(stem, entry)`` of the LoRA ``name`` means, or None: its file name with its
    extension, ignoring case; its name without one; Forge's alias for it; else the one
    file whose name begins with it ("realism.safetensor"). A folder before the name is
    the file's own, which Forge does not tell LoRAs apart by."""
    wanted = str(name or "").strip().strip('"').replace("\\", "/").rsplit("/", 1)[-1].lower()
    if not wanted:
        return None
    networks = networks if networks is not None else _networks()
    entries = _entries(networks)
    if not entries:
        return None
    whole = _exact(wanted, entries)
    if whole is not None:
        return whole
    started = [(stem, entry) for stem, entry in entries if file_name(entry).lower().startswith(wanted)]
    if len(started) == 1:
        return str(started[0][0]), started[0][1]
    return None


def _roots() -> list:
    try:
        from mc_lora_common import lora_directories

        return [Path(root) for root in lora_directories()]
    except Exception:
        return []


def folder_of(entry, roots=None) -> str:
    """The folder a LoRA is in, under the LoRA folder that holds it, with ``/``: what the
    list shows and searches. Never a path on the machine: ``""`` when it is in no LoRA
    folder, or at the top of one."""
    path = Path(str(getattr(entry, "filename", "") or ""))
    for root in (roots if roots is not None else _roots()):
        try:
            relative = path.parent.resolve().relative_to(Path(root).resolve())
        except (OSError, ValueError):
            continue
        found = relative.as_posix()
        return "" if found == "." else found
    return ""


_card_lock = threading.Lock()
_cards: dict = {}


def card(entry) -> dict:
    """A LoRA's card as Forge keeps it beside its file (``NAME.json``: its user metadata):
    ``{}`` when it has none or it cannot be read. Read again when the file changes."""
    filename = str(getattr(entry, "filename", "") or "")
    if not filename:
        return {}
    path = os.path.splitext(filename)[0] + ".json"
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        return {}
    with _card_lock:
        held = _cards.get(path)
        if held is not None and held[0] == stamp:
            return held[1]
    try:
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        found = {}
    if not isinstance(found, dict):
        found = {}
    with _card_lock:
        if len(_cards) > 20000:
            _cards.clear()
        _cards[path] = (stamp, found)
    return found


def preferred_weight(entry) -> float | None:
    """The card's *Preferred weight*, which a press on the card writes into its tag;
    None when it names none (0 is none to Forge)."""
    try:
        value = float(card(entry).get("preferred weight") or 0)
    except (TypeError, ValueError):
        return None
    return round(value, 3) if value else None


def default_weight(entry) -> float:
    found = preferred_weight(entry)
    return found if found is not None and MIN_WEIGHT <= found <= MAX_WEIGHT else DEFAULT_WEIGHT


def _card_preset(entry) -> str:
    """The UI Preset a LoRA's card names -- Forge's *Preset*, kept as ``sd version`` --
    lower-cased, or ``""`` for none and for Unknown."""
    version = str(card(entry).get("sd version") or "").strip().lower()
    return "" if version in ("", "unknown") else version


def _from_card(entry) -> str:
    version = _card_preset(entry)
    if not version:
        return ""
    return PRESET_FAMILY.get(version, OTHER)


def _from_folders(entry) -> str:
    """The family of the one macro family's UI Preset whose LoRA folders hold it."""
    try:
        import mc_extra_networks_folders as folders

        store = folders.get_store()
        filename = str(getattr(entry, "filename", "") or "")
        held = set()
        for preset in store.presets_in_use():
            family = PRESET_FAMILY.get(folders.architecture_of(preset))
            rules = store.rules(preset, "lora")
            if family and rules and folders.file_allowed(filename, rules):
                held.add(family)
        return held.pop() if len(held) == 1 else ""
    except Exception:
        return ""


def _says_two_one(text: str) -> bool:
    """Whether a base model's words say 2.1: "Qwen-Image" alone is the 20B model before it,
    whose LoRAs Qwen-Image 2.1 does not run, and the loose match would take it for 2.1."""
    return "21" in re.sub(r"[^0-9]", "", str(text or ""))


def _from_words(values) -> str:
    """The family a base model's words name, when they name one alone."""
    try:
        import mc_lora_civitai as civitai
    except Exception:
        return ""
    held = set()
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        for family, words in BASE_NAMES:
            if family == QWEN21 and not _says_two_one(text):
                continue
            if civitai.matches_base_model(text, words):
                held.add(family)
    return held.pop() if len(held) == 1 else ""


def _from_metadata(entry) -> str:
    try:
        import mc_lora_civitai as civitai

        metadata = getattr(entry, "metadata", None) or {}
        values = [value for key, value in metadata.items()
                  if civitai.normalize_key(key) in civitai.LOCAL_BASE_KEYS]
    except Exception:
        return ""
    return _from_words(values)


def _from_library(entry, stem: str) -> str:
    try:
        import mc_lora_details
        import mc_lora_viewer

        item = {"name": stem, "filename": str(getattr(entry, "filename", "") or "")}
        details = mc_lora_details.gather(mc_lora_viewer.lora_page(), stem, item=item,
                                         hash_files=False)
        return _from_words([getattr(record, "base_model", "") for record in
                            details.get("records") or ()])
    except Exception:
        logger.debug("Model Chain: a LoRA's library record could not be read", exc_info=True)
        return ""


def _from_tensors(entry) -> str:
    try:
        import mc_lora_civitai as civitai

        _metadata, names = civitai.read_safetensors_header(Path(str(entry.filename)))
        found = civitai.local_architecture(names)
    except Exception:
        return ""
    return _from_words([found]) if found else ""


def family_of(entry, stem: str = "", deep: bool = False) -> str:
    """The model a LoRA is for, as a macro family: ``krea2``, ``moss``, ``other`` or
    ``""`` when it cannot be told. Its card's *SD version* first -- yours to set --
    then the UI Preset whose LoRA folders hold it, then the base model its own file
    names. ``deep``, for one a message names: LoRA Details' library and the tensors in
    its file too, which take longer."""
    for found in (_from_card(entry), _from_folders(entry), _from_metadata(entry)):
        if found:
            return found
    if deep:
        for found in (_from_library(entry, stem), _from_tensors(entry)):
            if found:
                return found
    return ""


PRESET_OF = {KREA2: "krea", MOSS: "moss", SDXL: "xl", KLEIN: "klein", QWEN21: "qwen21"}
"""Each macro family's UI Preset in Forge Neo (``modules_forge.presets.PresetArch``:
``krea`` is Krea2's, ``moss`` MOSS-Image's, ``xl`` SDXL's, ``klein`` Flux.2 Klein's,
``qwen21`` Qwen-Image 2.1's)."""


def _panel_rules(preset: str):
    """The LoRA folders Forge's extra networks panel shows under ``preset``
    (``mc_extra_networks_filter.rules_for``, LoRA Details' folders for each UI Preset): a
    list of them -- empty where the panel shows none at all -- or None where it shows
    every folder."""
    try:
        import mc_extra_networks_filter as panel

        return panel.rules_for(preset, "lora")
    except Exception:
        logger.debug("Model Chain: the UI Presets' LoRA folders could not be read",
                     exc_info=True)
        return None


def _held_by_another_preset(entry, preset: str) -> str:
    """Another UI Preset whose LoRA folders hold ``entry`` -- the first by name -- or
    ``""``: a LoRA kept in folders only other presets show is theirs."""
    try:
        import mc_extra_networks_folders as folders

        filename = str(getattr(entry, "filename", "") or "")
        if not filename:
            return ""
        store = folders.get_store()
        for other in store.presets_in_use():
            arch = folders.architecture_of(other)
            if arch == preset or PRESET_FAMILY.get(arch) == PRESET_FAMILY.get(preset, "-"):
                continue
            if folders.file_allowed(filename, store.rules(other, "lora")):
                return other
    except Exception:
        logger.debug("Model Chain: the UI Presets' LoRA folders could not be read",
                     exc_info=True)
    return ""


def misfit(entry, family: str, stem: str = "", deep: bool = False) -> str:
    """Why a LoRA cannot go to a macro of ``family``, in a few words, or ``""`` when it
    can -- judged as Forge's extra networks panel shows LoRAs under that model's UI
    Preset (:data:`PRESET_OF`):

    * its card's *Preset* -- yours to set in Forge -- says whose it is, either way;
    * else the LoRA folders the panel shows under that preset (:func:`_panel_rules`): a
      LoRA outside them is not this model's, and where the preset shows every folder, one
      in folders only another preset shows is that preset's;
    * else the model its file names (:func:`family_of`'s last ways): another of the macro
      families is not this one. ``deep`` reads LoRA Details' library and the file's
      tensors too, which take longer, for one a message names.

    A LoRA none of these tells about can go, as the panel shows a card whose Preset is
    Unknown."""
    preset = PRESET_OF.get(family, "")
    named = _card_preset(entry)
    if named:
        if PRESET_FAMILY.get(named, OTHER) == family:
            return ""
        return f"its card's Preset is {named}"
    if preset:
        rules = _panel_rules(preset)
        if rules is not None:
            if not rules:
                return f"the {preset} preset shows no LoRA folders"
            try:
                import mc_extra_networks_folders as folders

                inside = folders.file_allowed(str(getattr(entry, "filename", "") or ""), rules)
            except Exception:
                inside = True
            if inside:
                return ""
            return f"it is not in the LoRA folders the {preset} preset shows"
        other = _held_by_another_preset(entry, preset)
        if other:
            return f"it is in the LoRA folders the {other} preset shows"
    told = _from_metadata(entry)
    if not told and deep:
        told = _from_library(entry, stem) or _from_tensors(entry)
    if told and told != family:
        return "it is " + FAMILY_WORDS.get(told, FAMILY_WORDS[OTHER])
    return ""


def listing(networks=None, roots=None, families=None) -> list:
    """The LoRAs Forge has, for the page's ``@forge.lora.`` list: ``{name, folder,
    weight, family}`` each -- its file name, the folder it is in, its Preferred weight
    (None for none) and the model it is for (``""`` when that cannot be told) -- by
    name. With ``families``, only those a macro of one of them can load
    (:func:`misfit`). Nothing of a path on the machine."""
    networks = networks if networks is not None else _networks()
    roots = roots if roots is not None else _roots()
    families = [family for family in (families or ()) if family]
    found = []
    for stem, entry in _entries(networks):
        name = file_name(entry)
        if not name:
            continue
        if families and all(misfit(entry, family, str(stem)) for family in families):
            continue
        found.append({"name": name, "folder": folder_of(entry, roots),
                      "weight": preferred_weight(entry), "family": family_of(entry, str(stem))})
    found.sort(key=lambda row: (row["name"].casefold(), row["folder"].casefold()))
    return found[:LIST_MAX]


def offered(key, text="", history=(), uploads=(), networks=None, roots=None, model="") -> dict:
    """The ``@forge.lora.`` list for a message being written in ``key``: ``{loras, for,
    note}`` -- the LoRAs the macros it goes to can load (:func:`listing` with their
    families), ``for`` those macros (``{name, family, label}``), and ``note`` the sentence
    Send would refuse a LoRA with where there is no Forge macro to go to, ``loras`` then
    empty. The macros are Send's (:func:`targets_for`): those ``text`` names -- a macro of
    an object it names among them, as the thread keeps it or as Send would make it
    (``mc_plus_objects.planned_macros``) -- else the thread's pin, else the Forge macro
    the thread ran last. ``model``: the word of the model named before the LoRA
    (:data:`MODEL_WORDS`), whose LoRAs these then are; ``for`` is empty where Send would ask
    which of its macros is meant, since one may still be named."""
    import mc_plus
    import mc_plus_macros

    bare = without(text)
    named = [mc_plus_macros.get(name) for name in mc_plus.mentions(bare)]
    named = [record for record in named if record is not None]
    try:
        import mc_plus_objects

        # Never one of yours by name: an object's macro is named object.info, which no
        # macro you save may be.
        named.extend(mc_plus_objects.planned_macros(key, bare, history, uploads))
    except Exception:
        logger.debug("Model Chain: the macros of a message's objects could not be read for "
                     "its LoRAs", exc_info=True)
    pinned = None
    try:
        settings = mc_plus.state(key)
        pinned = mc_plus_macros.get(settings["pin"]) if settings.get("pin") else None
    except Exception:
        logger.debug("Model Chain: a thread's pin could not be read for its LoRAs",
                     exc_info=True)
    family = MODEL_WORDS.get(str(model or "").strip().lower(), "")
    try:
        if family:
            targets = targets_of_model(key, family, named, pinned=pinned, history=history)
        else:
            targets = targets_for(key, text, named, last_forge=last_forge(key, history),
                                  pinned=pinned)
    except LoraRefused as refusal:
        if refusal.code != WHICH_MACRO:
            return {"loras": [], "for": [], "note": str(refusal)}
        targets = []
    families = [family] if family else [record.get("family") or "" for record in targets]
    return {"loras": listing(networks, roots, families),
            "for": [{"name": record["name"], "family": record.get("family") or "",
                     "label": _macro_words(record)} for record in targets],
            "note": ""}


def _thumbs_root() -> Path:
    import mc_plus

    return mc_plus.path().parent / STORE_DIRNAME / "pictures"


def picture_file(entry, stem: str = "") -> Path | None:
    """The picture a LoRA's card shows: beside its file, as Forge finds it; else LoRA
    Details' first image of it. None for none."""
    filename = str(getattr(entry, "filename", "") or "")
    if filename:
        base = os.path.splitext(filename)[0]
        for suffix in PREVIEW_SUFFIXES:
            for candidate in (f"{base}.{suffix}", f"{base}.preview.{suffix}"):
                if os.path.isfile(candidate):
                    return Path(candidate)
    try:
        import mc_lora_details
        import mc_lora_images
        import mc_lora_viewer

        item = {"name": stem or file_name(entry), "filename": filename}
        details = mc_lora_details.gather(mc_lora_viewer.lora_page(), item["name"], item=item,
                                         hash_files=False)
        first = details.get("first_image")
        if first:
            found = mc_lora_images.find_local(*first)
            if found is not None and not mc_lora_images.is_video(found):
                return Path(found)
    except Exception:
        logger.debug("Model Chain: a LoRA's first image could not be looked up", exc_info=True)
    return None


def thumbnail(name, networks=None):
    """A small copy of the picture of the LoRA ``name`` names: ``(path, type)`` of a file
    kept for it, or None. Only a LoRA Forge has is ever read."""
    found = resolve(name, networks)
    if found is None:
        return None
    stem, entry = found
    source = picture_file(entry, stem)
    if source is None:
        return None
    try:
        stamp = source.stat()
    except OSError:
        return None
    key = hashlib.sha256(f"{source}|{stamp.st_size}|{stamp.st_mtime_ns}".encode("utf-8")).hexdigest()[:32]
    target = _thumbs_root() / f"{key}.jpg"
    if target.is_file():
        return target, "image/jpeg"
    try:
        from PIL import Image

        with Image.open(source) as opened:
            opened.seek(0)
            picture = opened.convert("RGB")
        picture.thumbnail((THUMB_SIDE, THUMB_SIDE))
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        picture.save(partial, "JPEG", quality=85)
        partial.replace(target)
    except Exception:
        logger.debug("Model Chain: a LoRA's small picture could not be made", exc_info=True)
        return None
    return target, "image/jpeg"


# ------------------------------------------------------------ at Send --


def _quoted_name(name: str) -> str:
    return f'"{name}"'


def _macro_words(record) -> str:
    import mc_plus_macros

    return mc_plus_macros.FAMILIES.get(record.get("family") or "", "another model")


def _refused_for(name: str, why: str, record: dict) -> str:
    return (f"{_quoted_name(name)} cannot go to @{record['name']}, which makes its pictures "
            f"with {_macro_words(record)}: {why}.")


def _forge(record) -> bool:
    import mc_plus

    return isinstance(record, dict) and record.get("target") in mc_plus.FORGE_TARGETS


def last_forge(key, history, family: str = "") -> dict | None:
    """The Forge macro the thread ran last -- of ``family``, when given: the newest reply
    that calls one, its last such call -- a macro of an object's included. None for a
    thread that has called none."""
    import mc_plus
    import mc_plus_macros

    for message in reversed(list(history or ())):
        if getattr(message, "role", "") != "assistant":
            continue
        for call in reversed(mc_plus.calls(getattr(message, "text", "") or "")):
            record = mc_plus_macros.get(call["name"]) or mc_plus.resolve(call["name"])
            if record is None and key is not None:
                try:
                    import mc_plus_objects

                    record = mc_plus_objects.temporary(key, call["name"])
                except Exception:
                    record = None
            if _forge(record) and (not family or record.get("family") == family):
                return record
    return None


def targets_for(key, text, named_records, last_forge=None, pinned=None) -> list:
    """The Forge macros a message's LoRAs go to: those it names; when it names none, the
    thread's pin when that is a Forge macro, else the Forge macro the thread ran last.
    Raises :class:`LoraRefused` for a message that names only macros that are not
    Forge's, or that names none in a thread with no Forge macro to go to."""
    named_records = [record for record in named_records or () if isinstance(record, dict)]
    if named_records:
        forge = [record for record in named_records if _forge(record)]
        if not forge:
            raise LoraRefused(
                f"@forge.lora adds a LoRA to a Forge macro, and @{named_records[0]['name']} makes "
                "its videos in WanGP: name a Krea 2, MOSS-Image, SDXL, Flux.2 Klein 9B or "
                "Qwen-Image 2.1 macro for it.")
        return forge
    for record in (pinned, last_forge):
        if _forge(record):
            return [record]
    raise LoraRefused("Name the macro the LoRA is for, such as @krea.photo: this thread has run "
                      "no Forge macro yet.")


def _model_word(family: str) -> str:
    return next(word for word, each in MODEL_WORDS.items() if each == family)


def targets_of_model(key, family: str, named_records=(), pinned=None, history=()) -> list:
    """The macros a LoRA goes to when its message names a model for it
    (``@forge.lora.moss.NAME``): those of that model the message names; when it names no
    macro at all, the thread's pin if it is that model's, else that model's macro the
    thread ran last, else your one macro of it, else the one your messages used most lately
    (``mc_plus_history``). Raises :class:`LoraRefused` for a message that names only other
    models' macros, for a model you have no macro of, and -- ``WHICH_MACRO`` -- where
    several could be meant and none has been used."""
    import mc_plus_macros

    label = FAMILY_LABELS[family]
    written = f"@{WORD}.{_model_word(family)}"
    named_records = [record for record in named_records or () if isinstance(record, dict)]
    if named_records:
        mine = [record for record in named_records if _forge(record) and record.get("family") == family]
        if not mine:
            raise LoraRefused(f"{written} is for a {label} macro, and this message names "
                              f"@{named_records[0]['name']}: name a {label} macro, or no "
                              "macro.")
        return mine
    if _forge(pinned) and pinned.get("family") == family:
        return [pinned]
    ran = last_forge(key, history, family)
    if ran is not None:
        return [ran]
    mine = [record for record in mc_plus_macros.catalog()
            if _forge(record) and record.get("family") == family]
    if not mine:
        raise LoraRefused(f"{written} needs a {label} macro, and you have none: press "
                          "Macros\u2026 to make one.")
    if len(mine) > 1:
        try:
            import mc_plus_history

            used = mc_plus_history.ranks()["tools"]
        except Exception:
            used = {}
        ranked = [record for record in mine if used.get(str(record["name"]).lower())]
        if not ranked:
            raise LoraRefused(f"Name the {label} macro the LoRA is for, such as "
                              f"@{mine[0]['name']}: you have {len(mine)}, and this thread has run "
                              "none of them.", WHICH_MACRO)
        mine = [max(ranked, key=lambda record: used[str(record["name"]).lower()])]
    return mine


def macros_asked_for(message, records) -> list:
    """Of ``records`` -- every macro there is, the thread's of an object among them -- those
    a message that names none asks for by naming a model for a LoRA (2026-12-27: "to build a
    new prompt by referencing a checkpoint that is not the current"): the macros of those
    models its LoRAs went to at Send."""
    families = {ref.model for ref in references(getattr(message, "text", "")) if ref.model}
    if not families:
        return []
    given = {entry["macro_id"] for entry in entries_of(getattr(message, "loras", None))}
    return [record for record in records
            if record.get("id") in given and record.get("family") in families]


def plan(key, text, *, named_records=(), last_forge=None, pinned=None, networks=None,
         history=()) -> list | None:
    """What a message's ``@forge.lora`` add, read at Send: ``{name, file, weight,
    macro, macro_id}`` for each LoRA and each macro it goes to, in the order written,
    or None for a message that names none. Raises :class:`LoraRefused` with the page's
    sentence -- a LoRA Forge does not have, a strength outside -10 to 10, one whose
    model is not the macro's, or no Forge macro to go to. One with a model before its name
    goes to that model's macro (:func:`targets_of_model`, which reads ``history``)."""
    if not names_in(text):
        return None
    refs = references(text)
    if not refs:
        return None
    networks = networks if networks is not None else _networks()
    refs = [settled(ref, networks) for ref in refs]
    for ref in refs:
        if ref.status == UNFINISHED:
            raise LoraRefused("Choose a LoRA after @forge.lora. -- type @forge.lora. to list "
                              "Forge's LoRAs.")
    goes = {}
    for model in dict.fromkeys(ref.model for ref in refs):
        goes[model] = (targets_of_model(key, model, named_records, pinned=pinned, history=history)
                       if model else
                       targets_for(key, text, named_records, last_forge=last_forge, pinned=pinned))
    if networks is None:
        raise LoraRefused("Forge's LoRAs could not be read, so @forge.lora cannot add one.")
    found = []
    for ref in refs:
        resolved = resolve(ref.name, networks)
        if resolved is None:
            try:
                import mc_lora_viewer

                mc_lora_viewer.resolve([os.path.splitext(ref.name)[0]], networks)
            except Exception:
                pass
            resolved = resolve(ref.name, networks)
        if resolved is None:
            raise LoraRefused(f"Forge has no LoRA named {_quoted_name(ref.name[:120])}. Type "
                              "@forge.lora. to choose one.")
        stem, entry = resolved
        weight = ref.weight if ref.weight is not None else default_weight(entry)
        if not MIN_WEIGHT <= weight <= MAX_WEIGHT:
            raise LoraRefused(f"{_quoted_name(file_name(entry))}: a LoRA's strength is from "
                              f"{MIN_WEIGHT:g} to {MAX_WEIGHT:g}.")
        targets = goes[ref.model]
        why = [misfit(entry, record.get("family") or "", stem, deep=True) for record in targets]
        fits = [record for record, said in zip(targets, why) if not said]
        if not fits:
            raise LoraRefused(_refused_for(file_name(entry), why[0], targets[0]))
        for record in fits:
            found.append({"name": tag_name(entry, stem), "file": file_name(entry),
                          "weight": round(float(weight), 3), "macro": record["name"],
                          "macro_id": record["id"]})
    logger.info("Model Chain: Conversation+ message adds %d LoRA(s) to %s", len(refs),
                ", ".join(sorted({_logged(entry["macro"]) for entry in found})))
    return found


def _logged(name) -> str:
    import mc_plus

    return "@" + mc_plus.logged(name)


# --------------------------------------------------------- the thread's layer --


def entries_of(raw) -> list:
    """A message's kept LoRAs, as they are read back: each ``{name, file, weight, macro,
    macro_id}`` with a name, a macro and a strength in range."""
    kept = []
    for entry in raw or ():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()[:MAX_NAME]
        macro_id = str(entry.get("macro_id") or "").strip()[:64]
        try:
            weight = round(float(entry.get("weight")), 3)
        except (TypeError, ValueError):
            continue
        if not name or not macro_id or not MIN_WEIGHT <= weight <= MAX_WEIGHT:
            continue
        kept.append({"name": name, "file": str(entry.get("file") or name)[:MAX_NAME],
                     "weight": weight, "macro": str(entry.get("macro") or "")[:96],
                     "macro_id": macro_id})
    return kept


def _named_ids(key, message, catalog) -> set:
    """The ids of the macros a message names -- a macro of an object's included -- read
    against ``catalog``, once for the whole thread."""
    import mc_plus

    found = set()
    if getattr(message, "compare", None) or getattr(message, "boxes", None):
        # @lora.compare names a macro to look at its LoRAs, never to start it again.
        return found
    if mc_plus._inspects(message):
        # Nor does a message that looks at notes run one.
        return found
    text = without(getattr(message, "text", "") or "")
    for match in mc_plus.MENTION.finditer(text):
        name = match.group(1).lower().rstrip(".")
        if name.split(".", 1)[0] in mc_plus.RESERVED:
            continue
        record = mc_plus.resolve(name, catalog)
        if record is not None:
            found.add(record["id"])
    if key is not None and ("@object" in text.lower() or getattr(message, "objects", None)):
        try:
            import mc_plus_objects

            for name in mc_plus_objects.named_macros(text, getattr(message, "objects", None)):
                record = mc_plus_objects.temporary(key, name)
                if record is not None:
                    found.add(record["id"])
        except Exception:
            pass
    return found


def _digest(text) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:24]


def _cut(users: list, marker) -> int:
    """How many of the thread's messages of yours a saved macro's marker spends: those
    up to the one that was the newest when it was saved, found by its words."""
    if not isinstance(marker, dict):
        return 0
    try:
        count = int(marker.get("count") or 0)
    except (TypeError, ValueError):
        count = 0
    digest = str(marker.get("digest") or "")
    if 0 < count <= len(users) and _digest(users[count - 1].text) == digest:
        return count
    for index in range(len(users) - 1, -1, -1):
        if digest and _digest(users[index].text) == digest:
            return index + 1
    return min(max(count, 0), len(users))


def same(one: dict, other: dict, networks=None) -> bool:
    """Whether two LoRA entries are the same LoRA: the same file, as Forge resolves each
    name, else the same name."""
    first = _identity(one, networks)
    second = _identity(other, networks)
    return bool(first) and first == second


def _identity(entry: dict, networks=None) -> str:
    for name in (entry.get("file"), entry.get("name")):
        if not name:
            continue
        found = resolve(name, networks) if networks is not False else None
        if found is not None:
            return os.path.normcase(str(getattr(found[1], "filename", "") or found[0]))
    return str(entry.get("file") or entry.get("name") or "").strip().lower()


def layer(key, history, networks=None) -> dict:
    """The LoRAs the thread's messages add to each Forge macro, as the thread stands at
    the end of ``history``: ``{macro_id: [{name, file, weight}]}``, in the order first
    added, a LoRA added again taking its new strength. A message that names the macro
    starts its list again before adding its own; ``@NAME.update`` spends what came
    before it (:func:`save_last_run`)."""
    import mc_plus

    history = list(history or ())
    users = [message for message in history if getattr(message, "role", "") == "user"]
    if not any(getattr(message, "loras", None) for message in users):
        return {}
    cleared = mc_plus.lora_cleared(key) if key is not None else {}
    cuts = {macro_id: _cut(users, marker) for macro_id, marker in cleared.items()}
    catalog = None
    found: dict = {}
    for index, message in enumerate(users):
        entries = entries_of(getattr(message, "loras", None))
        if found or entries:
            if catalog is None:
                import mc_plus_macros

                catalog = mc_plus_macros.catalog()
                if key is not None:
                    try:
                        import mc_plus_objects

                        catalog = catalog + mc_plus_objects.temporaries(key)
                    except Exception:
                        pass
            for macro_id in _named_ids(key, message, catalog):
                found.pop(macro_id, None)
        for entry in entries:
            macro_id = entry["macro_id"]
            if index < cuts.get(macro_id, 0):
                continue
            kept = found.setdefault(macro_id, [])
            added = {"name": entry["name"], "file": entry["file"], "weight": entry["weight"]}
            for at, held in enumerate(kept):
                if same(held, added, networks):
                    kept[at] = added
                    break
            else:
                kept.append(added)
    return {macro_id: entries for macro_id, entries in found.items() if entries}


def merged(own, added, networks=None) -> list:
    """``own`` -- a macro's LoRAs -- with ``added`` put in: a LoRA it has takes the added
    strength, where it stands; one it has not goes at the end. ``{name, weight}`` each,
    as a macro keeps them."""
    result = [{"name": str(item.get("name") or ""), "weight": float(item.get("weight", 1.0))}
              for item in own or () if isinstance(item, dict) and item.get("name")]
    for entry in added or ():
        fresh = {"name": entry["name"], "weight": float(entry["weight"])}
        for at, held in enumerate(result):
            if same(held, entry, networks):
                result[at] = {"name": held["name"], "weight": fresh["weight"]}
                break
        else:
            result.append(fresh)
    return result


def chosen_for(key, macro_id) -> list | None:
    """The LoRAs chosen for a macro in ``key``'s thread (:func:`mc_plus.choose_loras`),
    ``{name, file, weight}`` each, or None where it runs its own. Never raises."""
    if key is None:
        return None
    try:
        import mc_plus

        found = mc_plus.lora_set(key, macro_id)
    except Exception:
        logger.debug("Model Chain: a thread's chosen LoRAs could not be read", exc_info=True)
        return None
    if found is None:
        return None
    kept = []
    for entry in found["loras"]:
        if not isinstance(entry, dict) or not str(entry.get("name") or "").strip():
            continue
        try:
            weight = round(float(entry.get("weight")), 3)
        except (TypeError, ValueError):
            continue
        if MIN_WEIGHT <= weight <= MAX_WEIGHT:
            name = str(entry["name"]).strip()[:MAX_NAME]
            kept.append({"name": name, "file": str(entry.get("file") or name)[:MAX_NAME],
                         "weight": weight})
    return kept


def running(key, record, history, networks=None) -> list:
    """The LoRAs a Forge macro runs with in ``key``'s thread now, ``{name, weight}`` each:
    those chosen for it there (:func:`chosen_for`), else its own -- with what the thread's
    ``@forge.lora`` have added since put in."""
    base = chosen_for(key, record.get("id"))
    if base is None:
        base = record.get("loras") or []
    added = layer(key, history, networks).get(record.get("id")) or []
    return merged(base, added, networks)


def spent_marker(history) -> dict:
    """Where the thread's ``@forge.lora`` are spent up to, as it stands (:func:`_cut`)."""
    users = [message for message in history or () if getattr(message, "role", "") == "user"]
    return {"count": len(users), "digest": _digest(users[-1].text) if users else ""}


def words(entries) -> str:
    """``realism.safetensors -0.5, detail.safetensors 0.8``: LoRAs as a card and a status
    line say them."""
    return ", ".join(f"{entry.get('file') or entry.get('name')} {float(entry['weight']):g}"
                     for entry in entries or ())


# -------------------------------------------------------- as every prompt sends --


def as_sent(key, history) -> list:
    """``history`` as every prompt of a Conversation+ thread sends it: each
    ``@forge.lora`` of a message of yours said in its place as what it did -- ``[LoRA
    realism.safetensors at -0.5, added to @krea.photo for this conversation]`` -- each
    ``@lora.compare`` as what the page showed for it, and each ``@NAME.update`` as nothing
    to act on. Copies; never raises."""
    history = list(history or ())
    try:
        import mc_plus

        if not history or not mc_plus.is_plus(key):
            return history
    except Exception:
        return history
    shown = []
    for message in history:
        text = str(getattr(message, "text", "") or "")
        compared = getattr(message, "compare", None)
        opened = getattr(message, "boxes", None)
        if getattr(message, "role", "") != "user" or not (names_in(text) or compared or opened):
            shown.append(message)
            continue
        try:
            if compared:
                import mc_plus_compare

                text = mc_plus_compare.labelled(text)
            if opened:
                import mc_plus_boxes

                text = mc_plus_boxes.labelled(text)
            entries = entries_of(getattr(message, "loras", None))
            copied = copy.copy(message)
            copied.versions = list(message.versions)
            copied.text = _labelled(text, entries)
            shown.append(copied)
        except Exception:
            logger.debug("Model Chain: a message's LoRAs were not put in their place",
                         exc_info=True)
            shown.append(message)
    return shown


def _labelled(text: str, entries: list) -> str:
    refs = references(text)
    out, last = [], 0
    for ref in refs:
        out.append(text[last:ref.start])
        name = ref.name.lower()
        # The file, or -- for one whose own name begins with a model's word -- the whole.
        mine = next((held for held in ([entry for entry in entries if each and (
            entry["file"].lower() == each or entry["name"].lower() == each
            or entry["file"].lower().startswith(each))]
            for each in dict.fromkeys((name, ref.whole.lower()))) if held), [])
        if mine:
            macros = ", ".join(f"@{entry['macro']}" for entry in mine if entry["macro"])
            out.append(f"[LoRA {mine[0]['file']} at {mine[0]['weight']:g}, added to "
                       f"{macros or 'a macro'} for this conversation]")
        else:
            out.append(f"[LoRA {ref.name or 'with no name'}]")
        last = ref.end
    out.append(text[last:])
    return "".join(out)


NOTE = (
    "[LoRAs]\n"
    "A [LoRA FILE at W, added to @MACRO for this conversation] in a message is a LoRA the "
    "user added to that macro with @forge.lora: every run of the macro in this conversation "
    "uses it, until the user names the macro again. A [LoRA compare] in a message is a panel "
    "the page showed under your reply, where the user chose the LoRAs of a macro. The "
    "extension applies them for you: never write a LoRA or a <lora:...> tag in a call or a "
    "prompt."
)
"""What a Conversation+ thread's system prompt says about ``@forge.lora``: the same in
every prompt, so llama-server's cache of one serves the next."""


# ------------------------------------------------------------ @NAME.update --


def current_setup(key, record, history, *, last_run=None, networks=None, extra=None) -> dict:
    """What ``record`` runs now in ``key``'s thread, as ``@NAME.update`` saves it into the
    macro and ``.new`` into a new one (:mod:`mc_plus_new`): ``{changes, said, loras, ran}``
    -- the changes to make (``size``, ``loras``, ``saved``), the words for them, the LoRAs
    or None where they are not saved, and whether it has run here. Raises
    :class:`LoraRefused` for more LoRAs than a macro keeps.

    What its last run here used, as it ran (2026-12-11: "that should update the macro to
    the last run") -- the size the call asked for, the LoRAs it ran with, every other
    setting the call changed, and its seed where a call fixed one, for that run or the
    thread ("save it only when that run's seed was fixed on purpose", so a macro that
    draws a new seed each run goes on doing so; ``seed="new"`` saves a new one each run
    again); the macro's own LoRAs with the thread's when it has not run here. LoRAs chosen
    for it since that run (:mod:`mc_plus_compare`) are what it runs now, and are taken in
    place of that run's. ``extra``:
    LoRAs the message that saves it adds, ``{name, weight}`` each, put in last
    (2026-12-12: "take a macro from an uploaded attached image and add a lora all in the
    same prompt"). A WanGP macro's LoRAs are its own as it runs them: they are kept.

    ``last_run(macro_id)``: what that run ran with, ``{size, size_asked, size_mode, seed, seed_fixed,
    seed_asked, seed_here, changes, loras}`` (:func:`mc_plus_jobs.last_run`) -- or the list of
    its LoRAs alone -- or None when it has not run in the thread."""
    import mc_plus_macros as macros

    forge = _forge(record)
    ran = last_run(record["id"]) if callable(last_run) else None
    if isinstance(ran, list):
        ran = {"loras": ran}
    loras = None
    chosen = _chosen_since(key, record["id"], ran) if forge else False
    if ran is None or chosen:
        thread_loras = layer(key, history, networks).get(record["id"], []) if forge else []
        if thread_loras or chosen:
            loras = running(key, record, history, networks)
    elif forge and isinstance(ran.get("loras"), list):
        loras = [{"name": str(item["name"]), "weight": float(item["weight"])}
                 for item in ran["loras"] if isinstance(item, dict) and item.get("name")]
    if extra and forge:
        loras = merged(loras if loras is not None else record.get("loras") or [], extra, networks)
    changes = {}
    if loras is not None:
        changes["loras"] = loras
    said = []
    if ran is not None:
        size = ran.get("size")
        if ran.get("size_asked") and isinstance(size, dict):
            # The pixels a reference to video spent on its reference's shape are saved as that.
            by_picture = ran.get("size_mode") == macros.SIZE_PICTURE
            changes["size"] = {"width": int(size["width"]), "height": int(size["height"]),
                               "mode": macros.SIZE_PICTURE if by_picture else macros.SIZE_FIXED}
            said.append(f"{int(size['width'])}x{int(size['height'])}"
                        + (" of area, in its reference's shape" if by_picture else ""))
        saved = dict(record.get("saved") or {})
        for setting, value in (ran.get("changes") or {}).items():
            if setting not in ("size", "seed"):
                saved[setting] = value
                said.append(f"{setting} {value}")
        if ran.get("seed_asked") or ran.get("seed_here"):
            fixed = bool(ran.get("seed_fixed")) and isinstance(ran.get("seed"), int)
            saved["seed"] = int(ran["seed"]) if fixed else -1
            said.append(f"seed {int(ran['seed'])}" if fixed else "a new seed each run")
        if saved != (record.get("saved") or {}):
            changes["saved"] = saved
    return {"changes": changes, "said": said, "loras": loras, "ran": ran is not None}


def _chosen_since(key, macro_id, ran) -> bool:
    """Whether LoRAs were chosen for a macro in the thread after ``ran``, its last run."""
    if key is None:
        return False
    try:
        import mc_plus

        found = mc_plus.lora_set(key, macro_id)
        return found is not None and (ran is None or found["at"] > float(ran.get("at") or 0.0))
    except Exception:
        logger.debug("Model Chain: a thread's chosen LoRAs could not be read", exc_info=True)
        return False


def update_plan(key, record, history, *, last_run=None, networks=None, extra=None) -> dict:
    """What ``@NAME.update`` would save into ``record``, worked out and saved nowhere:
    ``{record, setup}`` (:func:`current_setup`). Raises :class:`LoraRefused` with the status
    line's sentence when there is nothing to save."""
    setup = current_setup(key, record, history, last_run=last_run, networks=networks,
                          extra=extra)
    if not setup["changes"]:
        if not setup["ran"]:
            raise LoraRefused(f"@{record['name']} has not run in this conversation"
                              + (" and has no LoRAs from it" if _forge(record) else "")
                              + ", so there is nothing to save.")
        raise LoraRefused(f"@{record['name']}'s last run here used its own settings, so there is "
                          "nothing to save.")
    return {"record": record, "setup": setup}


def write_update(key, plan: dict, history) -> dict:
    """``plan`` (:func:`update_plan`) saved into its macro, and the thread's LoRA additions
    to it spent. Answers ``{name, loras, said}``; raises :class:`LoraRefused`."""
    import mc_plus
    import mc_plus_macros as macros

    record, setup = plan["record"], plan["setup"]
    changes, loras = setup["changes"], setup["loras"]
    said = list(setup["said"])
    try:
        saved_record = macros.update(record["id"], changes)
    except macros.Refused as refusal:
        raise LoraRefused(str(refusal))
    if loras is not None and key is not None:
        # Its own now: what was chosen for it here goes with what was added.
        mc_plus.clear_loras(key, record["id"], spent_marker(history))
    kept = saved_record.get("loras") or []
    logger.info("Model Chain: Conversation+ saved @%s's last run into it (%s)", saved_record["name"],
                ", ".join(part for part, present in (
                    ("its size", "size" in changes), ("settings", "saved" in changes),
                    (f"{len(kept)} LoRA(s)", "loras" in changes)) if present))
    if loras is not None:
        said.append(f"{len(kept)} LoRA{'' if len(kept) == 1 else 's'}" if kept else "no LoRAs")
    joined = said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]
    sentence = f"@{saved_record['name']} keeps {joined} now" + (f": {words(kept)}." if loras is not None and kept
                                                                 else ".")
    return {"name": saved_record["name"], "loras": kept, "said": sentence}


def save_last_run(key, name, history, *, last_run=None, networks=None) -> dict:
    """``@NAME.update``: what the macro's last run in the thread used saved into the macro
    (:func:`current_setup`), and the thread's LoRA additions to it spent (2026-12-12: "all
    of the settings should be capable of being recorded as default by .update"). With
    LoRAs in the same message it is :func:`mc_plus_new.save_message`'s. Answers ``{name,
    loras, said}``; raises :class:`LoraRefused` with the status line's sentence."""
    import mc_plus

    wanted = str(name or "").strip().lstrip("@").lower()
    if wanted.startswith(mc_plus.OBJECT_MACRO_PREFIX):
        raise LoraRefused(f"@{wanted} is a macro of a file's settings, for this conversation "
                          f"alone: it cannot be saved into. @{wanted}.new saves it as a new macro.")
    record = mc_plus.resolve(wanted)
    if record is None:
        raise LoraRefused(f"There is no macro called @{wanted}.", UNKNOWN_MACRO)
    plan = update_plan(key, record, history, last_run=last_run, networks=networks)
    return write_update(key, plan, history)
