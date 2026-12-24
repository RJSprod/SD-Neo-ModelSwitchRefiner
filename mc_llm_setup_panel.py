"""LLM Studio's Setup, its Quick switch, and the Download and Move flows.

The design the user approved on 2026-12-06 ("setup mockup approved, build it"):
one model with a file per device, chosen on the fly; **Run on** prices the
device pressed before anything running is stopped ("The new device is checked
before the running server stops"); every download asks which folder; a move
copies, checks, then deletes; and every LLM setting that used to sit on the
Settings page is a control here, writing the same option with the same value.

What is here, in the screen's order:

* **Running** -- one line, what llama-server is doing now.
* **Run on** -- a tile per device from :func:`mc_llm_setup.devices`, each with
  its memory and the file it runs (:mod:`mc_llm_device_files`, or the library's
  recommendation). Pressing one prices it (:func:`price`) and shows the plan;
  **Switch** records it and starts it the way Load does (:func:`switch`). A
  refusal records nothing and offers what the refusal allows: *Switch when
  WanGP is idle* records without starting, *Start once at N tokens* starts the
  required context smaller, once.
* **Model** -- the model by group, the file each device runs, Change… with the
  tier picker, Download with its folder, and *A file of your own…*.
* **Context**, **Prompt writers**, **Sharing the cards** and **Advanced**.
* Beside them **Model folders** (Move…) and **Loaded now** (Unload).

Two modules it reads are optional: :mod:`mc_llm_library` (folders, groups,
tiers, downloads and moves) and :mod:`mc_llm_device_files` (the file each
device runs). Both are imported when used and never at import time, and without
either the Setup does what the old one did: the catalogue's backbones one to a
group, downloads into today's folder, no moves.

Nothing here logs a path, a file of the user's or a prompt (CLAUDE.md).
"""
from __future__ import annotations

import functools
import importlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr

import mc_broker
import mc_card_queue
import mc_llm_files
import mc_llm_paths
import mc_llm_roles
import mc_llm_ui as ui

logger = logging.getLogger("model_chain")

_GB = 1024 ** 3
_MB = 1024 ** 2

PREF_WEIGHTS = "llm_weights_on_card"
"""Setup -> Advanced -> Weights on the card, in the preferences file."""

OWN = "own"
"""The model chooser's value for *A file of your own…*."""

AUTOMATIC = "auto"
"""Required context's value for *Automatic: whatever fits*."""

POLL_SECONDS = 0.5
"""How often a waiting press reads what the work it started is doing."""

CARD, SYCL, PROCESSOR = "card", "sycl", "cpu"

WEIGHTS = (
    ("auto", "Automatic"),
    ("all", "All, or do not start"),
    ("experts", "Every expert in RAM"),
    ("none", "None, compute only"),
)
"""Weights on the card, and the four entries a card used to have in the device
list: Mixed Aggressive, GPU / VRAM Only, Mixed Minimum, Mixed Conservative."""

_PREFIX_OF = {"auto": "mixed_aggressive", "all": "gpu", "experts": "minimum",
              "none": "mixed_conservative"}

WIDE = ("NVIDIA", "GeForce", "(R)", "(TM)", "®", "™", "Graphics")
"""Words a device's driver name carries that its tile does not need."""


# --------------------------------------------------------------------------- #
# Optional modules and the Settings page's values
# --------------------------------------------------------------------------- #


def _optional(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        logger.debug("Model Chain: %s is not available", name, exc_info=True)
        return None


def library():
    """:mod:`mc_llm_library`, or None where it is not installed."""
    return _optional("mc_llm_library")


def device_files():
    """:mod:`mc_llm_device_files`, or None where it is not installed."""
    return _optional("mc_llm_device_files")


def option(name: str, default):
    return mc_broker.option(name, default)


def chosen(name: str, table, default: str) -> str:
    """A choice on the Settings page as its value, whether a value or a label is stored."""
    return mc_broker.resolve(mc_broker.option(name, default), table, default)


def flag(name: str, default: bool) -> bool:
    value = mc_broker.option(name, default)
    if isinstance(value, str):
        return value.strip().casefold() in ("true", "1", "yes", "on")
    return bool(value)


def number(name: str, default: float) -> float:
    try:
        return float(mc_broker.option(name, default))
    except (TypeError, ValueError):
        return float(default)


def write_option(name: str, value) -> str:
    """Write one Settings value -- the value, never its label. "" when saved."""
    try:
        from modules import shared

        shared.opts.set(name, value)
        shared.opts.save(shared.config_filename)
    except Exception:
        logger.warning("Model Chain: a Setup choice could not be saved", exc_info=True)
        return ui.notice("That choice could not be saved. The console says why.", "error")
    return ""


def _short(name) -> str:
    text = str(name or "")
    for word in WIDE:
        text = text.replace(word, " ")
    return " ".join(text.split())


def _tokens_short(tokens: int) -> str:
    """1,048,576 as 1M and 131,072 as 128K, the way the plan's notes say it."""
    tokens = int(tokens or 0)
    if tokens >= 1024 * 1024:
        return f"{tokens / (1024 * 1024):g}M"
    if tokens >= 1024:
        return f"{tokens // 1024}K"
    return str(tokens)


def _same_file(first, second) -> bool:
    if not first or not second:
        return False
    try:
        return os.path.normcase(str(Path(first).resolve())) == os.path.normcase(
            str(Path(second).resolve()))
    except (OSError, ValueError):
        return str(first) == str(second)


# --------------------------------------------------------------------------- #
# Places: the devices, one tile each
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Place:
    """One device as Run on shows it: a card, the Intel GPU, or the processor.

    ``token`` is the device without how a card holds its weights (``card:0``,
    ``sycl:0``, ``cpu``) -- :func:`mc_llm_device_files.place_of`'s spelling.
    ``device`` is the entry that names it in :func:`mc_llm_setup.devices`.
    """

    token: str
    name: str
    memory: str
    kind: str
    index: int
    total_bytes: int
    device: object = field(compare=False, repr=False, default=None)


def place_of(token) -> str:
    """``gpu:0``, ``mixed_aggressive:0`` and ``minimum:0`` are all ``card:0``;
    ``sycl:1`` is itself and ``cpu:-1`` is ``cpu``. :func:`mc_llm_device_files.place_of`
    spells it the same way, and is asked when it is there."""
    files = device_files()
    if files is not None and hasattr(files, "place_of"):
        try:
            return str(files.place_of(token) or "")
        except Exception:
            logger.debug("Model Chain: could not read a device's place", exc_info=True)
    text = str(token or "").strip().casefold()
    if not text:
        return ""
    kind, _, index = text.partition(":")
    if not index:
        kind, index = "", kind
    if kind == SYCL:
        try:
            return f"{SYCL}:{int(index)}"
        except ValueError:
            return ""
    if kind == PROCESSOR or index == PROCESSOR:
        return PROCESSOR
    try:
        number_ = int(index)
    except ValueError:
        return ""
    return PROCESSOR if number_ < 0 else f"{CARD}:{number_}"


def _kind(token: str) -> str:
    return token.partition(":")[0] if token != PROCESSOR else PROCESSOR


def places(refresh: bool = False) -> list[Place]:
    """Every device once, in the order the device list has them."""
    import mc_llm_setup

    try:
        found = list(mc_llm_setup.devices(refresh=refresh))
    except Exception:
        logger.warning("Model Chain: the devices could not be listed", exc_info=True)
        return []
    chosen_: dict[str, object] = {}
    for device in found:
        try:
            token = place_of(mc_llm_setup.device_token(device))
        except Exception:
            continue
        if not token:
            continue
        held = chosen_.get(token)
        # The entry that holds the weights names a card: its mixed entries are
        # how Weights on the card is spelt, not other devices.
        if held is None or (getattr(held, "mixed", False) and not getattr(device, "mixed", False)
                            and not mc_llm_setup.is_minimum_device(device)):
            chosen_[token] = device
    return [_place(token, device) for token, device in chosen_.items()]


def _place(token: str, device) -> Place:
    kind = _kind(token)
    index = -1 if kind == PROCESSOR else int(token.partition(":")[2] or 0)
    if kind == CARD:
        total = int(getattr(device, "memory_total_mb", 0) or 0) * _MB
        name = _short(getattr(device, "name", "")) or f"Card {index}"
        memory = f"{round(total / _GB)} GB VRAM"
    elif kind == SYCL:
        total = int(getattr(device, "shared_limit_mb", 0) or getattr(
            device, "memory_total_mb", 0) or 0) * _MB
        name = _short(getattr(device, "name", "")) or "Intel GPU"
        memory = "Uses system RAM"
    else:
        total = 0
        name, memory = "Processor", "System RAM"
    return Place(token, name, memory, kind, index, total, device)


def place_for(token) -> Place | None:
    wanted = place_of(token) if token else ""
    for place in places():
        if place.token == wanted:
            return place
    return None


def current_place(configuration=None) -> str:
    """The place the installation is recorded on."""
    import mc_llm_runtime

    configuration = configuration or mc_llm_runtime.config()
    if getattr(configuration, "uses_sycl_compute", False):
        return f"{SYCL}:{int(configuration.gpu_index)}"
    if (str(configuration.device or "").casefold() == "none"
            or str(configuration.mode or "") == PROCESSOR):
        return PROCESSOR
    return f"{CARD}:{int(configuration.gpu_index)}"


def weights() -> str:
    """Weights on the card: chosen, or read off how the recorded card is used."""
    import mc_llm_state

    stored = str(mc_llm_state.preferences().get(PREF_WEIGHTS) or "")
    if stored in _PREFIX_OF:
        return stored
    try:
        import mc_llm_runtime
        import mc_llm_studio

        recorded = mc_llm_studio._recorded_token(mc_llm_runtime.config())
    except Exception:
        return "auto"
    prefix = recorded.partition(":")[0]
    return {value: key for key, value in _PREFIX_OF.items()}.get(prefix, "auto")


def variant(place: Place, chosen_weights: str | None = None):
    """The device entry ``place`` runs as: a card as Weights on the card says."""
    import mc_llm_setup

    if place.kind != CARD:
        return place.device
    prefix = _PREFIX_OF.get(chosen_weights or weights(), "mixed_aggressive")
    try:
        found = mc_llm_setup.device_for_token(f"{prefix}:{place.index}",
                                              mc_llm_setup.devices())
    except Exception:
        found = None
    return found if found is not None else place.device


def device_token(place: Place) -> str:
    """The device list's token for ``place`` -- what the file table is asked by."""
    import mc_llm_setup

    try:
        return mc_llm_setup.device_token(place.device)
    except Exception:
        return place.token


# --------------------------------------------------------------------------- #
# Models: groups, files, and the file a device runs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FileChoice:
    """One file a device can run: a catalogue tier, or a file of the user's own."""

    value: str
    tier: str
    device_bytes: int = 0
    download_bytes: int = 0
    shared_bytes: int = 0
    path: Path | None = None
    projector: Path | None = None
    folder: str = ""

    @property
    def installed(self) -> bool:
        return self.path is not None


@dataclass(frozen=True)
class Group:
    group: str
    label: str
    vision: bool
    tiers: tuple

    def find(self, value: str) -> FileChoice | None:
        for tier in self.tiers:
            if tier.value == value or _same_file(tier.path, value):
                return tier
        return None


def folder_path(model) -> Path | None:
    """The folder a library model is in. The library hands a model's folder as a
    path (``LibraryModel.folder``); a :class:`mc_llm_library.Folder` is read too."""
    folder = getattr(model, "folder", None)
    folder = getattr(folder, "path", folder)
    return Path(folder) if folder else None


def folder_name(folder) -> str:
    """A model folder as the Setup names it: its label in the library's list
    ("Today's folder", "D:\\Models"), else its path."""
    if not folder:
        return ""
    label = str(getattr(folder, "label", "") or "")
    if label:
        return label
    path = getattr(folder, "path", folder)
    lib = library()
    if lib is not None:
        try:
            for listed in lib.folders():
                if _same_file(listed.path, path):
                    return str(listed.label)
        except Exception:
            logger.debug("Model Chain: the model folders could not be read", exc_info=True)
    return str(path)


def _folder_label(path) -> str:
    """The folder ``path`` is in, named as :func:`folder_name` names it."""
    lib = library()
    finder = getattr(lib, "folder_of", None) if lib is not None else None
    if finder is not None:
        try:
            folder = finder(path)
            if folder:
                return folder_name(folder)
        except Exception:
            logger.debug("Model Chain: could not tell which folder a model is in",
                         exc_info=True)
    return str(Path(path).parent) if path else ""


def _from_tier(tier) -> FileChoice:
    found = getattr(tier, "installed", None)
    path = projector = None
    folder = ""
    if found is not None and found is not False and found is not True:
        path = Path(found.path) if getattr(found, "path", None) else None
        projector = Path(found.projector) if getattr(found, "projector", None) else None
        folder = folder_name(folder_path(found))
    return FileChoice(str(tier.managed_id), str(tier.tier), int(tier.device_bytes or 0),
                      int(tier.download_bytes or 0), int(tier.shared_bytes or 0),
                      path, projector, folder)


def groups() -> list[Group]:
    """Every model as the chooser lists it: the library's groups, else the catalogue's."""
    lib = library()
    if lib is not None:
        try:
            return [Group(str(found.group), str(found.label), bool(found.vision),
                          tuple(_from_tier(tier) for tier in found.tiers))
                    for found in lib.groups()]
        except Exception:
            logger.warning("Model Chain: the model library could not be read", exc_info=True)
    return _catalogue_groups()


def _catalogue_groups() -> list[Group]:
    """Without the library, each catalogue backbone is a model with one file."""
    managed = _optional("mc_llm_managed_models")
    if managed is None:
        return []
    try:
        entries = list(managed.catalogue())
    except Exception:
        logger.debug("Model Chain: the catalogue could not be read", exc_info=True)
        return []
    found = []
    for entry in entries:
        try:
            bundle = managed.installed(entry.identifier)
        except Exception:
            bundle = None
        size = int(getattr(getattr(entry, "model", None), "size", 0) or 0)
        choice = FileChoice(entry.identifier, entry.label, size, size, 0,
                            Path(bundle.model) if bundle is not None else None,
                            Path(bundle.mmproj) if getattr(bundle, "mmproj", None) else None,
                            str(Path(bundle.model).parent) if bundle is not None else "")
        found.append(Group(entry.identifier, entry.label, bool(entry.multimodal), (choice,)))
    return found


def group_named(name: str) -> Group | None:
    for found in groups():
        if found.group == name:
            return found
    return None


def current_group(configuration=None) -> str:
    """The group the recorded model belongs to, or :data:`OWN` for a file of one's own."""
    import mc_llm_runtime

    configuration = configuration or mc_llm_runtime.config()
    model = getattr(configuration, "model", None)
    if model is None:
        return ""
    for found in groups():
        if found.find(str(model)) is not None:
            return found.group
        managed_id = getattr(configuration, "managed_id", "")
        if managed_id and any(tier.value == managed_id for tier in found.tiers):
            return found.group
    return OWN


def file_for(group: Group, place: Place) -> FileChoice | None:
    """The file ``place`` runs for ``group``: chosen, recommended, else the first."""
    if group is None or not group.tiers:
        return None
    token = device_token(place)
    files = device_files()
    if files is not None:
        try:
            value = str(files.file_for(group.group, token) or "")
        except Exception:
            logger.debug("Model Chain: could not read the file a device runs", exc_info=True)
            value = ""
        found = group.find(value) if value else None
        if found is not None:
            return found
        if value and files.is_path(value):
            path = Path(value)
            return FileChoice(value, path.name, path=path, folder=_folder_label(path))
    lib = library()
    if lib is not None:
        try:
            system = place.kind != CARD
            value = lib.recommended_tier(group.group, vram_bytes=None if system
                                         else place.total_bytes or None, system=system)
            found = group.find(str(value or ""))
            if found is not None:
                return found
        except Exception:
            logger.debug("Model Chain: no tier could be recommended", exc_info=True)
    return group.tiers[0]


def own_file(configuration=None) -> FileChoice | None:
    """The recorded model as a file of the user's own."""
    import mc_llm_runtime

    configuration = configuration or mc_llm_runtime.config()
    if configuration.model is None:
        return None
    path = Path(configuration.model)
    return FileChoice(str(path), path.name, path=path, projector=configuration.mmproj,
                      folder=_folder_label(path))


def choice_for(place: Place, group_name: str | None = None) -> FileChoice | None:
    """What ``place`` would run of the chosen model."""
    import mc_llm_runtime

    configuration = mc_llm_runtime.config()
    name = current_group(configuration) if group_name is None else group_name
    if name == OWN or not name:
        return own_file(configuration)
    found = group_named(name)
    return file_for(found, place) if found is not None else own_file(configuration)


def model_label(configuration=None) -> str:
    """The recorded model as the running line names it: model · tier."""
    import mc_llm_runtime

    configuration = configuration or mc_llm_runtime.config()
    if configuration.model is None:
        return "no model"
    for found in groups():
        tier = found.find(str(configuration.model))
        if tier is not None:
            return f"{found.label} · {tier.tier}"
    lib = library()
    if lib is not None:
        try:
            for model in lib.models():
                if _same_file(model.path, configuration.model):
                    return str(model.label)
        except Exception:
            logger.debug("Model Chain: the library's models could not be read", exc_info=True)
    return Path(configuration.model).name


# --------------------------------------------------------------------------- #
# Pricing a device: the plan under Run on
# --------------------------------------------------------------------------- #


@dataclass
class Price:
    """What starting ``choice`` on ``place`` would take, priced and not started.

    ``refusal`` is the :class:`mc_llm_runtime.ContextRefused` a start would
    raise; ``note`` says why there is no price at all (a file not downloaded, a
    runtime not set up). Nothing running is stopped to find any of this out.
    """

    place: Place
    choice: FileChoice | None
    configuration: object = None
    negotiation: object = None
    refusal: object = None
    note: str = ""
    card_bytes: int = 0
    ram_bytes: int = 0
    disk_bytes: int = 0
    context: int = 0
    estimate: object = None
    """What the device holds, part by part: the negotiation's estimate, or for
    the processor :func:`_host_estimate` -- the runtime's counts device memory,
    and a processor has none."""
    vision_bytes: int = 0
    ram_detail: str = ""
    blocks_bytes: int = 0
    """Of ``ram_bytes``, whole blocks a partial offload left in system RAM."""
    speed: object = None
    """:class:`mc_llm_runtime.FullSpeed` on a card: the longest length that runs
    with every expert and MTP on it. None elsewhere, or when it cannot be read."""


def _device_fields(place: Place, device, base) -> dict:
    """The recorded fields a switch to ``device`` writes, as :func:`mc_llm_setup.record` does."""
    import mc_llm_setup

    name = str(getattr(device, "name", "") or "")
    if place.kind == PROCESSOR:
        return {"device": "none", "gpu_layers": "0", "mode": PROCESSOR,
                "compute_backend": "cpu", "expert_minimum": False}
    if place.kind == SYCL:
        return {"device": f"SYCL{place.index}", "gpu_layers": "all", "mode": "gpu",
                "compute_backend": "sycl", "gpu_index": place.index, "gpu_name": name,
                "gpu_uuid": str(getattr(device, "uuid", "") or ""), "expert_minimum": False}
    same_card = (getattr(base, "uses_cuda_compute", False)
                 and int(base.gpu_index) == place.index
                 and str(base.device or "").upper().startswith("CUDA"))
    return {"device": base.device if same_card else f"CUDA{place.index}",
            "gpu_layers": "0" if getattr(device, "mixed", False) else "all",
            "mode": str(getattr(device, "mode", "gpu") or "gpu"), "compute_backend": "cuda",
            "gpu_index": place.index, "gpu_uuid": str(getattr(device, "uuid", "") or ""),
            "gpu_name": name, "expert_minimum": bool(mc_llm_setup.is_minimum_device(device))}


def candidate(place: Place, choice: FileChoice | None, chosen_weights: str | None = None):
    """The configuration a switch to ``place`` running ``choice`` would record."""
    import mc_llm_model_settings
    import mc_llm_runtime
    import mc_llm_setup
    import mc_llm_state

    base = mc_llm_runtime.config()
    device = variant(place, chosen_weights)
    fields = _device_fields(place, device, base)
    try:
        import mc_llm_runtime_components

        build = mc_llm_setup.runtime_families().get(
            mc_llm_runtime_components.runtime_component_id(device))
    except Exception:
        build = None
    if build is not None and place.kind != PROCESSOR:
        fields["runtime"] = Path(build)
    if choice is not None and choice.path is not None and not _same_file(choice.path,
                                                                         base.model):
        fields.update(model=Path(choice.path), mmproj=choice.projector)
        kept = mc_llm_model_settings.settings_for(choice.path, profile=base.profile,
                                                  prefs=mc_llm_state.preferences())
        fields.update(context_mode=kept.context_mode, kv_type_k=kept.cache_type_k,
                      kv_type_v=kept.cache_type_v)
        if kept.context is not None:
            fields["context_size"] = int(kept.context)
    return mc_llm_runtime._replaced(base, **fields)


def _projector_wanted(configuration) -> bool:
    import mc_llm_vision

    return (configuration.mmproj is not None
            and chosen(mc_llm_vision.OPT_PROJECTOR, mc_llm_vision.PROJECTOR_MODES,
                       mc_llm_vision.PROJECTOR_ALWAYS) == mc_llm_vision.PROJECTOR_ALWAYS)


def _negotiate(configuration, **kwargs):
    import mc_llm_runtime

    return mc_llm_runtime.negotiate(configuration, **kwargs)


def _ram_refusal(configuration, negotiated, **kwargs):
    import mc_llm_runtime

    return mc_llm_runtime.ram_refusal(configuration, negotiated, **kwargs)


def _host_estimate(configuration, placement):
    """A processor placement's footprint in system RAM: weights, cache, working.

    The runtime's estimate counts device memory, and for a placement on no
    device every figure in it is zero; the plan has to say what the processor
    holds instead (the mockup's "weights · cache · working · vision"). Priced as
    the same placement with every block on a device, which is the same bytes in
    the other pool. None when the file cannot be sized.
    """
    import dataclasses

    import mc_llm_context

    if configuration is None or getattr(configuration, "model", None) is None:
        return None
    try:
        whole = dataclasses.replace(placement, on_gpu=True,
                                    gpu_layers=mc_llm_context.ALL_LAYERS,
                                    cpu_expert_layers=mc_llm_context.NO_EXPERTS, uma=False)
        return mc_llm_context.estimate(configuration.model, whole)
    except Exception:
        logger.debug("Model Chain: a processor placement could not be sized", exc_info=True)
        return None


def _blocks_in_ram(configuration, placement) -> int:
    """Weights a card placement leaves in system RAM besides moved experts.

    Whole blocks a partial offload leaves behind, or every block under *None,
    compute only*: the weights of every block on the card, less what this
    placement puts there, by the estimate's own arithmetic so the card's row
    and this one add up to the file. Zero for every block on the card.
    """
    import dataclasses

    import mc_gguf
    import mc_llm_context

    if (configuration is None or getattr(configuration, "model", None) is None
            or placement is None or getattr(placement, "uma", False)):
        return 0
    layers = getattr(placement, "gpu_layers", mc_llm_context.ALL_LAYERS)
    if getattr(placement, "on_gpu", True) and layers == mc_llm_context.ALL_LAYERS:
        return 0
    try:
        described = mc_gguf.describe(configuration.model)
        if described is None:
            return 0
        whole = dataclasses.replace(placement, on_gpu=True,
                                    gpu_layers=mc_llm_context.ALL_LAYERS)
        return max(int(mc_llm_context.weights_bytes(described, whole))
                   - int(mc_llm_context.weights_bytes(described, placement)), 0)
    except Exception:
        logger.debug("Model Chain: the blocks left in system RAM could not be sized",
                     exc_info=True)
        return 0


def _ram_detail(configuration, placement, experts: int, blocks: int) -> str:
    """What the card's "In system RAM" row holds, in the mockup's words."""
    import mc_gguf
    import mc_llm_context

    said = []
    if experts:
        moved = int(getattr(placement, "cpu_expert_layers", mc_llm_context.NO_EXPERTS))
        count = 0
        if moved > 0:
            try:
                described = mc_gguf.describe(configuration.model)
                count = int(getattr(described, "block_count", 0) or 0)
            except Exception:
                count = 0
        if moved == mc_llm_context.ALL_EXPERTS or (count and moved >= count):
            said.append("every expert")
        elif count:
            said.append(f"{round(100 * moved / count)}% of the experts")
        else:
            said.append("experts")
    if blocks:
        said.append(f"whole blocks {blocks / _GB:.1f}")
    return " · ".join(said)


def price(place: Place, choice: FileChoice | None) -> Price:
    """Price ``choice`` on ``place`` the way a start would, moving nothing."""
    import mc_llm_runtime

    if choice is not None and not choice.installed:
        return Price(place, choice, note="download")
    try:
        configuration = candidate(place, choice)
        ours = 0
        if place.kind == CARD and mc_llm_runtime.runtime.running():
            # What the card's free reading counts as the running server's: the
            # bytes it would give back, as a start would count them.
            ours = int(mc_llm_runtime.runtime.counted_bytes(card=place.index) or 0)
        vision = _projector_wanted(configuration)
        negotiated = _negotiate(configuration, reclaim=False, already_ours=ours, vision=vision)
        refusal = negotiated.refusal
        if refusal is None:
            held = (int(mc_llm_runtime.runtime.host_ram_bytes() or 0)
                    if mc_llm_runtime.runtime.running() else 0)
            refusal = _ram_refusal(configuration, negotiated, held=held, already_ours=ours)
    except mc_llm_runtime.NotConfigured:
        return Price(place, choice, note="setup")
    except Exception as exc:
        logger.warning("Model Chain: a device could not be priced", exc_info=True)
        return Price(place, choice, note=ui.failure(exc))
    placement = negotiated.placement
    estimate = negotiated.estimate
    if place.kind == PROCESSOR:
        estimate = _host_estimate(configuration, placement) or estimate
    projector = int(mc_llm_runtime.projector_bytes(configuration, vision) or 0)
    card = int(getattr(estimate, "total_bytes", 0) or 0) + projector
    ram, detail, blocks = 0, "", 0
    if place.kind == CARD:
        # In system RAM: the experts the placement moved off the card, and any
        # whole blocks it left there.
        try:
            experts = int(mc_llm_runtime.experts_in_ram_bytes(configuration, placement) or 0)
        except Exception:
            experts = 0
        blocks = _blocks_in_ram(configuration, placement)
        ram = experts + blocks
        detail = _ram_detail(configuration, placement, experts, blocks)
    # Read from disk as it is used: the shared n-gram table a file keeps apart.
    disk = int(getattr(choice, "shared_bytes", 0) or 0) if choice is not None else 0
    speed = _full_speed(configuration, ours, vision) if place.kind == CARD else None
    return Price(place, choice, configuration, negotiated, refusal, "", card_bytes=card,
                 ram_bytes=ram, disk_bytes=disk,
                 context=int(getattr(placement, "context", 0) or 0), estimate=estimate,
                 vision_bytes=projector, ram_detail=detail, blocks_bytes=blocks, speed=speed)


def _full_speed(configuration, ours: int = 0, vision: bool = False):
    """:func:`mc_llm_runtime.full_speed` for the Setup: None rather than a failure."""
    import mc_llm_runtime

    try:
        return mc_llm_runtime.full_speed(configuration, already_ours=int(ours or 0),
                                         vision=bool(vision))
    except Exception:
        logger.debug("Model Chain: the full-speed length could not be priced", exc_info=True)
        return None


def _running_speed(place: Place, configuration):
    """The full-speed answer for the card the running server is on, its own bytes
    counted as free -- what a start there would count."""
    import mc_llm_runtime

    if place.kind != CARD:
        return None
    try:
        ours = int(mc_llm_runtime.runtime.counted_bytes(card=place.index) or 0)
    except Exception:
        ours = 0
    return _full_speed(configuration, ours, _projector_wanted(configuration))


@dataclass
class Plan:
    """What the Setup and the Quick switch say about one device."""

    place: Place | None
    choice: FileChoice | None
    price: Price | None
    title: str = ""
    rows: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    current: bool = False
    downloadable: bool = False
    switchable: bool = False
    refusal: object = None
    other_file: bool = False
    recorded: bool = False
    """The device and file already recorded, with nothing running: Start, not Switch."""
    speed: object = None
    """:class:`mc_llm_runtime.FullSpeed` for a card, or None."""

    @property
    def speed_offered(self) -> int:
        """The full-speed length Use offers: only when the required length is
        longer, so the start moves experts or leaves MTP off; else 0."""
        speed = self.speed
        if speed is None or self.place is None or self.place.kind != CARD:
            return 0
        tokens = int(getattr(speed, "context", 0) or 0)
        wanted = int(getattr(speed, "required", 0) or 0)
        return tokens if 0 < tokens < wanted else 0

    @property
    def refusal_kind(self) -> str:
        return str(getattr(self.refusal, "kind", "") or "") if self.refusal is not None else ""

    @property
    def fits_at(self) -> int:
        return int(getattr(self.refusal, "fits_at", 0) or 0) if self.refusal is not None else 0

    @property
    def once_offered(self) -> bool:
        kind = self.refusal_kind
        return self.fits_at > 0 and kind in ("ram", "card")


def is_current(place: Place, choice: FileChoice | None, configuration=None) -> bool:
    import mc_llm_runtime

    configuration = configuration or mc_llm_runtime.config()
    if current_place(configuration) != place.token:
        return False
    return choice is None or _same_file(choice.path, configuration.model)


def plan(place_token, group_name: str | None = None) -> Plan:
    """Price the device ``place_token`` names and say it in the mockup's words."""
    import mc_llm_runtime

    place = place_for(place_token) if place_token else None
    if place is None:
        return Plan(None, None, None, title="Choose a device.")
    configuration = mc_llm_runtime.config()
    choice = choice_for(place, group_name)
    running = mc_llm_runtime.runtime.running()
    current = is_current(place, choice, configuration)
    other_file = (choice is not None and configuration.model is not None
                  and not _same_file(choice.path, configuration.model))
    if choice is not None and not choice.installed:
        size = ui.gigabytes(choice.download_bytes) if choice.download_bytes else ""
        return Plan(place, choice, None,
                    title=f"{choice.tier} is not downloaded yet",
                    notes=[f"The {place.name} runs {choice.tier}"
                           + (f", a {size} download." if size else ".")],
                    downloadable=True, other_file=other_file)
    if current and running:
        speed = _running_speed(place, configuration)
        return Plan(place, choice, None, title=f"Running on the {place.name} now",
                    notes=_speed_notes(speed, configuration, group_name), current=True,
                    speed=speed)
    found = price(place, choice)
    if found.note == "setup":
        return Plan(place, choice, found, title="Nothing to run yet",
                    notes=["Choose a model under Model first."])
    if found.note:
        return Plan(place, choice, found, title="Could not be priced", notes=[found.note])
    advice = _speed_notes(found.speed, found.configuration, group_name)
    if found.refusal is not None:
        return Plan(place, choice, found, title=_refusal_title(found.refusal, place),
                    notes=[*_refusal_notes(found.refusal, place), *advice],
                    refusal=found.refusal, other_file=other_file, speed=found.speed)
    return Plan(place, choice, found, title=_fits_title(found), rows=_rows(found),
                notes=[*_notes(found), *advice], switchable=True,
                other_file=other_file and not current, recorded=current, speed=found.speed)


def _full_speed_keeps(speed) -> str:
    """What full speed keeps on the card, as the notes say it."""
    if not getattr(speed, "draft", False):
        return "every expert"
    return f"every expert and {getattr(speed, 'draft_name', 'MTP')}"


def _speed_notes(speed, configuration, group_name: str | None = None) -> list:
    """Full speed in the Setup's words: the longest length that keeps every
    expert (and MTP) on the card, and, when the required one is longer, what
    the weights would have to come under and a smaller file of the model that
    does. Nothing where there is no answer."""
    if speed is None:
        return []
    kept = _full_speed_keeps(speed)
    tokens = int(speed.context or 0)
    wanted = int(speed.required or 0)
    if not tokens:
        line = (f"Full speed ({kept} on the card) fits at no length with this file.")
    elif wanted and tokens >= wanted:
        line = (f"Full speed: {kept} on the card up to {tokens:,} tokens, so the required "
                f"{wanted:,} runs at full speed.")
    elif wanted:
        line = (f"Full speed: {kept} on the card up to {tokens:,} tokens. At the required "
                f"{wanted:,}, experts move to system RAM"
                + (f" or {getattr(speed, 'draft_name', 'MTP')} is left off"
                   if getattr(speed, "draft", False) else "")
                + ", and replies are slower.")
    else:
        line = f"Full speed: {kept} on the card up to {tokens:,} tokens."
    notes = [line]
    if getattr(speed, "short", False) and int(speed.weights_bytes or 0):
        room = int(speed.weights_room or 0)
        target = int(speed.target or 0)
        if room > 0:
            notes.append(f"For {target:,} tokens at full speed the weights must come under "
                         f"{room / _GB:.1f} GB; this file's are "
                         f"{speed.weights_bytes / _GB:.1f} GB.")
        else:
            notes.append(f"At {target:,} tokens the cache alone leaves no room on this card "
                         f"for the weights at full speed, whatever the file.")
        for tier, tokens in _smaller_files(configuration, group_name, speed):
            notes.append(f"{tier}, a smaller file of this model, runs "
                         + (f"the required {tokens:,} tokens" if tokens >= target
                            else f"up to {tokens:,} tokens")
                         + " at full speed here.")
    return notes


def _smaller_files(configuration, group_name: str | None, speed) -> list:
    """Smaller files of the model that run longer at full speed than this one,
    as ``(tier, tokens)``: the largest that runs any longer (the least given up
    in quality for the gain), and, when it is another, the largest that runs
    the required length. Empty when none does, or the model has no files to
    choose from (a file of the user's own)."""
    if configuration is None or speed is None or not getattr(speed, "rooms", ()):
        return []
    try:
        name = current_group(configuration) if group_name is None else group_name
        found = group_named(name) if name and name != OWN else None
    except Exception:
        found = None
    if found is None:
        return []
    projector = 0
    mmproj = getattr(configuration, "mmproj", None)
    if mmproj is not None:
        try:
            projector = Path(mmproj).stat().st_size
        except OSError:
            projector = 0
    mine = int(getattr(speed, "weights_bytes", 0) or 0)
    gains = []
    for tier in found.tiers:
        weights = int(tier.device_bytes or 0) - projector
        if weights <= 0 or (mine and weights >= mine) or _same_file(tier.path,
                                                                     configuration.model):
            continue
        tokens = speed.reach(weights)
        if tokens > int(speed.context or 0):
            gains.append((weights, str(tier.tier), tokens))
    if not gains:
        return []
    largest = max(gains)
    named = [(largest[1], largest[2])]
    target = int(getattr(speed, "target", 0) or 0)
    reaching = [gain for gain in gains if gain[2] >= target]
    if reaching and largest[2] < target:
        whole = max(reaching)
        named.append((whole[1], whole[2]))
    return named


def _fits_title(found: Price) -> str:
    where = ("in system RAM" if found.place.kind != CARD
             else f"on the {found.place.name}")
    title = f"{found.context:,} tokens fit {where}"
    if found.place.kind == CARD and getattr(found.negotiation, "degraded", False):
        title += ", just"
    return title


def _rows(found: Price) -> list:
    estimate = found.estimate if found.estimate is not None else getattr(
        found.negotiation, "estimate", None)
    parts = []
    if estimate is not None:
        cache = int(getattr(estimate, "kv_bytes", 0) or 0) + int(
            getattr(estimate, "state_bytes", 0) or 0)
        named = {"cache": f"cache {cache / _GB:.1f}",
                 "weights": f"weights {int(getattr(estimate, 'weights_bytes', 0) or 0) / _GB:.1f}",
                 "working": f"working {int(getattr(estimate, 'compute_bytes', 0) or 0) / _GB:.1f}"}
        # The mockup's order: the cache first on a card, where it is what a
        # long context costs, and the weights first where everything shares RAM.
        order = (("cache", "weights", "working") if found.place.kind == CARD
                 else ("weights", "cache", "working"))
        parts = [named[name] for name in order]
        if found.vision_bytes:
            parts.append(f"vision {found.vision_bytes / _GB:.1f}")
    if found.place.kind == CARD:
        rows = [("On the card", ui.gigabytes(found.card_bytes), " · ".join(parts))]
        if found.ram_bytes:
            rows.append(("In system RAM", ui.gigabytes(found.ram_bytes),
                         found.ram_detail or "experts"))
    else:
        label = (f"Shared with the {found.place.name}" if found.place.kind == SYCL
                 else "In system RAM")
        rows = [(label, ui.gigabytes(found.card_bytes), " · ".join(parts)),
                ("Free RAM needed", ui.gigabytes(found.card_bytes + found.ram_bytes),
                 f"plus the {mc_broker.ram_reserve_bytes() / _GB:.0f} GB always kept free")]
    if found.disk_bytes:
        rows.append(("Read from disk as it is used", ui.gigabytes(found.disk_bytes),
                     "the n-gram table; spare RAM caches it, nothing is set aside"))
    return rows


def _notes(found: Price) -> list:
    notes = list(getattr(found.negotiation, "notes", ()) or ())
    if found.place.kind == SYCL:
        notes.append("Checked against free RAM when it starts, with WanGP and the image model "
                     "counted. The first start compiles llama.cpp's kernels, which takes "
                     "minutes.")
    elif found.place.kind == PROCESSOR:
        notes.append("The processor is the fallback: any GPU runs the same file faster.")
    return notes


def _refusal_title(refusal, place: Place) -> str:
    kind = str(getattr(refusal, "kind", "") or "")
    if kind == "wangp":
        return f"Not switched: WanGP is using the {place.name}"
    if kind == "ram":
        return "Not switched: not enough free system RAM"
    return f"Not switched: the {place.name} has no room for it"


def _refusal_notes(refusal, place: Place) -> list:
    import mc_llm_runtime

    notes = [str(refusal)]
    if mc_llm_runtime.runtime.running():
        notes.append(f"The {_running_place_name()} server keeps running.")
    else:
        notes.append("Nothing was stopped.")
    fits_at = int(getattr(refusal, "fits_at", 0) or 0)
    if fits_at and str(getattr(refusal, "kind", "")) in ("ram", "card"):
        required = int(getattr(refusal, "required", 0) or 0)
        notes.append(f"Once only: the next start asks for {required:,} tokens again. A "
                     f"conversation longer than that leaves out its oldest part until the full "
                     f"length is back.")
    return notes


def _running_place_name() -> str:
    import mc_llm_runtime

    found = place_for(current_place(mc_llm_runtime.config()))
    return found.name if found is not None else "running"


def plan_html(found: Plan, compact: bool = False) -> str:
    """The plan as the Setup draws it; ``compact`` for the Quick switch's one line."""
    kind = ("refused" if found.refusal is not None else "download" if found.downloadable
            else "current" if found.current else "fits" if found.switchable else "note")
    if compact:
        return _compact_html(found, kind)
    rows = "".join(
        f'<div class="mc-llm-setup-plan-row"><span class="mc-llm-setup-plan-label">'
        f'{ui.escape(label)}</span><span class="mc-llm-setup-plan-amount">{ui.escape(amount)}'
        f'</span><span class="mc-llm-setup-plan-detail">{ui.escape(detail)}</span></div>'
        for label, amount, detail in found.rows)
    notes = "".join(f'<p class="mc-llm-setup-plan-note">{ui.escape(note)}</p>'
                    for note in found.notes)
    if found.other_file and not found.current:
        notes += ('<p class="mc-llm-setup-plan-note">Another file, so this conversation is read '
                  'again there from the start: minutes for a long one.</p>')
    return (f'<div class="mc-llm-setup-plan" data-kind="{kind}">'
            f'<div class="mc-llm-setup-plan-title">{ui.escape(found.title)}</div>'
            f'{rows}{notes}</div>')


def _compact_html(found: Plan, kind: str) -> str:
    if found.refusal is not None:
        line = str(found.refusal)
        title = found.title.replace("Not switched: ", "")
    elif found.downloadable:
        title, line = found.title, ""
    elif found.current:
        title, line = "Running here now", ""
    elif found.price is not None and found.switchable:
        title = found.title
        line = f"{ui.gigabytes(found.price.card_bytes)} " + (
            "on the card" if found.place.kind == CARD else "in system RAM")
        if found.price.ram_bytes and found.place.kind == CARD:
            line += f", {ui.gigabytes(found.price.ram_bytes)} " + (
                "in system RAM" if found.price.blocks_bytes else "of experts in system RAM")
    else:
        title, line = found.title, " ".join(found.notes)
    extra = ""
    if found.other_file and not found.current:
        extra = ('<p class="mc-llm-setup-plan-note">Another file, so this conversation is read '
                 'again there from the start: minutes for a long one.</p>')
    return (f'<div class="mc-llm-setup-plan mc-llm-setup-plan-compact" data-kind="{kind}">'
            f'<div class="mc-llm-setup-plan-title">{ui.escape(title)}</div>'
            + (f'<p class="mc-llm-setup-plan-note">{ui.escape(line)}</p>' if line else "")
            + f'{extra}</div>')


# --------------------------------------------------------------------------- #
# Switching: price, record, start; put the records back on a refusal
# --------------------------------------------------------------------------- #


@dataclass
class Outcome:
    ok: bool
    message: str
    refusal: object = None


def _state_file() -> Path:
    return mc_llm_paths.app_paths().state_file


def _snapshot() -> bytes | None:
    try:
        return _state_file().read_bytes()
    except OSError:
        return None


def _restore(saved: bytes | None) -> None:
    """Put the state file back as it was before a switch began."""
    path = _state_file()
    try:
        if saved is None:
            path.unlink(missing_ok=True)
            return
        temporary = path.with_name(path.name + ".restoring")
        temporary.write_bytes(saved)
        os.replace(temporary, path)
    except OSError:
        logger.warning("Model Chain: the previous LLM setup could not be put back",
                       exc_info=True)


def _build_for(device, say=None) -> Path:
    """The llama.cpp build ``device`` runs on, downloaded the first time it is needed."""
    import mc_llm_runtime
    import mc_llm_runtime_components
    import mc_llm_setup

    recorded = mc_llm_setup.recorded_runtime()
    if getattr(device, "is_cpu", False) and recorded is not None:
        return Path(recorded)
    wanted = mc_llm_runtime_components.runtime_component_id(device)
    found = mc_llm_setup.runtime_families().get(wanted)
    if found is not None:
        return Path(found)
    if recorded is not None and not mc_llm_setup.family_in(Path(recorded).parent):
        # An unmarked build from before the family marker: left alone, as
        # mc_llm_setup.record leaves it.
        return Path(recorded)
    if recorded is None:
        detected = mc_llm_setup.detect()
        if detected is not None and mc_llm_setup.family_in(Path(detected).parent) in ("", wanted):
            return Path(detected)
    (say or (lambda _text: None))("Downloading llama.cpp's build for this device…")
    if recorded is None:
        # The first build of all goes where the installation keeps its runtime.
        for found_runtime in mc_llm_runtime.registry.all():
            found_runtime.stop()
    return Path(mc_llm_setup.download(device, on_status=say))


def _record_model(choice: FileChoice) -> None:
    """Record ``choice`` as LLM Studio's model, as the model sheet's chooser does."""
    import mc_llm_studio
    from prompt_master.inference import model_choice

    model_choice.choose(mc_llm_paths.app_paths(), Path(choice.path),
                        Path(choice.projector) if choice.projector else None)
    mc_llm_studio._follow_managed(Path(choice.path))


def _start(progress=None, cancel=None) -> None:
    """Start what is recorded, as Load does, saying what a wait for WanGP says."""
    import mc_llm_runtime
    import mc_llm_studio

    caption = (mc_llm_studio._update_caption()
               or f"Starting llama-server…{mc_llm_studio._compiling_suffix()}")
    failed: list = []

    def run():
        try:
            mc_llm_runtime.runtime.client(cancel=cancel)
        except BaseException as exc:  # handed to the waiting press below
            failed.append(exc)

    worker = threading.Thread(target=run, name="mc-llm-setup-start", daemon=True)
    worker.start()
    while worker.is_alive():
        if progress is not None:
            try:
                progress(0, desc=getattr(mc_llm_runtime.runtime, "waiting", "") or caption)
            except Exception:
                logger.debug("Model Chain: the start's progress could not be shown",
                             exc_info=True)
        worker.join(POLL_SECONDS)
    if failed:
        raise failed[0]


def switch(place_token, *, record_only: bool = False, once: int = 0, progress=None,
           cancel=None, group_name: str | None = None) -> Outcome:
    """Move LLM Studio's model to ``place_token``: price, record, start.

    The device is priced first and a refusal records nothing. Then the device,
    its build and the file it runs are recorded and started the way Load starts
    them; a start that refuses anyway (the room went in between) or fails puts
    the previous records back. ``record_only`` is *Switch when WanGP is idle*:
    recorded, not started, so the next request waits for WanGP by itself.
    ``once`` is *Start once at N tokens*.
    """
    import mc_llm_model_settings
    import mc_llm_runtime
    import mc_llm_setup

    place = place_for(place_token)
    if place is None:
        return Outcome(False, ui.notice("That device is not here any more. Rescan and "
                                        "choose again.", "warn"))
    choice = choice_for(place, group_name)
    if choice is not None and not choice.installed:
        return Outcome(False, ui.notice(f"{choice.tier} is not downloaded yet. Download it "
                                        f"first.", "warn"))
    working = busy()
    if working:
        return Outcome(False, ui.notice(
            f"The LLM is busy ({working}). Switching would take the weights out from under "
            f"it: press again when it has finished. Nothing was changed.", "warn"))
    if not record_only and not once:
        found = price(place, choice)
        if found.refusal is not None:
            return Outcome(False, _refused(found.refusal, place), found.refusal)
        if found.note and found.note != "setup":
            return Outcome(False, ui.notice(found.note, "error"))
    saved = _snapshot()
    say = (lambda text: progress(0, desc=text)) if progress is not None else None
    model = Path(choice.path) if choice is not None and choice.path is not None else None
    try:
        device = variant(place)
        mc_llm_setup.record(_build_for(device, say), device)
        configuration = mc_llm_runtime.config()
        if model is not None and not _same_file(model, configuration.model):
            _record_model(choice)
        if once and model is not None:
            mc_llm_model_settings.start_once(model, int(once))
    except Exception as exc:
        _restore(saved)
        logger.warning("Model Chain: a switch could not be recorded: %s", type(exc).__name__)
        return Outcome(False, ui.notice(ui.failure(exc), "error"))
    if record_only:
        _remember_file(place, choice, group_name)
        logger.info("Model Chain: LLM Studio — switch recorded to start once WanGP is idle")
        return Outcome(True, ui.notice(
            f"Recorded. The next message waits until WanGP is idle, then starts on the "
            f"{place.name}."))
    try:
        _start(progress, cancel)
    except mc_llm_runtime.ContextRefused as exc:
        _restore(saved)
        if once and model is not None:
            mc_llm_model_settings.clear_once(model)
        return Outcome(False, _refused(exc, place), exc)
    except Exception as exc:
        _restore(saved)
        if once and model is not None:
            mc_llm_model_settings.clear_once(model)
        # The kind alone: the runtime's own lines say why a start failed, and an
        # error's words can name a file of the user's.
        logger.warning("Model Chain: a switch could not start: %s", type(exc).__name__)
        return Outcome(False, ui.notice(f"{ui.failure(exc)} The previous setup is recorded "
                                        f"again.", "error"))
    # Kept only once it ran: a start that failed leaves the device on the file
    # it was on, as it leaves the records.
    _remember_file(place, choice, group_name)
    logger.info("Model Chain: LLM Studio — switched to the %s", place.name)
    return Outcome(True, running_line())


def busy() -> str:
    """What the LLM is doing right now, or "".

    A reply being written holds the broker as an LLM workload, and a switch
    records a new device or file that the next start replaces the server with:
    refused meanwhile, as a backbone switch always was
    (``mc_llm_managed_models.Busy``), so the weights are never taken out from
    under a running request. Never raises: a broker that cannot be read is no
    reason to refuse.
    """
    try:
        running = mc_broker.active()
    except Exception:
        return ""
    if running is None or getattr(running, "family", None) != mc_broker.FAMILY_LLM:
        return ""
    return str(getattr(running, "label", "") or "a request")


def _remember_file(place: Place, choice: FileChoice | None, group_name=None) -> None:
    """Keep the file a switch ran as the one ``place`` runs for its model."""
    files = device_files()
    group_name = group_name or current_group()
    if files is None or choice is None or not group_name or group_name == OWN:
        return
    try:
        files.set_file(group_name, device_token(place), choice.value)
    except Exception:
        logger.debug("Model Chain: the file a device runs could not be kept", exc_info=True)


def _refused(refusal, place: Place) -> str:
    notes = " ".join(_refusal_notes(refusal, place))
    return ui.notice(f"{_refusal_title(refusal, place)}. {notes}", "warn")


LOADING = "The model is being loaded or moved."


def running_line(word: str = "Running") -> str:
    """Running: Qwen4 35B-A3B · UD-IQ4_XS on RTX 3090 · 1,048,576 tokens.

    ``word`` is the Quick switch's *Loaded*. Never raises: a line that cannot
    be read says so, and the tab around it is still drawn.
    """
    import mc_llm_runtime

    try:
        with mc_llm_runtime.glancing() as held:
            said = _running_line(word)
            return _line("waiting", LOADING) if held() else said
    except Exception:
        logger.debug("Model Chain: the running line could not be read", exc_info=True)
        return _line("idle", "The LLM's state could not be read. The console says why.")


def _running_line(word: str) -> str:
    import mc_llm_runtime

    runtime = mc_llm_runtime.runtime
    waiting = str(getattr(runtime, "waiting", "") or "")
    if waiting:
        return _line("waiting", waiting)
    configuration = mc_llm_runtime.config()
    if not runtime.running():
        if not configuration.configured:
            return _line("idle", "Nothing is set up yet. Choose a device and a model in Setup.")
        return _line("idle", "Not running. Switch, or send a message, to start it.")
    found = place_for(current_place(configuration))
    where = found.name if found is not None else "this device"
    report = getattr(runtime, "report", None)
    context = int(getattr(getattr(report, "placement", None), "context", 0) or 0)
    tail = f" \u00b7 {context:,} tokens" if context else ""
    return _line("running", f"{word}: {model_label(configuration)} on {where}{tail}")


def _line(state: str, text: str) -> str:
    return (f'<div class="mc-llm-setup-running" data-state="{state}">'
            f'{ui.escape(text)}</div>')


# --------------------------------------------------------------------------- #
# Work that runs in the background: downloads and moves, and their steps
# --------------------------------------------------------------------------- #


_cancels: dict = {}
"""The Event each running download or move stops on, by kind."""


class _Watch:
    """What a download or a move last said: status, fraction and its steps."""

    def __init__(self):
        self.status = ""
        self.fraction = None
        self.steps: list = []
        self.value = None
        self.error: BaseException | None = None

    def on_status(self, text) -> None:
        self.status = str(text or "")

    def on_progress(self, fraction) -> None:
        try:
            self.fraction = max(0.0, min(1.0, float(fraction)))
        except (TypeError, ValueError):
            self.fraction = None

    def on_step(self, steps) -> None:
        self.steps = list(steps or ())

    def key(self) -> tuple:
        return (self.status, self.fraction,
                tuple((getattr(step, "label", ""), getattr(step, "state", ""),
                       getattr(step, "fraction", None), getattr(step, "note", ""))
                      for step in self.steps))


def _watched(kind: str, work, progress=None):
    """Run ``work(watch, cancel)`` on a thread, yielding the watch whenever it changes.

    A press that downloads twenty gigabytes is a press Gradio has to keep
    answering for: the handler stays a generator so each change of a step is
    drawn, and Cancel -- a separate, unqueued press -- sets the event.
    """
    watch = _Watch()
    cancel = threading.Event()
    _cancels[kind] = cancel

    def run():
        try:
            watch.value = work(watch, cancel)
        except BaseException as exc:  # handed back to the press
            watch.error = exc

    worker = threading.Thread(target=run, name=f"mc-llm-setup-{kind}", daemon=True)
    worker.start()
    last = None
    try:
        while worker.is_alive():
            worker.join(POLL_SECONDS)
            if progress is not None:
                try:
                    progress(watch.fraction or 0, desc=watch.status or "Working…")
                except Exception:
                    logger.debug("Model Chain: progress could not be shown", exc_info=True)
            if watch.key() != last:
                last = watch.key()
                yield watch
    finally:
        if _cancels.get(kind) is cancel:
            _cancels.pop(kind, None)
    yield watch


def cancel(kind: str) -> str:
    """Stop the running download or move of ``kind``; "" when nothing was running."""
    event = _cancels.get(kind)
    if event is None:
        return ui.notice("Nothing is running to cancel.")
    event.set()
    return ui.working("Cancelling…")


_STEP_SLUGS = {"Waiting": "waiting", "Running": "running", "Done": "done", "Failed": "failed",
               "Cancelled": "cancelled", "Linked, no download": "done",
               "Copied, no download": "done", "Left in place": "left"}


def steps_html(steps) -> str:
    """Each step on a line of its own, with its note under it when it has one."""
    if not steps:
        return ""
    items = []
    for step in steps:
        state = str(getattr(step, "state", "") or "")
        fraction = getattr(step, "fraction", None)
        amount = (f" · {int(round(float(fraction) * 100))}%"
                  if fraction is not None and state == "Running" else "")
        note = str(getattr(step, "note", "") or "")
        items.append(
            f'<li class="mc-llm-setup-step" data-state="{_STEP_SLUGS.get(state, "waiting")}">'
            f'<span class="mc-llm-setup-step-label">{ui.escape(getattr(step, "label", ""))}'
            f'</span><span class="mc-llm-setup-step-state">{ui.escape(state)}{amount}</span>'
            + (f'<span class="mc-llm-setup-step-note">{ui.escape(note)}</span>' if note else "")
            + "</li>")
    return f'<ol class="mc-llm-setup-steps">{"".join(items)}</ol>'


# --------------------------------------------------------------------------- #
# Download: one chooser, one status line, one button
# --------------------------------------------------------------------------- #


def tier_choices(group_name: str) -> list:
    found = group_named(group_name)
    if found is None:
        return []
    return [(f"{tier.tier} · {ui.gigabytes(tier.device_bytes)}"
             + (" · downloaded" if tier.installed else ""), tier.value)
            for tier in found.tiers]


def download_targets(managed_id: str) -> tuple[list, str | None]:
    """The folders a tier can go to, as (label, path), and the one to preselect."""
    lib = library()
    if lib is None or not managed_id:
        return [], None
    try:
        found = list(lib.targets(managed_id))
    except Exception:
        logger.debug("Model Chain: the download targets could not be read", exc_info=True)
        return [], None
    choices, preferred, first_fit = [], None, None
    for target in found:
        folder = target.folder
        tags = (" · default" if folder.is_default else "") + (
            " · today's folder" if folder.is_today else "")
        text = f"{folder.label}{tags} · {ui.gigabytes(folder.free_bytes)} free"
        if not target.fits:
            text += f" · {target.reason or 'not enough room'}"
        elif target.reuses_shared:
            text += " · its n-gram table is already there"
        value = str(folder.path)
        choices.append((text, value))
        if target.fits and first_fit is None:
            first_fit = value
        if target.fits and folder.is_default:
            preferred = value
    return choices, preferred or first_fit or (choices[0][1] if choices else None)


def designated() -> bool:
    """Whether a models folder has been chosen; without the library, always."""
    lib = library()
    if lib is None:
        return True
    try:
        return bool(lib.designated())
    except Exception:
        return True


def drive_choices() -> tuple[list, str | None, str]:
    """(label, path) per drive, the one to preselect, and its suggested folder."""
    lib = library()
    if lib is None:
        return [], None, ""
    try:
        drives = list(lib.drives())
    except Exception:
        logger.debug("Model Chain: the drives could not be listed", exc_info=True)
        return [], None, ""
    choices = [(f"{drive.name} · {ui.gigabytes(drive.free_bytes)} free", str(drive.path))
               for drive in drives]
    if not drives:
        return [], None, ""
    roomiest = max(drives, key=lambda drive: int(drive.free_bytes or 0))
    return choices, str(roomiest.path), suggested_folder(str(roomiest.path))


def suggested_folder(drive) -> str:
    lib = library()
    if lib is None or not drive:
        return ""
    try:
        return str(lib.suggested_folder(drive))
    except Exception:
        return ""


def first_folder_intro() -> str:
    lib = library()
    today = ""
    if lib is not None:
        try:
            for folder in lib.folders():
                if folder.is_today:
                    today = (f" and {folder.label} has {ui.gigabytes(folder.free_bytes)} free")
        except Exception:
            today = ""
    return ui.notice(f"Choose where models go. You haven't picked a models folder yet{today}. "
                     f"The folder becomes the default for downloads, and LLM Studio looks "
                     f"there from now on. Models already in today's folder stay where they are "
                     f"until you move them.")


def use_first_folder(path_text: str) -> tuple[bool, str]:
    """Make ``path_text`` the models folder and the default for downloads."""
    lib = library()
    path = mc_llm_files.to_path(path_text)
    if lib is None or path is None:
        return False, ui.notice("Enter a folder, or press Browse to find one.", "warn")
    if path.is_file():
        path = path.parent
    try:
        lib.add_folder(path, make_default=True)
        lib.models(refresh=True)
    except Exception as exc:
        return False, ui.notice(ui.failure(exc), "warn")
    logger.info("Model Chain: LLM Studio — a models folder was chosen for downloads")
    return True, ui.notice("Models now go there. Choose what to download.")


def download(managed_id: str, folder: str | None, make_default: bool, watch, cancel_event):
    """Download ``managed_id``. Selects nothing and starts nothing by itself."""
    lib = library()
    if lib is not None:
        if not folder:
            raise RuntimeError("Choose where it goes first.")
        return lib.download(managed_id, Path(folder), make_default=bool(make_default),
                            on_status=watch.on_status, on_progress=watch.on_progress,
                            on_step=watch.on_step, cancel=cancel_event)
    import mc_llm_managed_models

    return mc_llm_managed_models.download(managed_id, on_status=watch.on_status,
                                          on_progress=watch.on_progress, cancel=cancel_event)


def use_file(group_name: str, place_token: str, value: str) -> str:
    """Record that ``place_token``'s device runs ``value`` of ``group_name``."""
    files = device_files()
    place = place_for(place_token)
    if files is None or place is None or not group_name or group_name == OWN:
        return ""
    try:
        files.set_file(group_name, device_token(place), value)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "warn")
    return ""


# --------------------------------------------------------------------------- #
# Move: choose a folder, then copy, check, point at the copy, delete
# --------------------------------------------------------------------------- #


def library_model(key: str):
    lib = library()
    if lib is None or not key:
        return None
    try:
        for model in lib.models():
            if str(model.key) == str(key):
                return model
    except Exception:
        logger.debug("Model Chain: the library's models could not be read", exc_info=True)
    return None


def move_targets(model) -> tuple[list, str | None]:
    lib = library()
    if lib is None or model is None:
        return [], None
    here = folder_path(model)
    try:
        folders = [folder for folder in lib.folders() if not _same_file(folder.path, here)]
    except Exception:
        return [], None
    choices = [(f"{folder.label}" + (" · default" if folder.is_default else "")
                + f" · {ui.gigabytes(folder.free_bytes)} free", str(folder.path))
               for folder in folders]
    preferred = next((str(folder.path) for folder in folders if folder.is_default), None)
    return choices, preferred or (choices[0][1] if choices else None)


def is_running(model) -> bool:
    import mc_llm_runtime

    for found in mc_llm_runtime.registry.all():
        try:
            if found.running() and _same_file(found.configuration().model, model.path):
                return True
        except Exception:
            continue
    return False


def _runs_from(found, paths) -> bool:
    """Whether the server ``found`` is configured with one of ``paths``."""
    try:
        configuration = found.configuration()
    except Exception:
        return False
    return any(_same_file(getattr(configuration, attribute, None), path)
               for attribute in ("model", "mmproj") for path in paths)


def restart(old, new, cancel=None) -> None:
    """Start again from the copy every server of ours that ran from ``old``.

    Handed to :func:`mc_llm_library.move`, which calls it once, after the setup
    state already names the copy -- so a server that ran from the original now
    reads ``new`` as its model, and stopping it and asking for it again starts
    it from the copy. Points nothing anywhere itself: the library has repointed
    the state, the writers and the device files before this is called.

    Returns only once nothing of ours holds the original. If a start fails or
    ``cancel`` is set while it waits for WanGP, every server running from the
    copy is stopped again and the failure goes back to the move, which then
    points everything at the original and takes the copy away.
    """
    import mc_llm_runtime

    moved = (old, new)
    running = [found for found in mc_llm_runtime.registry.all()
               if found.running() and _runs_from(found, moved)]
    for found in running:
        found.stop()
    try:
        for found in running:
            found.client(cancel=cancel)
    except BaseException:
        for found in mc_llm_runtime.registry.all():
            try:
                if found.running() and _runs_from(found, moved):
                    found.stop()
            except Exception:
                logger.debug("Model Chain: a server could not be stopped after a failed "
                             "restart", exc_info=True)
        raise
    logger.info("Model Chain: LLM Studio — %d server(s) started again from a moved model",
                len(running))


def move(key: str, folder: str, watch, cancel_event):
    lib = library()
    model = library_model(key)
    if lib is None or model is None:
        raise RuntimeError("That model is not in a models folder any more. Rescan and try "
                           "again.")
    return lib.move(model, Path(folder),
                    restart=lambda old, new: restart(old, new, cancel=cancel_event),
                    on_step=watch.on_step, cancel=cancel_event, on_status=watch.on_status,
                    on_progress=watch.on_progress)


def move_intro(model) -> str:
    if model is None:
        return ui.notice("That model is not in a models folder any more.", "warn")
    where = folder_name(folder_path(model))
    kind = " (model and vision projector)" if getattr(model, "projector", None) else ""
    running = ""
    if is_running(model):
        running = ('<p class="mc-llm-setup-plan-note">This model is running. Once the copy '
                   'checks out it restarts from the copy, and the conversation picks up from '
                   'its saved cache. The original is deleted after the old server has let '
                   'go of it.</p>')
    return (f'<div class="mc-llm-setup-move-head"><div class="mc-llm-setup-plan-title">'
            f'Move {ui.escape(model.label)}</div><p class="mc-llm-setup-plan-note">'
            f'{ui.escape(ui.gigabytes(model.size_bytes))}{kind}, now in {ui.escape(where)}</p>'
            f'<ol class="mc-llm-setup-steps" data-static="true">'
            f'<li class="mc-llm-setup-step">Copy the files to the new folder.</li>'
            f'<li class="mc-llm-setup-step">Check every copied file\'s SHA-256 against the '
            f'original.</li><li class="mc-llm-setup-step">Only then delete the original. Until '
            f'that point LLM Studio keeps using the original.</li></ol>{running}</div>')


# --------------------------------------------------------------------------- #
# The aside: Model folders and Loaded now
# --------------------------------------------------------------------------- #


def folders_html() -> str:
    """Every models folder with its models, a Move… on each."""
    lib = library()
    if lib is None:
        return ui.notice(f"LLM Studio looks in {mc_llm_paths.models_root()}.")
    try:
        folders = list(lib.folders())
        models = list(lib.models())
    except Exception as exc:
        return ui.notice(ui.failure(exc), "warn")
    blocks = []
    for folder in folders:
        inside = [model for model in models if _same_file(folder_path(model), folder.path)]
        tag = ("Default for new downloads · " if folder.is_default else "") + (
            "Today's folder · " if folder.is_today else "")
        rows = "".join(
            f'<li class="mc-llm-setup-folder-model"><span>{ui.escape(model.label)} · '
            f'{ui.escape(ui.gigabytes(model.size_bytes))}</span>'
            f'<button type="button" class="mc-llm-setup-move" data-key="{ui.escape(model.key)}">'
            f'Move…</button></li>' for model in inside)
        missing = "" if folder.exists else " · not found"
        blocks.append(
            f'<div class="mc-llm-setup-folder" data-default="{str(folder.is_default).lower()}">'
            # The path itself, as the mockup draws it: the library's label for
            # today's folder ("Today's folder") is what the tag line says.
            f'<div class="mc-llm-setup-folder-path">{ui.escape(str(folder.path))}</div>'
            f'<div class="mc-llm-setup-folder-tag">{ui.escape(tag)}'
            f'{ui.escape(ui.gigabytes(folder.free_bytes))} free{missing}</div>'
            f'<ul class="mc-llm-setup-folder-models">{rows}</ul></div>')
    return (f'<div class="mc-llm-setup-folders">{"".join(blocks)}'
            f'<p class="mc-llm-hint">Every download asks which folder to use. Moving a model '
            f'copies it, checks the copy, then deletes the original.</p></div>')


def folder_choices() -> tuple[list, str | None]:
    lib = library()
    if lib is None:
        return [], None
    try:
        folders = list(lib.folders())
    except Exception:
        return [], None
    return ([(str(folder.label), str(folder.path)) for folder in folders],
            next((str(folder.path) for folder in folders if folder.is_default), None))


def loaded_html() -> str:
    """What is on each device now: our servers, WanGP, and system RAM."""
    import mc_llm_runtime

    rows = []
    try:
        running = [found for found in mc_llm_runtime.registry.all() if found.running()]
    except Exception:
        running = []
    try:
        import mc_wangp

        wangp = mc_wangp.presence()
    except Exception:
        wangp = None
    for place in places():
        here = []
        for found in running:
            try:
                configuration = found.configuration()
                if current_place(configuration) != place.token:
                    continue
                held = (found.resident_bytes(card=place.index) if place.kind == CARD
                        else found.host_ram_bytes())
                here.append(f"{model_label(configuration)} · {ui.gigabytes(held)}")
            except Exception:
                continue
        if (wangp is not None and getattr(wangp, "running", False) and place.kind == CARD
                and getattr(wangp, "card", None) == place.index):
            here.append("WanGP, generating" if getattr(wangp, "generating", None)
                        else "WanGP, idle")
        rows.append((place.name, ", ".join(here) or "Nothing"))
    try:
        ram = int(mc_llm_runtime.registry.host_ram_bytes() or 0)
    except Exception:
        ram = 0
    # llama-server's copies of conversations it set aside for another, kept in system RAM
    # to come back to (mc_llm_prompt_ram), as its log last said.
    try:
        reader = getattr(mc_llm_runtime.runtime, "prompt_cache_bytes", None)
        kept = int(reader() or 0) if callable(reader) else 0
    except Exception:
        kept = 0
    held = [f"LLM · {ui.gigabytes(ram)}"] if ram else []
    if kept > 0:
        held.append(f"conversations kept by llama-server · {ui.gigabytes(kept)}")
    if held:
        rows.append(("System RAM", ", ".join(held)))
    waiting = str(getattr(mc_llm_runtime.runtime, "waiting", "") or "")
    body = "".join(f'<div class="mc-llm-setup-loaded-row"><span class="mc-llm-setup-loaded-where">'
                   f'{ui.escape(where)}</span><span class="mc-llm-setup-loaded-what">'
                   f'{ui.escape(what)}</span></div>' for where, what in rows)
    if waiting:
        body += f'<p class="mc-llm-setup-plan-note">{ui.escape(waiting)}</p>'
    return f'<div class="mc-llm-setup-loaded">{body}</div>'


# --------------------------------------------------------------------------- #
# What each part of the screen shows
# --------------------------------------------------------------------------- #


WRITER_SAME, WRITER_OWN, WRITER_CHOOSE = "same", "own", "choose"
"""A prompt writer's three answers: LLM Studio's model, its own, or choose one."""


def tile_label(place: Place, group_name: str | None = None, *, quick: bool = False) -> str:
    """A Run on tile: the device, its memory and the file it runs, a line each."""
    choice = choice_for(place, group_name)
    if choice is None:
        runs = "No model chosen"
    else:
        runs = choice.tier + ("" if choice.installed else " · not downloaded")
    return "\n".join([place.name] + ([] if quick else [place.memory]) + [runs])


def tile_choices(group_name: str | None = None, *, quick: bool = False) -> list:
    return [(tile_label(place, group_name, quick=quick), place.token) for place in places()]


def pressed(token=None) -> str | None:
    """The tile shown pressed: ``token`` while it is here, else the recorded device."""
    tokens = [place.token for place in places()]
    if token in tokens:
        return token
    try:
        here = current_place()
    except Exception:
        here = ""
    if here in tokens:
        return here
    return tokens[0] if tokens else None


def model_choices(*, own: bool = True) -> list:
    """The model chooser: a group per model, and *A file of your own…*."""
    found = [(group.label + (" · vision" if group.vision else ""), group.group)
             for group in groups()]
    if own or current_group() == OWN:
        found.append(("A file of your own…", OWN))
    return found


def chosen_group(group_name: str | None = None) -> str | None:
    """The chooser's value: ``group_name`` when one was chosen, else what runs."""
    if group_name:
        return group_name
    return current_group() or None


def table_html(group_name: str | None = None) -> str:
    """Device, File, Size and Where, with Change… on each row."""
    group_name = chosen_group(group_name)
    if group_name == OWN:
        found = own_file()
        name = Path(found.path).name if found is not None and found.path else "no file yet"
        return (f'<div class="mc-llm-setup-table" data-own="true"><p class="mc-llm-hint">'
                f'Every device runs {ui.escape(name)}.</p></div>')
    if not group_name or group_named(group_name) is None:
        return ""
    rows = []
    for place in places():
        choice = choice_for(place, group_name)
        if choice is None:
            continue
        size = ui.gigabytes(choice.device_bytes or choice.download_bytes)
        where = choice.folder if choice.installed else "Not downloaded"
        rows.append(
            f'<tr><td>{ui.escape(place.name)}</td><td><span class="mc-llm-setup-file">'
            f'{ui.escape(choice.tier)}</span><button type="button" class="mc-llm-setup-change" '
            f'data-place="{ui.escape(place.token)}">Change…</button></td>'
            f'<td>{ui.escape(size)}</td><td>{ui.escape(where or "")}</td></tr>')
    return (f'<table class="mc-llm-setup-table"><thead><tr><th>Device</th><th>File</th>'
            f'<th>Size</th><th>Where</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


def picker_view(token, group_name: str | None = None) -> tuple:
    """Change… on ``token``'s row: (column, title, radio of the group's files)."""
    place = place_for(token) if token else None
    found = group_named(chosen_group(group_name) or "")
    if place is None or found is None:
        return gr.update(visible=False), "", gr.update()
    running = choice_for(place, found.group)
    choices = []
    for tier in found.tiers:
        text = f"{tier.tier} · {ui.gigabytes(tier.device_bytes or tier.download_bytes)}"
        if running is not None and tier.value == running.value:
            text += " · in use"
        elif not tier.installed:
            text += " · not downloaded"
        choices.append((text, tier.value))
    title = (f'<div class="mc-llm-setup-plan-title">File for the {ui.escape(place.name)}</div>'
             f'<p class="mc-llm-hint">A file is checked against the required context on this '
             f'device before it is used.</p>')
    return (gr.update(visible=True), title,
            gr.update(choices=choices, value=running.value if running is not None else None))


# -- Context ---------------------------------------------------------------- #


def _profile_for(model):
    """The catalogue profile ``model`` runs under, or None for a file of one's own."""
    try:
        import mc_llm_managed_models as managed

        identifier = managed.identify_path(model)
        if not identifier:
            return None
        entry = managed.entry(identifier)
        return managed.active_profile(managed.Selection(
            managed.SOURCE_MANAGED, identifier, str(getattr(entry, "profile_id", "") or
                                                     identifier)))
    except Exception:
        return None


def context_model(token=None, group_name: str | None = None):
    """The model Context and Cache type are kept for: the pressed device's file
    when it is on disk, else the one recorded."""
    import mc_llm_runtime

    place = place_for(token) if token else None
    if place is not None:
        choice = choice_for(place, group_name)
        if choice is not None and choice.installed and choice.path is not None:
            return Path(choice.path)
    model = mc_llm_runtime.config().model
    return Path(model) if model else None


def model_settings(model):
    """``model``'s kept settings, read the way the runtime reads them; None for none."""
    if model is None:
        return None
    try:
        import mc_llm_model_settings
        import mc_llm_state

        return mc_llm_model_settings.settings_for(model, profile=_profile_for(model),
                                                  prefs=mc_llm_state.preferences())
    except Exception:
        logger.debug("Model Chain: a model's own settings could not be read", exc_info=True)
        return None


def context_choices(model) -> tuple[list, str]:
    """Required context's choices for ``model``, and the one kept for it."""
    import mc_llm_model_settings

    automatic = ("Automatic: whatever fits", AUTOMATIC)
    settings = model_settings(model)
    if settings is None:
        return [automatic], AUTOMATIC
    try:
        offered = [int(value) for value in mc_llm_model_settings.choices_for(model)]
        native = int(mc_llm_model_settings.native_context(model) or 0)
    except Exception:
        offered, native = [], 0
    if settings.context is not None and int(settings.context) not in offered:
        offered = sorted(offered + [int(settings.context)], reverse=True)
    choices = [(f"{value:,} tokens" + (" (the model's native length)"
                                       if native and value == native else ""), str(value))
               for value in offered]
    choices.append(automatic)
    return choices, (str(int(settings.context)) if settings.context is not None else AUTOMATIC)


def side_cache(model) -> bool:
    """Whether ``model``'s required context is long enough for the small side cache."""
    import mc_llm_model_settings

    settings = model_settings(model)
    return bool(settings is not None and settings.context
                and int(settings.context) >= mc_llm_model_settings.SIDE_CACHE_FROM)


def warm_html(model) -> str:
    import mc_llm_model_settings

    settings = model_settings(model)
    if settings is None or not side_cache(model):
        return ""
    return (f'<div class="mc-llm-setup-value"><strong>One at '
            f'{_tokens_short(int(settings.context))}, plus a small one</strong>'
            f'<p class="mc-llm-hint">{mc_llm_model_settings.SIDE_CACHE_TOKENS:,} tokens for '
            f'Prompt Studio, the writers and Mini Paint\'s Enhance, so they never push the '
            f'conversation out.</p></div>')


def cache_html(model, found: Plan | None = None) -> str:
    """The cache this model runs with, and what it takes where it was last priced."""
    settings = model_settings(model)
    if settings is None:
        return '<p class="mc-llm-hint">Choose a model first.</p>'
    text = settings.cache_type
    estimate = getattr(getattr(getattr(found, "price", None), "negotiation", None),
                       "estimate", None)
    context = int(getattr(getattr(found, "price", None), "context", 0) or 0)
    kv = int(getattr(estimate, "kv_bytes", 0) or 0) if estimate is not None else 0
    if kv and context:
        text += f" · {ui.gigabytes(kv)} at {_tokens_short(context)}"
    return (f'<div class="mc-llm-setup-value"><strong>{ui.escape(text)}</strong>'
            f'<p class="mc-llm-hint">Kept for this model. Change it under Advanced.</p></div>')


def is_gemma(model, group_name: str | None = None) -> bool:
    """Whether the Gemma 4 choices apply: the model's architecture, or its group."""
    found = group_named(group_name or "") if group_name else None
    if found is not None and "gemma" in found.label.casefold():
        return True
    if model is None:
        return False
    try:
        import mc_gguf

        described = mc_gguf.describe(Path(model))
        architecture = str(getattr(described, "architecture", "") or "") if described else ""
    except Exception:
        architecture = ""
    return (architecture.casefold().startswith("gemma")
            or "gemma" in Path(str(model)).name.casefold())


# -- Prompt writers --------------------------------------------------------- #


def writer_choices(role: str) -> tuple[list, str]:
    """A writer's radio: LLM Studio's model, its own (when it has one), Choose…"""
    import mc_llm_runtime
    import mc_llm_studio

    choices = [("Same as LLM Studio", WRITER_SAME)]
    try:
        split = mc_llm_studio._role_is_split(role)
    except Exception:
        split = False
    if split:
        configuration = mc_llm_runtime.config(role)
        where = place_for(current_place(configuration))
        choices.append((model_label(configuration)
                        + (f" on the {where.name}" if where is not None else ""), WRITER_OWN))
    choices.append(("Choose…", WRITER_CHOOSE))
    return choices, (WRITER_OWN if split else WRITER_SAME)


def writers_view() -> dict:
    found = {}
    for role in mc_llm_roles.ROLES:
        choices, value = writer_choices(role)
        found[f"writer_{role}"] = gr.update(choices=choices, value=value)
    return found


def forget_writer(role: str) -> str:
    import mc_llm_setup

    try:
        mc_llm_setup.forget_role(role)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")
    return ui.notice(f"{mc_llm_roles.LABELS[role]} uses LLM Studio's model again.")


def use_writer(role: str, token, model_path, mmproj_path) -> str:
    """Give ``role`` a device of its own, and a model when one is named."""
    import mc_llm_setup
    import mc_llm_studio

    role = mc_llm_roles.named(role)
    place = place_for(token) if token else None
    if not role or place is None:
        return ui.notice("Choose a device for it first.", "warn")
    try:
        device = variant(place)
        mc_llm_setup.record(_build_for(device), device, role=role)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")
    if not str(model_path or "").strip():
        return ui.notice(f"{mc_llm_roles.LABELS[role]} runs LLM Studio's model on the "
                         f"{place.name}.")
    answer = mc_llm_studio._apply_model(model_path, mmproj_path, role)
    return answer[0]


# -- Choices that are plain values -------------------------------------------- #


def saved_choice(name: str, value, *, as_flag: bool = False, on: str = "on") -> str:
    """Write a radio's value, or a flag read off it. "" when saved."""
    return write_option(name, (str(value) == on) if as_flag else value)


def saved_number(name: str, value, *, whole: bool = False) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return ui.notice("That needs a number.", "warn")
    if amount < 0:
        return ui.notice("That cannot be less than nothing.", "warn")
    return write_option(name, int(amount) if whole else amount)


def apply_weights(value) -> str:
    """Advanced -> Weights on the card: kept, and recorded on the card in use."""
    import mc_llm_runtime
    import mc_llm_setup
    import mc_llm_state

    value = value if value in dict(WEIGHTS) else AUTOMATIC
    mc_llm_state.remember(**{PREF_WEIGHTS: value})
    configuration = mc_llm_runtime.config()
    place = place_for(current_place(configuration))
    if place is None or place.kind != CARD or configuration.runtime is None:
        return ui.notice("Kept. It applies the next time LLM Studio runs on a card.")
    device = variant(place, value)
    if device is None:
        return ui.notice("Kept. It applies the next time LLM Studio runs on a card.")
    try:
        mc_llm_setup.record(Path(configuration.runtime), device)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")
    return ui.notice(f"Kept. The {place.name} starts with it at the next message.")


def accelerator_value() -> str:
    """The model's own draft: Automatic or Off. A stored *MTP* reads as Automatic."""
    try:
        import mc_llm_accel

        current = mc_llm_accel.settings("").accelerator
    except Exception:
        return "auto"
    return "none" if current == "none" else "auto"


def priority_value() -> str:
    try:
        import mc_llm_accel

        return mc_llm_accel.settings("").memory_priority
    except Exception:
        return "cooperative"


def remember_accelerator(value) -> str:
    try:
        import mc_llm_accel

        mc_llm_accel.remember(accelerator="none" if value == "none" else "auto")
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")
    return ""


def remember_priority(value) -> str:
    try:
        import mc_llm_accel

        mc_llm_accel.remember(memory_priority=str(value or "cooperative"))
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")
    return ""


def use_runtime(path) -> str:
    """Advanced -> Files -> Use your own build…: today's Use this runtime."""
    import mc_llm_studio

    try:
        answer = mc_llm_studio._apply_runtime(path, mc_llm_studio._current_device(), "")
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")
    return answer[0]


def use_data_folder(path) -> str:
    """Advanced -> Files -> LLM data folder: the setting, written; nothing moved."""
    folder = mc_llm_files.to_path(path)
    if folder is None:
        return ui.notice("Enter a folder, or press Browse to find one.", "warn")
    if folder.is_file():
        folder = folder.parent
    saved = write_option(mc_llm_paths.OPT_ROOT, str(folder))
    if saved:
        return saved
    logger.info("Model Chain: LLM Studio — the LLM data folder was changed")
    return ui.notice("LLM Studio keeps its chats, characters, llama.cpp builds and logs there "
                     "from now on. Nothing was moved: copy across what you want to keep.")


def ram_disk_html() -> str:
    """The line under Conversation caches: where they are kept now, or why nowhere."""
    import mc_llm_reroll_backup
    import mc_llm_slot_cache as cache

    reason = cache.why_not()
    if reason:
        return f'<p class="mc-llm-hint" data-ram-disk="off">{ui.escape(reason)}</p>'
    files, size = cache.usage()
    held = mc_llm_reroll_backup.held()
    total = size + int(held.get("bytes", 0))
    return ('<p class="mc-llm-hint" data-ram-disk="on">Kept on the RAM disk in '
            f'{ui.escape(cache.folder_setting())}: {files} conversation'
            f'{"" if files == 1 else "s"}, {ui.escape(ui.gigabytes(total))} of '
            f'{ui.escape(ui.gigabytes(cache.budget_bytes()))}. A re-roll keeps its '
            'conversation there too. Nothing is written to any other drive. From the '
            'next time the model loads.</p>')


def save_ram_disk_switch(value):
    """Conversation caches: Off or RAM disk."""
    import mc_llm_slot_cache as cache

    said = saved_choice(cache.OPT_SAVE, value, as_flag=True)
    cache.forget_kinds()
    if not said and str(value) == "on" and cache.why_not():
        said = ui.notice(cache.why_not(), "warn")
    return said, ram_disk_html()


def save_ram_disk_budget(value):
    import mc_llm_slot_cache as cache

    return saved_number(cache.OPT_BUDGET_GB, value), ram_disk_html()


def use_ram_disk_folder(path):
    """RAM disk folder: written, unless it is no whole path, a network folder or a
    folder on the drive this machine starts from -- those are refused and not
    saved. Any other drive is taken as the RAM disk you made. One on a RAM disk
    that is not there, or did not answer, is saved and said: every model load
    asks its drive again before anything is written to it."""
    import mc_llm_slot_cache as cache

    text = str(path or "").strip().strip('"')
    cache.forget_kinds()
    refusal = cache.folder_refusal(text)
    if refusal and text and refusal not in (cache.NOT_THERE, cache.STALLED):
        return ui.notice(f"Not saved. {refusal}", "warn"), ram_disk_html()
    said = write_option(cache.OPT_FOLDER, text)
    if said:
        return said, ram_disk_html()
    logger.info("Model Chain: LLM Studio — the RAM disk folder for conversation caches "
                "was %s", "changed" if text else "cleared")
    if refusal:
        return ui.notice(refusal, "warn"), ram_disk_html()
    if not cache.enabled():
        return ui.notice("Saved. Turn Conversation caches to RAM disk to use it."), \
            ram_disk_html()
    return ui.notice("Saved. Caches go there from the next time the model loads."), \
        ram_disk_html()


def default_folder_value() -> str | None:
    return folder_choices()[1]


def set_default_folder(path) -> str:
    lib = library()
    if lib is None or not path:
        return ""
    try:
        lib.set_default(Path(path))
    except Exception as exc:
        return ui.notice(ui.failure(exc), "warn")
    return ui.notice("New downloads go there first.")


def add_folder(path) -> str:
    lib = library()
    folder = mc_llm_files.to_path(path)
    if lib is None:
        return ui.notice("Folders need the model library, which could not be loaded.", "warn")
    if folder is None:
        return ui.notice("Enter a folder, or press Browse to find one.", "warn")
    if folder.is_file():
        folder = folder.parent
    try:
        lib.add_folder(folder)
        lib.models(refresh=True)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "warn")
    logger.info("Model Chain: LLM Studio — a models folder was added")
    return ui.notice("Added. LLM Studio looks there too now.")


def rescan() -> str:
    lib = library()
    try:
        if lib is not None:
            lib.models(refresh=True)
        import mc_llm_setup

        mc_llm_setup.devices(refresh=True)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "warn")
    return ""


# --------------------------------------------------------------------------- #
# The views, by part: every handler answers in :data:`FULL_PARTS`'s order
# --------------------------------------------------------------------------- #


WRITER_PARTS = tuple(f"writer_{role}" for role in mc_llm_roles.ROLES)

FULL_PARTS = ("notice", "status", "running",
              "run_on", "group", "own", "table",
              "plan", "go", "wangp", "once", "speed", "again",
              "download", "first", "first_intro", "drive", "first_folder", "target_row",
              "target",
              "context", "cache", "warm", "slots", "cache_type", "gemma",
              *WRITER_PARTS, "image_card",
              "folders", "default_folder", "loaded", "residency")
"""Everything a press can change on the Setup, in the order its outputs are listed."""


def ordered(values: dict, parts=FULL_PARTS) -> tuple:
    """``values`` as a handler's answer: one update per part, no change where unnamed."""
    return tuple(values.get(name, gr.update()) for name in parts)


def _go_label(found: Plan) -> str:
    place = found.place
    if found.recorded:
        return f"Start on {place.name}"
    if found.choice is not None and current_place() == place.token:
        return f"Switch to {found.choice.tier}"
    return f"Switch to {place.name}"


def run_on_view(token, group_name: str | None = None, found: Plan | None = None) -> dict:
    """The plan for the pressed device, its buttons, and the download row."""
    found = found if found is not None else plan(token, group_name)
    show = bool(found.downloadable and found.choice is not None)
    first = show and not designated()
    values = {
        "plan": plan_html(found),
        "go": gr.update(value=_go_label(found), visible=True) if (
            found.switchable and found.place is not None) else gr.update(visible=False),
        "wangp": gr.update(visible=found.refusal_kind == "wangp"),
        "once": gr.update(value=f"Start once at {found.fits_at:,} tokens",
                          visible=True) if found.once_offered else gr.update(visible=False),
        "speed": gr.update(value=f"Use {found.speed_offered:,} tokens: full speed",
                           visible=True) if found.speed_offered else gr.update(visible=False),
        "again": gr.update(visible=found.refusal is not None),
        "download": gr.update(visible=show),
        "first": gr.update(visible=first),
        "first_intro": first_folder_intro() if first else "",
        "target_row": gr.update(visible=show and not first),
    }
    if first:
        drives, preselected, suggestion = drive_choices()
        values["drive"] = gr.update(choices=drives, value=preselected)
        values["first_folder"] = gr.update(value=suggestion)
    if show and not first:
        choices, preferred = download_targets(found.choice.value)
        values["target"] = gr.update(choices=choices, value=preferred,
                                     visible=library() is not None)
    return values


def model_view(token, group_name: str | None = None) -> dict:
    group_name = chosen_group(group_name)
    return {"run_on": gr.update(choices=tile_choices(group_name), value=pressed(token)),
            "group": gr.update(choices=model_choices(), value=group_name),
            "own": gr.update(visible=group_name == OWN),
            "table": table_html(group_name)}


def context_view(token, group_name: str | None = None, found: Plan | None = None) -> dict:
    import mc_llm_model_settings

    model = context_model(token, group_name)
    choices, value = context_choices(model)
    settings = model_settings(model)
    kinds = list(mc_llm_model_settings.CACHE_TYPES)
    current = settings.cache_type if settings is not None else None
    if current and current not in kinds:
        kinds.append(current)
    side = side_cache(model)
    return {"context": gr.update(choices=choices, value=value, interactive=model is not None),
            "cache": cache_html(model, found),
            "warm": gr.update(value=warm_html(model), visible=side),
            "slots": gr.update(visible=not side),
            "cache_type": gr.update(choices=kinds, value=current,
                                    interactive=model is not None),
            "gemma": gr.update(visible=is_gemma(model, chosen_group(group_name)))}


def aside_view() -> dict:
    import mc_llm_studio

    choices, value = folder_choices()
    return {"folders": folders_html(),
            "default_folder": gr.update(choices=choices, value=value, visible=bool(choices)),
            "loaded": loaded_html(),
            "residency": mc_llm_studio._residency_html()}


BEING_LOADED = ("The model is being loaded or moved. What is here is how it stood; "
                "press the device again to see it afterwards.")
SLOW_VIEW_SECONDS = 1.0
"""A Setup that took longer than this to draw says in the log where the time went."""


def full_view(token=None, group_name: str | None = None, notice: str = "",
              status=None) -> dict:
    """Every part of the Setup, as the press that has just landed leaves it."""
    import mc_llm_runtime

    began, took = time.monotonic(), []

    def part(name: str, view, *args):
        since = time.monotonic()
        answer = view(*args)
        took.append((time.monotonic() - since, name))
        return answer

    with mc_llm_runtime.glancing() as held:
        token = part("devices", pressed, token)
        group_name = chosen_group(group_name)
        found = part("price", plan, token, group_name)
        values = {"running": running_line()}
        if status is not None:
            values["status"] = status
        values.update(part("models", model_view, token, group_name))
        values.update(part("plan", run_on_view, token, group_name, found))
        values.update(part("context", context_view, token, group_name, found))
        values.update(part("writers", writers_view))
        values.update(part("folders", aside_view))
        # Conversation+'s Settings has this choice as well.
        values["image_card"] = gr.update(value=chosen(
            mc_card_queue.OPT_MODE, mc_card_queue.MODES, mc_card_queue.TURNS))
        values["notice"] = notice or (ui.notice(BEING_LOADED) if held() else "")
    spent = time.monotonic() - began
    if spent >= SLOW_VIEW_SECONDS:
        logger.info("Model Chain: LLM Studio's Setup took %.1f s to draw: %s", spent,
                    ", ".join(f"{name} {seconds:.1f} s" for seconds, name in
                              sorted(took, reverse=True) if seconds >= 0.1))
    return values


def _safely(view, *args, **kwargs) -> dict:
    """A view that never costs the tab its answer: a failure is the notice."""
    try:
        return view(*args, **kwargs)
    except Exception as exc:
        logger.warning("Model Chain: the Setup could not be drawn: %s", type(exc).__name__)
        logger.debug("Model Chain: the Setup's view failed", exc_info=True)
        return {"notice": ui.notice(ui.failure(exc), "error")}


# --------------------------------------------------------------------------- #
# The Setup's presses
# --------------------------------------------------------------------------- #


def on_press(token, group_name=None):
    """A tile, the model chooser, Try again: the plan for what is pressed now."""
    return ordered(_safely(full_view, token, group_name))


def on_refresh(mode=None, token=None, group_name=None):
    """The Setup drawn again when the tab shows it; nothing while it is hidden.

    The device and the model on screen are kept: the Quick switch's Download…
    presses a device here and then opens the Setup, and a refresh that went
    back to the recorded device would hide the download it came for.
    """
    if mode is not None and mode != "setup":
        return ordered({})
    return ordered(_safely(full_view, token, group_name))


def on_go(token, group_name=None, progress=gr.Progress()):
    """Switch to (or Start on) the pressed device: priced, recorded, started."""
    found = plan(token, group_name)
    if not found.switchable or found.place is None:
        yield ordered(_safely(full_view, token, group_name, ui.notice(found.title, "warn")))
        return
    yield ordered({"notice": ui.working(f"Starting on the {found.place.name}…")})
    outcome = switch(token, progress=progress, group_name=group_name)
    yield ordered(_safely(full_view, token, group_name, outcome.message))


def on_wangp(token, group_name=None):
    """Switch when WanGP is idle: recorded now, started by the next message."""
    outcome = switch(token, record_only=True, group_name=group_name)
    return ordered(_safely(full_view, token, group_name, outcome.message))


def on_once(token, group_name=None, progress=gr.Progress()):
    """Start once at N tokens: the refusal's longest fit, for the next start only."""
    found = plan(token, group_name)
    if found.once_offered:
        yield ordered({"notice": ui.working(f"Starting once at {found.fits_at:,} tokens…")})
        outcome = switch(token, once=found.fits_at, progress=progress, group_name=group_name)
    elif found.switchable:
        outcome = switch(token, progress=progress, group_name=group_name)
    else:
        outcome = Outcome(False, ui.notice(found.title, "warn"))
    yield ordered(_safely(full_view, token, group_name, outcome.message))


def on_speed(token, group_name=None):
    """Use the full-speed length: the model requires it from its next start."""
    import mc_llm_model_settings

    found = plan(token, group_name)
    tokens = found.speed_offered
    model = context_model(token, group_name)
    if not tokens or model is None:
        return ordered(_safely(full_view, token, group_name,
                               ui.notice("Nothing to change: this length already runs at "
                                         "full speed.", "info")))
    was = int(getattr(found.speed, "required", 0) or 0)
    try:
        mc_llm_model_settings.set_context(model, tokens)
    except (TypeError, ValueError) as exc:
        return ordered(_safely(full_view, token, group_name,
                               ui.notice(str(exc) or "That is not a context length.", "warn")))
    logger.info("Model Chain: Setup — the required context was set to the full-speed length, "
                "%s tokens (was %s)", f"{tokens:,}", f"{was:,}")
    kept = _full_speed_keeps(found.speed)
    message = ui.notice(f"This model now requires {tokens:,} tokens, with {kept} on the card. "
                        f"The next start uses it; a conversation longer than that leaves out "
                        f"its oldest part.", "info")
    return ordered(_safely(full_view, token, group_name, message))


def _cancelled(exc) -> bool:
    kinds = [getattr(library(), "Cancelled", None)]
    try:
        import mc_llm_managed_models

        kinds.append(mc_llm_managed_models.Cancelled)
    except Exception:
        pass
    return any(isinstance(exc, kind) for kind in kinds if isinstance(kind, type))


def download_status(watch, tier: str) -> str:
    line = watch.status or "Starting…"
    if watch.fraction is not None:
        line += f" · {int(round(watch.fraction * 100))}%"
    return steps_html(watch.steps) + ui.working(f"Downloading {tier}. {line}")


def on_download(token, group_name, target, make_default, progress=gr.Progress()):
    """Download and use: the file into the folder chosen, then the switch.

    One press, as every download this extension makes is: Gradio's progress,
    one status line with the steps, Cancel beside it. The download itself
    selects and starts nothing (:func:`mc_llm_library.download`); *and use* is
    the switch that follows it, priced like any other.
    """
    found = plan(token, group_name)
    if not found.downloadable or found.choice is None:
        yield ordered(_safely(full_view, token, group_name))
        return
    if library() is not None and not target:
        yield ordered({"notice": ui.notice("Choose where it goes first.", "warn")})
        return
    choice = found.choice

    def work(watch, cancel_event):
        return download(choice.value, target, make_default, watch, cancel_event)

    watch = None
    for watch in _watched("download", work, progress):
        yield ordered({"status": download_status(watch, choice.tier), "notice": ""})
    steps = steps_html(watch.steps) if watch is not None else ""
    if watch is None or watch.error is not None:
        error = watch.error if watch is not None else RuntimeError("The download did not start.")
        # What arrived is kept (mc_llm_managed_models keeps a cancelled
        # download's part files), so the next press carries on from it.
        message = (ui.notice("Download cancelled. What arrived is kept, so pressing "
                             "Download and use again carries on from there. Nothing "
                             "else changed.", "warn") if _cancelled(error)
                   else ui.notice(ui.failure(error), "error"))
        yield ordered(_safely(full_view, token, group_name, message, status=steps))
        return
    logger.info("Model Chain: LLM Studio — a catalogue model was downloaded")
    noted = use_file(chosen_group(group_name) or "", token, choice.value)
    outcome = switch(token, progress=progress, group_name=group_name)
    yield ordered(_safely(full_view, token, group_name, noted or outcome.message,
                          status=""))


def on_cancel_download():
    return cancel("download")


# -- Video: ffmpeg for llama-server ----------------------------------------- #


def video_html() -> str:
    """The Video section's line: where llama-server finds ffmpeg, if anywhere.

    An info line in every state: a missing ffmpeg is a download not made yet,
    not something gone wrong, and a warning would be written to the log every
    time the Setup is drawn (mc_log_shown). A video press says it in amber when
    it matters (:func:`mc_llm_ffmpeg.missing_sentence`).
    """
    import mc_llm_ffmpeg

    said = mc_llm_ffmpeg.status()
    if said["installing"]:
        return ui.working("ffmpeg is being installed…")
    return ui.notice(said["message"])


def video_offered() -> bool:
    """Whether Install ffmpeg is shown: Windows without it, and nothing installing."""
    import mc_llm_ffmpeg

    said = mc_llm_ffmpeg.status()
    return bool(said["offer_install"]) and not said["installing"]


def install_label() -> str:
    import mc_llm_ffmpeg

    return f"Install ffmpeg ({mc_llm_ffmpeg.ARCHIVE_BYTES / 1e6:.0f} MB)"


def on_install_ffmpeg(progress=gr.Progress()):
    """Install ffmpeg: the pinned build fetched, checked and put in place.

    One press, as every download here is: Gradio's progress, the line filling
    to the share that has arrived, and the line saying what happened. The
    server is not restarted for it: the next request that carries a video
    starts it again with ffmpeg named (:meth:`mc_llm_runtime.Runtime.client`),
    and nothing else needs it.
    """
    import mc_llm_ffmpeg

    if not video_offered():
        yield video_html(), gr.update(visible=video_offered())
        return

    def work(watch, _cancel):
        return mc_llm_ffmpeg.install(watch.on_status, watch.on_progress)

    watch = None
    for watch in _watched("ffmpeg", work, progress):
        yield (ui.working(watch.status or "Installing ffmpeg…", progress=watch.fraction),
               gr.update(visible=False))
    if watch is None or watch.error is not None:
        error = watch.error if watch is not None else RuntimeError(
            "The ffmpeg download did not start.")
        yield ui.notice(ui.failure(error), "error"), gr.update(visible=video_offered())
        return
    yield (ui.notice(mc_llm_ffmpeg.status()["message"] + " A video in a conversation "
                     "starts the model again with it, once."),
           gr.update(visible=False))


def on_drive(drive):
    return gr.update(value=suggested_folder(drive))


def on_first_folder(token, group_name, path):
    done, message = use_first_folder(path)
    return ordered(_safely(full_view, token, group_name, message))


# -- Model: the file each device runs, and a file of one's own --------------- #


def on_nominated(payload, group_name=None):
    """Change… on a row of the table, or Move… on a model in a folder.

    The browser writes ``{"action": "change", "place": token}`` or
    ``{"action": "move", "key": key}`` and presses the hidden button
    (``javascript/llm_studio_setup.js``). Answers the picker's four parts, then
    the move panel's five.
    """
    try:
        asked = json.loads(payload or "{}")
    except (TypeError, ValueError):
        asked = {}
    action = str(asked.get("action") or "") if isinstance(asked, dict) else ""
    unchanged = (gr.update(),) * 9
    if action == "change":
        token = str(asked.get("place") or "")
        column, title, files = picker_view(token, group_name)
        return (column, title, files, token) + (gr.update(),) * 5
    if action == "move":
        key = str(asked.get("key") or "")
        model = library_model(key)
        choices, preferred = move_targets(model)
        return ((gr.update(),) * 4
                + (gr.update(visible=model is not None), move_intro(model),
                   gr.update(choices=choices, value=preferred), key, ""))
    return unchanged


def on_use_tier(picked_token, value, token, group_name=None):
    message = use_file(chosen_group(group_name) or "", picked_token, value) if value else ""
    found = place_for(picked_token)
    if not message and found is not None and value:
        message = ui.notice(f"The {found.name} runs that file from now on.")
    return (gr.update(visible=False),) + ordered(_safely(full_view, token, group_name,
                                                         message))


def on_own_model(model_path, mmproj_path, token):
    """A file of your own: today's *Use this model*, then the Setup again."""
    import mc_llm_studio

    answer = mc_llm_studio._apply_model(model_path, mmproj_path, "")
    return (answer[2], answer[3]) + ordered(_safely(full_view, token, OWN, answer[0]))


def on_suggest(model_path):
    import mc_llm_studio

    return mc_llm_studio._suggest_projector(model_path)


# -- Context and the cache ---------------------------------------------------- #


def on_context(value, token, group_name=None):
    import mc_llm_model_settings

    model = context_model(token, group_name)
    message = ""
    if model is None:
        message = ui.notice("Choose a model first.", "warn")
    else:
        try:
            mc_llm_model_settings.set_context(
                model, None if str(value) == AUTOMATIC else int(str(value)))
        except (TypeError, ValueError) as exc:
            message = ui.notice(str(exc) or "That is not a context length.", "warn")
    return ordered(_safely(full_view, token, group_name, message))


def on_cache_type(value, token, group_name=None):
    import mc_llm_model_settings

    model = context_model(token, group_name)
    message = ""
    if model is None:
        message = ui.notice("Choose a model first.", "warn")
    else:
        try:
            mc_llm_model_settings.set_cache_type(model, str(value or ""))
        except ValueError as exc:
            message = ui.notice(str(exc), "warn")
    return ordered(_safely(full_view, token, group_name, message))


def on_weights(value, token, group_name=None):
    return ordered(_safely(full_view, token, group_name, apply_weights(value)))


# -- Prompt writers ------------------------------------------------------------ #


def on_writer(role: str):
    """A writer's radio: Same as LLM Studio forgets its own; Choose… opens the editor."""
    def picked(value):
        import mc_llm_runtime

        if value == WRITER_CHOOSE:
            configuration = mc_llm_runtime.config(role)
            where = current_place(configuration) if mc_llm_studio_split(role) else pressed()
            title = (f'<div class="mc-llm-setup-plan-title">'
                     f'{ui.escape(mc_llm_roles.LABELS[role])}\'s own model</div>')
            return ("", gr.update(visible=True), title,
                    gr.update(choices=[(place.name, place.token) for place in places()],
                              value=where),
                    gr.update(value=str(configuration.model or "")
                              if mc_llm_studio_split(role) else ""),
                    gr.update(value=str(configuration.mmproj or "")
                              if mc_llm_studio_split(role) else ""),
                    role) + ordered(writers_view(), WRITER_PARTS)
        message = forget_writer(role) if value == WRITER_SAME and mc_llm_studio_split(
            role) else ""
        return ((message, gr.update(visible=False), "", gr.update(), gr.update(), gr.update(),
                 "") + ordered(writers_view(), WRITER_PARTS))

    return picked


def mc_llm_studio_split(role: str) -> bool:
    try:
        import mc_llm_studio

        return bool(mc_llm_studio._role_is_split(role))
    except Exception:
        return False


def on_writer_use(role, token, model_path, mmproj_path):
    message = use_writer(role, token, model_path, mmproj_path)
    return (message, gr.update(visible=False)) + ordered(writers_view(), WRITER_PARTS)


def on_writer_cancel():
    return (gr.update(visible=False),) + ordered(writers_view(), WRITER_PARTS)


# -- Model folders and Move ------------------------------------------------------ #


def on_default_folder(path, token, group_name=None):
    return ordered(_safely(full_view, token, group_name, set_default_folder(path)))


def on_add_folder(path, token, group_name=None):
    return ordered(_safely(full_view, token, group_name, add_folder(path)))


def on_rescan(token, group_name=None):
    return ordered(_safely(full_view, token, group_name, rescan()))


def on_move(key, folder, token, group_name=None, progress=gr.Progress()):
    """Move: copy, check, point at the copy (a running model restarts from it), delete."""
    model = library_model(key)
    if model is None:
        yield ("",) + ordered(_safely(full_view, token, group_name, ui.notice(
            "That model is not in a models folder any more. Rescan and try again.", "warn")))
        return
    if not folder:
        yield (ui.notice("Choose a folder to move it to.", "warn"),) + ordered({})
        return

    def work(watch, cancel_event):
        return move(key, folder, watch, cancel_event)

    watch = None
    for watch in _watched("move", work, progress):
        yield (steps_html(watch.steps) + ui.working(watch.status or "Moving…"),) + ordered(
            {})
    steps = steps_html(watch.steps) if watch is not None else ""
    if watch is None or watch.error is not None:
        error = watch.error if watch is not None else RuntimeError("The move did not start.")
        message = (ui.notice("Move cancelled. The original is where it was, and the "
                             "half-made copy is gone.", "warn") if _cancelled(error)
                   else ui.notice(ui.failure(error), "error"))
    else:
        logger.info("Model Chain: LLM Studio — a model was moved to another folder")
        message = ui.notice("Moved. LLM Studio uses the copy now.")
    yield (steps + message,) + ordered(_safely(full_view, token, group_name))


def on_move_cancel():
    """Cancel: stops a move under way, or closes the panel when none is."""
    if "move" in _cancels:
        return cancel("move"), gr.update()
    return "", gr.update(visible=False)


# -- Loaded now ------------------------------------------------------------------ #


def on_unload(token, group_name=None):
    import mc_llm_studio

    answer = mc_llm_studio._unload_model()
    said = answer[0] if "mc-llm-notice" in str(answer[0]) else ui.notice(
        "Unloaded. The next message starts it again.")
    return ordered(_safely(full_view, token, group_name, said))


# --------------------------------------------------------------------------- #
# Building the Setup
# --------------------------------------------------------------------------- #


# Gradio 4.40 drops a listener's event while that listener's last call is
# still on its way: "once", the trigger mode of every ``input``, ``submit``
# and ``click`` that does not say otherwise. A second tile, a second choice or
# the next digit typed on a slow connection never reached the server, and the
# screen showed a choice that was not the one saved. LLM Studio's one rule for
# that (mc_llm_ui.CHOSEN_TRIGGER, which its generation controls say too) sends
# the latest once the pending call has answered. The actions (Switch, Start
# once, Download and use, Move) keep "once": a second press of one must not
# start it twice.
PICKED_TRIGGER = ui.CHOSEN_TRIGGER


def _picked(component):
    """The event a *user's* pick fires, bound so the latest pick always lands.

    ``input`` where the host has it: ``change`` also fires when a handler here
    puts a new value in, and every handler here does -- a chooser bound to
    ``change`` would answer its own refill. A number is a pick too: it is saved
    as it is typed, the last value winning, because Gradio 4.40's Number has no
    ``blur`` to bind (change, input, submit and focus are its events) and its
    ``input`` fires at every key that leaves a number in the box.
    """
    event = getattr(component, "input", None) or component.change
    return functools.partial(event, trigger_mode=PICKED_TRIGGER)


def _section(title: str, hint: str = "") -> None:
    gr.Markdown(f"#### {title}", elem_classes=ui.classes("setup-heading"))
    if hint:
        gr.Markdown(hint, elem_classes=ui.classes("hint"))


def _flag_choice(name: str, default: bool, on: str = "on", off: str = "off") -> str:
    return on if flag(name, default) else off


def _saver(name: str, *, as_flag: bool = False, on: str = "on"):
    def save(value):
        return saved_choice(name, value, as_flag=as_flag, on=on)

    return save


def _number_saver(name: str, *, whole: bool = False):
    def save(value):
        return saved_number(name, value, whole=whole)

    return save


def _cap_saver(value):
    import mc_plan

    return saved_choice(mc_plan.OPT_CAP_MODE, value), gr.update(visible=value == mc_plan.CAP_CUSTOM)


def build() -> dict:
    """The Setup: Run on, Model, Context, Prompt writers, the two folded
    sections, and beside them Model folders and Loaded now.

    Returns its components by name (the parts every handler answers in, the
    path boxes, the controls), and ``changed``: the events after which the
    tab's state chips are read again.
    """
    import mc_broker as broker
    import mc_llm_browse
    import mc_llm_model_settings
    import mc_llm_runtime
    import mc_llm_setup
    import mc_llm_slot_cache
    import mc_llm_studio
    import mc_llm_template
    import mc_llm_vision
    import mc_memory
    import mc_plan
    import mc_wangp

    configuration = mc_llm_runtime.config()
    token = pressed()
    group_name = chosen_group()
    parts: dict = {}
    built: dict = {}

    with gr.Row(elem_classes=ui.classes("workspace", "setup")):
        with gr.Column(scale=3, min_width=340, elem_classes=ui.classes("setup-main")):
            parts["running"] = gr.HTML(running_line(), elem_id=ui.ident("setup", "running"))
            parts["notice"] = gr.HTML("", elem_id=ui.ident("setup", "notice"))

            # -- Run on ------------------------------------------------------ #
            _section("Run on", "Change it any time. The new device is checked before the "
                               "running server stops.")
            parts["run_on"] = gr.Radio(
                label="Run on", show_label=False, container=False,
                choices=tile_choices(group_name), value=token,
                elem_id=ui.ident("setup", "run-on"), elem_classes=ui.classes("setup-tiles"))
            parts["plan"] = gr.HTML("", elem_id=ui.ident("setup", "plan"))
            with gr.Row(elem_classes=ui.classes("setup-actions")):
                parts["go"] = gr.Button("Switch", variant="primary", size="sm", visible=False,
                                        elem_id=ui.ident("setup", "switch"))
                parts["wangp"] = gr.Button("Switch when WanGP is idle", size="sm",
                                           visible=False, elem_id=ui.ident("setup", "wangp"))
                parts["once"] = gr.Button("Start once", size="sm", visible=False,
                                          elem_id=ui.ident("setup", "once"))
                parts["speed"] = gr.Button("Use full speed", size="sm", visible=False,
                                           elem_id=ui.ident("setup", "speed"))
                parts["again"] = gr.Button("Try again", size="sm", visible=False,
                                           elem_id=ui.ident("setup", "again"))

            # The download: one chooser, one status line, one button -- the
            # way every other download this extension makes is drawn. The
            # first time, the same place asks where models go.
            with gr.Column(visible=False, elem_id=ui.ident("setup", "download"),
                           elem_classes=ui.classes("setup-download")) as download_row:
                with gr.Column(visible=False, elem_classes=ui.classes("setup-first")) as first:
                    parts["first_intro"] = gr.HTML("")
                    parts["drive"] = gr.Dropdown(label="Drive", choices=[], value=None,
                                                 elem_id=ui.ident("setup", "drive"))
                    parts["first_folder"] = gr.Textbox(
                        label="Folder", value="", placeholder="A folder for models",
                        elem_id=ui.ident("setup", "first-folder"))
                    mc_llm_browse.attach(parts["first_folder"], suffixes=(),
                                         key="first-folder", allow_folders=True,
                                         title="Choose a folder for models",
                                         folder_title="Choose a folder for models")
                    use_folder = gr.Button("Use this folder", variant="primary", size="sm",
                                           elem_id=ui.ident("setup", "use-folder"))
                with gr.Column(visible=False, elem_classes=ui.classes("setup-target")) as target_row:
                    has_library = library() is not None
                    parts["target"] = gr.Dropdown(label="Download to", choices=[], value=None,
                                                  visible=has_library,
                                                  elem_id=ui.ident("setup", "target"))
                    make_default = gr.Checkbox(label="Make this the default for downloads",
                                               value=False, visible=has_library,
                                               elem_id=ui.ident("setup", "make-default"))
                    with gr.Row(elem_classes=ui.classes("setup-actions")):
                        download_go = gr.Button("Download and use", variant="primary",
                                                size="sm",
                                                elem_id=ui.ident("setup", "download-go"))
                        download_cancel = gr.Button("Cancel", size="sm",
                                                    elem_id=ui.ident("setup", "download-cancel"))
            parts["download"], parts["first"], parts["target_row"] = (download_row, first,
                                                                      target_row)
            parts["status"] = gr.HTML("", elem_id=ui.ident("setup", "status"))

            # -- Model ------------------------------------------------------- #
            _section("Model", "One model, and the file each device runs.")
            parts["group"] = gr.Dropdown(label="Model", choices=model_choices(),
                                         value=group_name, elem_id=ui.ident("setup", "group"))
            with gr.Column(visible=group_name == OWN,
                           elem_classes=ui.classes("setup-own")) as own:
                model_path = gr.Textbox(
                    label="GGUF model", value=str(configuration.model or ""),
                    placeholder="Path to a .gguf file, or to the folder holding it",
                    elem_id=ui.ident("settings", "model"))
                mc_llm_browse.attach(model_path, key="model", title="Choose a GGUF model",
                                     fallback=mc_llm_studio._folder("models"))
                mmproj_path = gr.Textbox(
                    label="Vision projector (optional)", value=str(configuration.mmproj or ""),
                    placeholder="Path to an mmproj .gguf, or empty for a text-only model",
                    elem_id=ui.ident("settings", "mmproj"))
                mc_llm_browse.attach(mmproj_path, key="mmproj",
                                     fallback=mc_llm_studio._folder("models"),
                                     title="Choose a vision projector")
                with gr.Row(elem_classes=ui.classes("setup-actions")):
                    use_own = gr.Button("Use this model", variant="primary", size="sm")
                    suggest = gr.Button("Find the projector beside it", size="sm")
            parts["own"] = own
            parts["table"] = gr.HTML(table_html(group_name),
                                     elem_id=ui.ident("setup", "table"))
            with gr.Column(visible=False, elem_id=ui.ident("setup", "picker"),
                           elem_classes=ui.classes("setup-picker")) as picker:
                with gr.Row(elem_classes=ui.classes("setup-picker-head")):
                    picker_title = gr.HTML("")
                    close_picker = gr.Button("✕", size="sm", scale=0, min_width=44,
                                             elem_classes=ui.classes("icon-button"))
                tiers = gr.Radio(label="File", show_label=False, container=False,
                                 choices=[], value=None,
                                 elem_classes=ui.classes("setup-tier-list"))
                use_tier = gr.Button("Use this file", variant="primary", size="sm")
            picked_place = gr.State("")

            # -- Context ----------------------------------------------------- #
            _section("Context", "Kept per model. A start never runs with less: room comes "
                                "from moving experts to system RAM, and if it still doesn't "
                                "fit, the start stops and says why.")
            model = context_model(token, group_name)
            choices, value = context_choices(model)
            parts["context"] = gr.Dropdown(label="Required context", choices=choices,
                                           value=value, elem_id=ui.ident("setup", "context"))
            parts["cache"] = gr.HTML(cache_html(model), elem_id=ui.ident("setup", "cache"))
            parts["warm"] = gr.HTML(warm_html(model), visible=side_cache(model))
            parts["slots"] = gr.Radio(
                label="Warm caches", choices=[(label.split(" — ")[0], key)
                                              for key, label in mc_llm_runtime.SLOT_MODES],
                value=chosen(mc_llm_runtime.OPT_LLM_SLOTS, mc_llm_runtime.SLOT_MODES,
                             mc_llm_runtime.SLOTS_AUTOMATIC),
                visible=not side_cache(model), elem_id=ui.ident("setup", "slots"))
            with gr.Row(elem_classes=ui.classes("setup-pair")):
                saved = gr.Radio(label="Conversation caches", choices=[("Off", "off"),
                                                                       ("RAM disk", "on")],
                                 value=_flag_choice(mc_llm_slot_cache.OPT_SAVE, False),
                                 elem_id=ui.ident("setup", "saved"))
                budget = gr.Number(label="RAM disk space for them (GB)",
                                   value=number(mc_llm_slot_cache.OPT_BUDGET_GB,
                                                mc_llm_slot_cache.DEFAULT_BUDGET_GB),
                                   minimum=0, elem_id=ui.ident("setup", "saved-gb"))
            ram_folder = gr.Textbox(label="RAM disk folder",
                                    value=mc_llm_slot_cache.folder_setting(),
                                    placeholder="R:\\llm-slots",
                                    elem_id=ui.ident("setup", "ram-disk-folder"))
            use_ram_folder = gr.Button("Use this RAM disk folder", size="sm")
            ram_state = gr.HTML(ram_disk_html(), elem_id=ui.ident("setup", "ram-disk"))

            # -- Prompt writers ---------------------------------------------- #
            _section("Prompt writers", "Each can use LLM Studio's model or one of its own. "
                                       "Prompt Studio, MiniMax H3, Krea 2 and Mini Paint's "
                                       "Enhance always use LLM Studio's.")
            for role in mc_llm_roles.ROLES:
                writer_choices_, writer_value = writer_choices(role)
                parts[f"writer_{role}"] = gr.Radio(
                    label=mc_llm_roles.LABELS[role], choices=writer_choices_,
                    value=writer_value, elem_id=ui.ident("setup", "writer", role),
                    elem_classes=ui.classes("setup-choice"))
            with gr.Column(visible=False, elem_id=ui.ident("setup", "writer-editor"),
                           elem_classes=ui.classes("setup-picker")) as writer_editor:
                writer_title = gr.HTML("")
                writer_place = gr.Radio(label="Device", choices=[], value=None,
                                        elem_classes=ui.classes("setup-choice"))
                writer_model = gr.Textbox(
                    label="Its own model (empty for LLM Studio's)", value="",
                    placeholder="Path to a .gguf file, or empty for LLM Studio's model",
                    elem_id=ui.ident("setup", "writer-model"))
                mc_llm_browse.attach(writer_model, key="writer-model",
                                     title="Choose a GGUF model",
                                     fallback=mc_llm_studio._folder("models"))
                writer_mmproj = gr.Textbox(label="Its vision projector (optional)", value="",
                                           elem_id=ui.ident("setup", "writer-mmproj"))
                with gr.Row(elem_classes=ui.classes("setup-actions")):
                    writer_use = gr.Button("Use this", variant="primary", size="sm")
                    writer_cancel = gr.Button("Cancel", size="sm")
            writer_role = gr.State("")
            processes = gr.Radio(
                label="When two use the same model and device",
                choices=[("One server", mc_llm_runtime.PROCESSES_SHARED),
                         ("One each", mc_llm_runtime.PROCESSES_SEPARATE)],
                value=chosen(mc_llm_runtime.OPT_ROLE_PROCESSES, mc_llm_runtime.PROCESS_MODES,
                             mc_llm_runtime.PROCESSES_SHARED),
                elem_classes=ui.classes("setup-choice"))
            sharing = gr.Radio(
                label="When two want the same memory",
                choices=[("Automatic", mc_llm_runtime.SHARE_AUTO),
                         ("Take turns", mc_llm_runtime.SHARE_TAKE_TURNS),
                         ("Coexist", mc_llm_runtime.SHARE_COEXIST)],
                value=chosen(mc_llm_runtime.OPT_ROLE_SHARING, mc_llm_runtime.SHARING_MODES,
                             mc_llm_runtime.SHARE_AUTO),
                elem_classes=ui.classes("setup-choice"))
            gr.Markdown("A writer's own model is counted in the same memory checks as LLM "
                        "Studio's.", elem_classes=ui.classes("hint"))

            # -- Sharing the cards ------------------------------------------- #
            with gr.Accordion("Sharing the cards", open=False,
                              elem_id=ui.ident("setup", "sharing")):
                gr.Markdown("##### With image generation")
                image_card = parts["image_card"] = gr.Radio(
                    label="The LLM and pictures on one card",
                    choices=[("Switch", mc_card_queue.TURNS),
                             ("Side by side", mc_card_queue.SIDE)],
                    value=chosen(mc_card_queue.OPT_MODE, mc_card_queue.MODES,
                                 mc_card_queue.TURNS),
                    elem_classes=ui.classes("setup-choice"))
                gr.Markdown("**Switch**: the LLM runs at full speed, leaves for the pictures "
                            "and comes back. **Side by side**: it keeps less of itself on the "
                            "card, writes more slowly, and works while pictures are made. "
                            "Conversation+'s Settings has this choice too.",
                            elem_classes=ui.classes("hint"))
                priority = gr.Radio(
                    label="When a picture waits for its prompt and the LLM needs more room",
                    choices=[("The LLM gives way", "cooperative"),
                             ("The image model gives way", "llm_priority")],
                    value=priority_value(), elem_classes=ui.classes("setup-choice"))
                residency_mode = gr.Radio(
                    label="Between images",
                    choices=[("Keep the LLM loaded", broker.MODE_HYBRID),
                             ("Free it for every image", broker.MODE_EXCLUSIVE)],
                    value=chosen(broker.OPT_MODE, broker.MODES, broker.MODE_HYBRID),
                    elem_classes=ui.classes("setup-choice"))
                release = gr.Radio(
                    label="When the image side takes the VRAM back",
                    choices=[("Stop llama-server", mc_llm_runtime.RELEASE_STOP),
                             ("Keep it running in system RAM",
                              mc_llm_runtime.RELEASE_SYSTEM_RAM)],
                    value=chosen(mc_llm_runtime.OPT_RELEASE, mc_llm_runtime.RELEASE_MODES,
                                 mc_llm_runtime.RELEASE_STOP),
                    elem_classes=ui.classes("setup-choice"))
                cap_value = chosen(mc_plan.OPT_CAP_MODE, mc_plan.CAP_MODES, mc_plan.CAP_AUTO)
                with gr.Row(elem_classes=ui.classes("setup-pair")):
                    cap = gr.Radio(label="VRAM the LLM may keep",
                                   choices=[("Automatic", mc_plan.CAP_AUTO),
                                            ("Custom", mc_plan.CAP_CUSTOM),
                                            ("None", mc_plan.CAP_OFF)],
                                   value=cap_value, elem_classes=ui.classes("setup-choice"))
                    cap_gb = gr.Number(label="Custom (GB)",
                                       value=number(mc_plan.OPT_CAP_GB, 0.0), minimum=0,
                                       visible=cap_value == mc_plan.CAP_CUSTOM)
                with gr.Row(elem_classes=ui.classes("setup-pair")):
                    headroom = gr.Number(label="Extra headroom for images (GB)",
                                         value=number(mc_plan.OPT_SAFETY_GB, 0.0), minimum=0)
                    kept_free = gr.Number(label="VRAM always kept free (GB)",
                                          value=number(mc_memory.OPT_VRAM_RESERVE, 0.0),
                                          minimum=0)
                gr.Markdown("##### With WanGP")
                wangp_mode = gr.Radio(
                    label="WanGP on its card",
                    choices=[("On WanGP's terms", mc_wangp.MODE_SHARE),
                             ("Off", mc_wangp.MODE_OFF)],
                    value=chosen(mc_wangp.OPT_MODE, mc_wangp.MODES, mc_wangp.MODE_SHARE),
                    elem_classes=ui.classes("setup-choice"))
                gr.Markdown("The LLM fits around WanGP, steps off while it generates, and "
                            "comes back when it is idle.", elem_classes=ui.classes("hint"))
                with gr.Row(elem_classes=ui.classes("setup-pair")):
                    wangp_reserve = gr.Number(label="Kept free for WanGP (GB)",
                                              value=number(mc_wangp.OPT_RESERVE_GB,
                                                           mc_wangp.DEFAULT_RESERVE_GB),
                                              minimum=0)
                    wangp_threads = gr.Number(
                        label="Processor threads while WanGP runs (0 is half the cores)",
                        value=int(number(mc_wangp.OPT_THREADS, 0)), minimum=0, precision=0)

            # -- Advanced ---------------------------------------------------- #
            with gr.Accordion("Advanced", open=False, elem_id=ui.ident("setup", "advanced")):
                gr.Markdown("##### Placement")
                weights_ = gr.Radio(label="Weights on the card",
                                    choices=[(label, value) for value, label in WEIGHTS],
                                    value=weights(), elem_classes=ui.classes("setup-choice"))
                gr.Markdown("Automatic puts as much as fits on the card and the rest in system "
                            "RAM.", elem_classes=ui.classes("hint"))
                settings = model_settings(model)
                kinds = list(mc_llm_model_settings.CACHE_TYPES)
                current_kind = settings.cache_type if settings is not None else None
                if current_kind and current_kind not in kinds:
                    kinds.append(current_kind)
                parts["cache_type"] = gr.Radio(label="Cache type, for this model",
                                               choices=kinds, value=current_kind,
                                               interactive=model is not None,
                                               elem_id=ui.ident("setup", "cache-type"),
                                               elem_classes=ui.classes("setup-choice"))
                draft = gr.Radio(label="Draft (MTP, or a draft model)",
                                 choices=[("Automatic", "auto"), ("Off", "none")],
                                 value=accelerator_value(),
                                 elem_classes=ui.classes("setup-choice"))
                gr.Markdown("##### Pictures")
                projector = gr.Radio(
                    label="Vision projector",
                    choices=[("Loaded from the start", mc_llm_vision.PROJECTOR_ALWAYS),
                             ("When a picture is attached", mc_llm_vision.PROJECTOR_ON_DEMAND)],
                    value=chosen(mc_llm_vision.OPT_PROJECTOR, mc_llm_vision.PROJECTOR_MODES,
                                 mc_llm_vision.PROJECTOR_ALWAYS),
                    elem_classes=ui.classes("setup-choice"))
                every = gr.Radio(label="Show the model every picture in the conversation",
                                 choices=[("Off", "off"), ("On", "on")],
                                 value=_flag_choice(mc_llm_vision.OPT_EVERY_PICTURE, False),
                                 elem_classes=ui.classes("setup-choice"))
                # How much of a picture the model is shown (2026-12-15): the picture
                # itself is always kept and shown to you as it was attached.
                detail = gr.Radio(
                    label="Picture detail the model sees",
                    choices=[("Automatic", mc_llm_vision.DETAIL_AUTO),
                             ("Standard (640)", mc_llm_vision.DETAIL_STANDARD),
                             ("High (1 MP)", mc_llm_vision.DETAIL_HIGH)],
                    value=chosen(mc_llm_vision.OPT_PICTURE_DETAIL, mc_llm_vision.DETAIL_MODES,
                                 mc_llm_vision.DETAIL_AUTO),
                    elem_id=ui.ident("setup", "picture-detail"),
                    elem_classes=ui.classes("setup-choice"))
                # ffmpeg, which llama.cpp reads a video with (mc_llm_ffmpeg). Its
                # release archives carry none, so on Windows it is one download
                # from here; elsewhere the PATH's.
                gr.Markdown("##### Video")
                parts["video"] = gr.HTML(video_html(), elem_id=ui.ident("setup", "video"))
                video_install = gr.Button(install_label(), size="sm", visible=video_offered(),
                                          elem_id=ui.ident("setup", "video-install"))
                with gr.Column(visible=is_gemma(model, group_name),
                               elem_classes=ui.classes("setup-gemma")) as gemma:
                    gr.Markdown("##### Gemma 4")
                    window = gr.Radio(
                        label="Sliding-window cache",
                        choices=[("Full cache", mc_llm_runtime.FULL_WINDOW_AUTO),
                                 ("Window", mc_llm_runtime.FULL_WINDOW_NEVER)],
                        value=(mc_llm_runtime.FULL_WINDOW_NEVER
                               if chosen(mc_llm_runtime.OPT_FULL_WINDOW,
                                         mc_llm_runtime.FULL_WINDOW_MODES,
                                         mc_llm_runtime.FULL_WINDOW_AUTO)
                               == mc_llm_runtime.FULL_WINDOW_NEVER
                               else mc_llm_runtime.FULL_WINDOW_AUTO),
                        elem_classes=ui.classes("setup-choice"))
                    marker = gr.Radio(
                        label="Empty thought marker on past replies",
                        choices=[("Keep", "keep"), ("Drop", "drop")],
                        value=_flag_choice(mc_llm_template.OPT_KEEP_MARKER, True, "keep",
                                           "drop"),
                        elem_classes=ui.classes("setup-choice"))
                    gr.Markdown("Keeping it stops the cache from reading the last reply again.",
                                elem_classes=ui.classes("hint"))
                parts["gemma"] = gemma
                gr.Markdown("##### Files")
                gr.Markdown("Each device gets its llama.cpp build the first time it needs it.",
                            elem_classes=ui.classes("hint"))
                found_runtime = mc_llm_setup.recorded_runtime()
                runtime_path = gr.Textbox(
                    label="llama-server", value=str(found_runtime or ""),
                    placeholder="Path to llama-server, or to the folder holding it",
                    elem_id=ui.ident("settings", "runtime"))
                mc_llm_browse.attach(runtime_path, suffixes=(), key="runtime",
                                     allow_folders=True, title="Choose llama-server",
                                     folder_title="Choose an unpacked llama.cpp release",
                                     fallback=mc_llm_studio._folder(
                                         mc_llm_setup.RUNTIME_DIRNAME))
                use_build = gr.Button("Use your own build", size="sm")
                data_folder = gr.Textbox(
                    label="LLM data folder", value=str(option(mc_llm_paths.OPT_ROOT, "") or ""),
                    placeholder=str(mc_llm_paths.data_root()),
                    elem_id=ui.ident("setup", "data-folder"))
                mc_llm_browse.attach(data_folder, suffixes=(), key="data", allow_folders=True,
                                     title="Choose the LLM data folder",
                                     folder_title="Choose the LLM data folder")
                use_data = gr.Button("Use this data folder", size="sm")

        # -- beside them: Model folders and Loaded now ---------------------- #
        with gr.Column(scale=2, min_width=300, elem_classes=ui.classes("setup-aside")):
            with gr.Row(elem_classes=ui.classes("setup-aside-head")):
                gr.Markdown("#### Model folders")
                rescan_ = gr.Button("Rescan", size="sm", scale=0, min_width=80)
            gr.Markdown("LLM Studio looks in every folder here.",
                        elem_classes=ui.classes("hint"))
            choices, value = folder_choices()
            parts["default_folder"] = gr.Radio(label="Default for new downloads",
                                               choices=choices, value=value,
                                               visible=bool(choices),
                                               elem_classes=ui.classes("setup-choice"))
            parts["folders"] = gr.HTML(folders_html(), elem_id=ui.ident("setup", "folders"))
            add_path = gr.Textbox(label="Add a folder", value="",
                                  placeholder="A folder with models in it",
                                  elem_id=ui.ident("setup", "add-folder"))
            mc_llm_browse.attach(add_path, suffixes=(), key="add-folder", allow_folders=True,
                                 title="Choose a folder of models",
                                 folder_title="Choose a folder of models")
            add = gr.Button("Add a folder", size="sm")
            with gr.Column(visible=False, elem_id=ui.ident("setup", "move"),
                           elem_classes=ui.classes("setup-picker")) as move_panel:
                move_head = gr.HTML("")
                move_target = gr.Dropdown(label="Move to", choices=[], value=None)
                with gr.Row(elem_classes=ui.classes("setup-actions")):
                    move_go = gr.Button("Move", variant="primary", size="sm")
                    move_cancel = gr.Button("Cancel", size="sm")
                move_status = gr.HTML("")
            move_key = gr.State("")

            gr.Markdown("#### Loaded now", elem_classes=ui.classes("setup-heading"))
            parts["loaded"] = gr.HTML(loaded_html(), elem_id=ui.ident("setup", "loaded"))
            unload = gr.Button("Unload the LLM", variant="stop", size="sm",
                               elem_id=ui.ident("setup", "unload"))
            with gr.Accordion("Details", open=False):
                parts["residency"] = gr.HTML(mc_llm_studio._residency_html(),
                                             elem_id=ui.ident("settings", "residency"))
                refresh = gr.Button("Refresh", size="sm")

    # Nothing here to do without the script: Change… on a row of the table and
    # Move… on a model write what they are about into this box and press the
    # button (javascript/llm_studio_setup.js).
    nominee = gr.Textbox(value="", visible=False, container=False,
                         elem_id=ui.ident("setup", "nominee"))
    nominate = gr.Button("Change or move", visible=False,
                         elem_id=ui.ident("setup", "nominate"))

    # -- wiring ------------------------------------------------------------ #

    full = [parts[name] for name in FULL_PARTS]
    writers = [parts[name] for name in WRITER_PARTS]
    where = [parts["run_on"], parts["group"]]
    changed = []

    for control in (parts["run_on"], parts["group"]):
        _picked(control)(fn=on_press, inputs=where, outputs=full, queue=False)
    parts["again"].click(fn=on_press, inputs=where, outputs=full, queue=False)
    # Queued: a switch can download a llama.cpp build and start a server, and
    # Gradio's progress is drawn only for a queued press.
    changed.append(parts["go"].click(fn=on_go, inputs=where, outputs=full))
    changed.append(parts["wangp"].click(fn=on_wangp, inputs=where, outputs=full,
                                       queue=False))
    changed.append(parts["once"].click(fn=on_once, inputs=where, outputs=full))
    changed.append(parts["speed"].click(fn=on_speed, inputs=where, outputs=full, queue=False))

    changed.append(download_go.click(fn=on_download,
                                     inputs=where + [parts["target"], make_default],
                                     outputs=full))
    download_cancel.click(fn=on_cancel_download, outputs=[parts["notice"]], queue=False)
    # Queued, for Gradio's progress, as every download here is.
    video_install.click(fn=on_install_ffmpeg, outputs=[parts["video"], video_install])
    _picked(parts["drive"])(fn=on_drive, inputs=[parts["drive"]],
                            outputs=[parts["first_folder"]], queue=False)
    use_folder.click(fn=on_first_folder, inputs=where + [parts["first_folder"]],
                     outputs=full, queue=False)

    # The page's Change... and Move... are picks of what to open, so the latest
    # press is the one answered, never the first of two.
    nominate.click(fn=on_nominated, inputs=[nominee, parts["group"]],
                   outputs=[picker, picker_title, tiers, picked_place,
                            move_panel, move_head, move_target, move_key, move_status],
                   queue=False, trigger_mode=PICKED_TRIGGER)
    use_tier.click(fn=on_use_tier, inputs=[picked_place, tiers] + where,
                   outputs=[picker] + full, queue=False)
    close_picker.click(fn=lambda: gr.update(visible=False), outputs=[picker], queue=False)
    changed.append(use_own.click(fn=on_own_model,
                                 inputs=[model_path, mmproj_path, parts["run_on"]],
                                 outputs=[model_path, mmproj_path] + full, queue=False))
    suggest.click(fn=on_suggest, inputs=[model_path], outputs=[mmproj_path, parts["notice"]],
                  queue=False)

    _picked(parts["context"])(fn=on_context, inputs=[parts["context"]] + where,
                              outputs=full, queue=False)
    _picked(parts["cache_type"])(fn=on_cache_type, inputs=[parts["cache_type"]] + where,
                                 outputs=full, queue=False)
    _picked(weights_)(fn=on_weights, inputs=[weights_] + where, outputs=full, queue=False)

    editor = [parts["notice"], writer_editor, writer_title, writer_place, writer_model,
              writer_mmproj, writer_role] + writers
    for role in mc_llm_roles.ROLES:
        _picked(parts[f"writer_{role}"])(fn=on_writer(role), inputs=[parts[f"writer_{role}"]],
                                          outputs=editor, queue=False)
    changed.append(writer_use.click(fn=on_writer_use,
                                    inputs=[writer_role, writer_place, writer_model,
                                            writer_mmproj],
                                    outputs=[parts["notice"], writer_editor] + writers,
                                    queue=False))
    writer_cancel.click(fn=on_writer_cancel, outputs=[writer_editor] + writers, queue=False)

    notice = [parts["notice"]]
    for control, save in (
            (parts["slots"], _saver(mc_llm_runtime.OPT_LLM_SLOTS)),
            (processes, _saver(mc_llm_runtime.OPT_ROLE_PROCESSES)),
            (sharing, _saver(mc_llm_runtime.OPT_ROLE_SHARING)),
            (image_card, _saver(mc_card_queue.OPT_MODE)),
            (priority, remember_priority),
            (residency_mode, _saver(broker.OPT_MODE)),
            (release, _saver(mc_llm_runtime.OPT_RELEASE)),
            (wangp_mode, _saver(mc_wangp.OPT_MODE)),
            (draft, remember_accelerator),
            (projector, _saver(mc_llm_vision.OPT_PROJECTOR)),
            (every, _saver(mc_llm_vision.OPT_EVERY_PICTURE, as_flag=True)),
            (detail, _saver(mc_llm_vision.OPT_PICTURE_DETAIL)),
            (window, _saver(mc_llm_runtime.OPT_FULL_WINDOW)),
            (marker, _saver(mc_llm_template.OPT_KEEP_MARKER, as_flag=True, on="keep"))):
        _picked(control)(fn=save, inputs=[control], outputs=notice, queue=False)
    _picked(cap)(fn=_cap_saver, inputs=[cap], outputs=notice + [cap_gb], queue=False)
    _picked(saved)(fn=save_ram_disk_switch, inputs=[saved], outputs=notice + [ram_state],
                   queue=False)
    _picked(budget)(fn=save_ram_disk_budget, inputs=[budget], outputs=notice + [ram_state],
                    queue=False)
    use_ram_folder.click(fn=use_ram_disk_folder, inputs=[ram_folder],
                         outputs=notice + [ram_state], queue=False)
    for control, save in (
            (cap_gb, _number_saver(mc_plan.OPT_CAP_GB)),
            (headroom, _number_saver(mc_plan.OPT_SAFETY_GB)),
            (kept_free, _number_saver(mc_memory.OPT_VRAM_RESERVE)),
            (wangp_reserve, _number_saver(mc_wangp.OPT_RESERVE_GB)),
            (wangp_threads, _number_saver(mc_wangp.OPT_THREADS, whole=True))):
        _picked(control)(fn=save, inputs=[control], outputs=notice, queue=False)
    changed.append(use_build.click(fn=use_runtime, inputs=[runtime_path], outputs=notice,
                                   queue=False))
    use_data.click(fn=use_data_folder, inputs=[data_folder], outputs=notice, queue=False)

    rescan_.click(fn=on_rescan, inputs=where, outputs=full, queue=False)
    _picked(parts["default_folder"])(fn=on_default_folder,
                                     inputs=[parts["default_folder"]] + where,
                                     outputs=full, queue=False)
    add.click(fn=on_add_folder, inputs=[add_path] + where, outputs=full, queue=False)
    changed.append(move_go.click(fn=on_move, inputs=[move_key, move_target] + where,
                                 outputs=[move_status] + full))
    move_cancel.click(fn=on_move_cancel, outputs=[move_status, move_panel], queue=False)
    changed.append(unload.click(fn=on_unload, inputs=where, outputs=full, queue=False))
    refresh.click(fn=lambda: (loaded_html(), mc_llm_studio._residency_html()),
                  outputs=[parts["loaded"], parts["residency"]], queue=False)

    built.update(parts)
    built.update({
        "full": full, "where": where, "changed": changed,
        "model": model_path, "mmproj": mmproj_path, "runtime": runtime_path,
        "data_folder": data_folder, "add_folder": add_path, "make_default": make_default,
        "download_go": download_go, "download_cancel": download_cancel,
        "use_folder": use_folder, "picker": picker, "tiers": tiers, "use_tier": use_tier,
        "nominee": nominee, "nominate": nominate, "move_panel": move_panel,
        "move_target": move_target, "move_go": move_go, "move_cancel": move_cancel,
        "unload": unload, "weights": weights_, "draft": draft, "projector": projector,
        "video_install": video_install,
        "every": every, "detail": detail, "window": window, "marker": marker, "saved": saved,
        "budget": budget, "ram_folder": ram_folder, "use_ram_folder": use_ram_folder,
        "ram_state": ram_state, "processes": processes, "sharing": sharing,
        "image_card": image_card, "priority": priority, "residency_mode": residency_mode, "release": release,
        "cap": cap, "cap_gb": cap_gb, "headroom": headroom, "kept_free": kept_free,
        "wangp_mode": wangp_mode, "wangp_reserve": wangp_reserve,
        "wangp_threads": wangp_threads, "writer_editor": writer_editor,
        "writer_use": writer_use, "rescan": rescan_,
        # Everything else the Setup draws, so whoever walks the returned
        # components -- the tests that every stored setting has a control and
        # that every pick is sent as it lands -- walks all of them.
        "add": add, "close_picker": close_picker, "refresh": refresh, "suggest": suggest,
        "use_build": use_build, "use_data": use_data, "use_own": use_own,
        "picked_place": picked_place, "picker_title": picker_title,
        "move_head": move_head, "move_key": move_key, "move_status": move_status,
        "writer_cancel": writer_cancel, "writer_mmproj": writer_mmproj,
        "writer_model": writer_model, "writer_place": writer_place,
        "writer_role": writer_role, "writer_title": writer_title,
    })
    return built


# --------------------------------------------------------------------------- #
# The Quick switch: the model sheet, as a small Setup
# --------------------------------------------------------------------------- #


QUICK_PARTS = ("quick_notice", "quick_loaded", "quick_run_on", "quick_model", "quick_plan",
               "quick_go", "quick_download", "quick_wangp", "quick_once")
"""The Quick switch's parts, in the order its handlers answer."""


def quick_view(token=None, group_name: str | None = None, notice: str = "") -> dict:
    """The devices, the plan in a line or two, and the buttons it allows."""
    token = pressed(token)
    group_name = chosen_group(group_name)
    found = plan(token, group_name)
    download = found.downloadable and found.choice is not None
    size = (ui.gigabytes(found.choice.download_bytes)
            if download and found.choice.download_bytes else "")
    return {
        "quick_notice": notice,
        "quick_loaded": running_line("Loaded"),
        "quick_run_on": gr.update(choices=tile_choices(group_name, quick=True), value=token),
        "quick_model": gr.update(choices=model_choices(own=False), value=group_name),
        "quick_plan": plan_html(found, compact=True),
        "quick_go": gr.update(value=_go_label(found), visible=True) if (
            found.switchable and found.place is not None) else gr.update(visible=False),
        "quick_download": gr.update(
            value=(f"Download {found.choice.tier}" + (f" ({size})" if size else "") + "…")
            if download else "Download…", visible=download),
        "quick_wangp": gr.update(visible=found.refusal_kind == "wangp"),
        "quick_once": gr.update(value=f"Start once at {found.fits_at:,} tokens",
                                visible=True) if found.once_offered else gr.update(
                                    visible=False),
    }


def _quick_safely(*args, **kwargs) -> tuple:
    import mc_llm_runtime

    try:
        with mc_llm_runtime.glancing():
            return ordered(quick_view(*args, **kwargs), QUICK_PARTS)
    except Exception as exc:
        logger.warning("Model Chain: the Quick switch could not be drawn: %s",
                       type(exc).__name__)
        logger.debug("Model Chain: the Quick switch's view failed", exc_info=True)
        return ordered({"quick_notice": ui.notice(ui.failure(exc), "error")}, QUICK_PARTS)


def on_quick_press(token=None, group_name=None):
    return _quick_safely(token, group_name)


def on_quick_open(open_now=None, token=None, group_name=None):
    """Drawn again whenever the sheet opens; left alone when it closes."""
    if open_now not in (None, "model"):
        return ordered({}, QUICK_PARTS)
    return _quick_safely(token, group_name)


def on_quick_go(token, group_name=None, progress=gr.Progress()):
    found = plan(token, group_name)
    if not found.switchable or found.place is None:
        yield _quick_safely(token, group_name, ui.notice(found.title, "warn"))
        return
    yield ordered({"quick_notice": ui.working(f"Starting on the {found.place.name}…")},
                  QUICK_PARTS)
    outcome = switch(token, progress=progress, group_name=group_name)
    yield _quick_safely(token, group_name, "" if outcome.ok else outcome.message)


def on_quick_wangp(token, group_name=None):
    outcome = switch(token, record_only=True, group_name=group_name)
    return _quick_safely(token, group_name, outcome.message)


def on_quick_once(token, group_name=None, progress=gr.Progress()):
    found = plan(token, group_name)
    if not found.once_offered:
        yield _quick_safely(token, group_name)
        return
    yield ordered({"quick_notice": ui.working(
        f"Starting once at {found.fits_at:,} tokens…")}, QUICK_PARTS)
    outcome = switch(token, once=found.fits_at, progress=progress, group_name=group_name)
    yield _quick_safely(token, group_name, "" if outcome.ok else outcome.message)


def on_quick_unload(token=None, group_name=None):
    import mc_llm_studio

    answer = mc_llm_studio._unload_model()
    said = answer[0] if "mc-llm-notice" in str(answer[0]) else ""
    return _quick_safely(token, group_name, said)


def build_quick_switch() -> dict:
    """The Quick switch's body, built inside the model sheet the studio draws.

    Returns its parts by name, ``quick`` (the list its handlers answer in),
    ``where`` (its device and model), ``download`` and ``setup`` (the two
    presses the studio sends on to the Setup), and ``changed``.
    """
    token = pressed()
    group_name = chosen_group()
    parts: dict = {}
    parts["quick_loaded"] = gr.HTML(running_line("Loaded"),
                                    elem_id=ui.ident("quick", "loaded"))
    parts["quick_notice"] = gr.HTML("", elem_id=ui.ident("quick", "notice"))
    parts["quick_run_on"] = gr.Radio(label="Run on", choices=tile_choices(group_name,
                                                                          quick=True),
                                     value=token, elem_id=ui.ident("quick", "run-on"),
                                     elem_classes=ui.classes("setup-tiles", "quick-tiles"))
    parts["quick_model"] = gr.Dropdown(label="Model", choices=model_choices(own=False),
                                       value=group_name, elem_id=ui.ident("quick", "model"))
    parts["quick_plan"] = gr.HTML("", elem_id=ui.ident("quick", "plan"))
    with gr.Row(elem_classes=ui.classes("setup-actions")):
        parts["quick_go"] = gr.Button("Switch", variant="primary", size="sm", visible=False,
                                      elem_id=ui.ident("quick", "switch"))
        parts["quick_download"] = gr.Button("Download…", size="sm", visible=False,
                                            elem_id=ui.ident("quick", "download"))
        parts["quick_wangp"] = gr.Button("Switch when WanGP is idle", size="sm",
                                         visible=False, elem_id=ui.ident("quick", "wangp"))
        parts["quick_once"] = gr.Button("Start once", size="sm", visible=False,
                                        elem_id=ui.ident("quick", "once"))
    with gr.Row(elem_classes=ui.classes("setup-actions")):
        unload = gr.Button("Unload", variant="stop", size="sm",
                           elem_id=ui.ident("quick", "unload"))
        to_setup = gr.Button("Setup…", size="sm", elem_classes=ui.classes("nav-entry"),
                             elem_id=ui.ident("quick", "setup"))

    quick = [parts[name] for name in QUICK_PARTS]
    where = [parts["quick_run_on"], parts["quick_model"]]
    changed = []
    for control in where:
        _picked(control)(fn=on_quick_press, inputs=where, outputs=quick, queue=False)
    changed.append(parts["quick_go"].click(fn=on_quick_go, inputs=where, outputs=quick))
    changed.append(parts["quick_wangp"].click(fn=on_quick_wangp, inputs=where, outputs=quick,
                                              queue=False))
    changed.append(parts["quick_once"].click(fn=on_quick_once, inputs=where, outputs=quick))
    changed.append(unload.click(fn=on_quick_unload, inputs=where, outputs=quick,
                                queue=False))

    parts.update({"quick": quick, "where": where, "changed": changed, "unload": unload,
                  "download": parts["quick_download"], "setup": to_setup})
    return parts
