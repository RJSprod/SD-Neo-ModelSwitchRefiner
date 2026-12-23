"""The managed backbone catalogue: a short list of models, fetched safely.

LLM Studio has always been able to run any GGUF on the machine, and that is the
right floor. It is a poor *first* experience: somebody who has just installed
the extension has no GGUF, no idea which of the several thousand on Hugging Face
this application was written against, and no way to find out except by
downloading a few and comparing. So this module adds the other half -- a handful
of backbones chosen in advance, each with the settings it should run at already
decided, downloaded and verified by the extension rather than by hand.

What it is not is a downloader. There is no box to paste a URL into and no way
to reach one: the only thing this will fetch is an artifact named by
``prompt_master/models/managed-models.json``, which is checked in, reviewed like
any other source file, and carries a SHA-256 for every byte it names. That file
is the trust root. Nothing here reads a model card at run time to discover what
to download or how to run it, because a model card is somebody else's mutable
web page and this decides what a user's machine executes against.

Two lifecycles, deliberately not merged
---------------------------------------
The llama.cpp runtime is a *program this extension starts* and is installed by
``mc_llm_setup``. A GGUF is *data the program reads*, and is installed here.
They are versioned separately, break separately and are replaced separately, and
the one thing that would guarantee they could not be is a single install
function that does both.

The transaction
---------------
A download is not finished when the bytes arrive; it is finished when a
directory that did not exist becomes one that does, in a single rename. Until
that rename, everything lives under ``managed/.downloads/<id>/`` and the
installed tree does not know it exists. That is what makes the interesting
failures boring: a cancelled download is a ``.part`` file and a sidecar, a
corrupted one is a hash mismatch and a deleted ``.part``, a crash halfway is a
staging directory nothing reads. In every one of them the model that was
selected a minute ago is still selected, still on disk and still startable,
because *nothing outside the staging directory was touched at all.*

Applying is the other transaction, and it has a stricter rule: exactly one
llama-server may hold weights at a time. Downloading eight gigabytes while a
model is loaded is fine and does not disturb it; swapping which model is
resident stops the old server, waits for it to be gone, starts the new one, and
puts the old state back if the new one will not answer.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import mc_llm_paths

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

_MB = 1024**2
_GB = 1024**3

MODEL_FILENAME = "model.gguf"
MMPROJ_FILENAME = "mmproj.gguf"
DRAFT_FILENAME = "draft.gguf"
INSTALLED_FILENAME = "installed.json"
SIDECAR_FILENAME = "download-state.json"
"""The four names a managed bundle is allowed to contain.

Fixed rather than taken from the registry, and that is a security decision as
much as a tidiness one: a publisher's filename is a string from a JSON file,
and the set of strings that are safe to join onto a path is much smaller than
the set that look like it. The publisher's name is *recorded* in
``installed.json`` -- so a bundle can always say what it really is -- and is
never what anything here opens.
"""

BUNDLE_SUFFIX = ".previous"
"""Where a bundle being replaced waits until the replacement has succeeded."""

REPAIR_DIRNAME = ".projector-repair"
"""Where a projector being repaired on its own is staged.

Beside the ordinary staging directory rather than inside it, because the two
are different transactions with different contents. A repair stages one file
and writes a sidecar naming one artifact; a full download that happened to be
half finished names two, and :func:`_prepare_staging` -- quite correctly --
discards a staging directory whose sidecar disagrees with what is being
fetched now. Sharing the directory would mean an automatic vision repair threw
away eight gigabytes of somebody's paused model download.
"""

SAFETY_MARGIN_BYTES = 512 * _MB
SAFETY_MARGIN_FRACTION = 0.05
"""Free disk a download insists on beyond the bytes it is about to write.

The larger of the two. A fixed floor alone is meaningless against a 17 GB
model, and a percentage alone is meaningless against a 700 MB projector.
Neither number is precise; what they are for is refusing at the start, with a
sentence, rather than at 94% with an OSError.
"""

SWITCH_LOCK_TIMEOUT = 20.0
"""How long a switch waits for the GPU before saying something else has it.

Short because the answer to "an image generation is running" is a sentence
rather than a queue: a user who pressed Use is watching the panel, and twenty
seconds of a frozen button followed by success is a worse experience than an
immediate "Stable Diffusion is using the GPU — try again when it has finished."
"""

RESIDENT_STOP_TIMEOUT = 30.0
"""Seconds a switch waits for the previous llama-server to actually be gone.

Not a formality. The whole point of a switch is that two models never hold the
card at once, and ``stop()`` returning is a statement about a handle rather
than about a process: on Windows the server can still be unmapping a 17 GB file
for several seconds after it has been asked to exit.
"""

SMOKE_TOKENS = 8
SMOKE_TIMEOUT = 120.0
"""The health check after a switch: one very small completion.

A server that reaches ``/health`` has loaded a file. It has not necessarily
loaded a *chat model*, applied a template, or been given a projector it can
use, and every one of those fails at the first real request instead -- which,
without this, would be somebody's actual generation, several minutes later,
with the previous model long since discarded. Eight tokens is enough to prove
the template runs and costs a fraction of a second.
"""


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ManagedError(RuntimeError):
    """Something a user can act on, phrased as a sentence for the panel.

    The same contract ``mc_llm_setup.SetupError`` keeps: these strings are
    printed as-is, so they say what happened *and* what state the installation
    was left in -- "the model you had is still selected" is the half of the
    message that stops a failed download from reading like a broken install.
    """


class Cancelled(ManagedError):
    """The user pressed Cancel. Not a failure, and never reported as one."""


class Busy(ManagedError):
    """A generation is running, so the resident model must not be swapped."""


# --------------------------------------------------------------------------- #
# The registry
# --------------------------------------------------------------------------- #


REGISTRY_PATH = Path(__file__).resolve().parent / "prompt_master" / "models" / "managed-models.json"

_ID = re.compile(r"^[a-z0-9]+(?:[-.][a-z0-9]+)*$")
"""What a model id may look like. It becomes a directory name, so this is the
whole of the traversal defence: no separators, no dots on their own, no spaces,
nothing that means anything to a path parser."""

_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_FILENAME = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*/)*[A-Za-z0-9][A-Za-z0-9._-]*\.gguf$",
                       re.IGNORECASE)
"""A publisher's file name, which may sit in a folder of the repository.

Qwen4's tiers each live in a folder of their own (``UD-Q5_K_XL/...``). Every
segment starts with a letter or a digit, so ``..``, ``.``, an empty segment, a
leading slash and a backslash are all refused: the name only ever becomes the
end of a URL, and this keeps it from meaning anything but a file in that
repository."""

_SPLIT_PART = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$",
                         re.IGNORECASE)
"""llama.cpp's split naming, ``<prefix>-00001-of-00002.gguf``, as gguf-split writes it."""

MAX_SHARDS = 15
"""How many parts after the first an entry may name. A ceiling, not a design."""

_SPLIT_LOCAL = re.compile(r"^model-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$")
"""What a split bundle calls its parts on disk: ``model-00001-of-00002.gguf``.

Fixed for the reason :data:`MODEL_FILENAME` is, and shaped the way llama.cpp's
own split naming is, because llama.cpp is handed the first part and finds the
others beside it by that name alone."""

_SHA256 = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_COMMIT = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
_REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,63}$")
_RUNTIME_FAMILY = re.compile(r"^[a-z0-9]+(?:[-.][a-z0-9]+)*$")
"""What a runtime family may be called. It becomes part of a directory name
in ``mc_llm_setup``, so it is held to the same rule :data:`_ID` is."""

_SIZE = re.compile(r"^~?\s*([0-9]+(?:\.[0-9]+)?)\s*(TB|GB|MB|KB|B)$", re.IGNORECASE)
_SIZE_UNITS = {"B": 1, "KB": 1024, "MB": _MB, "GB": _GB, "TB": 1024 * _GB}


@dataclass(frozen=True)
class Artifact:
    """One file in a bundle: what to fetch, and what it must turn out to be."""

    filename: str
    """The publisher's own name for it. Used to build the URL and to record
    provenance, and never joined onto a local path -- see :data:`MODEL_FILENAME`."""
    sha256: str
    local_name: str
    size: int | None = None
    display_size: str = ""
    shared: bool = False
    """The same bytes in other entries of the catalogue, kept once per folder.

    True for Qwen4's n-gram table, which six of its eight tiers carry byte for
    byte. A shared file is stored as ``.shared/<sha256>.gguf`` in a folder and
    hard-linked into each bundle that needs it (see :mod:`mc_llm_library`)."""
    label: str = ""
    """What the file is, in a few words, for a step's label ("n-gram table")."""
    repo_id: str = ""
    revision: str = ""
    """Where this one file comes from, when it is not the entry's own repository.

    Empty for nearly every file. Two builds of one model by two publishers can
    use the same vision projector and draft model, and only one of the two
    publishes them: the other's entry names the first's, so the bytes are the
    same bytes in both bundles and are kept once (:func:`_reusable`)."""

    @property
    def approximate_bytes(self) -> int:
        """The size to plan with: exact when the registry pins one, else the
        catalogue's own display figure parsed back into a number.

        Used for the disk-space check and for the progress fraction, and for
        nothing else -- an approximation may decide how full a bar looks and
        may never decide whether a file is the right file. That is
        :attr:`sha256`'s job, and it is exact.
        """
        if self.size is not None:
            return int(self.size)
        found = _SIZE.match(str(self.display_size or "").strip())
        if not found:
            return 0
        return int(float(found.group(1)) * _SIZE_UNITS[found.group(2).upper()])

    def url(self, repo_id: str, revision: str) -> str:
        """The file's address: in its own repository when it names one, else the entry's."""
        if self.repo_id:
            repo_id, revision = self.repo_id, self.revision
        return f"https://huggingface.co/{repo_id}/resolve/{revision}/{self.filename}"


@dataclass(frozen=True)
class Multitoken:
    """Multi-token prediction, which a backbone either has inside it or has not.

    Nothing to download and nothing to place: the extra heads are tensors in
    the GGUF that was installed anyway, so the whole of this is a *claim* the
    registry makes about a file whose hash is already pinned. It is recorded
    rather than probed because the alternative -- reading the tensor list to
    look for MTP heads -- means walking past the metadata block :mod:`mc_gguf`
    has promised not to read past, to learn something a reviewer already knew
    when the entry was written.
    """

    embedded: bool = False
    draft_tokens: int = 0
    """How many tokens the publisher drafts per step. Zero leaves it to the
    runtime's own default, which is a different thing from asking for none."""


@dataclass(frozen=True)
class Drafter:
    """A draft model of the backbone's own: a second, small file beside the weights.

    Meta's Muse Glimmer 1.5 has one (DFlash, 1.9 GB), and llama.cpp runs it with
    ``--spec-type draft-dflash``. Unlike :class:`Multitoken` it is a file to
    download, which is the entry's :attr:`ManagedModel.draft`, and a context to
    find room for; a bundle without the file decodes as any other model does.
    """

    draft_tokens: int = 0
    """How many tokens the publisher drafts per step. Zero leaves it to llama.cpp."""


@dataclass(frozen=True)
class Accelerators:
    """What a backbone can be made to decode faster with, if anything.

    Absent for every entry that predates this, and an absent accelerator is
    not a slower model -- it is the model this catalogue has always run, at
    the speed it has always run at. Nothing below changes a placement, a
    sampler or a template: an accelerator is a statement about how tokens are
    produced, not about which tokens they are.
    """

    mtp: Multitoken | None = None
    dflash: Drafter | None = None

    @property
    def any(self) -> bool:
        return self.mtp is not None or self.dflash is not None


@dataclass(frozen=True)
class ManagedModel:
    """One catalogue entry: a backbone, its artifacts, and how to describe it."""

    identifier: str
    label: str
    role: str
    group: str
    family: str
    profile_id: str
    repo_id: str
    revision: str
    source_url: str
    license_url: str
    model: Artifact
    projector: Artifact | None = None
    multimodal: bool = True
    registry_version: str = ""
    accelerators: Accelerators = field(default_factory=Accelerators)
    """Optional, and optional in the strong sense: an entry without it is an
    entry this module treats exactly as it did before accelerators existed."""
    shards: tuple[Artifact, ...] = ()
    """The parts of a split model after the first, in order. Empty for every
    single-file entry, which is every entry from before Qwen4."""
    model_group: str = ""
    """Which model this entry is a tier of. Absent, an entry is a model of its own."""
    model_label: str = ""
    """What that model is called, once for all of its tiers."""
    tier: str = ""
    """This entry's quantisation within its model, e.g. ``UD-Q5_K_XL``."""
    draft: Artifact | None = None
    """The backbone's draft model, when it has one (:class:`Drafter`)."""

    @property
    def artifacts(self) -> tuple[Artifact, ...]:
        """What an ordinary install downloads: the weights, the projector, the draft model.

        The weights -- one file, or every part of a split model in order --
        and whichever of the two others the entry names, which is the whole of
        what a managed bundle holds.
        """
        sidecars = tuple(file for file in (self.projector, self.draft) if file is not None)
        return (self.model, *self.shards, *sidecars)

    @property
    def group_id(self) -> str:
        """The model this entry is a tier of: its ``model_group``, else itself."""
        return self.model_group or self.identifier

    @property
    def group_label(self) -> str:
        return self.model_label or self.label

    @property
    def tier_name(self) -> str:
        """The tier, as the catalogue names it or as the file's name does."""
        if self.tier:
            return self.tier
        from prompt_master.inference import model_choice

        return model_choice.describe(Path(self.model.filename.rsplit("/", 1)[-1]))

    @property
    def device_bytes(self) -> int:
        """What goes on a device: the first part and the projector.

        The parts after the first of a Qwen4 tier are its n-gram table, which
        llama.cpp maps from the disk as it reads it rather than placing it. The
        draft model is left out too: a start without room for it leaves it off.
        """
        projector = self.projector.approximate_bytes if self.projector is not None else 0
        return self.model.approximate_bytes + projector

    @property
    def shared_bytes(self) -> int:
        return sum(part.approximate_bytes for part in self.shards if part.shared)

    @property
    def pinned(self) -> bool:
        """Whether ``revision`` is an immutable commit rather than a branch.

        A branch still cannot install the wrong thing -- every byte is checked
        against the SHA-256 in this repository, so a publisher who re-uploads
        gets a refusal rather than a silent substitution. What it costs is the
        *quality* of that refusal: pinned, a moved branch is invisible; on a
        branch, it is a hash mismatch and a sentence asking for an extension
        update. The panel says which it is; ``scripts/pin_managed_models.py``
        turns the second into the first.
        """
        return bool(_COMMIT.match(self.revision))

    @property
    def total_bytes(self) -> int:
        return sum(artifact.approximate_bytes for artifact in self.artifacts)

    def describe(self) -> str:
        """The one line the catalogue shows: role, size, family, and speed here.

        Everything a choice between six models actually turns on, and nothing
        else. No temperature, no top-k, no cache type -- those are decided in
        ``managed_profiles`` and showing them here would turn a choice of
        backbone back into the settings screen this replaces.

        The measured rate is here because size is a bad proxy for it and the
        catalogue was implying otherwise. On one machine, both in system RAM,
        the 12B marked *Recommended* wrote at 4.9 tokens a second and the 26B
        marked *Current large baseline* wrote at 12.8 -- the larger file being
        two and a half times faster, because generation from RAM is
        bandwidth-bound and a mixture-of-experts activates a fraction of its
        weights per token. No amount of reading the sizes gets you there. One
        line of measurement does.
        """
        parts = [self.role, self._sizes()]
        if self.family:
            parts.append(self.family)
        measured = self.measured_speed()
        if measured:
            parts.append(measured)
        return " · ".join(part for part in parts if part)

    def measured_speed(self) -> str:
        """What this machine measured this backbone writing at, and where.

        llama.cpp's own figure for the requests it served, not an estimate from
        character counts. Absent until this backbone has answered at least once
        here, which is the honest state: nothing about somebody else's hardware
        belongs in this line.

        The placement is named beside it because the rate is not a property of
        the backbone alone -- the same model writes at forty tokens a second
        resident and at five from system RAM, and "measured here: 5.0 tokens/s"
        with no placement beside it reads as a fact about the model. What is
        reported is the best placement on record for this entry; see
        ``mc_llm_runtime.best_measured``.
        """
        try:
            import mc_llm_runtime

            _prompt, reply, where = mc_llm_runtime.best_measured(self.identifier)
            said = mc_llm_runtime.describe_placement_token(where)
        except Exception:
            return ""
        if reply <= 0:
            return ""
        return (f"measured here: {reply:.1f} tokens/s ({said})" if said
                else f"measured here: {reply:.1f} tokens/s")

    def _sizes(self) -> str:
        main = self.model.display_size or _bytes_label(self.model.approximate_bytes)
        for part in self.shards:
            size = part.display_size or _bytes_label(part.approximate_bytes)
            main = f"{main} + {size} {part.label}" if part.label else f"{main} + {size}"
        draft = ""
        if self.draft is not None:
            size = self.draft.display_size or _bytes_label(self.draft.approximate_bytes)
            draft = f" + {size} draft model"
        if self.projector is None:
            return f"{main}{draft} · text only"
        vision = self.projector.display_size or _bytes_label(self.projector.approximate_bytes)
        return f"{main} + {vision} vision{draft}"


@dataclass(frozen=True)
class Recommendation:
    """Which tier of a model to offer first, for one kind of device.

    Read from the catalogue's ``groups`` table: a card with at least
    ``min_vram_gb`` of memory, or -- with ``system`` -- the Intel GPU and the
    processor, which share the machine's own memory rather than having a card's.
    """

    tier: str
    min_vram_gb: float = 0.0
    system: bool = False


_registry_cache: tuple | None = None
"""``(stamp, models, recommendations)``, or ``None`` before the first read."""
_registry_lock = threading.RLock()


def registry(refresh: bool = False) -> dict[str, ManagedModel]:
    """Every catalogue entry, validated, keyed by id and in file order.

    Cached against the registry file's modification time rather than for a
    duration: it is a file in the extension, so it changes when the extension
    is updated and not otherwise, and the panel asks for it several times per
    render.
    """
    global _registry_cache

    with _registry_lock:
        try:
            stamp = REGISTRY_PATH.stat().st_mtime
        except OSError as exc:
            raise ManagedError(
                f"The managed model registry is missing ({REGISTRY_PATH}). This extension's "
                f"files are incomplete — reinstall or update it."
            ) from exc
        if not refresh and _registry_cache is not None and _registry_cache[0] == stamp:
            return dict(_registry_cache[1])
        loaded, advice = _load_catalogue(REGISTRY_PATH)
        _registry_cache = (stamp, loaded, advice)
        return dict(loaded)


def recommendations(group: str) -> tuple[Recommendation, ...]:
    """What the catalogue recommends among ``group``'s tiers, best device first.

    Empty for a group the catalogue says nothing about, which is every model
    with one tier. Never raises: a registry that cannot be read recommends
    nothing, and the caller falls back to the first entry.
    """
    try:
        registry()
    except ManagedError:
        return ()
    with _registry_lock:
        cached = _registry_cache
    if cached is None:
        return ()
    return tuple(cached[2].get(str(group or ""), ()))


def catalogue() -> list[ManagedModel]:
    """The registry as a list, in the order the file lists them.

    That order is editorial -- recommended first, the large baseline last -- and
    is the order the panel offers them in, so it is preserved rather than
    sorted.
    """
    try:
        return list(registry().values())
    except ManagedError:
        logger.warning("Model Chain: the managed model registry could not be read",
                       exc_info=True)
        return []


def entry(identifier: str) -> ManagedModel:
    """The catalogue entry ``identifier`` names.

    The only way to reach a download, and therefore the only place an id is
    turned into a URL. An id that is not in the checked-in file is refused here
    and no network access happens at all.
    """
    found = registry().get(str(identifier or "").strip())
    if found is None:
        raise ManagedError(f"{identifier!r} is not a model in the managed catalogue.")
    return found


def _load_registry(path: Path) -> dict[str, ManagedModel]:
    return _load_catalogue(path)[0]


def _load_catalogue(path: Path) -> tuple[dict[str, ManagedModel], dict]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManagedError(f"The managed model registry cannot be read ({exc}).") from exc
    if not isinstance(document, dict):
        raise ManagedError("The managed model registry is not a JSON object.")

    version = str(document.get("registry_version") or document.get("version") or "")
    found: dict[str, ManagedModel] = {}
    for raw in document.get("models") or []:
        model = _read_entry(raw, version)
        if model.identifier in found:
            raise ManagedError(f"The managed model registry lists {model.identifier} twice.")
        found[model.identifier] = model
    if not found:
        raise ManagedError("The managed model registry lists no models.")
    return found, _read_groups(document.get("groups"), found)


def _read_groups(raw, models: dict[str, ManagedModel]) -> dict:
    """The ``groups`` table: which tier of each model to offer on which device.

    Optional, like everything added to an entry after the first catalogue: a
    registry without it recommends nothing and offers each model's first
    entry, which is what the catalogue did before groups existed. Present, it
    is held to the rule the rest of the registry is -- every group it names
    has entries, every tier it names is one of them -- because a
    recommendation of a tier that does not exist is a Download button that
    fails.
    """
    if raw in (None, {}):
        return {}
    if not isinstance(raw, dict):
        raise ManagedError("The managed model registry's groups table is not a JSON object.")
    tiers: dict[str, set[str]] = {}
    for model in models.values():
        tiers.setdefault(model.group_id, set()).add(model.tier_name)
    found: dict[str, tuple[Recommendation, ...]] = {}
    for group, entry_raw in raw.items():
        if group not in tiers:
            raise ManagedError(f"The groups table names {group!r}, which no entry belongs to.")
        if not isinstance(entry_raw, dict):
            raise ManagedError(f"{group}: its groups entry is not a JSON object.")
        listed = entry_raw.get("recommendations") or []
        if not isinstance(listed, list):
            raise ManagedError(f"{group}: recommendations is not a list.")
        advice = []
        for item in listed:
            if not isinstance(item, dict):
                raise ManagedError(f"{group}: a recommendation is not a JSON object.")
            tier = str(item.get("tier") or "").strip()
            if tier not in tiers[group]:
                raise ManagedError(f"{group}: recommends {tier!r}, which is not one of its "
                                   f"tiers.")
            system = bool(item.get("system", False))
            vram = item.get("min_vram_gb")
            if system:
                if vram is not None:
                    raise ManagedError(f"{group}: a recommendation is for a card or for the "
                                       f"system, not both.")
                advice.append(Recommendation(tier=tier, system=True))
                continue
            try:
                vram = float(vram)
            except (TypeError, ValueError):
                raise ManagedError(f"{group}: a recommendation names no card size.") from None
            if not vram > 0:
                raise ManagedError(f"{group}: a recommendation's card size is not positive.")
            advice.append(Recommendation(tier=tier, min_vram_gb=vram))
        found[group] = tuple(advice)
    return found


def _read_entry(raw, registry_version: str) -> ManagedModel:
    """One registry row, refused unless every field is what it claims to be.

    Every check here is against a file inside the extension, so none of them
    can be triggered by a user -- which is exactly why they are worth having.
    A registry row is the input that decides what gets downloaded and where it
    is written, and the cost of validating one at load time is nothing next to
    the cost of finding out at write time that a filename contained ``..``.
    """
    if not isinstance(raw, dict):
        raise ManagedError("A managed model entry is not a JSON object.")

    identifier = str(raw.get("id") or "").strip()
    if not _ID.match(identifier):
        raise ManagedError(f"{identifier!r} is not a usable managed model id.")

    repo_id = str(raw.get("repo_id") or "").strip()
    if not _REPO_ID.match(repo_id):
        raise ManagedError(f"{identifier}: {repo_id!r} is not a Hugging Face repository id.")

    revision = str(raw.get("revision") or "").strip()
    if not _REVISION.match(revision) or "latest" in revision.casefold():
        raise ManagedError(f"{identifier}: {revision!r} is not a usable revision.")

    for key in ("source_url", "license_url"):
        url = str(raw.get(key) or "")
        if url and not url.startswith("https://"):
            raise ManagedError(f"{identifier}: {key} must be an HTTPS URL.")

    model = _read_artifact(identifier, raw.get("model"), MODEL_FILENAME, required=True)
    model, shards = _read_shards(identifier, model, raw.get("shards"))
    projector = _read_artifact(identifier, raw.get("projector"), MMPROJ_FILENAME,
                               required=False)
    if bool(raw.get("multimodal", True)) and projector is None:
        raise ManagedError(f"{identifier}: is marked multimodal but names no projector.")
    draft = _read_artifact(identifier, raw.get("draft"), DRAFT_FILENAME, required=False)
    accelerators = _read_accelerators(identifier, raw.get("accelerators"))
    if (draft is None) != (accelerators.dflash is None):
        raise ManagedError(f"{identifier}: a draft model and accelerators.dflash go together, "
                           f"and it names only one of them.")

    model_group = str(raw.get("model_group") or "").strip()
    if model_group and not _ID.match(model_group):
        raise ManagedError(f"{identifier}: {model_group!r} is not a usable model group id.")

    return ManagedModel(
        identifier=identifier,
        label=str(raw.get("label") or identifier),
        role=str(raw.get("role") or ""),
        group=str(raw.get("group") or ""),
        family=str(raw.get("family") or ""),
        profile_id=str(raw.get("profile") or identifier),
        repo_id=repo_id,
        revision=revision,
        source_url=str(raw.get("source_url") or ""),
        license_url=str(raw.get("license_url") or raw.get("source_url") or ""),
        model=model,
        projector=projector,
        multimodal=bool(raw.get("multimodal", True)),
        registry_version=registry_version,
        accelerators=accelerators,
        draft=draft,
        shards=shards,
        model_group=model_group,
        model_label=str(raw.get("model_label") or "").strip(),
        tier=str(raw.get("tier") or "").strip(),
    )


def split_name(part: int, total: int) -> str:
    """What part ``part`` of ``total`` is called in a split bundle."""
    return f"model-{part:05d}-of-{total:05d}.gguf"


def _read_shards(identifier: str, model: Artifact, raw) -> tuple[Artifact, tuple[Artifact, ...]]:
    """The parts of a split model after the first, and the first renamed to match.

    A split model is downloaded as the publisher's parts and stored under
    llama.cpp's own split names (:func:`split_name`), because llama.cpp is
    handed part one and finds the rest beside it by name. The publisher's names
    are checked to be the parts they claim to be, in order -- a catalogue that
    listed part two as the model would otherwise install a bundle whose first
    file is a table and whose second is the weights, and every byte of both
    would verify.
    """
    if raw in (None, []):
        return model, ()
    if not isinstance(raw, list):
        raise ManagedError(f"{identifier}: shards is not a list.")
    if len(raw) > MAX_SHARDS:
        raise ManagedError(f"{identifier}: names more parts than this extension will install.")
    total = len(raw) + 1
    model = dataclasses.replace(model, local_name=split_name(1, total))
    parts = [model]
    for number, item in enumerate(raw, start=2):
        part = _read_artifact(identifier, item, split_name(number, total), required=True)
        # Only a part after the first can be shared: the first is what makes a
        # tier the tier it is.
        parts.append(dataclasses.replace(part, shared=bool(item.get("shared", False))))
    stems = set()
    for number, part in enumerate(parts, start=1):
        folder, _, name = part.filename.rpartition("/")
        found = _SPLIT_PART.match(name)
        if (found is None or int(found.group("part")) != number
                or int(found.group("total")) != total):
            raise ManagedError(f"{identifier}: {part.filename} is not part {number} of "
                               f"{total} of a split model.")
        stems.add((folder, found.group("stem")))
    if len(stems) != 1:
        raise ManagedError(f"{identifier}: its parts are not the parts of one model.")
    return model, tuple(parts[1:])


def _read_accelerators(identifier: str, raw) -> Accelerators:
    """The optional accelerator block, validated like everything else here.

    Absent is the common case and returns an empty :class:`Accelerators`
    rather than ``None``, so every caller asks the same question of every
    entry. Present and malformed is a refusal, for the reason the rest of this
    validator exists: a registry row decides what a machine downloads and how
    it is started, and "the key was there but was not a mapping" must not
    become "the accelerator was quietly ignored".
    """
    if raw in (None, {}):
        return Accelerators()
    if not isinstance(raw, dict):
        raise ManagedError(f"{identifier}: accelerators is not a JSON object.")

    mtp = None
    raw_mtp = raw.get("mtp")
    if raw_mtp not in (None, {}):
        if not isinstance(raw_mtp, dict):
            raise ManagedError(f"{identifier}: accelerators.mtp is not a JSON object.")
        mtp = Multitoken(embedded=bool(raw_mtp.get("embedded", False)),
                         draft_tokens=_whole(identifier, raw_mtp.get("draft_tokens"),
                                             "accelerators.mtp.draft_tokens"))

    dflash = None
    raw_dflash = raw.get("dflash")
    if raw_dflash is not None:
        if not isinstance(raw_dflash, dict):
            raise ManagedError(f"{identifier}: accelerators.dflash is not a JSON object.")
        dflash = Drafter(draft_tokens=_whole(identifier, raw_dflash.get("draft_tokens"),
                                             "accelerators.dflash.draft_tokens"))

    return Accelerators(mtp=mtp, dflash=dflash)


def _whole(identifier: str, value, field_name: str) -> int:
    """A non-negative whole number, or zero when the registry left it out."""
    if value is None:
        return 0
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ManagedError(f"{identifier}: {field_name} is not a whole number.") from None
    if number < 0:
        raise ManagedError(f"{identifier}: {field_name} cannot be negative.")
    return number


def _fraction(identifier: str, value, field_name: str) -> float:
    """A probability, which is the only shape any of these fields has."""
    if value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ManagedError(f"{identifier}: {field_name} is not a number.") from None
    if not 0.0 <= number <= 1.0:
        raise ManagedError(f"{identifier}: {field_name} is not between 0 and 1.")
    return number


def _cache_type(identifier: str, value) -> str:
    """One of llama.cpp's own cache-type spellings, or ``""`` for unspecified.

    Checked against :mod:`mc_llm_context`'s table rather than against a regular
    expression, because this string is passed to llama-server as an argument
    and the set of values it accepts is a list somebody wrote down, not a
    shape. An unknown one is a refusal here rather than a server that will not
    start on somebody's machine.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    import mc_llm_context

    if text not in mc_llm_context.KV_TYPE_BYTES:
        raise ManagedError(f"{identifier}: {text!r} is not a key/value cache type.")
    return text


def _read_artifact(identifier: str, raw, local_name: str, required: bool) -> Artifact | None:
    if raw in (None, {}):
        if required:
            raise ManagedError(f"{identifier}: names no model file.")
        return None
    if not isinstance(raw, dict):
        raise ManagedError(f"{identifier}: an artifact entry is not a JSON object.")

    filename = str(raw.get("filename") or "").strip()
    if not _FILENAME.match(filename):
        raise ManagedError(f"{identifier}: {filename!r} is not a usable GGUF filename.")

    sha256 = str(raw.get("sha256") or "").strip()
    if not _SHA256.match(sha256):
        raise ManagedError(f"{identifier}: {filename} has no complete SHA-256.")

    size = raw.get("bytes")
    if size is not None:
        try:
            size = int(size)
        except (TypeError, ValueError):
            raise ManagedError(f"{identifier}: {filename} has an unreadable byte count.") from None
        if size <= 0:
            raise ManagedError(f"{identifier}: {filename} has an impossible byte count.")

    # A file from another repository is held to the rule an entry is, and to one
    # more: its revision is a commit. The entry's own page is where a reader
    # looks, so a branch of somebody else's moving under it is not a thing to
    # find out from a hash that stopped matching.
    repo_id = str(raw.get("repo_id") or "").strip()
    revision = str(raw.get("revision") or "").strip()
    if repo_id or revision:
        if not _REPO_ID.match(repo_id):
            raise ManagedError(f"{identifier}: {repo_id!r} is not a Hugging Face repository id.")
        if not _COMMIT.match(revision):
            raise ManagedError(f"{identifier}: {filename} comes from another repository and "
                               f"names no commit of it.")

    return Artifact(filename=filename, sha256=sha256.casefold(), local_name=local_name,
                    size=size, display_size=str(raw.get("display_size") or ""),
                    label=str(raw.get("label") or "").strip(),
                    repo_id=repo_id, revision=revision)


# --------------------------------------------------------------------------- #
# What is on disk
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Installed:
    """A verified bundle on disk, as its own ``installed.json`` describes it."""

    identifier: str
    root: Path
    model: Path
    mmproj: Path | None
    registry_version: str = ""
    revision: str = ""
    profile_id: str = ""
    profile_version: str = ""
    hashes: dict = field(default_factory=dict)
    installed_at: float = 0.0
    shards: tuple[Path, ...] = ()
    """The parts of a split model after the first, in order, as the manifest
    names them -- on disk or not, which is what :attr:`complete` asks."""
    tier: str = ""
    label: str = ""
    group: str = ""
    sizes: dict = field(default_factory=dict)
    """What the manifest recorded each stored file's size as, by stored name."""
    shared: tuple[str, ...] = ()
    """The stored names that are a table several bundles share."""
    draft: Path | None = None
    """The backbone's draft model, when it has one and it is on disk."""

    @property
    def sees(self) -> bool:
        return self.mmproj is not None

    @property
    def weights(self) -> tuple[Path, ...]:
        """Every file llama.cpp loads as the model: the first part and the rest."""
        return (self.model, *self.shards)

    @property
    def files(self) -> tuple[Path, ...]:
        """Every file of the bundle that is a model's: the projector and the draft
        model when present."""
        return (*self.weights,
                *(path for path in (self.mmproj, self.draft) if path is not None))

    @property
    def complete(self) -> bool:
        """Whether every part of the model is on disk: what a server needs to start."""
        return all(part.is_file() for part in self.weights)

    def matches(self, model: ManagedModel) -> bool:
        """Whether what is on disk is what the registry now describes.

        Compared by hash, because that is the only field that means anything: a
        registry update that renames a file or moves to a pinned revision has
        not changed the bytes, and re-downloading eight gigabytes to obtain the
        same eight gigabytes would be a poor way to celebrate it. A *changed*
        hash is a different model wearing the same id, and the panel says so.

        A draft model the entry names and the folder no longer holds is not a
        match either, so that downloading again fetches it: nothing else would.
        """
        if model.draft is not None and self.draft is None:
            return False
        wanted = {artifact.local_name: artifact.sha256 for artifact in model.artifacts}
        return all(str(self.hashes.get(name, "")).casefold() == sha
                   for name, sha in wanted.items())


_NOT_BUNDLE_PARENTS = (*mc_llm_paths.PRIVATE_DIRNAMES, REPAIR_DIRNAME)
"""Directories whose contents are never a bundle, however complete they look:
a download before its promotion, a move before its rename, a repair."""


def _stored_name(value) -> str:
    """A stored file name from a manifest, or ``""`` when it is not one of ours.

    A manifest is a file on somebody's disk, so what it calls its files is held
    to the rule a registry row is: only the fixed names a bundle may contain
    are ever joined onto its directory.
    """
    name = str(value or "")
    if (name in (MODEL_FILENAME, MMPROJ_FILENAME, DRAFT_FILENAME)
            or _SPLIT_LOCAL.match(name)):
        return name
    return ""


def _manifest_files(document: dict) -> list[dict]:
    """Every file a manifest lists, as ``{stored_as, sha256, bytes, role, shared}``.

    From the ``files`` list a manifest has had since split models, and from the
    two ``artifacts`` every older one has otherwise. Both describe the same
    files; the second cannot describe more than two.
    """
    listed = document.get("files")
    found: list[dict] = []
    if isinstance(listed, list) and listed:
        for item in listed:
            if not isinstance(item, dict):
                continue
            name = _stored_name(item.get("stored_as"))
            role = str(item.get("role") or "")
            if not name or role not in ("model", "shard", "projector", "draft"):
                continue
            found.append({"stored_as": name, "sha256": str(item.get("sha256") or "").casefold(),
                          "bytes": item.get("bytes"), "role": role,
                          "shared": bool(item.get("shared", False))})
        return found
    artifacts = document.get("artifacts") or {}
    if not isinstance(artifacts, dict):
        return found
    for key, fixed in (("model", MODEL_FILENAME), ("projector", MMPROJ_FILENAME)):
        item = artifacts.get(key)
        if not isinstance(item, dict):
            continue
        name = _stored_name(item.get("stored_as") or fixed)
        if name:
            found.append({"stored_as": name, "sha256": str(item.get("sha256") or "").casefold(),
                          "bytes": item.get("bytes"), "role": key, "shared": False})
    return found


def _read_bundle(folder) -> Installed | None:
    """The bundle in ``folder`` as its own manifest describes it, or ``None``.

    Identity by content: what the folder is called and where it sits decide
    nothing, its ``installed.json`` does -- so a bundle moved to another drive
    is the bundle it was. A directory that is a download before its promotion,
    a move before its rename or a bundle waiting to be replaced is never one,
    whatever its manifest says: those are exactly the directories that hold a
    manifest *before* they are anything.
    """
    try:
        folder = Path(folder)
    except TypeError:
        return None
    if (folder.name.endswith(BUNDLE_SUFFIX) or folder.name in _NOT_BUNDLE_PARENTS
            or folder.parent.name in _NOT_BUNDLE_PARENTS
            or folder.parent.parent.name in _NOT_BUNDLE_PARENTS):
        return None
    try:
        document = json.loads((folder / INSTALLED_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict):
        return None
    identifier = str(document.get("model_id") or folder.name).strip()
    if not _ID.match(identifier):
        return None

    files = _manifest_files(document)
    models = [item for item in files if item["role"] == "model"]
    if len(models) != 1:
        return None
    model = folder / models[0]["stored_as"]
    if not model.is_file():
        return None
    shards = tuple(folder / item["stored_as"] for item in files if item["role"] == "shard")
    projectors = [item for item in files if item["role"] == "projector"]
    mmproj = folder / (projectors[0]["stored_as"] if projectors else MMPROJ_FILENAME)
    drafts = [folder / item["stored_as"] for item in files if item["role"] == "draft"]

    sizes = {}
    for item in files:
        try:
            sizes[item["stored_as"]] = int(item["bytes"])
        except (TypeError, ValueError):
            continue
    return Installed(
        identifier=identifier,
        root=folder,
        model=model,
        mmproj=mmproj if mmproj.is_file() else None,
        registry_version=str(document.get("registry_version") or ""),
        revision=str(document.get("revision") or ""),
        profile_id=str(document.get("profile") or ""),
        profile_version=str(document.get("profile_version") or ""),
        hashes={item["stored_as"]: item["sha256"] for item in files if item["sha256"]},
        installed_at=float(document.get("installed_at") or 0.0),
        shards=shards,
        tier=str(document.get("tier") or ""),
        label=str(document.get("label") or ""),
        group=str(document.get("model_group") or ""),
        sizes=sizes,
        shared=tuple(item["stored_as"] for item in files if item["shared"]),
        draft=drafts[0] if drafts and drafts[0].is_file() else None,
    )


_seen_lock = threading.Lock()
_seen: dict[str, list[Path]] = {}
"""Bundles found somewhere other than ``<folder>/<id>``, by id.

A bundle somebody moved one level down by hand is still that bundle -- its
manifest says so -- and once a path has shown where it is, asking for it by id
finds it there too."""

_SEEN_LIMIT = 16


def _remember(bundle: Installed) -> None:
    with _seen_lock:
        known = _seen.setdefault(bundle.identifier, [])
        if any(_same_path(path, bundle.root) for path in known):
            return
        known.append(bundle.root)
        del known[:-_SEEN_LIMIT]


def _same_path(first, second) -> bool:
    """Whether two paths name one place, as the platform compares them."""
    return _path_key(first) == _path_key(second)


def _path_key(path) -> str:
    try:
        return os.path.normcase(str(Path(path).expanduser().resolve()))
    except (OSError, ValueError, RuntimeError):
        return os.path.normcase(os.path.abspath(str(path)))


def _homes() -> list[Path]:
    """Where bundles live: every model folder's, then today's managed folder.

    Asked of :mod:`mc_llm_library`, which knows the folders, and never allowed
    to fail: a folder list that cannot be read is the list this extension had
    before there was one, which is today's managed folder alone.
    """
    found: list[Path] = []
    try:
        import mc_llm_library

        found = list(mc_llm_library.homes())
    except Exception:
        logger.debug("Model Chain: could not read the model folders", exc_info=True)
    legacy = mc_llm_paths.managed_models_root()
    if not any(_same_path(home, legacy) for home in found):
        found.append(legacy)
    return found


def _default_home() -> Path:
    """Where a download nobody chose a folder for goes.

    The folder chosen as the default for downloads, and today's managed folder
    until one has been -- which is where every download went before there were
    folders to choose from.
    """
    try:
        import mc_llm_library

        return Path(mc_llm_library.default_home())
    except Exception:
        logger.debug("Model Chain: could not read the default model folder", exc_info=True)
        return mc_llm_paths.managed_models_root()


def _bundle_dirs(identifier: str) -> list[Path]:
    places = [home / identifier for home in _homes()]
    with _seen_lock:
        seen = list(_seen.get(identifier, ()))
    for path in seen:
        if not any(_same_path(path, place) for place in places):
            places.append(path)
    return places


def bundles(identifier: str) -> list[Installed]:
    """Every copy of ``identifier`` on disk, complete or not, best first.

    Best is a complete copy, then one of what the catalogue describes now, then
    the copy LLM Studio is set to run, then folder order. Nearly always one copy
    or none: a second exists while a move is between its rename and its delete,
    or when somebody copied a bundle by hand.
    """
    identifier = str(identifier or "").strip()
    if not _ID.match(identifier):
        return []
    found: list[Installed] = []
    for folder in _bundle_dirs(identifier):
        bundle = _read_bundle(folder)
        if bundle is None or bundle.identifier != identifier:
            continue
        if any(_same_path(bundle.root, other.root) for other in found):
            continue
        found.append(bundle)
    if len(found) < 2:
        return found
    try:
        model = entry(identifier)
    except ManagedError:
        model = None
    recorded = {_path_key(path) for path in _recorded_models()}

    def rank(bundle: Installed) -> tuple:
        current = model is not None and bundle.matches(model)
        return (not bundle.complete, not current, _path_key(bundle.model) not in recorded)

    return sorted(found, key=rank)


def _recorded_models() -> list[Path]:
    """Every model path the setup state records: the installation's and each role's."""
    state = _read_state()
    roles = state.get("roles")
    sections = [state, *(roles.values() if isinstance(roles, dict) else ())]
    paths = mc_llm_paths.app_paths()
    found = []
    for section in sections:
        if not isinstance(section, dict) or not section.get("model"):
            continue
        try:
            found.append(paths.locate(str(section["model"])))
        except (OSError, ValueError):
            continue
    return found


def installed(identifier: str, home=None) -> Installed | None:
    """The bundle on disk for ``identifier``, or ``None`` when there is not one.

    Searched for in every model folder, so a bundle moved to another drive is
    still installed; ``home`` asks about one folder only. A bundle missing a
    part of its model is not installed: a server could not start from it.

    Cheap on purpose: it reads small JSON files and stats large ones. It does
    *not* re-hash them, because this is called every time the Setup panel is
    drawn and a panel that hashed twenty gigabytes to render itself would never
    finish. The hashes were checked when the bundle was promoted, and nothing
    but the user can have changed the files since.
    """
    identifier = str(identifier or "").strip()
    if not _ID.match(identifier):
        return None
    if home is not None:
        bundle = _read_bundle(Path(home) / identifier)
        if bundle is None or bundle.identifier != identifier or not bundle.complete:
            return None
        return bundle
    for bundle in bundles(identifier):
        if bundle.complete:
            return bundle
    return None


def bundle_root(identifier: str, home=None) -> Path:
    """Where ``identifier``'s bundle is, or where a new one would go.

    The bundle on disk when there is one, wherever it is; otherwise its place in
    ``home``, or -- with no home named -- in the folder downloads go to: the one
    chosen as the default, or today's managed folder before one has been.

    Checked to be directly inside that folder: this is the function every path
    in the module is built from, and a containment rule enforced at the one
    place paths are made is a rule that cannot be forgotten at the twenty places
    they are used.
    """
    identifier = str(identifier or "").strip()
    if not _ID.match(identifier):
        raise ManagedError(f"{identifier!r} is not a usable managed model id.")
    if home is None:
        found = installed(identifier)
        if found is not None:
            return found.root
        home = _default_home()
    return _contained(Path(home), identifier)


def _contained(home: Path, identifier: str) -> Path:
    if not _ID.match(str(identifier or "")):
        raise ManagedError(f"{identifier!r} is not a usable managed model id.")
    base = Path(home).resolve()
    candidate = (base / identifier).resolve()
    if candidate.parent != base:
        raise ManagedError(f"{identifier!r} does not resolve inside the models folder.")
    return candidate


def _download_home(identifier: str) -> Path:
    """Where a download of ``identifier`` with no folder named goes.

    Beside the copy already on disk -- a newer revision replaces an older one
    where it is, as it always has -- or beside a download already under way,
    which carries on from where it stopped; otherwise the default folder.
    """
    for bundle in bundles(identifier):
        if bundle.root.name == identifier:
            return bundle.root.parent
    for home in _homes():
        if (home / mc_llm_paths.STAGING_DIRNAME / identifier / SIDECAR_FILENAME).is_file():
            return home
    return _default_home()


def staging_root(identifier: str, home=None) -> Path:
    """Where ``identifier`` is downloaded to before it is promoted.

    In the folder the bundle will be promoted into, so the promotion is a
    rename within one drive.
    """
    identifier = str(identifier or "").strip()
    base = Path(home) if home is not None else _download_home(identifier)
    _contained(base, identifier)  # the same check, for the same reason
    return base / mc_llm_paths.STAGING_DIRNAME / identifier


def _bundle_of(path) -> Installed | None:
    """The bundle ``path`` is a file of (or is), wherever it is on disk."""
    if not path:
        return None
    try:
        resolved = Path(path).expanduser().resolve()
    except (OSError, ValueError, RuntimeError, TypeError):
        return None
    bundle = _read_bundle(resolved if resolved.is_dir() else resolved.parent)
    if bundle is None:
        return None
    if not any(_same_path(bundle.root, home / bundle.identifier) for home in _homes()):
        _remember(bundle)
    return bundle


def identify_path(path) -> str | None:
    """The managed model a path belongs to, if it is a file of a managed bundle.

    What makes the catalogue survive contact with the manual chooser. A managed
    bundle sits in a folder the model chooser scans, so a downloaded backbone
    appears in that list like any other GGUF -- and picking it there used to be
    indistinguishable from picking a stranger's file, which would have silently
    dropped the hidden profile that is the whole point of having downloaded it.
    Recognising the path puts it back.

    By content: the bundle's own ``installed.json`` says what it is, in any
    model folder and after any move.
    """
    bundle = _bundle_of(path)
    return bundle.identifier if bundle is not None else None


# --------------------------------------------------------------------------- #
# Selection state (section 6 of the design intent)
# --------------------------------------------------------------------------- #


SOURCE_MANAGED = "managed"
SOURCE_MANUAL = "manual"

STATE_KEY_SOURCE = "source"
STATE_KEY_ID = "managed_model_id"
STATE_KEY_PROFILE = "managed_profile"
STATE_KEY_PROFILE_VERSION = "managed_profile_version"


@dataclass(frozen=True)
class Selection:
    """Which backbone every LLM mode resolves, and where its settings come from.

    Three states rather than two, and the third is the one worth naming:
    ``managed`` with an id nothing on disk answers to. That is what a user who
    deleted a bundle by hand has, and the honest thing to do with it is to fall
    back to manual behaviour -- run the recorded file with the installation's
    own settings -- rather than to apply a profile to weights that may no
    longer be there.
    """

    source: str = SOURCE_MANUAL
    identifier: str = ""
    profile_id: str = ""
    profile_version: str = ""

    @property
    def managed(self) -> bool:
        return self.source == SOURCE_MANAGED and bool(self.identifier)


def selection(state: dict | None = None) -> Selection:
    """What the state file says is selected. Never raises."""
    if state is None:
        state = _read_state()
    source = str(state.get(STATE_KEY_SOURCE) or SOURCE_MANUAL).strip().casefold()
    identifier = str(state.get(STATE_KEY_ID) or "").strip()
    if source != SOURCE_MANAGED or not identifier:
        return Selection()
    return Selection(SOURCE_MANAGED, identifier,
                     str(state.get(STATE_KEY_PROFILE) or identifier),
                     str(state.get(STATE_KEY_PROFILE_VERSION) or ""))


def active_profile(chosen: Selection | None = None):
    """The :class:`ManagedProfile` in force, or ``None`` on a manual install.

    ``None`` is not a failure state: it is what "the user chose their own GGUF"
    looks like, and it is what makes the Settings page's context size and cache
    types authoritative again. A managed selection whose profile this build has
    never heard of also lands here -- see :func:`managed_profiles.profile`.
    """
    from prompt_master.models import managed_profiles

    picked = selection() if chosen is None else chosen
    if not picked.managed:
        return None
    return managed_profiles.profile(picked.profile_id or picked.identifier)


def follow_path(model_path) -> Selection:
    """Set the source to match a model somebody chose by hand. Returns it.

    Called after the manual boxes and the model sheet's chooser have recorded a
    path, and it is the whole of what keeps those two routes and this one
    telling the same story.

    Both directions matter. Picking a stranger's GGUF while a managed backbone
    was selected has to clear the selection, or the profile written for one
    model would be applied to another -- an 8192 context and a q8_0 cache
    silently imposed on a file that was never measured for them. And picking a
    *managed* bundle's own weights out of the ordinary chooser -- which happens
    the moment one is downloaded, because the managed root is under the folder
    that chooser scans -- has to restore the selection, or a curated backbone
    would quietly run as an anonymous GGUF with the previous model's settings.

    The projector is restored with the profile, and that is the regression this
    line exists to close rather than a convenience. The ordinary chooser records
    a model with no projector -- correctly, because a filename proves nothing
    about which weights a projector was made for -- and clears ``mmproj`` doing
    it. Recognising the managed path afterwards used to put back the identity
    and not the association, which left a state file that knew a multimodal
    backbone was selected and reported that it had no eyes. A registry entry is
    not a guess (invariant I-8): it is the exact artifact this bundle was
    downloaded with, so it is what goes back.

    Recorded whether or not the file is on disk at this moment, because those
    are two different facts (section 10). What the state file holds is "the
    compatible projector to use when vision is needed"; whether that artifact
    is present is a question for the filesystem, and whether it is *loaded* is
    a question for the running process. Dropping the association because the
    file is missing is what turns a repairable bundle into a text-only one.
    """
    bundle = _bundle_of(model_path)
    identifier = bundle.identifier if bundle is not None else None
    state = _read_state()
    current = selection(state)

    if identifier is not None:
        try:
            model = entry(identifier)
        except ManagedError:
            model = None
        if model is not None:
            projector = _recorded_projector(model, bundle.root)
            settled = (current.managed and current.identifier == identifier
                       and (projector is None or str(state.get("mmproj") or "") == projector))
            if settled:
                return current
            updated = {**state, STATE_KEY_SOURCE: SOURCE_MANAGED,
                       STATE_KEY_ID: model.identifier,
                       STATE_KEY_PROFILE: model.profile_id,
                       STATE_KEY_PROFILE_VERSION: _profile_version()}
            if projector is not None:
                updated["mmproj"] = projector
            _write_state(updated)
            logger.info("Model Chain: the chosen GGUF is the managed backbone %s; its profile "
                        "applies%s", model.identifier,
                        " and its vision projector stays associated" if projector else "")
            return selection()

    select_manual()
    return selection()


def _recorded_projector(model: ManagedModel, root=None) -> str | None:
    """How the state file should name ``model``'s projector, or ``None``.

    ``None`` for a text-only entry, which must not have an ``mmproj`` written
    for it: an entry the catalogue declares no projector for has none to
    associate, and inventing a path to a file that will never exist would make
    every later vision request fail on a missing artifact instead of saying
    plainly that this backbone does not see.

    ``root`` is the copy of the bundle being chosen, when the caller knows it;
    otherwise the one :func:`bundle_root` finds.
    """
    if model.projector is None:
        return None
    try:
        where = Path(root) if root is not None else bundle_root(model.identifier)
        return mc_llm_paths.app_paths().record(where / model.projector.local_name)
    except (ManagedError, OSError, ValueError):
        logger.debug("Model Chain: could not name the projector for %s", model.identifier,
                     exc_info=True)
        return None


def select_manual() -> None:
    """Record that the user is running their own GGUF again.

    Called by the manual model boxes rather than by anything here. Without it,
    a state file could say ``managed`` while naming a hand-picked file, and the
    hidden profile for a model that is no longer loaded would be applied to one
    that is.
    """
    state = _read_state()
    if str(state.get(STATE_KEY_SOURCE) or SOURCE_MANUAL) == SOURCE_MANUAL:
        return
    _write_state({**state, STATE_KEY_SOURCE: SOURCE_MANUAL, STATE_KEY_ID: "",
                  STATE_KEY_PROFILE: "", STATE_KEY_PROFILE_VERSION: ""})


def _read_state() -> dict:
    from prompt_master.core.config import read_json

    try:
        state = read_json(mc_llm_paths.app_paths().state_file)
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write_state(state: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    paths = mc_llm_paths.app_paths()
    paths.data.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.state_file, state)


# --------------------------------------------------------------------------- #
# Status, for the panel
# --------------------------------------------------------------------------- #


NOT_DOWNLOADED = "Not downloaded"
INSTALLED = "Installed"
ACTIVE = "Active"
SUPERSEDED = "Installed — older revision"
PARTIAL = "Download interrupted"


@dataclass(frozen=True)
class Status:
    """One catalogue entry, and everything the panel needs to draw it."""

    model: ManagedModel
    state: str
    bundle: Installed | None = None
    detail: str = ""

    @property
    def ready(self) -> bool:
        """Downloaded and current: the button says Use rather than Download."""
        return self.state in (INSTALLED, ACTIVE)

    @property
    def active(self) -> bool:
        return self.state == ACTIVE


def status(model: ManagedModel, chosen: Selection | None = None) -> Status:
    """What state ``model`` is in. Never raises -- the panel renders this."""
    picked = selection() if chosen is None else chosen
    try:
        bundle = installed(model.identifier)
    except Exception:
        logger.debug("Model Chain: could not read the managed bundle for %s",
                     model.identifier, exc_info=True)
        bundle = None

    if bundle is None:
        if _staged_bytes(model) > 0:
            return Status(model, PARTIAL, None,
                          "Part of this download is already on disk; it will carry on from "
                          "there.")
        return Status(model, NOT_DOWNLOADED, None, _pin_note(model))
    if model.draft is not None and bundle.draft is None and model.draft.sha256 in {
            str(value).casefold() for value in bundle.hashes.values()}:
        return Status(model, SUPERSEDED, bundle,
                      "Its draft model is missing from its folder, so replies decode one token "
                      "at a time. Download it again to put it back; only that file is fetched.")
    if not bundle.matches(model):
        return Status(model, SUPERSEDED, bundle,
                      "The catalogue now names different files for this backbone. Download "
                      "it again to move to them; what is installed keeps working until you "
                      "do.")
    if picked.managed and picked.identifier == model.identifier:
        return Status(model, ACTIVE, bundle, "Every LLM Studio mode is using this backbone.")
    return Status(model, INSTALLED, bundle, "Downloaded and verified. Ready to use.")


def statuses() -> list[Status]:
    """Every catalogue entry's state, read once against one selection."""
    picked = selection()
    return [status(model, picked) for model in catalogue()]


def _pin_note(model: ManagedModel) -> str:
    if model.pinned:
        return ""
    return ("This entry resolves its files from the publisher's branch rather than a pinned "
            "commit. Every byte is still checked against the hash in this extension, so a "
            "changed file is refused rather than installed.")


def _staged_bytes(model: ManagedModel) -> int:
    """How much of ``model`` is already sitting in a staging directory, in any folder."""
    total = 0
    for home in _homes():
        try:
            staging = staging_root(model.identifier, home)
        except ManagedError:
            return 0
        for artifact in model.artifacts:
            for name in (artifact.local_name, artifact.local_name + ".part"):
                try:
                    total += (staging / name).stat().st_size
                except OSError:
                    continue
    return total


# --------------------------------------------------------------------------- #
# The download transaction (section 7 of the design intent)
# --------------------------------------------------------------------------- #


WAITING = "Waiting"
RUNNING = "Running"
DONE = "Done"
FAILED = "Failed"
CANCELLED = "Cancelled"
LINKED = "Linked, no download"
COPIED = "Copied, no download"
LEFT = "Left in place"
"""What a step can be in. :data:`LINKED` and :data:`COPIED` are a file taken from
somewhere on this machine instead of being downloaded again; :data:`LEFT` is a
move's original that could not be deleted yet."""

CANNOT_LINK = "This drive cannot hard-link files, so it was copied."

COPY_BLOCK_BYTES = 8 * _MB


@dataclass(frozen=True)
class Step:
    """One line of what a download or a move is doing, as the panel draws it.

    ``fraction`` is ``None`` while there is nothing to measure; ``note`` says
    what the label cannot, such as why a file was copied rather than linked.
    """

    label: str
    state: str = WAITING
    fraction: float | None = None
    note: str = ""


class _Steps:
    """The whole list of steps, handed to a listener each time it changes.

    A change of fraction alone is said at most every :data:`QUIET_SECONDS`: a
    download reports every chunk, and a listener redrawing a panel for each one
    would spend more time drawing than the download spends downloading.
    """

    QUIET_SECONDS = 0.2

    def __init__(self, sink=None):
        self._sink = sink
        self.rows: list[Step] = []
        self._said = 0.0

    def add(self, label: str, state: str = WAITING) -> int:
        self.rows.append(Step(label, state))
        return len(self.rows) - 1

    def update(self, index: int, *, quiet: bool = False, **changes) -> None:
        old = self.rows[index]
        new = dataclasses.replace(old, **changes)
        if new == old:
            return
        self.rows[index] = new
        if quiet and (new.label, new.state, new.note) == (old.label, old.state, old.note):
            if (time.monotonic() - self._said < self.QUIET_SECONDS
                    and new.fraction not in (None, 1.0)):
                return
        self.emit()

    def emit(self) -> None:
        if self._sink is None:
            return
        self._said = time.monotonic()
        try:
            self._sink(list(self.rows))
        except Exception:
            # A panel that failed to draw a line is not a reason to throw away
            # twenty gigabytes of somebody's download.
            logger.debug("Model Chain: a step listener failed", exc_info=True)

    def stop(self, state: str) -> None:
        """Mark whatever was under way as :data:`FAILED` or :data:`CANCELLED`."""
        changed = False
        for index, row in enumerate(self.rows):
            if row.state == RUNNING:
                self.rows[index] = dataclasses.replace(row, state=state)
                changed = True
        if changed:
            self.emit()


_operations_lock = threading.Lock()
_operations: dict[str, str] = {}


@contextlib.contextmanager
def _operation(key: str, doing: str):
    """One download or move of a model at a time, process-wide.

    Two downloads of one model would write into one staging directory, and a
    move of a model being downloaded would copy half a bundle. The key is the
    model's library identity, ``managed:<id>`` for a catalogue model.
    """
    with _operations_lock:
        if key in _operations:
            raise ManagedError(f"That model is already being {_operations[key]}. Wait for it "
                               f"to finish.")
        _operations[key] = doing
    try:
        yield
    finally:
        with _operations_lock:
            _operations.pop(key, None)


def busy(key: str) -> str:
    """What is being done to the model ``key`` names right now, or ``""``."""
    with _operations_lock:
        return _operations.get(key, "")


@dataclass(frozen=True)
class _Reuse:
    """A file already on this machine that a download can take instead of fetching it."""

    source: Path
    linkable: bool
    """On the same drive as the folder it is wanted in, so a hard link costs nothing."""
    place: str
    """The model folder it is in, for the step's label."""


@dataclass(frozen=True)
class _Planned:
    artifact: Artifact
    reuse: _Reuse | None = None
    staged: bool = False
    """Already complete in the staging directory, from an earlier attempt."""


def download(identifier: str, on_status=None, on_progress=None,
             cancel: threading.Event | None = None, *, home=None,
             on_step=None) -> Installed:
    """Fetch, verify and install one managed bundle. Changes no selection.

    Seven steps, and the order is the whole design: resolve the entry from the
    checked-in registry, check there is room, stage every file under
    ``.downloads``, verify each one against its committed SHA-256 and its GGUF
    header, write the manifest, and only then rename the finished directory
    into place. Applying it is a separate call and a separate press --
    a download that succeeds while a model is loaded must not disturb the model
    that is loaded.

    ``home`` is the folder the bundle goes into (see :mod:`mc_llm_library`,
    which turns a model folder into one). Without it a download goes where it
    always has: beside a copy already on disk, or the default folder for
    downloads, or today's managed folder until a default has been chosen. The
    staging directory is in that same folder, so the promotion is a rename on
    one drive.

    A bundle already installed and still matching the catalogue is returned
    without a single HTTP request, wherever it is. That check is here rather
    than only in the panel because it is a property of the operation and not of
    the button: nothing should be able to spend eight gigabytes of somebody's
    connection re-fetching a file that is already on their disk, whichever
    route asked for it. A file another bundle already holds -- the projector
    four Gemma tiers share, the n-gram table six Qwen4 tiers share -- is linked
    rather than fetched, and copied where a link cannot be made.

    ``on_step`` is handed the whole list of :class:`Step` each time it changes.
    """
    say = on_status or (lambda _text: None)
    tick = on_progress or (lambda _fraction: None)

    model = entry(identifier)                                          # STEP 1
    for already in bundles(model.identifier):
        if already.complete and already.matches(model):
            say(f"{model.label} is already downloaded.")
            tick(1.0)
            steps = _Steps(on_step)
            steps.add("Already downloaded", DONE)
            steps.emit()
            return already

    home = Path(home) if home is not None else _download_home(model.identifier)
    staging = staging_root(model.identifier, home)
    target = _contained(home, model.identifier)
    with _operation(f"managed:{model.identifier}", "downloaded"):
        return _download(model, home, staging, target, say, tick, cancel, on_step)


def _download(model: ManagedModel, home: Path, staging: Path, target: Path, say, tick,
              cancel, on_step) -> Installed:
    planned = _plan(model, home, staging)
    _preflight(model, staging, home=home, planned=planned)            # STEP 2
    _prepare_staging(model, staging)                                   # STEPS 3, 4

    steps = _Steps(on_step)
    rows = [steps.add(_step_label(model, item)) for item in planned]
    check = steps.add("Check SHA-256")
    place = steps.add("Move into place")
    steps.emit()

    def stop_if_cancelled() -> None:
        _check_cancelled(cancel)

    total = max(sum(item.artifact.approximate_bytes for item in planned), 1)
    taken: list[tuple[_Planned, int]] = []
    try:
        done_before = 0
        for item, row in zip(planned, rows):                           # STEP 3
            _check_cancelled(cancel)
            artifact = item.artifact
            destination = staging / artifact.local_name
            if item.reuse is not None and _take(item, destination, home, steps, row,
                                                stop_if_cancelled):
                say(f"{artifact.filename}: reused the copy already on this machine.")
                taken.append((item, row))
            else:
                if item.reuse is not None:
                    steps.update(row, label=_fetch_label(model, artifact), state=WAITING,
                                 fraction=None, note="")
                _download_one(model, artifact, destination, steps, row, check, say, tick,
                              cancel, done_before, total)
            done_before += artifact.approximate_bytes
            tick(min(done_before / total, 1.0))

        # STEP 5. The downloader checked every file it fetched before giving it a
        # name; a file taken from elsewhere on this machine is checked here, and
        # a header is read for all of them -- the part a hash cannot tell.
        steps.update(check, state=RUNNING)
        hashing = max(sum(item.artifact.approximate_bytes for item, _row in taken), 1)
        hashed = 0
        for item, row in taken:
            artifact = item.artifact
            destination = staging / artifact.local_name
            say(f"Verifying {artifact.filename}…")

            def progress(done, _total, base=hashed):
                _check_cancelled(cancel)
                steps.update(check, fraction=min((base + done) / hashing, 1.0), quiet=True)

            if not _verified(destination, artifact, progress):
                logger.info("Model Chain: a file reused from this machine for %s no longer "
                            "matches its hash, so it is downloaded instead", model.identifier)
                destination.unlink(missing_ok=True)
                _forget_shared(item)
                steps.update(row, label=_fetch_label(model, artifact), state=WAITING,
                             fraction=None, note="")
                _download_one(model, artifact, destination, steps, row, check, say, tick,
                              cancel, 0, total)
            hashed += artifact.approximate_bytes
        for artifact in model.artifacts:
            say(f"Verifying {artifact.filename}…")
            _check_gguf(staging / artifact.local_name, artifact)
        steps.update(check, state=DONE, fraction=1.0)

        say("Installing…")
        steps.update(place, state=RUNNING)
        _write_manifest(model, staging)                                # STEP 6
        _promote(staging, target)
    except Cancelled:
        steps.stop(CANCELLED)
        raise
    except BaseException:
        steps.stop(FAILED)
        raise

    _share_tables(target, home)
    _tidy_shared(home)
    bundle = _read_bundle(target)
    if bundle is None or bundle.identifier != model.identifier:
        steps.stop(FAILED)
        raise ManagedError(
            f"{model.label} was downloaded and verified, but the installed bundle cannot be "
            f"read back from {target}. Nothing else was changed."
        )
    steps.update(place, state=DONE, fraction=1.0)
    tick(1.0)
    logger.info("Model Chain: managed backbone %s downloaded, verified and installed",
                model.identifier)
    return bundle


def _download_one(model: ManagedModel, artifact: Artifact, destination: Path, steps: _Steps,
                  row: int, check: int, say, tick, cancel, base: int, total: int) -> None:
    """One file fetched by the vendored downloader, its step kept up to date."""
    share = artifact.approximate_bytes
    steps.update(row, state=RUNNING, fraction=0.0)
    say(f"Downloading {artifact.filename}…")

    def report(done, _expected):
        _check_cancelled(cancel)
        tick(min((base + min(done, share or done)) / total, 1.0))
        if not share:
            return
        steps.update(row, fraction=min(done / share, 1.0), quiet=True)
        if done >= share and not steps.rows[row].note:
            # The bytes are all here; the downloader is hashing them before it
            # gives the file its name.
            steps.update(row, note="Checking SHA-256…")
            if steps.rows[check].state == WAITING:
                steps.update(check, state=RUNNING)

    _fetch(model, artifact, destination, report, say)
    steps.update(row, state=DONE, fraction=1.0, note="")


def _plan(model: ManagedModel, home: Path, staging: Path) -> list[_Planned]:
    """What each file of ``model`` will take: what is staged, what is reused, the rest fetched."""
    planned = []
    for artifact in model.artifacts:
        if (staging / artifact.local_name).is_file():
            planned.append(_Planned(artifact, staged=True))
            continue
        planned.append(_Planned(artifact, _reusable(model, artifact, home)))
    return planned


def _remaining(planned, staging: Path) -> tuple[int, int]:
    """``(bytes still to write, the part of them that is a shared table)``.

    A file linked from the same drive costs nothing; one copied from another
    costs its size; one to fetch costs what has not arrived yet.
    """
    total = table = 0
    for item in planned:
        artifact = item.artifact
        if item.staged or (item.reuse is not None and item.reuse.linkable):
            continue
        if item.reuse is not None:
            need = artifact.approximate_bytes
        else:
            have = 0
            for name in (artifact.local_name, artifact.local_name + ".part"):
                try:
                    have = max(have, (staging / name).stat().st_size)
                except OSError:
                    continue
            need = max(artifact.approximate_bytes - have, 0)
        total += need
        if artifact.shared:
            table += need
    return total, table


def download_cost(identifier: str, home) -> tuple[int, bool, int]:
    """What downloading ``identifier`` into ``home`` would add to that drive.

    ``(bytes, reuses_shared, table_bytes)``: the bytes to write, whether a
    shared table already on that drive is reused rather than written again, and
    how much of the bytes is a table it has to keep a copy of. Nothing at all
    for a bundle already there and current. Asked by the folder chooser, before
    anything is downloaded.
    """
    model = entry(identifier)
    home = Path(home)
    existing = installed(model.identifier, home)
    if existing is not None and existing.matches(model):
        return 0, False, 0
    staging = staging_root(model.identifier, home)
    planned = _plan(model, home, staging)
    total, table = _remaining(planned, staging)
    reuses = any(item.artifact.shared and item.reuse is not None and item.reuse.linkable
                 for item in planned)
    return total, reuses, table


def margin_for(remaining: int) -> int:
    """The free space a download insists on beyond the bytes it writes."""
    return max(SAFETY_MARGIN_BYTES, int(remaining * SAFETY_MARGIN_FRACTION))


def free_bytes(path) -> int | None:
    """Free space on the drive ``path`` is on (or would be), ``None`` when it will not say."""
    probe = _existing_ancestor(path)
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def _existing_ancestor(path) -> Path:
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return probe


def _device_of(path) -> int | None:
    try:
        return _existing_ancestor(path).stat().st_dev
    except OSError:
        return None


def _reusable(model: ManagedModel, artifact: Artifact, home: Path) -> _Reuse | None:
    """The best copy of ``artifact`` already on this machine, or ``None``.

    A copy on the drive ``home`` is on wins, because a hard link there costs no
    space at all; any other copy is still better than the network.
    """
    found = None
    drive = _device_of(home)
    for candidate in _reuse_candidates(model, artifact, home):
        linkable = drive is not None and _device_of(candidate) == drive
        if linkable:
            return _Reuse(candidate, True, _place_of(candidate))
        if found is None:
            found = _Reuse(candidate, False, _place_of(candidate))
    return found


def _reuse_candidates(model: ManagedModel, artifact: Artifact, home):
    """Every file on this machine recorded as exactly ``artifact``'s bytes, nearest first.

    Matched on the SHA-256 alone. The filename and the revision are how the
    catalogue talks about a file; the hash is what the file *is*, and two
    entries whose hashes agree cannot disagree about a byte. Nearest is the
    folder's own shared table, then a bundle in that folder, then the same
    everywhere else. This entry's own bundles come before any other entry's:
    re-running a download to repair a bundle that is already on disk is exactly
    the shape of "these bytes are already here".
    """
    homes = [Path(home), *(other for other in _homes() if not _same_path(other, home))]
    try:
        entries = list(registry().values())
    except ManagedError:
        entries = [model]
    ordered = [model, *(other for other in entries if other.identifier != model.identifier)]
    seen: set[str] = set()
    for where in homes:
        candidates = [where / mc_llm_paths.SHARED_DIRNAME / f"{artifact.sha256}.gguf"]
        for other in ordered:
            bundle = _read_bundle(where / other.identifier)
            if bundle is None or bundle.identifier != other.identifier:
                continue
            candidates.extend(bundle.root / name for name, sha in bundle.hashes.items()
                              if sha == artifact.sha256)
        for candidate in candidates:
            key = _path_key(candidate)
            if key in seen or not candidate.is_file():
                continue
            seen.add(key)
            yield candidate


def _place_of(path) -> str:
    """The model folder ``path`` is in, as a step names it."""
    try:
        import mc_llm_library

        return str(mc_llm_library.folder_of(path))
    except Exception:
        logger.debug("Model Chain: could not tell which model folder a file is in",
                     exc_info=True)
        return str(Path(path).parent)


def _what(model: ManagedModel, artifact: Artifact) -> str:
    """What a file is, in a step's words: "19.4 GB file", "vision projector"."""
    if model.projector is not None and artifact.local_name == model.projector.local_name:
        return "vision projector"
    if model.draft is not None and artifact.local_name == model.draft.local_name:
        return "draft model"
    size = _decimal_label(artifact.approximate_bytes)
    if artifact.local_name == model.model.local_name:
        return f"{size} file"
    if artifact.label:
        return f"{size} {artifact.label}"
    names = [part.local_name for part in model.shards]
    number = names.index(artifact.local_name) + 2 if artifact.local_name in names else 0
    return f"{size} part {number}" if number else f"{size} file"


def _fetch_label(model: ManagedModel, artifact: Artifact) -> str:
    return f"Download the {_what(model, artifact)}"


def _step_label(model: ManagedModel, item: _Planned) -> str:
    if item.reuse is None:
        return _fetch_label(model, item.artifact)
    if item.reuse.linkable:
        return f"Reuse the {_what(model, item.artifact)} already in {item.reuse.place}"
    return f"Copy the {_what(model, item.artifact)} from {item.reuse.place}"


def _take(item: _Planned, destination: Path, home: Path, steps: _Steps, row: int,
          check) -> bool:
    """Put a file already on this machine at ``destination``. ``False``: download it.

    A hard link where the drive allows one -- the same bytes under a second
    name, costing nothing -- and a copy where it does not, which still saves
    the download. Its hash is checked with the rest, before anything is
    promoted.
    """
    reuse = item.reuse
    destination.parent.mkdir(parents=True, exist_ok=True)
    note = ""
    if reuse.linkable:
        try:
            with _shared_lock:
                os.link(reuse.source, destination)
            steps.update(row, state=LINKED, fraction=1.0)
            return True
        except (OSError, AttributeError, NotImplementedError):
            logger.info("Model Chain: a drive could not hard-link a file a download reuses, "
                        "so it is copied instead")
            note = CANNOT_LINK
            _room_for_copy(item.artifact, home)
    size = max(item.artifact.approximate_bytes, 1)
    copied = 0
    steps.update(row, state=RUNNING, fraction=0.0, note=note)

    def moved(count: int) -> None:
        nonlocal copied
        copied += count
        steps.update(row, fraction=min(copied / size, 1.0), quiet=True)

    try:
        _copy_file(reuse.source, destination, moved, check)
    except Cancelled:
        with contextlib.suppress(OSError):
            destination.unlink()
        raise
    except OSError:
        logger.info("Model Chain: a file a download reuses could not be copied, so it is "
                    "downloaded instead")
        with contextlib.suppress(OSError):
            destination.unlink()
        return False
    steps.update(row, state=COPIED, fraction=1.0, note=note)
    return True


def _room_for_copy(artifact: Artifact, home: Path) -> None:
    """Refuse, with the preflight's sentence, a copy the drive has no room for.

    The preflight counted a link as free; a drive that turned out not to take
    links is asked again for the copy, rather than failing at 94% with an
    OSError.
    """
    need = artifact.approximate_bytes
    margin = margin_for(need)
    free = free_bytes(home)
    if free is None or free >= need + margin:
        return
    raise ManagedError(
        f"{artifact.filename} needs about {_bytes_label(need)} plus {_bytes_label(margin)} of "
        f"headroom to be copied, and {_existing_ancestor(home)} has {_bytes_label(free)} free. "
        f"Nothing was installed and the model you are using is unchanged."
    )


def _verified(path: Path, artifact: Artifact, progress=None) -> bool:
    """Whether ``path`` is byte for byte what ``artifact`` declares."""
    try:
        if artifact.size is not None and path.stat().st_size != artifact.size:
            return False
        from prompt_master.provisioning.verifier import digest_of

        return digest_of(path, progress).casefold() == artifact.sha256
    except Cancelled:
        raise
    except Exception:
        logger.debug("Model Chain: could not check %s against the catalogue", artifact.filename,
                     exc_info=True)
        return False


def _forget_shared(item: _Planned) -> None:
    """A folder's shared table that no longer hashes is no longer offered to anyone.

    Only its name in ``.shared`` goes: every bundle holding the same bytes holds
    a name of its own, and the next download keeps a verified copy there again.
    """
    reuse = item.reuse
    if reuse is None or reuse.source.parent.name != mc_llm_paths.SHARED_DIRNAME:
        return
    with _shared_lock, contextlib.suppress(OSError):
        reuse.source.unlink()
        logger.info("Model Chain: a shared table that no longer matched its hash was forgotten")


_shared_lock = threading.Lock()
"""Held while a name is added to or taken from a folder's ``.shared`` directory,
so a table is never removed between being found and being linked."""


def _share_tables(root: Path, home) -> None:
    """Keep each shared table of the bundle at ``root`` once in its folder.

    As ``<folder>/.shared/<sha256>.gguf``, a hard link to the bundle's own part:
    no copy, and the next tier that needs the same table links to it. A drive
    that cannot link keeps no such name, and the next tier copies the table
    from this bundle instead.
    """
    bundle = _read_bundle(root)
    if bundle is None:
        return
    for name in bundle.shared:
        sha = str(bundle.hashes.get(name) or "")
        source = bundle.root / name
        if not _SHA256.match(sha) or not source.is_file():
            continue
        kept = Path(home) / mc_llm_paths.SHARED_DIRNAME / f"{sha}.gguf"
        with _shared_lock:
            if kept.exists():
                continue
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, kept)
            except (OSError, AttributeError, NotImplementedError):
                logger.debug("Model Chain: a shared table could not be kept once in its folder",
                             exc_info=True)


def _tidy_shared(home) -> int:
    """Remove each of a folder's shared tables no bundle holds any more.

    A table whose only name is its own in ``.shared`` (a link count of one) is
    a table nothing uses. Removing it never takes anything from a bundle: every
    bundle holds a name of its own for the same bytes. Returns how many went.
    """
    folder = Path(home) / mc_llm_paths.SHARED_DIRNAME
    removed = 0
    with _shared_lock:
        try:
            entries = list(folder.iterdir())
        except OSError:
            return 0
        for path in entries:
            if path.suffix != ".gguf":
                continue
            try:
                if path.is_file() and path.stat().st_nlink <= 1:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        with contextlib.suppress(OSError):
            folder.rmdir()
    if removed:
        logger.info("Model Chain: removed %d shared table(s) no model uses any more", removed)
    return removed


def _copy_file(source, destination, on_bytes=None, check=None) -> str:
    """Copy ``source`` to ``destination``, hashing what is read. Returns the SHA-256.

    The hash is of the bytes as they were read from the original, which is what
    a copy of a file of the user's own -- one no catalogue has a hash for -- is
    checked against afterwards. ``check`` is called between blocks and may
    raise to stop the copy.
    """
    digest = hashlib.sha256()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(source, "rb") as reader, open(destination, "wb") as writer:
        while True:
            if check is not None:
                check()
            block = reader.read(COPY_BLOCK_BYTES)
            if not block:
                break
            writer.write(block)
            digest.update(block)
            if on_bytes is not None:
                on_bytes(len(block))
        writer.flush()
        os.fsync(writer.fileno())
    with contextlib.suppress(OSError):
        shutil.copystat(source, destination)
    return digest.hexdigest()


def repair_projector(identifier: str, on_status=None, on_progress=None,
                     cancel: threading.Event | None = None) -> Path:
    """Put ``identifier``'s registry-declared vision projector back on disk.

    Design intent section 12: a managed installation is not fully valid merely
    because an old manifest remembers that a projector once existed. If the
    registry requires ``mmproj.gguf`` and the file is missing, truncated, or
    fails its hash, that bundle is *incomplete for vision* -- and the repair is
    automatic, because the alternative is asking a user to go and find a file
    this extension already knows the exact name, revision and SHA-256 of.

    Deliberately not ``download(identifier)``. That call is a whole-bundle
    transaction: it stages every artifact, verifies every artifact, and renames
    a finished directory over the installed one. Re-running it to obtain one
    missing sidecar would re-verify -- and, when the manifest no longer matches,
    re-fetch -- seventeen gigabytes of weights that are already on the disk and
    quite possibly mmapped by a llama-server that is answering requests. So the
    same verified downloader is reused a file at a time, and the finished file
    is moved in beside weights that were never touched.

    The model's own bytes are the invariant here: nothing in this function
    removes, renames or rewrites ``model.gguf``, and a failure at any step
    leaves an installation that still runs exactly as it did, without eyes.
    """
    say = on_status or (lambda _text: None)
    tick = on_progress or (lambda _fraction: None)

    model = entry(identifier)
    if model.projector is None:
        raise ManagedError(f"{model.label} has no vision projector in this extension's "
                           f"catalogue, so there is nothing to repair.")
    bundle = installed(model.identifier)
    if bundle is None:
        raise ManagedError(f"{model.label} is not installed, so its vision projector cannot be "
                           f"repaired on its own. Download the backbone first.")

    target = bundle.root / model.projector.local_name
    if _is_the_declared_artifact(target, model.projector):
        # Present and correct, and the manifest simply did not say so -- which
        # is what an interrupted repair or a hand-copied file looks like.
        _record_projector(bundle.root, model)
        tick(1.0)
        return target

    home = bundle.root.parent
    staging = _repair_staging(model.identifier, home)
    _preflight(model, staging, artifacts=(model.projector,), home=home)
    _prepare_staging(model, staging, artifacts=(model.projector,))

    destination = staging / model.projector.local_name
    total = max(model.projector.approximate_bytes, 1)
    _check_cancelled(cancel)
    if not _adopt_local_copy(model, model.projector, destination, say, home=home):
        say(f"Downloading {model.projector.filename}…")

        def report(done, _expected):
            _check_cancelled(cancel)
            tick(min(done / total, 1.0))

        _fetch(model, model.projector, destination, report, say)
    _check_cancelled(cancel)

    say(f"Verifying {model.projector.filename}…")
    _check_gguf(destination, model.projector)
    _install_beside(destination, target)
    _record_projector(bundle.root, model)
    shutil.rmtree(staging, ignore_errors=True)
    tick(1.0)
    logger.info("Model Chain: repaired the vision projector for managed backbone %s",
                model.identifier)
    return target


def _repair_staging(identifier: str, home=None) -> Path:
    """Where a single-artifact repair for ``identifier`` is staged."""
    base = Path(home) if home is not None else _download_home(identifier)
    _contained(base, identifier)  # the same containment check every path here gets
    return base / mc_llm_paths.STAGING_DIRNAME / REPAIR_DIRNAME / identifier


def _is_the_declared_artifact(path: Path, artifact: Artifact) -> bool:
    """Whether ``path`` is byte-for-byte the file the catalogue declares.

    Size first because it is a stat and settles the common case -- a truncated
    or half-written file -- without reading a gigabyte. The hash is what
    actually decides, and it is read rather than remembered: a manifest saying
    a file verified once is a statement about the past, and this is somebody's
    disk.
    """
    if not path.is_file():
        return False
    return _verified(path, artifact)


def _install_beside(source: Path, target: Path) -> None:
    """Move one verified artifact into an installed bundle, atomically.

    ``os.replace`` rather than a delete and a rename: the moment between those
    two is a bundle with no projector at all, and a power cut inside it is an
    installation that has lost a file it used to have. A staging directory on
    another filesystem cannot be renamed across, so that case copies to a name
    nothing reads and replaces from there -- the same guarantee, one copy later.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(source, target)
        return
    except OSError:
        logger.debug("Model Chain: a repaired projector could not be renamed into place; "
                     "copying it instead", exc_info=True)
    incoming = target.with_name(target.name + ".incoming")
    try:
        shutil.copy2(source, incoming)
        os.replace(incoming, target)
    except OSError as exc:
        with contextlib.suppress(OSError):
            incoming.unlink()
        raise ManagedError(
            f"The verified vision projector could not be moved into {target.parent} ({exc}). "
            f"It is still at {source} and the model you are running is unchanged."
        ) from None


def _record_projector(root: Path, model: ManagedModel) -> None:
    """Note the repaired projector in the bundle's own ``installed.json``.

    Without it the manifest keeps describing a bundle with no projector, which
    is what :meth:`Installed.matches` reads -- so the panel would go on offering
    to re-download a backbone whose files are now complete, and the local-reuse
    optimisation would not see a projector it could hard-link for the next
    tier of the same family.
    """
    if model.projector is None:
        return
    try:
        document = json.loads((root / INSTALLED_FILENAME).read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            return
        described = {
            "filename": model.projector.filename,
            "stored_as": model.projector.local_name,
            "sha256": model.projector.sha256,
            "bytes": _size_of(root / model.projector.local_name),
        }
        artifacts = document.get("artifacts")
        document["artifacts"] = artifacts = dict(artifacts) if isinstance(artifacts, dict) else {}
        artifacts["projector"] = described
        files = document.get("files")
        if isinstance(files, list) and files:
            kept = [item for item in files
                    if not (isinstance(item, dict) and item.get("role") == "projector")]
            kept.append({**described, "role": "projector", "shared": False})
            document["files"] = kept
        _write_json(root / INSTALLED_FILENAME, document)
    except (OSError, ValueError, ManagedError):
        logger.debug("Model Chain: could not record a repaired projector in its bundle",
                     exc_info=True)


def _preflight(model: ManagedModel, staging: Path, artifacts=None, *, home=None,
               planned=None) -> None:
    """STEP 2 — is there room? Asked before anything is created or stopped.

    Against the *remaining* bytes rather than the whole bundle, so resuming a
    download that is nine tenths done is not refused by a disk that has room
    for the last tenth -- and a file linked from elsewhere on the same drive
    costs nothing. Measured on the drive the download goes to. The margin is
    deliberately generous: llama.cpp mmaps these files and a filesystem with
    nothing left is a machine with bigger problems than a failed download.
    """
    root = Path(home) if home is not None else mc_llm_paths.managed_models_root()
    if planned is None:
        planned = [_Planned(artifact)
                   for artifact in (model.artifacts if artifacts is None else artifacts)]
    remaining, _table = _remaining(planned, staging)
    if remaining <= 0:
        return

    margin = margin_for(remaining)
    probe = _existing_ancestor(root)
    free = free_bytes(root)
    if free is None:
        # A drive that will not answer is not a reason to refuse: the download
        # itself will fail with a real error if there is genuinely no room, and
        # refusing on a failed stat would break the feature on network shares.
        logger.debug("Model Chain: could not measure the free space for a download")
        return
    if free >= remaining + margin:
        return
    raise ManagedError(
        f"{model.label} needs about {_bytes_label(remaining)} plus "
        f"{_bytes_label(margin)} of headroom, and {probe} has {_bytes_label(free)} free. "
        f"Nothing was downloaded and the model you are using is unchanged."
    )


def _prepare_staging(model: ManagedModel, staging: Path, artifacts=None) -> None:
    """STEPS 3 and 4 — the staging directory, and the sidecar that guards it.

    The sidecar is what makes resuming safe rather than merely possible. A
    ``.part`` file is a pile of bytes with no memory of what it was going to
    be: if the registry has moved to a different quantisation since it was
    written, appending to it produces a file that is exactly the right length
    and is not any model at all. So the expectations are written down first,
    and a staging directory whose sidecar does not match the entry being
    downloaded now is discarded rather than continued.

    The catalogue's own version is not one of them: a new catalogue that adds a
    model has not changed the bytes of this one, and a paused download of it
    should carry on rather than start again.
    """
    def expected_of(artifact: Artifact) -> dict:
        found = {"filename": artifact.filename, "sha256": artifact.sha256,
                 "bytes": artifact.size}
        if artifact.repo_id:
            # Only where there is one to say, so a download paused before a file
            # could have a repository of its own still matches and carries on.
            found.update(repo_id=artifact.repo_id, revision=artifact.revision)
        return found

    wanted = {
        "revision": model.revision,
        "repo_id": model.repo_id,
        "artifacts": {artifact.local_name: expected_of(artifact)
                      for artifact in (model.artifacts if artifacts is None
                                       else artifacts)},
    }
    sidecar = staging / SIDECAR_FILENAME
    try:
        current = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        current = None
    if current is not None:
        expected = current.get("expected") if isinstance(current, dict) else None
        if isinstance(expected, dict):
            expected = {key: value for key, value in expected.items()
                        if key != "registry_version"}
        if expected != wanted:
            logger.info("Model Chain: discarding a staged download of %s — the catalogue "
                        "entry has changed since it was started", model.identifier)
            shutil.rmtree(staging, ignore_errors=True)

    try:
        staging.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ManagedError(f"The models folder cannot be created ({exc}).") from exc
    _write_json(sidecar, {"expected": wanted, "started_at": time.time()})


def _adopt_local_copy(model: ManagedModel, artifact: Artifact, destination: Path,
                      say, home=None) -> bool:
    """Take an identical, already-installed file instead of downloading it again.

    What a repair uses; a download plans the same reuse for every file (see
    :func:`_reusable`). A bundle that already holds a file with exactly the
    hash this one wants is linked into staging -- the same inode, no copy, no
    second allocation -- or copied where a link cannot be made, which still
    saves the download.

    Optional, and written so that it is: every failure here returns ``False``
    and the caller downloads the file exactly as it always did. The hash is
    re-read from the source before it is trusted, because "verified when it was
    promoted" is a statement about the past and this is somebody's disk.
    """
    if destination.exists():
        return False
    source = _identical_installed_file(model, artifact, home)
    if source is None:
        return False

    say(f"{artifact.filename}: already on disk from another backbone; verifying…")
    if not _verified(source, artifact):
        logger.info("Model Chain: the copy of %s on disk no longer matches its recorded "
                    "hash, so it is being downloaded rather than reused", artifact.filename)
        return False

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
            how = "linked"
        except (OSError, AttributeError, NotImplementedError):
            shutil.copy2(source, destination)
            how = "copied"
    except OSError:
        logger.debug("Model Chain: could not reuse the local copy of %s", artifact.filename,
                     exc_info=True)
        with contextlib.suppress(OSError):
            destination.unlink()
        return False

    say(f"{artifact.filename}: reused the verified copy already on disk.")
    logger.info("Model Chain: %s %s into %s — identical hash, nothing downloaded",
                how, artifact.filename, model.identifier)
    return True


def _identical_installed_file(model: ManagedModel, artifact: Artifact,
                              home=None) -> Path | None:
    """The nearest file on this machine recorded with exactly ``artifact``'s hash."""
    where = Path(home) if home is not None else _download_home(model.identifier)
    for candidate in _reuse_candidates(model, artifact, where):
        return candidate
    return None


def _fetch(model: ManagedModel, artifact: Artifact, destination: Path, report, say) -> None:
    """One artifact, resumed where possible and verified before it is kept.

    The transfer itself is the vendored provisioning downloader, unchanged: it
    already does HTTP Range resumption, the retry budget that only counts
    attempts which moved no bytes, the 416-means-start-again rule, and the
    verify-then-rename that keeps a failed hash from ever becoming a file with
    a real name. Re-implementing that here to add a catalogue would have been
    two downloaders to keep correct instead of one.
    """
    from prompt_master.provisioning.downloader import download as fetch
    from prompt_master.provisioning.manifest import Component

    component = Component(
        component_id=f"{model.identifier}:{artifact.local_name}",
        url=artifact.url(model.repo_id, model.revision),
        destination=artifact.local_name,
        size=artifact.size,
        sha256=artifact.sha256,
        version=artifact.revision or model.revision,
    )
    try:
        component.validate()
    except ValueError as exc:
        raise ManagedError(f"{model.label}: {exc}") from None

    try:
        fetch(component, destination, report, notice=lambda text: say(f"{artifact.filename}: {text}"))
    except Cancelled:
        raise
    except ValueError as exc:
        # The downloader's own words for a size or hash failure. Restated,
        # because "SHA-256 mismatch for model.gguf" is a true sentence that
        # tells a user nothing about what to do, and this is the one failure
        # that means the extension itself is out of date.
        raise ManagedError(
            f"{artifact.filename} downloaded, but its contents are not what this extension's "
            f"catalogue says they should be ({exc}). The published file has changed since "
            f"this version of the extension was released — update the extension rather than "
            f"retrying. Nothing was installed and your current model is unchanged."
        ) from None
    except OSError as exc:
        raise ManagedError(f"{artifact.filename} could not be written ({exc}). Nothing was "
                           f"installed and your current model is unchanged.") from None
    except Exception as exc:
        raise ManagedError(
            f"{artifact.filename} could not be downloaded ({exc}). What has arrived is kept, "
            f"so pressing Download again carries on from there; your current model is "
            f"unchanged."
        ) from None


def _check_gguf(path: Path, artifact: Artifact) -> None:
    """STEP 5 — the part a hash cannot tell you.

    A file can match its SHA-256 perfectly and still be the wrong *kind* of
    thing: a publisher who uploads an ONNX export under a ``.gguf`` name, or a
    projector where a model should be, produces a bundle that verifies and then
    fails at llama-server startup with a message about tensors. Reading the
    header is a few kilobytes and turns that into a refusal here, before
    anything is promoted.
    """
    import mc_gguf

    try:
        mc_gguf.read(path)
    except Exception as exc:
        raise ManagedError(
            f"{artifact.filename} is not a GGUF file this extension can read ({exc}). It has "
            f"not been installed and your current model is unchanged."
        ) from None


def _write_manifest(model: ManagedModel, staging: Path) -> None:
    """STEP 6a — what this bundle is, written beside it before it becomes one.

    Inside the staging directory rather than after the rename, so the promotion
    is one operation with nothing to finish afterwards: a bundle that exists is
    a bundle that can describe itself, always, including after a power cut
    between the two.

    Schema 2 lists every file under ``files`` -- each part of a split model,
    which a table of two ``artifacts`` cannot describe -- and keeps that table
    as it was, the model's first part in it, for anything that reads it.
    """
    def described(artifact: Artifact) -> dict:
        found = {"filename": artifact.filename, "stored_as": artifact.local_name,
                 "sha256": artifact.sha256,
                 "bytes": _size_of(staging / artifact.local_name)}
        if artifact.repo_id:
            found.update(repo_id=artifact.repo_id, revision=artifact.revision)
        return found

    def role(artifact: Artifact) -> str:
        if artifact.local_name == model.model.local_name:
            return "model"
        if model.projector is not None and artifact.local_name == model.projector.local_name:
            return "projector"
        if model.draft is not None and artifact.local_name == model.draft.local_name:
            return "draft"
        return "shard"

    document = {
        "schema": 2,
        "model_id": model.identifier,
        "label": model.label,
        "tier": model.tier_name,
        "model_group": model.model_group,
        "registry_version": model.registry_version,
        "source_url": model.source_url,
        "repo_id": model.repo_id,
        "revision": model.revision,
        "profile": model.profile_id,
        "profile_version": _profile_version(),
        "artifacts": {
            key: described(artifact)
            for key, artifact in (("model", model.model), ("projector", model.projector))
            if artifact is not None
        },
        "files": [{**described(artifact), "role": role(artifact), "shared": artifact.shared}
                  for artifact in model.artifacts],
        "installed_at": time.time(),
    }
    _write_json(staging / INSTALLED_FILENAME, document)
    # The sidecar described a download. This directory is about to stop being
    # one, and leaving the file behind would put a stale set of expectations
    # inside an installed bundle for the next resume to find.
    (staging / SIDECAR_FILENAME).unlink(missing_ok=True)


def _promote(staging: Path, target: Path) -> None:
    """STEP 6b — the verified staging directory becomes the installed one.

    One rename, so there is no moment at which ``<folder>/<id>`` holds half a
    bundle. A previous bundle is moved aside rather than deleted and put back if
    the rename fails, which is the pattern ``mc_llm_setup`` established for
    replacing the runtime and for the same reason: ``rmtree`` walks a directory
    file by file, so a bundle whose weights are held open by a server is not
    left alone by a failed delete, it is left in pieces -- and an installation
    that had a working model before the attempt would have none after it.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    previous = target.with_name(target.name + BUNDLE_SUFFIX)
    shutil.rmtree(previous, ignore_errors=True)
    moved = False
    try:
        if target.exists():
            target.rename(previous)
            moved = True
        staging.rename(target)
    except OSError as exc:
        if moved and not target.exists():
            try:
                previous.rename(target)
            except OSError:
                logger.error("Model Chain: a managed bundle could not be put back after a "
                             "failed promotion; it is beside its own folder, its name ending "
                             "in %s", BUNDLE_SUFFIX, exc_info=True)
        raise ManagedError(
            f"The verified download could not be moved into {target} ({exc}). It is still at "
            f"{staging} and nothing about the model you are using has changed."
        ) from None
    shutil.rmtree(previous, ignore_errors=True)


def _check_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("Download cancelled. What has arrived is kept, so starting it again "
                        "carries on from there.")


def _decimal_label(value: int) -> str:
    """A size as a drive's label says it: decimal gigabytes, ``19.4 GB``."""
    value = int(value or 0)
    if value >= 10**9:
        return f"{value / 10**9:.1f} GB"
    if value >= 10**6:
        return f"{value / 10**6:.0f} MB"
    if value >= 10**3:
        return f"{value / 10**3:.0f} KB"
    return f"{value} B"


# --------------------------------------------------------------------------- #
# Apply / switch (section 8 of the design intent)
# --------------------------------------------------------------------------- #


_switch_lock = threading.Lock()
"""One switch at a time, process-wide.

Coarser than the runtime's own lock and deliberately outside it: a switch stops
a server, writes state and starts another server, and two of them interleaving
would produce exactly the thing this feature must never do, which is two
llama-servers holding weights at once.
"""


def use(identifier: str, on_status=None) -> Selection:
    """Make ``identifier`` the backbone every LLM Studio mode resolves.

    The transaction, in order: refuse if a generation is running, snapshot what
    is selected now, stop the server and wait for it to be *gone*, write the
    new selection, start it, and prove it can answer. Any failure after the
    snapshot puts the snapshot back and restarts what was there before.

    Only a fully verified bundle can be applied. That is not a second check for
    its own sake -- it is what makes a download failure and an apply failure
    two separate events with two separate blast radii, which is the property
    that lets a download run while a model is loaded.
    """
    say = on_status or (lambda _text: None)

    model = entry(identifier)
    bundle = installed(model.identifier)
    if bundle is None:
        raise ManagedError(f"{model.label} is not downloaded yet.")

    from prompt_master.models import managed_profiles

    if managed_profiles.profile(model.profile_id) is None:
        raise ManagedError(
            f"{model.label} names a quality profile ({model.profile_id}) that this version of "
            f"the extension does not have. Update the extension; nothing was changed."
        )

    with _switch_lock:
        return _switch(model, bundle, say)


def _switch(model: ManagedModel, bundle: Installed, say) -> Selection:
    import mc_broker

    running = mc_broker.active()
    if running is not None and running.family == mc_broker.FAMILY_LLM:
        raise Busy(
            f"The LLM is busy ({running.label}). Switching backbones would take the weights "
            f"out from under it — wait for it to finish and press Use again."
        )

    previous = _read_state()                                           # STEP 2
    previous_label = _state_label(previous)

    # Held for the whole switch so nothing can start a generation between the
    # old server stopping and the new one answering. Not required=True: a
    # workload we cannot take is an image generation on the card, and the
    # honest answer is to say so rather than to queue behind it for minutes.
    with mc_broker.workload(mc_broker.FAMILY_LLM, f"switching to {model.label}",
                            timeout=SWITCH_LOCK_TIMEOUT, required=False,
                            domain=_switch_domain()) as held:
        if not held:
            busy = mc_broker.active()
            raise Busy(
                f"{busy.label if busy else 'Something else'} is using the GPU. The backbone "
                f"was not changed — try again when it has finished."
            )

        say("Stopping the current model…")
        _stop_and_wait()                                               # STEPS 3, 4

        say(f"Starting {model.label}…")
        _record(model, bundle, previous)                               # STEP 5
        # Said again, once the selection is recorded, because only then is the
        # device known -- and an Intel GPU start compiles llama.cpp's kernels
        # before it will answer. On the machine that found this it was six
        # minutes behind a progress bar reading "Starting …" at nothing, which
        # is indistinguishable from a hang. See ``mc_llm_sycl.COMPILING``.
        waiting = _compiling_note()
        if waiting:
            say(f"Starting {model.label}… {waiting}")
        try:
            _start_and_smoke_test()                                    # STEPS 6, 7
        except Exception as exc:
            logger.warning("Model Chain: %s could not be started; rolling back to %s",
                           model.label, previous_label, exc_info=True)
            _rollback(previous)
            raise ManagedError(
                f"{model.label} was downloaded but would not start ({_sentence(exc)}). Rolled "
                f"back to {previous_label}; the files that were downloaded are kept."
            ) from None

    logger.info("Model Chain: LLM backbone switched to %s (%s)", model.label, model.identifier)
    return selection()                                                 # STEP 8


def _switch_domain():
    """Where the server this switch starts will execute, for the image side.

    A managed switch changes the backbone and keeps the installation's device,
    so this is the installation's domain, read before anything is stopped. It
    is what an image generation consults to decide whether it has to wait for
    this workload at all: a switch on the Intel GPU shares no processor with a
    generation on a CUDA card, and one on the same card does. Left unsaid, a
    workload is the conservative "unresolved CUDA card", which conflicts with
    every card there is -- a switch to a backbone on the Intel GPU held a
    3090's generation for the whole of the wait it is allowed, twice over,
    while llama.cpp compiled kernels on a processor Forge was never going to
    touch. None on any failure, which is that conservative answer again.
    """
    try:
        import mc_llm_runtime

        return mc_llm_runtime.execution_domain(mc_llm_runtime.config())
    except Exception:
        logger.debug("Model Chain: could not tell which device this switch starts on",
                     exc_info=True)
        return None


def _compiling_note() -> str:
    """What to add to the progress line when this start will compile kernels.

    Empty for every other device, so that line stays exactly what it was, and
    empty on any failure: a progress caption is not worth failing a switch for.
    """
    try:
        import mc_llm_runtime
        import mc_llm_sycl

        if mc_llm_runtime.config().uses_sycl_compute:
            return mc_llm_sycl.COMPILING
    except Exception:
        logger.debug("Model Chain: could not tell whether this start compiles kernels",
                     exc_info=True)
    return ""


def _record(model: ManagedModel, bundle: Installed, previous: dict) -> None:
    """STEP 5 — the new selection, written in one atomic replace.

    Merged onto the previous state rather than built fresh: the runtime, the
    device, the offload and everything else the installation has learned about
    this machine are not decisions this feature gets to make.
    """
    from prompt_master.inference import model_choice

    paths = mc_llm_paths.app_paths()
    # The association and not the file. A bundle whose projector has been
    # deleted still *has* one declared for it, and recording "" here is how a
    # switch to a multimodal backbone used to come up reporting no eyes -- with
    # nothing left in the state file for the first image request to repair from.
    # See :func:`_recorded_projector` and section 10 of the design intent.
    _write_state({
        **previous,
        "model": paths.record(bundle.model),
        "mmproj": _recorded_projector(model, bundle.root) or "",
        "quantization": model_choice.describe(Path(model.model.filename)),
        STATE_KEY_SOURCE: SOURCE_MANAGED,
        STATE_KEY_ID: model.identifier,
        STATE_KEY_PROFILE: model.profile_id,
        STATE_KEY_PROFILE_VERSION: _profile_version(),
    })


def _rollback(previous: dict) -> None:
    """STEP 9 — put the state back, and try to put the model back with it.

    Best-effort on the restart and not on the state: writing the previous
    selection must succeed or the installation is left describing a model it
    could not start, while *starting* it again is a courtesy -- the next
    request starts it anyway, and a second failure here would replace a useful
    error message with an unrelated one.
    """
    import mc_llm_runtime

    try:
        _stop_and_wait()
    except Exception:
        logger.debug("Model Chain: could not stop the failed backbone", exc_info=True)
    _write_state(previous)
    if not previous.get("model"):
        return
    try:
        mc_llm_runtime.runtime.client()
    except Exception:
        logger.warning("Model Chain: the previous model could not be restarted after a failed "
                       "backbone switch; it is still selected and will start on the next "
                       "request", exc_info=True)


def _stop_and_wait() -> None:
    """STEPS 3 and 4 — the old server is stopped, and *observed* to be gone."""
    import mc_llm_runtime

    mc_llm_runtime.runtime.stop()
    deadline = time.monotonic() + RESIDENT_STOP_TIMEOUT
    while time.monotonic() < deadline:
        if not mc_llm_runtime.runtime.running():
            return
        time.sleep(0.25)
    raise ManagedError(
        "The llama-server that was running has not exited. The backbone was not changed — "
        "press Unload in the model sheet and try again."
    )


def _start_and_smoke_test() -> None:
    """STEPS 6 and 7 — start the new backbone, and make it answer once."""
    import mc_llm_runtime

    client = mc_llm_runtime.runtime.client()
    client.stream_chat(
        [{"role": "user", "content": "Reply with the single word: ready."}],
        max_tokens=SMOKE_TOKENS, seed=1, on_text=lambda _chunk: None,
    )


def _state_label(state: dict) -> str:
    """What to call the model a rollback went back to, in one phrase."""
    chosen = selection(state)
    if chosen.managed:
        try:
            return entry(chosen.identifier).label
        except ManagedError:
            return chosen.identifier
    recorded = str(state.get("model") or "")
    return Path(recorded).name if recorded else "no model"


def _sentence(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or exc.__class__.__name__


# --------------------------------------------------------------------------- #
# Small shared pieces
# --------------------------------------------------------------------------- #


def _profile_version() -> str:
    from prompt_master.models import managed_profiles

    return str(managed_profiles.VERSION)


def _size_of(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _write_json(path: Path, document: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    try:
        atomic_write_json(path, document)
    except OSError as exc:
        raise ManagedError(f"{path.name} could not be written ({exc}).") from None


def _bytes_label(value: int) -> str:
    value = int(value or 0)
    if value >= _GB:
        return f"{value / _GB:.1f} GB"
    if value >= _MB:
        return f"{value / _MB:.0f} MB"
    return f"{value} B"


def cleanup(identifier: str) -> None:
    """Throw away a staged, unfinished download for ``identifier``, in every folder.

    Offered because a resumable download is only a kindness while the user
    still wants the model. Installed bundles are never touched here: deleting
    twenty gigabytes is not something a panel should do on a button that also
    means "tidy up".

    The ``~draft`` directory is swept with it. Nothing writes one any more --
    it staged a speculative sidecar for an accelerator this extension no longer
    has -- and an installation upgraded from a build that did may still be
    holding a part-finished one.
    """
    if busy(f"managed:{identifier}"):
        raise ManagedError("That model is being downloaded or moved; it cannot be tidied up "
                           "until that has finished.")
    for home in _homes():
        try:
            staging = staging_root(identifier, home)
        except ManagedError:
            return
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(staging.with_name(f"{identifier}~draft"), ignore_errors=True)
        with contextlib.suppress(OSError):
            staging.parent.rmdir()
