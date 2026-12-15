"""Vision as a capability a llama-server acquires, not a mode a request sets.

Three facts about a multimodal backbone are separate, and the regression this
module exists to close came from treating them as one:

    the registry says this backbone has a projector        -- *declared*
    the projector is a file on this disk                   -- *present*
    the running llama-server was started with ``--mmproj`` -- *loaded*

A managed multimodal backbone whose projector is declared and present but not
loaded is not a broken installation. It is the preferred cold-start state: the
lightest possible text-only server, with everything still known that a first
image-bearing request needs to upgrade it without asking the user anything.

What lives here is the middle fact and the bridge to the first. Given a
configuration that is about to be shown a picture, :func:`ensure_projector`
answers "which file do I load", repairing a managed bundle from the registry
when the file is missing, and it does that *before* the runtime takes its
process lock -- a slow download must not hold an unrelated warm server shut
(design intent section 13).

The third fact is not here. Whether a process was started with a projector is
process state, and it belongs to :class:`mc_llm_runtime.Runtime` -- see
``Runtime._projector`` and :meth:`mc_llm_runtime.Runtime.vision_loaded`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import mc_broker
import mc_llm_paths

OPT_PROJECTOR = "model_chain_llm_vision_projector"

PROJECTOR_ALWAYS = "always"
PROJECTOR_ON_DEMAND = "on_demand"

PROJECTOR_MODES = (
    (PROJECTOR_ALWAYS, "From the start — a backbone with a projector starts with it loaded, so "
                       "attaching a picture never restarts the server"),
    (PROJECTOR_ON_DEMAND, "When a picture is attached — text turns start without it; the first "
                          "picture restarts the server once with the projector, and it stays"),
)
"""When a vision projector is loaded beside the model.

From the start is the default, and the reason is what an unused projector
costs, measured on the machine this was written for: nothing per token. The
projector is a separate encoder that llama.cpp runs only over the image
chunks of a prompt; a text-only prompt never touches it, and the decode path
is the same graph with or without it. From one user's llama-server log, on
the same Intel GPU with the same model, text-only servers wrote at 7.2, 8.1
and 7.4 tokens a second and projector-loaded ones at 7.25 and 7.6 on their
first replies, with every later difference tracking the length of the
conversation and not the projector. What it does cost is VRAM -- a gigabyte
and a third on the card for a 26B backbone's projector -- and a few seconds
at every start, against which a picture attached to a warm text server used
to cost a whole model load and the prompt cache with it.

When a picture is attached is the old rule, kept for a card that has no
gigabyte to spare beside the weights.
"""


def projector_mode() -> str:
    return mc_broker.resolve(mc_broker.option(OPT_PROJECTOR, PROJECTOR_ALWAYS),
                             PROJECTOR_MODES, PROJECTOR_ALWAYS)


def loaded_from_the_start() -> bool:
    """Whether a backbone with a projector starts with it, picture or no picture."""
    return projector_mode() == PROJECTOR_ALWAYS


OPT_EVERY_PICTURE = "model_chain_llm_every_picture"
"""Whether the model is shown every picture in a conversation, or the newest.

Off by default: the newest picture is the still, older ones are named to the
model and stay in the thread for the reader. On, every picture in the window
goes as a still, which is what the builder did before the prompt's prefix was
made to hold -- each still costs about 300 tokens of the window, and a thread
full of pictures keeps fewer turns for them.
"""


def every_picture() -> bool:
    return bool(mc_broker.option(OPT_EVERY_PICTURE, False))


# ------------------------------------------------- the picture the model sees --

OPT_PICTURE_DETAIL = "model_chain_llm_picture_detail"
"""How much of a picture the model is shown (2026-12-15: "lets make teh 640 vs max 1mp
(same aspect ratio!) image cap a setting in the menu").

The picture you attach is kept as it was (``mc_llm_attachments.original``) and the
model is shown a copy made from it as each request is built: Standard at most 640
pixels on its longer side, High at most a megapixel, its shape kept either way and
nothing ever enlarged. Automatic is High while the model runs on an NVIDIA card and
Standard on the Intel GPU or the processor, where a picture's tokens are read slowly
-- about 400 of them for a square picture at Standard and about 1,000 at High."""

DETAIL_AUTO, DETAIL_STANDARD, DETAIL_HIGH = "auto", "standard", "high"
DETAIL_MODES = (
    (DETAIL_AUTO, "Automatic — High on an NVIDIA card, Standard elsewhere"),
    (DETAIL_STANDARD, "Standard — at most 640 pixels on the longer side"),
    (DETAIL_HIGH, "High — at most a megapixel, its shape kept"),
)

STANDARD_SIDE = 640
"""Standard's longest side: the size every picture was shown at until 2026-12-15."""

HIGH_PIXELS = 1024 * 1024
"""High's most pixels: a square picture is 1024 by 1024, a 16:9 one 1365 by 768."""

STANDARD_TOKENS = 300
HIGH_TOKENS = 1000
"""What a picture is counted at before the server has read it: Standard's the builder's
own (``prompt_master.chat.prompt.IMAGE_TOKENS``), High's a megapixel at Qwen's 32 by 32
pixels a token."""

JPEG_QUALITY = 85


def detail_setting() -> str:
    """The choice as Setup shows it: :data:`DETAIL_AUTO`, ``STANDARD`` or ``HIGH``."""
    return mc_broker.resolve(mc_broker.option(OPT_PICTURE_DETAIL, DETAIL_AUTO), DETAIL_MODES,
                             DETAIL_AUTO)


def picture_detail() -> str:
    """:data:`DETAIL_STANDARD` or :data:`DETAIL_HIGH`, Automatic decided by where the
    model runs. Never raises: a device that cannot be read is Standard's."""
    chosen = detail_setting()
    if chosen != DETAIL_AUTO:
        return chosen
    try:
        import mc_llm_setup_panel

        place = str(mc_llm_setup_panel.current_place() or "")
    except Exception:
        return DETAIL_STANDARD
    return DETAIL_HIGH if place.startswith(mc_llm_setup_panel.CARD + ":") else DETAIL_STANDARD


def still_tokens(detail: str | None = None) -> int:
    """What a picture the model is shown is counted at, before the server reads it."""
    return HIGH_TOKENS if (detail or picture_detail()) == DETAIL_HIGH else STANDARD_TOKENS


def fitted_size(width: int, height: int, detail: str | None = None) -> tuple:
    """A picture of ``width`` by ``height`` as the model is shown it: never larger, its
    shape kept, at most :data:`STANDARD_SIDE` on its longer side or :data:`HIGH_PIXELS`
    in all."""
    width, height = max(int(width), 1), max(int(height), 1)
    if (detail or picture_detail()) == DETAIL_HIGH:
        scale = min(1.0, (HIGH_PIXELS / float(width * height)) ** 0.5)
    else:
        scale = min(1.0, STANDARD_SIDE / float(max(width, height)))
    return max(1, int(width * scale)), max(1, int(height * scale))


def for_model(raw: bytes, detail: str | None = None) -> bytes:
    """``raw`` as the JPEG the model is shown at ``detail`` (else the setting's).
    A JPEG already within it comes back as it is. Bytes that are no picture come back
    as they are, as :func:`prompt_master.imaging.preprocess.fit_bytes` does."""
    import io

    from PIL import Image, ImageOps

    detail = detail or picture_detail()
    try:
        with Image.open(io.BytesIO(raw)) as source:
            kind = str(source.format or "")
            wanted = fitted_size(*source.size, detail=detail)
            if kind == "JPEG" and wanted == tuple(source.size) \
                    and not (source.getexif() or {}).get(0x0112):
                return bytes(raw)
            prepared = ImageOps.exif_transpose(source).convert("RGB")
    except Exception:
        return bytes(raw)
    wanted = fitted_size(*prepared.size, detail=detail)
    if wanted != prepared.size:
        prepared = prepared.resize(wanted, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    prepared.save(buffer, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return buffer.getvalue()

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""


class VisionUnavailable(RuntimeError):
    """A projector this request needs is known and could not be provided.

    Distinct from "this model has no projector at all", which is a sentence
    about the *selection* and is written by the caller. This one always names
    an artifact and a local reason, because it is the failure a user can do
    something about -- and because design intent section 17 forbids the other
    way of handling it, which would be to send the picture somewhere else.
    """


NO_PROJECTOR = (
    "This request carries an image, and the model running has no vision projector. "
    "Choose one in LLM Studio’s Setup mode, or pick a managed multimodal backbone; "
    "send the request without the image if you meant it as text. Text-only fallback "
    "is disabled, and nothing is ever sent to a cloud model."
)
"""What a request that needs eyes is told when the selection simply has none.

Spelled once, here, because three callers used to spell it three ways and the
one thing every version of it has to keep saying is the last clause: an image
request that cannot be served locally fails locally (invariants I-4 and I-10).
"""


# --------------------------------------------------------------------------- #
# What the registry declares
# --------------------------------------------------------------------------- #


def declared_projector(identifier: str):
    """The catalogue's projector artifact for ``identifier``, or ``None``.

    Never raises. A registry that will not load is a reason to fall back to
    whatever the state file already names, exactly as :func:`mc_llm_runtime.config`
    treats the same failure -- not a reason for an image request to explode
    with a JSON error.
    """
    if not identifier:
        return None
    try:
        import mc_llm_managed_models

        return mc_llm_managed_models.entry(identifier).projector
    except Exception:
        logger.debug("Model Chain: could not read the managed projector for %s", identifier,
                     exc_info=True)
        return None


def declared_path(identifier: str) -> Path | None:
    """Where ``identifier``'s projector belongs on disk, declared or not present.

    Deliberately answers about a file that may not exist. Section 10: the
    configuration records *the compatible projector to use when vision is
    needed*, which is a fact about the bundle rather than about the filesystem,
    and losing it because the file is missing is how a repairable installation
    comes to look like a text-only one.
    """
    if declared_projector(identifier) is None:
        return None
    try:
        import mc_llm_managed_models

        return mc_llm_managed_models.bundle_root(identifier) / mc_llm_managed_models.MMPROJ_FILENAME
    except Exception:
        logger.debug("Model Chain: could not place the managed projector for %s", identifier,
                     exc_info=True)
        return None


def projector_for_model(model_path) -> Path | None:
    """The trusted projector for a GGUF somebody picked out of a file list.

    The whole of invariant I-8 at the one place it can be enforced. A managed
    bundle lives under the folder the ordinary model chooser scans, so picking
    a curated multimodal backbone there is routine rather than exotic -- and
    the chooser's own rule, quite correctly, is that a projector is never
    inferred from a filename. A registry entry is not an inference. It is the
    association the bundle was downloaded with, and it survives every selection
    path by being restored here rather than guessed at there.
    """
    try:
        import mc_llm_managed_models

        identifier = mc_llm_managed_models.identify_path(model_path)
    except Exception:
        logger.debug("Model Chain: could not recognise %s as a managed bundle", model_path,
                     exc_info=True)
        return None
    return declared_path(identifier) if identifier else None


# --------------------------------------------------------------------------- #
# Resolving and repairing, before any process lock is held
# --------------------------------------------------------------------------- #


def ensure_projector(configuration, role: str = "", say=None, cancel=None) -> Path | None:
    """The projector to start this configuration's server with, repaired if need be.

    ``None`` means the selection genuinely has no eyes -- a hand-picked GGUF
    with no projector, which is a perfectly good text model and whose image
    requests are refused with :data:`NO_PROJECTOR` by the caller. It never
    means "the download failed": that raises :class:`VisionUnavailable`, so a
    repairable bundle can never be mistaken for a text-only one.

    Section 11's sequence, minus the step that is not this module's to take:

        1. the projector the configuration names is on disk      -> use it
        2. the managed bundle's declared projector is on disk     -> record and use it
        3. the managed registry declares one that is missing      -> repair it
        4. nothing is declared                                    -> ``None``

    Called *outside* :attr:`mc_llm_runtime.Runtime._lock` on purpose. Step 3
    can be a gigabyte over somebody's connection, and section 13 is explicit
    that a slow transfer must not lock a llama-server that is answering other
    requests perfectly well in the meantime.
    """
    known = configuration.mmproj
    if known is not None and Path(known).is_file():
        return Path(known)

    identifier = str(getattr(configuration, "managed_id", "") or "")
    if not identifier or getattr(configuration, "source", "manual") != "managed":
        # A manual install whose recorded projector has gone missing is a
        # broken path rather than an incomplete bundle: there is no trusted
        # association to repair it from, and guessing at one is I-8's whole
        # prohibition. The runtime says which file is missing.
        return Path(known) if known is not None else None

    declared = declared_path(identifier)
    if declared is None:
        return Path(known) if known is not None else None

    if declared.is_file():
        if known is None or Path(known) != declared:
            logger.info("Model Chain: the managed backbone %s declares a vision projector that "
                        "was not recorded; the association has been restored", identifier)
            remember(declared, role)
        return declared

    logger.info("Model Chain: %s needs vision and %s's projector is not on disk; repairing the "
                "managed bundle before anything is started", role or "this request", identifier)
    import mc_llm_managed_models

    try:
        repaired = mc_llm_managed_models.repair_projector(identifier, on_status=say,
                                                          cancel=cancel)
    except mc_llm_managed_models.Cancelled:
        # Section 24.4. A user who pressed Stop is told they pressed Stop, in
        # the downloader's own words -- "what has arrived is kept, so starting
        # it again carries on from there" -- rather than being told the bundle
        # could not be provisioned, which is a different and worrying thing.
        raise
    except Exception as exc:
        # Section 24.1: the text server that is running stays running. Nothing
        # has been stopped at this point -- that is the reason this call
        # happens before the runtime's lock is taken and not inside it.
        raise VisionUnavailable(
            f"This request needs the vision projector for {identifier}, and it could not be "
            f"put in place ({exc}). The model you are running is untouched and still answers "
            f"text; nothing was sent anywhere else."
        ) from None

    remember(repaired, role)
    return repaired


def remember(projector, role: str = "") -> None:
    """Record ``projector`` as this configuration's compatible one. Never raises.

    Written into the layer the *model* came from, which is the only way a role
    with a backbone of its own does not quietly inherit the installation's
    projector -- and the only way a role that follows the installation does not
    grow an override it never asked for.

    Best-effort by design. A state file that cannot be written is a reason for
    the next vision request to resolve the projector again, which costs a
    directory listing; it is not a reason to fail the image request that has
    just had its projector successfully verified.
    """
    try:
        import mc_llm_roles
        from prompt_master.core.config import atomic_write_json, read_json

        paths = mc_llm_paths.app_paths()
        try:
            state = read_json(paths.state_file)
        except (OSError, ValueError):
            state = {}
        recorded = paths.record(Path(projector))
        chosen = mc_llm_roles.named(role)
        own = mc_llm_roles.overrides(chosen, state, keys=("model", "mmproj")) if chosen else {}
        if "model" in own:
            if str(own.get("mmproj") or "") == recorded:
                return
            mc_llm_roles.apply(state, chosen, {"mmproj": recorded},
                               keys=mc_llm_roles.STATE_FIELDS)
        else:
            if str(state.get("mmproj") or "") == recorded:
                return
            state["mmproj"] = recorded
        paths.data.mkdir(parents=True, exist_ok=True)
        atomic_write_json(paths.state_file, state)
        logger.info("Model Chain: recorded %s as the compatible vision projector%s",
                    Path(projector).name, f" for {chosen}" if chosen and "model" in own else "")
    except Exception:
        logger.debug("Model Chain: could not record the vision projector", exc_info=True)


__all__ = ["NO_PROJECTOR", "VisionUnavailable", "declared_path", "declared_projector",
           "ensure_projector", "projector_for_model", "remember"]
