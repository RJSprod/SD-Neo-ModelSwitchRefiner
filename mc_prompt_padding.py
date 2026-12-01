"""A batch's prompts of different lengths padded to the longest, so the batch is one model pass.

Before every sampling step Forge stacks the conditioning of every image in the
batch (``modules/prompt_parser.py``: ``reconstruct_multicond_batch`` for the
prompts, ``reconstruct_cond_batch`` for the negatives). Prompts of different
lengths, which a wildcard picked per image gives a batch, cannot be stacked as
they are. What Forge Neo does with them has changed twice:

* **Until 2026-10-30** ``stack_conds`` padded the shorter ones to the longest
  with copies of their last token, and the batch ran as one model pass.
* **2026-10-30** (``49bc706``, "batching") repeated every prompt whole up to
  the least common multiple of the lengths, with no limit. Krea 2's text
  encoder gives every token 12 layers x 2560 float32 values (120 KiB), so two
  wildcard picks of 250 and 254 tokens became 31,750 tokens each: 7.3 GB of
  conditioning for a batch of two, and every wildcard batch above one ran the
  user's 24 GB card out of memory (handoff 61).
* **Since 2026-10-31** (``2d79fc2f``, "batching") ``stack_conditioning`` hands
  prompts of different shapes back unstacked, ``backend/sampling/condition.py``
  groups them by shape with each group's ``batch_indices``, and
  ``calc_cond_uncond_batch`` never puts two groups in one model call
  (``can_concat_cond`` asks for equal ``batch_indices``). Bounded and exact --
  each image is what its prompt gives alone -- but a batch whose prompts are
  all of different lengths runs one model pass per image every step, and above
  CFG 1 the negatives cannot join them either. ``stack_conds`` itself now
  refuses tensors of different shapes.

This module puts the old padding back on every one of those hosts: a batch
whose conditioning differs in its first dimension alone -- its length -- is
padded as Forge padded it before 2026-10-30 and stacked into one tensor, so
the batch is one model pass again; every other call is the host's own (one
shape, every batch without a wildcard; or shapes that differ elsewhere). At
first the user's word was "I would like this to work like the older builds";
on 2026-11-30, with Forge's grouping in hand, it became the faster of the two
on purpose: "I want the behavior we developed to be updated to work on the new
Forge and make it on by default this time. So I should get the faster version
that is using padding." The cost is the old one: a shorter prompt sees a few
copies of its last token, so its image differs very slightly from the same
prompt made alone. The speed was not measured here (no GPU): one pass of the
batch against one pass per length, which a batch of two with and without a
wildcard compares on the user's card.

On a host with ``stack_conditioning`` that function is wrapped (one tensor
back where the host would hand back a list); on the 2026-10-30 build, which
has no such function, ``stack_conds`` is. Each is a module attribute that
Forge looks up when it is called (``condition.py`` imports
``stack_conditioning`` inside its functions), so the wrapper reaches every
caller.

Tied to the host by what the host does, not by its build. The user's rule for
an override of a host internal is that it is tied to the host it was verified
on; a build pin, as the batch-count override (``mc_batch_once``) keeps, would
stand this down at every Forge update. So every start asks the function what
it makes of a 3-token and a 5-token tensor (two tiny tensors on the CPU): two
tensors handed back is the grouping, 15 tokens the uncapped repeat, 5 the
padding. Only those answers are wrapped; anything else -- an error, another
length -- is a host this was not checked against, which keeps its own
function, and the log warns that the padding is off. The switch in Settings is
read on every call.

The log says what the probe found when the wrapper goes in, and the first time
each set of lengths is padded in a session it says the lengths, what they were
padded to and what the host would have done instead. Token counts and sizes
only: no prompt reaches the log. CLAUDE.md, "Forge batches a batch's prompts
of different lengths its own way", handoff 61 and handoff 82 are the record.
"""

from __future__ import annotations

import json
import logging
import math
import time

logger = logging.getLogger("model_chain")

OPT_ENABLED = "model_chain_pad_batch_prompts"
ENABLED_DEFAULT = True

OPT_RECORD = "model_chain_pad_batch_prompts_record"
"""The record of the one-time switch-on (:func:`switch_on_once`): ``{"when", "was", "set"}``.

At the user's word on 2026-12-01, before their Forge Neo update: "Make it the
default so i dont have to fiddle with setting after update forge neo." It was
already on by default; but handoff 61 had asked for the switch to be turned off
for a test, and a stored off outlives every update. So the first start with
this record missing turns the switch on, whatever was stored, and writes the
record; from then on the switch is the user's again, and off stays off."""

HIDDEN_SECTION = (None, "Model Chain: batch padding (hidden)")

FORGE_CHANGE = "2026-10-30"
"""The day Forge Neo's ``stack_conds`` stopped padding (commit ``49bc706``)."""

REPEATS = "repeats"
"""The host repeats prompts of different lengths up to their least common multiple."""

PADS = "pads"
"""The host pads them to the longest, as Forge did before :data:`FORGE_CHANGE`."""

GROUPS = "groups"
"""The host hands them back unstacked, to run each length as a model pass of its own."""

UNKNOWN = "unknown"
"""The host's answer could not be read: no torch, or an answer of another shape."""

TARGETS = ("stack_conditioning", "stack_conds")
"""The host's stacking functions, in the order they are looked for: the first the host has is
wrapped. ``stack_conditioning`` since 2026-10-31; before it, ``stack_conds`` alone."""

_MARK = "_model_chain_pads_prompts"

_GB = 1024**3

_host: str = UNKNOWN
"""What the wrapped host function does with prompts of different lengths."""

_said: set = set()
"""The sets of lengths already said this session."""


def settings(shared) -> dict:
    """The option of the Settings page, registered by the main script in its section."""
    return {
        OPT_ENABLED: shared.OptionInfo(
            ENABLED_DEFAULT,
            "Pad a batch's prompts to the longest, so a batch with wildcards runs as one pass",
        ).info(
            "When a batch's prompts have different lengths, as wildcards give them, Forge "
            "now runs each length as a model pass of its own every step. On pads the "
            "shorter prompts to the longest, as Forge did before October 30, so the batch "
            "is one pass; each image then differs very slightly from its prompt made alone"
        ),
    }


def hidden_settings(shared) -> dict:
    """The record, registered by the main script under a section the host draws nothing for."""
    return {
        OPT_RECORD: shared.OptionInfo("", "The record of the batch padding switched on once for the new Forge"),
    }


def switch_on_once(opts, *, save=None, now=None) -> dict | None:
    """The padding switched on once, whatever was stored (:data:`OPT_RECORD`).

    Returns the record, or None when there was nothing to do: already done,
    or a host whose settings cannot be read (nothing is recorded then).
    """
    data = getattr(opts, "data", None)
    if not isinstance(data, dict) or data.get(OPT_RECORD):
        return None
    was = data.get(OPT_ENABLED, ENABLED_DEFAULT)
    turned = was is not True
    if turned:
        opts.set(OPT_ENABLED, True)
    record = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now() if now else time.time())),
        "was": was if isinstance(was, bool) else str(was),
        "set": turned,
    }
    opts.set(OPT_RECORD, json.dumps(record, ensure_ascii=False))
    if save is not None:
        try:
            save()
        except Exception:
            logger.warning("Model Chain: the batch padding's switch could not be saved", exc_info=True)
    if turned:
        logger.info("Model Chain: the padding of a batch's prompts was switched off and is on again, "
                    "once, for the new Forge; Settings, Model Chain turns it off for good")
    return record


def enabled() -> bool:
    import mc_memory

    return bool(mc_memory.option(OPT_ENABLED, ENABLED_DEFAULT))


def lengths_differ(tensors) -> bool:
    """True when ``tensors`` share every dimension but their first, and that one differs."""
    try:
        shapes = [tuple(int(size) for size in x.shape) for x in tensors]
    except Exception:
        return False
    if len(shapes) < 2 or any(not shape or shape[0] < 1 for shape in shapes):
        return False
    if any(shape[1:] != shapes[0][1:] for shape in shapes):
        return False
    return len({shape[0] for shape in shapes}) > 1


def _column(tensors):
    """The tensors whose lengths differ, or None when the batch is not one to pad.

    ``tensors`` is a batch of plain tensors, or of dictionaries of them (SDXL's
    ``crossattn`` and ``vector``): of dictionaries, every key has to be one
    shape across the batch or differ in its length alone, and one has to differ.
    """
    try:
        if not tensors or len(tensors) < 2:
            return None
        if not isinstance(tensors[0], dict):
            return list(tensors) if lengths_differ(tensors) else None
        keys = list(tensors[0].keys())
        if any(not isinstance(x, dict) or list(x.keys()) != keys for x in tensors):
            return None
        found = None
        for key in keys:
            column = [x[key] for x in tensors]
            if len({tuple(x.shape) for x in column}) == 1:
                continue
            if not lengths_differ(column):
                return None
            found = found or column
        return found
    except Exception:
        return None


def padded(tensors):
    """Forge Neo's ``stack_conds`` before 2026-10-30, for tensors of different lengths.

    Line for line what ``modules/prompt_parser.py`` did: each tensor shorter
    than the longest is followed by copies of its last token until it is as
    long, and the tensors are stacked.
    """
    import torch

    token_count = max(x.shape[0] for x in tensors)
    new_tensors = []
    for x in tensors:
        if x.shape[0] == token_count:
            new_tensors.append(x)
        else:
            diff = token_count - x.shape[0]
            last_vector = x[-1:]
            repeats = [diff] + [1] * (x.dim() - 1)
            new_tensors.append(torch.cat([x, last_vector.repeat(repeats)], dim=0))
    return torch.stack(new_tensors)


def padded_conditioning(tensors, module=None):
    """A batch of conditioning as one stack: tensors padded, dictionaries padded key by key.

    A dictionary's keys of one shape are stacked as the host stacks them; the
    result is the host's ``DictWithShape`` where it has one, as its own
    ``stack_conditioning`` returns for a batch of one shape.
    """
    import torch

    if not isinstance(tensors[0], dict):
        return padded(tensors)
    out = {}
    for key in tensors[0]:
        column = [x[key] for x in tensors]
        out[key] = padded(column) if lengths_differ(column) else torch.stack(column)
    make = getattr(module, "DictWithShape", None)
    return make(out) if callable(make) else out


def probe(original) -> str:
    """What ``original`` makes of a 3-token and a 5-token tensor: :data:`GROUPS`,
    :data:`REPEATS`, :data:`PADS` or :data:`UNKNOWN`. Never raises."""
    try:
        import torch

        answer = original([torch.zeros(3, 1), torch.ones(5, 1)])
        if isinstance(answer, (list, tuple)):
            return GROUPS if len(answer) == 2 else UNKNOWN
        length = int(answer.shape[1])
    except Exception:
        return UNKNOWN
    if length == 15:
        return REPEATS
    if length == 5:
        return PADS
    return UNKNOWN


def hosts_function(module=None):
    """``(module, name, function)``: the host's stacking function to wrap, or ``(None, None, None)``."""
    if module is None:
        try:
            from modules import prompt_parser as module
        except Exception:
            return None, None, None
    for name in TARGETS:
        original = getattr(module, name, None)
        if callable(original):
            return module, name, original
    return None, None, None


def install(module=None) -> bool:
    """Wrap the host's stacking function, once. True when the wrapper is in place.

    False on a host without one, and on one whose answer to the probe is none
    of those this was checked against: that host keeps its own function.
    """
    global _host

    module, name, original = hosts_function(module)
    if original is None:
        return False
    if getattr(original, _MARK, False):
        return True
    _host = probe(original)
    if _host == UNKNOWN:
        return False

    def wrapper(tensors):
        try:
            column = _column(tensors)
            if column is not None and not enabled():
                column = None
        except Exception:
            column = None
        if column is None:
            return original(tensors)
        result = padded_conditioning(tensors, module)
        _say(column)
        return result

    setattr(wrapper, _MARK, True)
    wrapper.__wrapped__ = original
    wrapper.__name__ = name
    wrapper.__doc__ = original.__doc__
    setattr(module, name, wrapper)
    return True


def uninstall(module=None) -> bool:
    """Put the host's own function back. True when there was a wrapper to take off."""
    if module is None:
        try:
            from modules import prompt_parser as module
        except Exception:
            return False
    found = False
    for name in TARGETS:
        current = getattr(module, name, None)
        if getattr(current, _MARK, False):
            setattr(module, name, current.__wrapped__)
            found = True
    return found


def on_app_started(_demo=None, _app=None) -> None:
    """Install the wrapper and say what the host does. Never raises.

    Signature is ``script_callbacks.on_app_started``'s.
    """
    try:
        from modules import shared

        switch_on_once(shared.opts, save=lambda: shared.opts.save(shared.config_filename))
    except Exception:
        logger.debug("Model Chain: could not switch the batch padding on", exc_info=True)
    try:
        module, _name, original = hosts_function()
        if original is None:
            logger.debug("Model Chain: Forge has no prompt stacking function to wrap")
            return
        if not install(module):
            logger.warning(
                "Model Chain: Forge's prompt stacking answered a batch of a 3- and a 5-token "
                "prompt in none of the ways this extension was checked against (padding, "
                "repeating or grouping by length), so the padding of a batch's prompts is off "
                "on this Forge build")
            return
        # Installed means the probe answered one of the ways it knows.
        if _host == PADS:
            logger.info(
                "Model Chain: Forge pads a batch's prompts of different lengths itself on "
                "this build, so the extension's padding changes nothing here")
        elif _host == GROUPS:
            if enabled():
                logger.info(
                    "Model Chain: Forge runs a batch's prompts of different lengths as a model "
                    "pass for each length; they are padded to the longest instead, so the "
                    "batch is one pass, as Forge did before %s", FORGE_CHANGE)
            else:
                logger.info(
                    "Model Chain: Forge runs a batch's prompts of different lengths as a model "
                    "pass for each length, and the padding switch is off, so that stands")
        elif enabled():
            logger.info(
                "Model Chain: Forge repeats a batch's prompts of different lengths up to a "
                "common multiple of their lengths; they are padded to the longest instead, "
                "as Forge did before %s", FORGE_CHANGE)
        else:
            logger.info(
                "Model Chain: Forge repeats a batch's prompts of different lengths up to a "
                "common multiple of their lengths, and the padding switch is off, so that "
                "stands; with an LLM text encoder it can run the card out of memory")
    except Exception:
        logger.debug("Model Chain: could not install the prompt padding", exc_info=True)


def _say(tensors) -> None:
    """One line the first time this session a set of lengths is padded."""
    try:
        lengths = [int(x.shape[0]) for x in tensors]
        key = tuple(sorted(set(lengths)))
        if key in _said:
            return
        _said.add(key)
        line = (f"Model Chain: a batch's prompts were {_span(key)} tokens long and were "
                f"padded to {max(lengths):,}, as Forge did before {FORGE_CHANGE}")
        if _host == REPEATS:
            common = math.lcm(*key)
            line += f"; Forge's own stacking would have repeated each to {common:,} tokens"
            size = len(tensors) * common * _token_bytes(tensors[0])
            if size:
                line += f", {size / _GB:.1f} GB for the batch"
        elif _host == GROUPS:
            line += (f"; Forge's own batching would have run {len(key)} model passes a step "
                     "in place of one")
        logger.info(line)
    except Exception:
        logger.debug("Model Chain: could not describe the padded prompts", exc_info=True)


def _span(key) -> str:
    if len(key) == 2:
        return f"{key[0]:,} and {key[1]:,}"
    return f"{key[0]:,} to {key[-1]:,}"


def _token_bytes(tensor) -> int:
    """The bytes of one token of ``tensor``; 0 when they cannot be read."""
    try:
        return math.prod(int(size) for size in tensor.shape[1:]) * int(tensor.element_size())
    except Exception:
        return 0


def forget() -> None:
    """Session state cleared, for tests."""
    global _host
    _host = UNKNOWN
    _said.clear()
