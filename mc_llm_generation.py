"""A thread's generation settings: how its replies are sampled, kept with the thread.

"It seems for LLM studio that my generation settings (like temperature) are not
being kept. I have to keep setting them again when i return to the
conversation. These should be kept per conversation. I would also like more
controls there ... Im not able to get random enough output, and infact, i get a
lot of repetition. Lets surface controls that can help with that" (2026-11-09).

**What there was.** Four controls -- Temperature, Top-p, Reply tokens, Seed --
written to the *character's* file whenever one moved, and drawn at the
package's defaults whenever Forge built the page: the character's values were
put back only by a change of character. So a page loaded later, or a tab
returned to, showed the defaults and sent them with every reply -- the choice
was in the file and not in force. And a seed typed once stayed in the file
while the box showed -1 again, which the request read as "no preference" and
answered with the file's seed: the same reply on every Regenerate.

**What is built.** Every thread keeps its own choices, by character and thread
(:func:`for_thread`), in one file beside the threads -- not in the
conversation's own file, for the emotion's reason (:mod:`mc_llm_emotions`): a
write there is a new revision of the conversation, which would make the other
window's next Send stale. Every request in the thread is made from them,
whichever view sends it (``mc_llm_conversation_ops._capture``).

"It should be default until I override for a thread. And then kept for that
thread through sessions" (the same day). A setting a thread has not chosen is
the default (:func:`base`): the package's own for the four LLM Studio has
always sent -- temperature 0.85, top-p 0.95, 512 reply tokens (8,192 since
2026-12-12), a new seed each reply -- and for the rest what llama-server uses for a request that does not
say: the managed profile's sampler fields (sent with every request), else the
model file's own recommendation (``general.sampling.*``, which llama-server
takes as its default), else llama-server's built-in default. That is what is
drawn for it, and nothing more than the four is sent for it
(:func:`request_fields`). The four in a character's own file -- written there
by the sliders until 2026-11-09, whatever they showed, a seed typed once among
them -- are not a default: nothing shows them any more, and a value nobody can
see is not one anybody chose.

A new thread starts at the defaults; a branch -- the same conversation carried
on from one of its messages -- keeps its thread's choices (:func:`carry`);
**Reset** puts a thread back to the defaults (:func:`reset`); a deleted
thread's are forgotten (:func:`forget`).

**The controls** (:data:`SETTINGS`) are what llama-server b10621 reads from a
request (``tools/server/server-schema.cpp``) that bear on variety and
repetition, with its own defaults (``common/common.h``,
``common_params_sampling``). Two things read from its source decide the ranges.
Its repetition penalties and DRY are given every token of the prompt
(``server-context.cpp``, ``init_sampler``), but each looks back only as far as
its range -- 64 tokens by default, less than one reply -- so phrases repeated
from earlier replies go unpenalised until a range is raised (**Penalty range**,
**DRY range**). And both ranges are refused below zero there (no -1 for "the
whole context"), so their sliders start at 0, which turns them off. Left out:
Mirostat (it replaces the rest of the chain, which would make every other
control here do nothing), adaptive-p (it acts only when named in a request's
``samplers`` list), typical-p and top-nσ (neither is a repetition or a variety
control the others do not already give).
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "generation.json"
"""Under the LLM data root, beside ``emotions.json`` and ``start_with.json``."""

VERSION = 1

VARIETY = "variety"
REPETITION = "repetition"
LENGTH = "length"

GROUPS = ((VARIETY, "Variety"), (REPETITION, "Repetition"), (LENGTH, "Length and seed"))
"""The sections of the Generation controls, in order, with their headings."""


@dataclass(frozen=True)
class Setting:
    """One control: what a request and this file call it, and its range.

    ``default`` is llama-server b10621's own for a request that does not say.
    ``model_key`` is the name the model file may recommend a value under
    (``general.sampling.<model_key>``). ``vendored`` names the field of the
    vendored package's ``Character`` whose default is this setting's -- the
    package's own, named rather than copied; those four are sent with every
    request whether a thread chose them or not.
    """

    key: str
    label: str
    group: str
    minimum: float
    maximum: float
    step: float
    default: float = 0.0
    whole: bool = False
    info: str = ""
    model_key: str = ""
    vendored: str = ""


SETTINGS: tuple[Setting, ...] = (
    # Drawn two to a row, in this order: each pair is two halves of one idea.
    # -- variety ----------------------------------------------------------- #
    Setting("temperature", "Temperature", VARIETY, 0.0, 2.0, 0.05, 0.8,
            info="Higher is more varied", model_key="temp", vendored="temperature"),
    Setting("dynatemp_range", "Dynamic temperature", VARIETY, 0.0, 1.5, 0.05, 0.0,
            info="0 = off; ± this, higher where the model is unsure"),
    Setting("min_p", "Min-p", VARIETY, 0.0, 1.0, 0.01, 0.05, info="0 = off",
            model_key="min_p"),
    Setting("top_p", "Top-p", VARIETY, 0.0, 1.0, 0.01, 0.95, info="1 = off",
            model_key="top_p", vendored="top_p"),
    Setting("xtc_probability", "XTC", VARIETY, 0.0, 1.0, 0.05, 0.0,
            info="0 = off; how often the likeliest words are dropped",
            model_key="xtc_probability"),
    Setting("xtc_threshold", "XTC threshold", VARIETY, 0.0, 0.5, 0.01, 0.1,
            info="Words likelier than this can be dropped", model_key="xtc_threshold"),
    Setting("top_k", "Top-k", VARIETY, 0, 200, 1, 40, whole=True, info="0 = off",
            model_key="top_k"),
    # -- repetition -------------------------------------------------------- #
    Setting("repeat_penalty", "Repeat penalty", REPETITION, 1.0, 2.0, 0.01, 1.0,
            info="1 = off", model_key="penalty_repeat"),
    Setting("repeat_last_n", "Penalty range", REPETITION, 0, 4096, 16, 64, whole=True,
            info="Tokens the penalties look back over; 0 = off",
            model_key="penalty_last_n"),
    Setting("presence_penalty", "Presence penalty", REPETITION, 0.0, 2.0, 0.05, 0.0,
            info="0 = off"),
    Setting("frequency_penalty", "Frequency penalty", REPETITION, 0.0, 2.0, 0.05, 0.0,
            info="0 = off"),
    Setting("dry_multiplier", "DRY", REPETITION, 0.0, 5.0, 0.05, 0.0,
            info="0 = off; 0.8 is a usual start"),
    Setting("dry_penalty_last_n", "DRY range", REPETITION, 0, 8192, 64, 64, whole=True,
            info="Tokens DRY looks back over; 0 = off"),
    Setting("dry_base", "DRY base", REPETITION, 1.0, 4.0, 0.05, 1.75,
            info="How fast it grows with the run"),
    Setting("dry_allowed_length", "DRY allowed length", REPETITION, 0, 20, 1, 2, whole=True,
            info="Tokens repeated before it starts"),
    # -- length and seed --------------------------------------------------- #
    Setting("reply_tokens", "Reply length", LENGTH, 64, 131072, 64, 8192, whole=True,
            vendored="max_reply_tokens"),
    Setting("seed", "Seed", LENGTH, -1, 2 ** 31 - 2, 1, -1, whole=True,
            info="-1: a new seed each reply", vendored="seed"),
)
"""Every control, in the order they are drawn."""

BY_KEY = {setting.key: setting for setting in SETTINGS}

KEYS = tuple(setting.key for setting in SETTINGS)

SENT_ALWAYS = tuple(setting.key for setting in SETTINGS if setting.vendored)
"""The four every request carries, chosen or not: they have their own fields on
the request (``ChatRequest.temperature`` and the rest)."""

SENT_IF_CHOSEN = tuple(setting.key for setting in SETTINGS if not setting.vendored)
"""The rest, sent only for a thread that chose them (:func:`request_fields`).
Their names are llama-server's own; ``prompt_master.inference.llama_client``
lets exactly these through (``REQUEST_SAMPLER_FIELDS``)."""

THINKING_KEY, LENGTH_KEY, KEEP_KEY = "thinking", "thinking_length", "keep_thinking"
MODEL_KEYS = (THINKING_KEY, LENGTH_KEY, KEEP_KEY)
"""What is kept once per model rather than per thinking set: whether a thread
thinks, how long it may, and whether earlier replies keep their thinking
(mc_llm_thinking). A thread may choose each of its own as well."""

THINKING_LENGTH_MIN, THINKING_LENGTH_MAX = 1024, 262144

REPLY_LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
"""The reply lengths offered: up to Qwen4's card's 131,072, and never more than
the context (``choices_below``)."""

REPLY_DEFAULT = BY_KEY["reply_tokens"].default
"""A reply's length where nothing names one: 8,192 tokens since 2026-12-12, at the
user's word ("512 tokens is, by default, is a very low number ... update those token
limits to be something that is a lot more useful for me, creating very long prompts and
long conversations? I have the VRAM"); 512 until then. A limit costs no memory: the
window keeps room for what the thread's replies are (mc_llm_window.reserve), and a
reply ends where the model ends it -- the limit only stops one that would not."""

PLUS_FILE = "plus-generation.json"
"""Each character's Conversation+ settings, under the LLM data root beside
``generation.json`` (:func:`for_character`)."""

PLUS_KEYS = (THINKING_KEY, "temperature", "top_k", "top_p", "reply_tokens")
"""What Conversation+'s Settings sheet shows, in its order: the simple ones, never
the penalties (2026-12-12: "start with generation settings, the simple ones, not the
stuff with penalties. Just the simple stuff like top K and temperature and response
token length")."""

TOP_KEYS = ("temperature", "top_p", "top_k", "min_p")
"""The four drawn on top, in Generation itself; the rest is More settings."""

MORE_KEYS = ("presence_penalty", "repeat_penalty", "frequency_penalty", "repeat_last_n",
             "dry_multiplier", "dry_allowed_length", "dry_base", "dry_penalty_last_n",
             "dynatemp_range", "xtc_probability", "xtc_threshold", "seed")
"""More settings, in the order drawn: repetition, DRY, variety, seed."""

DRY_ON = 0.8
"""DRY's strength when its switch is turned on: llama.cpp's usual start."""

SAME_SEED = 1234
"""The seed "Same every reply" starts from when the seed was a new one each reply."""

OFF_SET, ON_SET = "off", "on"
"""A model's two sets of values: without thinking, and with it."""

RECOMMENDED = {
    "qwen4exp": {
        "name": "Qwen4",
        THINKING_KEY: "off", LENGTH_KEY: 262144, KEEP_KEY: True,
        OFF_SET: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                  "presence_penalty": 1.5, "repeat_penalty": 1.0, "reply_tokens": 131072},
        ON_SET: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 0.0, "repeat_penalty": 1.0, "reply_tokens": 131072},
    },
    "muse-glimmer": {
        "name": "Muse Glimmer",
        OFF_SET: {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    },
}
"""A model card's own recommendations, by GGUF ``general.architecture``, so a
Qwen4 file of the user's own gets them too. Qwen4's card ("API Usage", "Best
Practices"): thinking ``temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
presence_penalty=0.0, repetition_penalty=1.0``; non-thinking ``temperature=0.7,
top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5,
repetition_penalty=1.0``; 131,072 tokens for the answer and 262,144 for the
reasoning. Its own default effort is High; the user chose Off ("keep off as
default", 2026-12-05). Muse Glimmer's card gives one set, ``temperature = 1.0,
top_p = 0.95, top_k = 64``. Every other model: the file's ``general.sampling.*``,
else llama.cpp's own, and 8,192 reply tokens where neither names a length (512 until
2026-12-12: :data:`REPLY_DEFAULT`)."""

DEFAULTS_FILE = "generation-defaults.json"
"""The user's defaults, per model, under the LLM data root beside
``generation.json``."""

_lock = threading.Lock()


class Refused(ValueError):
    """A setting that cannot be kept, in a sentence for the screen."""


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def _key(character, thread_id) -> str:
    return f"{str(character or '').strip()}/{str(thread_id or '').strip()}"


def value_of(setting: Setting, value):
    """``value`` as ``setting`` keeps it -- a number in its range, whole where it
    is whole -- or ``None`` for something that is not a number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    number = min(max(number, float(setting.minimum)), float(setting.maximum))
    if setting.whole:
        return int(round(number))
    return round(number, 4)


def _clean(record) -> dict:
    if not isinstance(record, dict):
        return {}
    found = {}
    for key in KEYS:
        if key in record:
            kept = value_of(BY_KEY[key], record[key])
            if kept is not None:
                found[key] = kept
    found.update(_clean_model(record))
    return found


def _clean_model(record) -> dict:
    """The thinking keys of ``record`` (:data:`MODEL_KEYS`), each as it is kept."""
    found = {}
    if not isinstance(record, dict):
        return found
    level = record.get(THINKING_KEY)
    if isinstance(level, str) and level.strip().casefold() in _thinking().LEVELS:
        found[THINKING_KEY] = level.strip().casefold()
    length = record.get(LENGTH_KEY)
    if isinstance(length, (int, float)) and not isinstance(length, bool) \
            and math.isfinite(float(length)):
        found[LENGTH_KEY] = int(min(max(int(length), THINKING_LENGTH_MIN), THINKING_LENGTH_MAX))
    keep = record.get(KEEP_KEY)
    if isinstance(keep, bool):
        found[KEEP_KEY] = keep
    return found


def _thinking():
    import mc_llm_thinking

    return mc_llm_thinking


def _read() -> dict:
    where = path()
    if not where.is_file():
        return {}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: the threads' generation settings could not be read; "
                       "each thread follows its defaults until one is changed again")
        return {}
    threads = data.get("threads") if isinstance(data, dict) else None
    if not isinstance(threads, dict):
        return {}
    found = {}
    for key, record in threads.items():
        kept = _clean(record)
        if isinstance(key, str) and kept:
            found[key] = kept
    return found


def _write(threads: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"version": VERSION, "threads": dict(threads)})


# -- each thread's choices ------------------------------------------------------ #


def for_thread(character, thread_id) -> dict:
    """What this thread chose, by key; ``{}`` for a thread that chose nothing. A
    Conversation+ thread's, and Learn's, are its character's (:func:`for_character`)."""
    if is_plus_thread(character, thread_id):
        return for_character(character)
    with _lock:
        return dict(_read().get(_key(character, thread_id), {}))


def choose(character, thread_id, key, value) -> dict:
    """Keep ``value`` for one setting of this thread, or forget it with ``None``.

    Returns what the thread has chosen now. A value outside the setting's range
    is held at its end, as llama-server holds one; a key that is no setting, or
    a value that is no number, is refused.
    """
    setting = BY_KEY.get(str(key or ""))
    if not str(character or "").strip() or not str(thread_id or "").strip():
        raise Refused("Open a thread first: its settings are kept with it.")
    if is_plus_thread(character, thread_id):
        return choose_for_character(character, key, value)
    setting, kept = _kept_value(key, value)
    name = _key(character, thread_id)
    with _lock:
        threads = _read()
        record = _changed(dict(threads.get(name, {})), setting, kept)
        if record is None:
            return dict(threads.get(name, {}))
        if record:
            threads[name] = record
        else:
            threads.pop(name, None)
        _write(threads)
    return record


def _kept_value(key, value) -> tuple:
    """``(setting, kept)``: the setting ``key`` names and ``value`` as it is kept --
    ``None`` to forget it -- or Refused, in a sentence for the screen."""
    setting = BY_KEY.get(str(key or ""))
    if setting is None and str(key or "") not in MODEL_KEYS:
        raise Refused("That is not a generation setting.")
    if setting is None:
        kept = None if value is None else _clean_model({key: value}).get(key)
        if value is not None and kept is None:
            raise Refused("That is not a thinking setting this thread can keep.")
        setting = Setting(key, key, LENGTH, 0, 0, 0)
    else:
        kept = None if value is None else value_of(setting, value)
    if value is not None and kept is None:
        raise Refused(f"{setting.label} takes a number.")
    return setting, kept


def _changed(record: dict, setting: Setting, kept):
    """``record`` with ``setting`` kept as ``kept`` (forgotten for ``None``), or
    ``None`` when that changes nothing."""
    if kept is None:
        if setting.key not in record:
            return None
        del record[setting.key]
    else:
        if record.get(setting.key) == kept:
            return None
        record[setting.key] = kept
    return record


def reset(character, thread_id) -> None:
    """Forget every choice of this thread: it follows its defaults again. A
    Conversation+ thread's are its character's, which go back to the model's
    defaults for every Conversation+ thread of that character."""
    if is_plus_thread(character, thread_id):
        reset_character(character)
        return
    _forget_thread(character, thread_id)


def _forget_thread(character, thread_id) -> None:
    name = _key(character, thread_id)
    with _lock:
        threads = _read()
        if name in threads:
            del threads[name]
            _write(threads)


def carry(character, source_thread, made_thread) -> None:
    """Give a branch the choices of the thread it was made from: the same
    conversation, carried on from one of its messages. (A new thread is not
    made from one, and starts at the defaults.) Never fails a caller."""
    try:
        if not str(source_thread or "").strip() or not str(made_thread or "").strip():
            return
        with _lock:
            threads = _read()
            record = threads.get(_key(character, source_thread))
            if not record:
                return
            threads[_key(character, made_thread)] = dict(record)
            _write(threads)
    except Exception:
        logger.debug("Model Chain: could not carry a thread's generation settings",
                     exc_info=True)


def forget(character, thread_id) -> None:
    """Drop a deleted thread's choices -- its own, never its character's
    Conversation+ settings, which its other threads go on using. Never fails a
    caller."""
    try:
        _forget_thread(character, thread_id)
    except Exception:
        logger.debug("Model Chain: could not forget a deleted thread's generation settings",
                     exc_info=True)


# -- each character's Conversation+ settings ---------------------------------------- #
#
# "in conversation+ mode, I want these settings to be separate from the Regular
# conversation mode. I want my characters to be consistent across all the conversation+
# conversations" (2026-12-12). So a Conversation+ thread -- and the character's Learn
# conversation -- has no settings of its own: its character's are its, kept once for
# every Conversation+ thread of that character, over the model's defaults as a thread's
# own are. LLM Studio's threads keep theirs; neither reaches the other.


def plus_path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / PLUS_FILE


def is_plus_thread(character, thread_id) -> bool:
    """Whether a thread's settings are its character's: a Conversation+ thread
    (``mc_plus.is_plus``) or the character's Learn conversation. Never raises."""
    if not str(character or "").strip() or not str(thread_id or "").strip():
        return False
    try:
        from mc_llm_conversation_store import Key

        import mc_plus
        import mc_plus_learn

        key = Key(character=str(character).strip(), thread_id=str(thread_id).strip())
        return bool(mc_plus_learn.is_learn(key) or mc_plus.is_plus(key))
    except Exception:
        logger.debug("Model Chain: could not read whether a thread is Conversation+",
                     exc_info=True)
        return False


def _read_plus() -> dict:
    where = plus_path()
    if not where.is_file():
        return {}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: Conversation+'s generation settings could not be read; "
                       "every character follows the model's defaults until one is changed again")
        return {}
    characters = data.get("characters") if isinstance(data, dict) else None
    if not isinstance(characters, dict):
        return {}
    found = {}
    for name, record in characters.items():
        kept = _clean(record)
        if isinstance(name, str) and name.strip() and kept:
            found[name.strip()] = kept
    return found


def _write_plus(characters: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(plus_path(), {"version": VERSION, "characters": dict(characters)})


def for_character(character) -> dict:
    """What ``character``'s Conversation+ threads chose, by key; ``{}`` for none."""
    name = str(character or "").strip()
    if not name:
        return {}
    with _lock:
        return dict(_read_plus().get(name, {}))


def choose_for_character(character, key, value) -> dict:
    """Keep ``value`` for one of ``character``'s Conversation+ settings, or forget it
    with ``None``; what the character has chosen now. Every setting a thread can
    keep: Settings shows the simple ones (:data:`PLUS_KEYS`), and a Conversation+
    thread shown in LLM Studio's Generation writes here too."""
    name = str(character or "").strip()
    if not name:
        raise Refused("Choose who you are talking to first.")
    setting, kept = _kept_value(key, value)
    with _lock:
        characters = _read_plus()
        record = _changed(dict(characters.get(name, {})), setting, kept)
        if record is None:
            return dict(characters.get(name, {}))
        if record:
            characters[name] = record
        else:
            characters.pop(name, None)
        _write_plus(characters)
    return record


def reset_character(character) -> None:
    """Back to the model's defaults: forget every Conversation+ setting ``character``
    chose."""
    name = str(character or "").strip()
    with _lock:
        characters = _read_plus()
        if name in characters:
            del characters[name]
            _write_plus(characters)


def character_in_force(character, configuration=None,
                       model: "Model | None" = None) -> "InForce":
    """``character``'s Conversation+ settings in force: its own, else the user's
    defaults for the model, else the model's recommended values."""
    return _in_force(for_character(character), configuration, model)


def choose_character_value(character, key, value, configuration=None) -> "InForce":
    """Keep ``value`` as one of ``character``'s Conversation+ settings -- or forget it
    when it is what the model's defaults give anyway, so a value put back is no longer
    the character's -- and the settings in force after. Settings asks for the simple
    ones alone (:data:`PLUS_KEYS`)."""
    if str(key or "") not in PLUS_KEYS:
        raise Refused("That is not one of Conversation+'s settings.")
    state = character_in_force(character, configuration)
    _choose_in(state, key, value, lambda name, kept: choose_for_character(character, name, kept))
    return character_in_force(character, configuration, state.model)


# -- what applies ------------------------------------------------------------------ #


def _configuration():
    try:
        import mc_llm_runtime

        return mc_llm_runtime.config()
    except Exception:
        logger.debug("Model Chain: no LLM configuration to read sampling defaults from",
                     exc_info=True)
        return None


def model_recommendations(configuration=None) -> dict:
    """What the model file recommends, by key: llama-server's default for it.

    Read from the file's own metadata (``general.sampling.*``), which
    llama-server applies to every request that does not say otherwise --
    ``common_init_sampler_from_model``, unless a flag on its command line set
    the value, and this extension sets none. ``{}`` for a model with none, or
    none configured.
    """
    found: dict = {}
    model = getattr(configuration, "model", None)
    if not model:
        return found
    try:
        import mc_gguf

        described = mc_gguf.describe(model)
    except Exception:
        logger.debug("Model Chain: could not read the model's sampling recommendations",
                     exc_info=True)
        return found
    metadata = getattr(described, "metadata", None) or {}
    for setting in SETTINGS:
        if not setting.model_key:
            continue
        kept = value_of(setting, metadata.get(f"general.sampling.{setting.model_key}"))
        if kept is not None:
            found[setting.key] = kept
    return found


def profile_fields(configuration=None) -> dict:
    """The managed profile's sampler fields, by key: sent with every request."""
    profile = getattr(configuration, "profile", None)
    if profile is None:
        return {}
    try:
        from prompt_master.models import managed_profiles

        fields = managed_profiles.sampler_arguments(profile)
    except Exception:
        logger.debug("Model Chain: could not read the profile's sampler fields",
                     exc_info=True)
        return {}
    found = {}
    for key, value in fields.items():
        setting = BY_KEY.get(key)
        kept = value_of(setting, value) if setting is not None else None
        if kept is not None:
            found[key] = kept
    return found


def base(configuration=None) -> dict:
    """Every setting's default, by key: its value for a thread that chose none
    -- the user's defaults for the model LLM Studio runs, at the thinking new
    threads start with, else that model's recommended values (:func:`recommended`)."""
    values = thread_in_force("", "", configuration).values
    return {key: values[key] for key in KEYS if key in values}


def in_force(record, defaults: dict) -> dict:
    """Every setting's value for a thread: its choice, else the default."""
    found = dict(defaults)
    found.update(_clean(record))
    return found


def request_fields(record, against: dict | None = None) -> dict:
    """What a request carries beyond the four for this thread.

    With ``against`` (:func:`server_defaults`): every value of ``record`` that
    llama-server would not use by itself -- a thread's own, the user's defaults
    for the model, a card's recommendation. Without: what ``record`` holds, as
    a thread's own choices were sent before there were defaults per model.
    """
    chosen = _clean(record)
    if against is None:
        return {key: chosen[key] for key in SENT_IF_CHOSEN if key in chosen}
    return {key: chosen[key] for key in SENT_IF_CHOSEN
            if key in chosen and chosen[key] != against.get(key)}


def shown(setting: Setting, value) -> str:
    """``value`` as a person reads it: no trailing zeros, -1 as random."""
    if setting.key == "seed" and value == -1:
        return "random"
    if setting.whole:
        return str(int(value))
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def label(record) -> str:
    """The section's label: what this thread chose, in a few words."""
    chosen = _clean(record)
    if not chosen:
        return "Generation"
    parts = [f"{BY_KEY[key].label} {shown(BY_KEY[key], chosen[key])}"
             for key in KEYS if key in chosen]
    more = len(parts) - 2
    return "Generation · " + " · ".join(parts[:2]) + (f" · +{more}" if more > 0 else "")


# --------------------------------------------------------------------------- #
# Defaults per model, and a thread's settings in force
# --------------------------------------------------------------------------- #
#
# "1. per model 2. 512" (2026-12-05): generation defaults are kept per model,
# starting at that model's recommended values (:data:`RECOMMENDED`, else the
# file's own, else llama.cpp's), with 512 reply tokens where nothing names a
# length -- 8,192 since 2026-12-12 (:data:`REPLY_DEFAULT`). A model is known by
# what it is, not where it is -- models move between drives -- so its defaults
# are filed under its GGUF architecture and ``general.name``, else its file name
# without its tier and shard suffix.


@dataclass(frozen=True)
class Model:
    """A model as its defaults know it."""

    key: str
    name: str
    architecture: str
    sampling: tuple = ()
    """The file's own ``general.sampling.*``, by setting key, as pairs."""

    @property
    def thinks(self) -> bool:
        """Whether a thread on it may think (mc_llm_thinking)."""
        return self.architecture in _thinking().THINKING_ARCHITECTURES \
            and ON_SET in RECOMMENDED.get(self.architecture, {})


_SHARD = r"-\d{5}-of-\d{5}$"
_TIER = (r"[-._](?:i?q\d(?:_[a-z0-9]+)*|bf16|f16|f32|fp8|fp16|mxfp4(?:_[a-z0-9]+)*"
         r"|nvfp4|ud(?:-[a-z0-9_]+)?)$")


def plain_name(file_name: str) -> str:
    """A model file's name without its extension, shard and tier suffixes."""
    import re

    stem = Path(str(file_name or "")).name
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    stem = re.sub(_SHARD, "", stem, flags=re.IGNORECASE)
    while True:
        shorter = re.sub(_TIER, "", stem, flags=re.IGNORECASE)
        if shorter == stem or not shorter:
            break
        stem = shorter
    return stem


def model_of(model) -> "Model | None":
    """``model`` (a GGUF path) as its defaults know it, or ``None`` for none."""
    if not model:
        return None
    architecture, name, metadata = "", "", {}
    try:
        import mc_gguf

        described = mc_gguf.describe(model)
        architecture = str(getattr(described, "architecture", "") or "").strip().casefold()
        metadata = getattr(described, "metadata", None) or {}
        name = str(metadata.get("general.name") or "").strip()
    except Exception:
        logger.debug("Model Chain: could not read the model's own name", exc_info=True)
    if not name:
        name = plain_name(Path(str(model)).name)
    sampling = []
    for setting in SETTINGS:
        if setting.model_key:
            kept = value_of(setting, metadata.get(f"general.sampling.{setting.model_key}"))
            if kept is not None:
                sampling.append((setting.key, kept))
    key = f"{architecture or 'model'}/{name.casefold()}"
    return Model(key=key, name=name, architecture=architecture, sampling=tuple(sampling))


def current(configuration=None) -> "Model | None":
    """The model LLM Studio runs, as its defaults know it."""
    if configuration is None:
        configuration = _configuration()
    return model_of(getattr(configuration, "model", None))


def server_defaults(configuration=None, model: "Model | None" = None) -> dict:
    """What llama-server uses for a setting a request does not name: its own
    default, the model file's recommendation, then the managed profile's field
    (sent with every request). Only the settings sent if chosen."""
    if configuration is None:
        configuration = _configuration()
    if model is None:
        model = current(configuration)
    found = {setting.key: value_of(setting, setting.default) for setting in SETTINGS
             if not setting.vendored}
    found.update({key: value for key, value in (model.sampling if model else ())
                  if key in found})
    found.update({key: value for key, value in profile_fields(configuration).items()
                  if key in found})
    return found


def recommended(model: "Model | None", configuration=None) -> dict:
    """``{"model": {...}, "sets": {"off": {...}[, "on": {...}]}}``: a model's
    recommended values -- the card's (:data:`RECOMMENDED`), over the managed
    profile's, the file's own and llama.cpp's -- with 8,192 reply tokens and a
    new seed each reply where nothing names them."""
    if configuration is None:
        configuration = _configuration()
    values = {setting.key: value_of(setting, setting.default) for setting in SETTINGS}
    values.update(dict(model.sampling) if model else {})
    values.update(profile_fields(configuration))
    card = RECOMMENDED.get(model.architecture if model else "", {})
    sets = {OFF_SET: {**values, **card.get(OFF_SET, {})}}
    if model is not None and model.thinks:
        sets[ON_SET] = {**values, **card.get(ON_SET, {})}
    thinking = _thinking()
    kept = {THINKING_KEY: card.get(THINKING_KEY, thinking.DEFAULT_LEVEL),
            LENGTH_KEY: card.get(LENGTH_KEY, thinking.DEFAULT_LENGTH),
            KEEP_KEY: card.get(KEEP_KEY, True)}
    return {"model": kept, "sets": sets}


def defaults_path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / DEFAULTS_FILE


def _clean_set(record) -> dict:
    if not isinstance(record, dict):
        return {}
    found = {}
    for key in KEYS:
        if key in record:
            kept = value_of(BY_KEY[key], record[key])
            if kept is not None:
                found[key] = kept
    return found


def _read_defaults() -> dict:
    where = defaults_path()
    if not where.is_file():
        return {}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: the models' generation defaults could not be read; "
                       "each model starts at its recommended values until one is changed")
        return {}
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, dict):
        return {}
    found = {}
    for key, record in models.items():
        if not isinstance(key, str) or not isinstance(record, dict):
            continue
        kept = {OFF_SET: _clean_set(record.get(OFF_SET)), ON_SET: _clean_set(record.get(ON_SET))}
        kept.update(_clean_model(record))
        kept["name"] = str(record.get("name") or "")
        kept["architecture"] = str(record.get("architecture") or "")
        sampling = record.get("sampling")
        kept["sampling"] = _clean_set(sampling) if isinstance(sampling, dict) else {}
        found[key] = kept
    return found


def _write_defaults(models: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(defaults_path(), {"version": VERSION, "models": dict(models)})


def saved(model: "Model | None") -> dict:
    """What the user changed of ``model``'s defaults; ``{}`` for nothing."""
    if model is None:
        return {}
    with _lock:
        record = _read_defaults().get(model.key, {})
    found = {key: record[key] for key in MODEL_KEYS if key in record}
    for name in (OFF_SET, ON_SET):
        if record.get(name):
            found[name] = dict(record[name])
    return found


def defaults_for(model: "Model | None", configuration=None) -> dict:
    """``model``'s defaults: its recommended values with the user's over them,
    in :func:`recommended`'s shape."""
    found = recommended(model, configuration)
    mine = saved(model)
    for key in MODEL_KEYS:
        if key in mine:
            found["model"][key] = mine[key]
    for name in list(found["sets"]):
        found["sets"][name].update(mine.get(name, {}))
    return found


def set_of(level) -> str:
    """The set of values a thinking level uses."""
    return ON_SET if _thinking().thinks(level) else OFF_SET


def known_models() -> list:
    """Every model the user has kept defaults for, as :class:`Model`, by name."""
    with _lock:
        models = _read_defaults()
    found = []
    for key, record in models.items():
        name = record.get("name") or key.split("/", 1)[-1]
        found.append(Model(key=key, name=name, architecture=record.get("architecture", ""),
                           sampling=tuple(sorted(record.get("sampling", {}).items()))))
    return sorted(found, key=lambda model: model.name.casefold())


def set_default(model: "Model", key: str, value, level=None) -> dict:
    """Keep ``value`` as ``model``'s default for ``key`` -- in the set of
    ``level`` (the defaults' own thinking when none), or once for the model for
    a thinking key -- and forget it when it is the recommended value. Returns
    the model's defaults."""
    if model is None:
        raise Refused("No model is chosen in Setup, so there are no defaults to keep.")
    key = str(key or "")
    recommended_values = recommended(model)
    with _lock:
        models = _read_defaults()
        record = dict(models.get(model.key, {}))
        if key in MODEL_KEYS:
            kept = None if value is None else _clean_model({key: value}).get(key)
            if value is not None and kept is None:
                raise Refused("That is not a thinking setting a model can keep.")
            if key == THINKING_KEY and not model.thinks:
                raise Refused(f"{model.name} does not think.")
            if kept is None or kept == recommended_values["model"].get(key):
                record.pop(key, None)
            else:
                record[key] = kept
        else:
            setting = BY_KEY.get(key)
            if setting is None:
                raise Refused("That is not a generation setting.")
            kept = None if value is None else value_of(setting, value)
            if value is not None and kept is None:
                raise Refused(f"{setting.label} takes a number.")
            if level is None:
                level = record.get(THINKING_KEY, recommended_values["model"][THINKING_KEY])
            name = set_of(level) if model.thinks else OFF_SET
            values = dict(record.get(name) or {})
            if kept is None or kept == recommended_values["sets"][name].get(key):
                values.pop(key, None)
            else:
                values[key] = kept
            record[name] = values
        _store_model(models, model, record)
    return defaults_for(model)


def _store_model(models: dict, model: "Model", record: dict) -> None:
    record = {key: value for key, value in record.items()
              if key in MODEL_KEYS or (key in (OFF_SET, ON_SET) and value)}
    if record:
        record.update({"name": model.name, "architecture": model.architecture,
                       "sampling": dict(model.sampling)})
        models[model.key] = record
    else:
        models.pop(model.key, None)
    _write_defaults(models)


def reset_defaults(model: "Model") -> None:
    """Back to recommended: forget everything the user changed of ``model``'s
    defaults."""
    if model is None:
        return
    with _lock:
        models = _read_defaults()
        if model.key in models:
            del models[model.key]
            _write_defaults(models)


def differing(model: "Model", configuration=None) -> int:
    """How many of ``model``'s defaults differ from its recommended values,
    counting both sets."""
    if model is None:
        return 0
    mine = saved(model)
    return sum(1 for key in MODEL_KEYS if key in mine) + \
        sum(len(mine.get(name, {})) for name in (OFF_SET, ON_SET))


@dataclass
class InForce:
    """A thread's settings as its replies are made from them."""

    model: "Model | None"
    level: str
    own: dict
    base: dict
    values: dict

    @property
    def thinks(self) -> bool:
        return _thinking().thinks(self.level)

    @property
    def set(self) -> str:
        return set_of(self.level)

    def own_keys(self) -> list:
        """The thread's own, in the order drawn: thinking, the four, reply
        length, then More settings."""
        order = [THINKING_KEY] + list(TOP_KEYS) + ["reply_tokens", LENGTH_KEY, KEEP_KEY] \
            + list(MORE_KEYS)
        return [key for key in order if key in self.own]


def thread_in_force(character, thread_id, configuration=None,
                    model: "Model | None" = None) -> InForce:
    """A thread's settings in force: its own, else the user's defaults for the
    model it runs on at its thinking level, else the model's recommended."""
    own = for_thread(character, thread_id) if str(thread_id or "").strip() else {}
    return _in_force(own, configuration, model)


def _in_force(own: dict, configuration=None, model: "Model | None" = None) -> InForce:
    """``own`` over the user's defaults for the model at its thinking level, over
    the model's recommended values."""
    if configuration is None:
        configuration = _configuration()
    if model is None:
        model = current(configuration)
    defaults = defaults_for(model, configuration)
    thinking = _thinking()
    thinks = model is not None and model.thinks
    default_level = (thinking.level_of(defaults["model"][THINKING_KEY]) if thinks
                     else thinking.DEFAULT_LEVEL)
    level = thinking.level_of(own.get(THINKING_KEY, default_level)) if thinks \
        else thinking.DEFAULT_LEVEL
    base = dict(defaults["sets"].get(set_of(level), defaults["sets"][OFF_SET]))
    base.update(defaults["model"])
    base[THINKING_KEY] = default_level
    values = dict(base)
    values.update(own)
    values[THINKING_KEY] = level
    return InForce(model=model, level=level, own=own, base=base, values=values)


def choose_value(character, thread_id, key, value, configuration=None) -> InForce:
    """Keep ``value`` as the thread's own -- or forget it when it is what the
    thread would have anyway (its defaults at its level), so a value put back
    is no longer its own."""
    state = thread_in_force(character, thread_id, configuration)
    _choose_in(state, key, value, lambda name, kept: choose(character, thread_id, name, kept))
    return thread_in_force(character, thread_id, configuration, state.model)


def _choose_in(state: InForce, key, value, keep) -> None:
    """``keep(key, value)`` -- or ``keep(key, None)`` when ``value`` is what
    ``state``'s defaults give anyway at its thinking level."""
    if key == THINKING_KEY:
        if state.model is None or not state.model.thinks:
            raise Refused("This model does not think.")
        level = _thinking().level_of(value)
        same = level == state.base.get(THINKING_KEY)
        keep(key, None if same else level)
        return
    setting = BY_KEY.get(str(key or ""))
    if setting is not None:
        kept = value_of(setting, value)
        if kept is None:
            raise Refused(f"{setting.label} takes a number.")
    else:
        kept = _clean_model({key: value}).get(key)
    same = kept is not None and kept == state.base.get(key)
    keep(key, None if same else value)


def save_as_defaults(character, thread_id, configuration=None) -> InForce:
    """The thread's own values become its model's defaults -- its thinking as
    the thinking new threads start with, the rest into the set for the thinking
    it uses -- and are its own no longer."""
    state = thread_in_force(character, thread_id, configuration)
    if state.model is None:
        raise Refused("No model is chosen in Setup, so there are no defaults to keep.")
    for key in state.own_keys():
        if key == THINKING_KEY:
            set_default(state.model, key, state.level)
        elif key in MODEL_KEYS:
            set_default(state.model, key, state.own[key])
        else:
            set_default(state.model, key, state.own[key], level=state.level)
    reset(character, thread_id)
    return thread_in_force(character, thread_id, configuration, state.model)


def thinking_fields(state: InForce) -> dict:
    """The thread's thinking fields for one request (mc_llm_thinking): ``{}``
    for a thread that does not think, so a request is made as it always was."""
    if state is None or state.model is None or not state.thinks:
        return {}
    return _thinking().architecture_fields(state.model.architecture, state.level,
                                           state.values.get(LENGTH_KEY),
                                           state.values.get(KEEP_KEY, True))


def choices_below(lengths, limit: int) -> list:
    """``lengths`` no longer than ``limit`` (the context); the shortest when none is."""
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 0
    found = [length for length in lengths if limit <= 0 or length <= limit]
    return found or [min(lengths)]


__all__ = ["BY_KEY", "DEFAULTS_FILE", "DRY_ON", "FILE_NAME", "GROUPS", "InForce", "KEEP_KEY",
           "KEYS", "LENGTH", "LENGTH_KEY", "MODEL_KEYS", "MORE_KEYS", "Model", "OFF_SET",
           "ON_SET", "PLUS_FILE", "PLUS_KEYS", "RECOMMENDED", "REPETITION", "REPLY_DEFAULT",
           "REPLY_LENGTHS", "Refused", "SAME_SEED",
           "SENT_ALWAYS", "SENT_IF_CHOSEN", "SETTINGS", "Setting", "THINKING_KEY", "TOP_KEYS",
           "VARIETY", "base", "carry", "character_in_force", "choices_below", "choose",
           "choose_character_value", "choose_for_character", "choose_value", "current",
           "defaults_for", "defaults_path", "differing", "for_character", "for_thread", "forget",
           "in_force", "is_plus_thread", "plus_path", "reset_character",
           "known_models", "label", "model_of", "model_recommendations", "path", "plain_name",
           "profile_fields", "recommended", "request_fields", "reset", "reset_defaults",
           "save_as_defaults", "saved", "server_defaults", "set_default", "set_of", "shown",
           "thinking_fields", "thread_in_force", "value_of"]
