"""Learn's conversation: the character you are talking to, asked how Conversation+ works.

Asked for (2026-12-11): "the learn guide should have a special mode where its content is
loaded by the LLM so i can talk with the LLM about it ... I expect for the Learn guides
to be very detailed then when I do this so that the LLM can make sense of it"; then
(2026-12-12) "I liked your proposal about having a highly detailed guide that the LLM can
read and a simple one for me, the human", and "The learn chat should be in the character
from the conversation that is currently set". Its design is docs/28 §43.

ONE CONVERSATION A CHARACTER, NEVER LISTED. The thread :data:`LEARN_ID` in the
character's own chats folder, ``.learn.json``: a file whose name starts with a dot is the
folder's own record to every list of threads (``ChatStore.listing``), so no list shows it
-- LLM Studio's, the Forge Assistant panel's, the WanGP studio's, Conversation+'s bank.
Learn's **Ask about this** opens it (:func:`open_for`) and the room goes back to the
thread it was on; nothing else reaches it.

THE CHARACTER ANSWERS, FROM THE DETAILED GUIDE. Its system prompt is the character's own,
in its own voice, and then :func:`note`: what this conversation is for, the detailed
reference (:data:`REFERENCE_FILE`, read at every question, so an edit shows at the next),
and the user's macros, last -- so a change of macros reads again only their list and the
questions after it, and the guide's tokens stay cached from one question to the next.

NOTHING ACTS IN IT. No macro runs: it is never a Conversation+ thread (``mc_plus``
answers so for it), so a name is a word asked about and no reply's call is read. No @
name attaches or reads anything, no picture or video goes with a question, it never
branches, and it is not deleted (Start over empties it).

ITS OWN TOKEN LIMIT, AND NOTHING KEPT AFTER IT (2026-12-12: "whenever I start that chat,
the token limit for that chat is different than the token limit for my normal
conversation and the conversation+ mode"; "we can keep the history of the text (thread)
that was put into the learn conversation, but let's not keep the cache around after it
closes"). The guide alone is about 25,000 tokens, more than many a model's own context,
so Learn's questions run the model on a start of its own (``mc_llm_runtime.sized``) at
:func:`context_for`'s size, and the model's own context -- the user's threads and
Conversation+'s -- is never changed for it. When Learn closes (:func:`close`: Back,
another thread or character, the page closed, or :data:`IDLE_SECONDS` without a
question) that start is stopped, and everything it held of the conversation goes with
it; nothing of it was ever written to disk. The thread itself, ``.learn.json``, stays.

Nothing here logs a question, an answer, the guide or a macro's words.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import mc_llm_model_settings

logger = logging.getLogger("model_chain")

LEARN_ID = ".learn"
"""The thread's id, and so its file's name (``.learn.json``): see the module docstring."""
TITLE = "Learn"
REFERENCE_FILE = Path(__file__).resolve().parent / "guides" / "conversation-plus-reference.md"
"""The detailed reference: written for the model, never drawn as the guide you read
(that is ``guides/conversation-plus.md``)."""
WORDS_ONLY = ("Learn's conversation takes words only. Ask in words, or go back to your "
              "thread to send a picture or a video.")
NO_BRANCH = "Learn's conversation does not branch. Ask again here instead."
NO_DELETE = "Learn's conversation is emptied with Start over, not deleted."
NOT_PLUS = "Learn's conversation runs no macros: go back to your thread to make something."
LITERAL_WORDS = 160
"""How much of a macro's literals the list says: enough to know what is put round its
prompt, never a whole page of words."""

INTRO = """[Learn]
This conversation is about Conversation+, the part of LLM Studio where you make pictures and videos with the user's macros. The person you are talking to is learning how it works: answer their questions as yourself, in your own voice, from the guide below.
Keep every fact exactly as the guide gives it: the names of buttons and menus, what to type, numbers and limits. When the guide does not say, tell them you are not sure rather than guess.
Nothing you write here makes anything: no macro runs in this conversation, and an @ name here is only a word to talk about. To try something, they go back to their thread and write it there.
Their own macros are listed after the guide, so you can answer about theirs by name."""

_lock = threading.Lock()


# ----------------------------------------------------------------- the thread --


def is_learn(key) -> bool:
    """Whether ``key`` is a character's Learn conversation."""
    try:
        return key is not None and str(getattr(key, "thread_id", "") or "") == LEARN_ID
    except Exception:
        return False


def key_for(character: str):
    from mc_llm_conversation_store import Key

    return Key(character=str(character or "").strip(), thread_id=LEARN_ID)


class Refused(ValueError):
    """Why Learn's conversation could not be opened, in a sentence for the page."""


# ------------------------------------------------------------------ the card --
#
# "if I need to keep it fast, it has to live on a 5090. Let's make that option only
# available in the 5090. So yeah, a GPU dependent feature. Do not allow me to have that
# chat and waste time loading it on any other processor" (2026-12-12). Learn's prompt is
# the whole reference, read again whenever its cache is gone: on the RTX 3090, the Arc or
# the processor that is minutes before the first word. So Learn runs only while LLM
# Studio's model is set to run (Setup -> Run on) on the NVIDIA card with the most memory
# -- the 5090 on the user's machine, found by its memory rather than its name -- and is
# refused before anything loads anywhere else.

ONLY_ON = ("Learn runs only on the {card}, so it never loads anywhere slower. LLM Studio's "
           "model is set to run on {here}: move it there in Setup → Run on, then ask again.")
NO_CARD = ("Learn runs only on an NVIDIA card, so it never loads anywhere slower, and LLM "
           "Studio has none to run on here.")


def fastest_card(places):
    """The NVIDIA card with the most memory among Setup's places, or None."""
    cards = [place for place in places or () if getattr(place, "kind", "") == "card"]
    return max(cards, key=lambda place: int(getattr(place, "total_bytes", 0) or 0)) if cards else None


def device_refusal() -> str:
    """Why Learn's conversation cannot run where LLM Studio's model is set to run, in a
    sentence for the page, or ``""`` where it can: on the NVIDIA card with the most
    memory (:func:`fastest_card`). Never raises: a device list that cannot be read
    refuses nothing, and says so in the log."""
    try:
        import mc_llm_setup_panel as setup

        places = list(setup.places())
        here = setup.current_place()
    except Exception:
        places = []
    # The processor is always listed: none at all is a list that could not be read.
    if not places:
        logger.warning("Model Chain: Conversation+ — the devices could not be read, so Learn "
                       "was not held to the fastest card")
        return ""
    card = fastest_card(places)
    if card is None:
        return NO_CARD
    if str(here or "") == card.token:
        return ""
    where = next((place for place in places if place.token == here), None)
    if str(here or "") == "cpu":
        # Run on's tile says "Processor"; a sentence says "the processor".
        shown = "the processor"
    else:
        shown = where.name if where is not None else "another device"
    return ONLY_ON.format(card=card.name, here=shown)


def offered() -> dict:
    """``{offered, reason}``: whether **Ask about this** can start Learn's conversation,
    and the sentence it is greyed with when not (:func:`device_refusal`)."""
    said = device_refusal()
    return {"offered": not said, "reason": said}


def open_for(character) -> dict:
    """The character's Learn conversation, made empty when it has none: ``{ok, character,
    thread_id, title, created}``. Refused for a character LLM Studio does not have."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module

    name = str(character or "").strip()
    if not name or name not in service.character_names():
        raise Refused("Choose who you are talking to in LLM Studio's Conversation first.")
    said = device_refusal()
    if said:
        raise Refused(said)
    key = key_for(name)
    store = service.chats()
    created = False
    with _lock:
        if not store_module.canonical(store, key).is_file():
            def build():
                from prompt_master.chat.history import Conversation

                now = time.time()
                return Conversation(identifier=LEARN_ID, character=name, title=TITLE,
                                    created=now, updated=now)

            try:
                store_module.create(store, key, build)
            except store_module.ConversationMissing:
                raise Refused("Learn's conversation could not be made for this character.")
            created = True
    if created:
        logger.info("Model Chain: Conversation+ — Learn's conversation was made for a character")
    return {"ok": True, "character": name, "thread_id": LEARN_ID, "title": TITLE,
            "created": created}


# ------------------------------------------------------------- what it is told --


def reference() -> str:
    """The detailed reference as written, read at every question; ``""`` when it cannot
    be read, which the log says once a start."""
    try:
        return REFERENCE_FILE.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        if not getattr(reference, "_said", False):
            reference._said = True
            logger.warning("Model Chain: Conversation+ — Learn's detailed guide could not be read; "
                           "Learn answers from the macros alone")
        return ""


def note(key) -> str:
    """What a Learn conversation's system prompt ends with, after the character's own:
    what this conversation is for, the guide, then the user's macros. ``""`` for any other
    thread."""
    if not is_learn(key):
        return ""
    parts = [INTRO]
    guide = reference()
    if guide:
        parts.append("[The guide]\n" + guide)
    parts.append(macros_block())
    return "\n\n".join(parts)


def macros_block() -> str:
    """The user's macros as the list says them: one line each, by name. Never a guide's
    words, which only their macro's own runs need."""
    try:
        import mc_plus_macros

        records = list(mc_plus_macros.catalog())
    except Exception:
        logger.debug("Model Chain: Learn could not read the macros", exc_info=True)
        records = []
    if not records:
        return "[Their macros]\nThey have no macros yet."
    return "\n".join(["[Their macros]"] + [_macro_line(record) for record in records])


def _macro_line(record: dict) -> str:
    import mc_plus_macros

    try:
        shown = mc_plus_macros.public(record)
    except Exception:
        shown = dict(record)
    facts = [shown.get("family_label"), shown.get("kind_label"), shown.get("via"),
             shown.get("target_label")]
    line = "@" + str(record.get("name") or "") + ": " + " · ".join(str(fact) for fact in facts if fact)
    label = str(record.get("label") or "").strip()
    if label:
        line += ". For: " + label
    prompt = record.get("prompt") if isinstance(record.get("prompt"), dict) else {}
    line += (". A fixed prompt: it runs its own" if prompt.get("mode") == mc_plus_macros.FIXED
             else ". The model writes its prompt")
    size = record.get("size") if isinstance(record.get("size"), dict) else {}
    if size.get("width") and size.get("height"):
        if size.get("mode") == "picture":
            line += f". Its picture's shape at {size['width']}×{size['height']}'s area"
        else:
            line += f". {size['width']}×{size['height']}"
    loras = [lora for lora in record.get("loras") or [] if isinstance(lora, dict)]
    if loras:
        line += ". LoRAs: " + ", ".join(
            f"{lora.get('name')} at {lora.get('multiplier') or lora.get('weight')}" for lora in loras)
    literals = shown.get("literals") if isinstance(shown.get("literals"), dict) else {}
    for side, word in (("positive", "Positive Literal"), ("negative", "Negative Literal")):
        text = " ".join(str(literals.get(side) or "").split())
        if text:
            line += f". {word}: " + (text if len(text) <= LITERAL_WORDS else text[:LITERAL_WORDS] + "…")
    if shown.get("reference"):
        line += ". " + str(shown["reference"])
    editable = [str(name) for name in record.get("editable") or []]
    if editable:
        line += ". The model may change: " + ", ".join(editable)
    return line + "."


# ---------------------------------------------------------- its own context --

CONTEXT_STEPS = tuple(sorted(mc_llm_model_settings.REQUIRED_CHOICES))
"""The sizes Learn's context is chosen from, smallest first: the ones the Setup offers a
required context in, 8,192 to 1,048,576 tokens."""
ROOM_TOKENS = 16_384
"""What Learn's context keeps beyond the guide, the macros, a question and room for its
answer: room for the conversation itself before its window has to move."""

_contexts: dict = {}


def context_for(needed: int, native: int = 0) -> int:
    """Learn's own context for a prompt that needs ``needed`` tokens -- the character, the
    guide, the macros, a question and room for its answer: the smallest of
    :data:`CONTEXT_STEPS` that holds it and :data:`ROOM_TOKENS` more. Never more than
    the model reads (``native``, its own length; 0 when unknown), which is all Learn gets
    where that holds ``needed``; 0 where it does not."""
    needed = max(int(needed or 0), 0)
    native = max(int(native or 0), 0)
    wanted = needed + ROOM_TOKENS
    chosen = next((step for step in CONTEXT_STEPS if step >= wanted), -(-wanted // 1024) * 1024)
    if native and chosen > native:
        return native if native >= needed else 0
    return chosen


def remember(key, context: int) -> None:
    """Keep the context ``key``'s questions run at, worked out at a Send, for everything
    that sizes this conversation until the next (:func:`context_of`)."""
    if is_learn(key) and int(context or 0) > 0:
        with _lock:
            _contexts[(str(key.character), LEARN_ID)] = int(context)


def context_of(key) -> int:
    """The context ``key``'s questions run at, as the last Send worked it out; 0 before any."""
    if not is_learn(key):
        return 0
    with _lock:
        return int(_contexts.get((str(key.character), LEARN_ID), 0))


def refusal_for_fit(needed: int, native: int = 0) -> str:
    """The sentence a question is refused with when the model cannot read the character,
    the guide, the question and room for its answer at all -- its own length is shorter --
    or ``""``. A model whose own context is merely smaller is no refusal: Learn runs it at
    a context of its own (:func:`context_for`)."""
    if context_for(needed, native):
        return ""
    return (f"Learn's guide and your question need about {int(needed):,} tokens, and this "
            f"model reads at most {int(native):,}. Choose a model that reads more in Setup "
            f"to ask Learn.")


# ------------------------------------------------------------ when it closes --

IDLE_SECONDS = 15 * 60
"""How long Learn's own start is kept after an answer with no question since: a page
that closed without saying so (a phone's tab put away) still lets it go."""
CLOSED = "Learn's conversation was closed"

_state = {"asking": 0, "closing": False, "generation": 0}
_timer = None


def asking(key) -> None:
    """A question was sent in ``key``, Learn's conversation: it is open, whatever closed it
    before, and its own start is kept while the answer is written."""
    if not is_learn(key):
        return
    with _lock:
        _state["asking"] += 1
        _state["closing"] = False
        _state["generation"] += 1
        _cancel_timer()


def answered(key) -> None:
    """The answer to a question in ``key`` ended, however it ended. Learn's own start is
    stopped now when Learn was closed while it was written, else :data:`IDLE_SECONDS` from
    now unless another question comes first."""
    if not is_learn(key):
        return
    with _lock:
        _state["asking"] = max(_state["asking"] - 1, 0)
        closing = _state["closing"] and not _state["asking"]
        if closing:
            _state["closing"] = False
        generation = _state["generation"]
        if not closing and not _state["asking"]:
            _arm_timer(generation)
    if closing:
        _stop(CLOSED)


def close(reason: str = CLOSED) -> dict:
    """Learn's conversation was left -- Back, another thread or character, the page put
    away: the model's start of its own for it is stopped, and with it everything that start
    holds of the conversation. The conversation itself, its thread, stays. While an answer
    is still being written, when that answer ends: ``{ok, stopped, when}``."""
    with _lock:
        _cancel_timer()
        if _state["asking"]:
            _state["closing"] = True
            return {"ok": True, "stopped": False, "when": "answered"}
    return {"ok": True, "stopped": _stop(reason or CLOSED), "when": "now"}


def _arm_timer(generation: int) -> None:
    """Under the lock: close Learn :data:`IDLE_SECONDS` from now unless asked again."""
    global _timer
    _cancel_timer()
    timer = threading.Timer(IDLE_SECONDS, _idle, args=(generation,))
    timer.daemon = True
    _timer = timer
    timer.start()


def _cancel_timer() -> None:
    """Under the lock."""
    global _timer
    timer, _timer = _timer, None
    if timer is not None:
        timer.cancel()


def _idle(generation: int) -> None:
    """The idle close, unless a question came since it was armed: every question moves
    the generation (:func:`asking`), and so does nothing else."""
    with _lock:
        if generation != _state["generation"]:
            return
    _stop(f"{CLOSED}: no question for {IDLE_SECONDS // 60} minutes")


def _stop(reason: str) -> bool:
    """Stop the model's start of its own for Learn, where one runs; whether one was."""
    try:
        import mc_llm_runtime

        stopped = bool(mc_llm_runtime.runtime.stop_asked(reason))
    except Exception:
        logger.warning("Model Chain: Conversation+ — Learn's own start of the model could not "
                       "be stopped", exc_info=True)
        return False
    if stopped:
        logger.info("Model Chain: Conversation+ — %s: the model's start of its own for Learn "
                    "was stopped, and nothing of the conversation is kept in memory; its "
                    "thread stays", reason)
    return stopped


def forget() -> None:
    """Every remembered context and closing forgotten, any timer cancelled. For tests."""
    with _lock:
        _contexts.clear()
        _cancel_timer()
        _state.update(asking=0, closing=False, generation=0)


__all__ = ["CLOSED", "CONTEXT_STEPS", "IDLE_SECONDS", "INTRO", "LEARN_ID", "NOT_PLUS",
           "NO_BRANCH", "NO_CARD", "NO_DELETE", "ONLY_ON", "REFERENCE_FILE", "ROOM_TOKENS",
           "Refused", "TITLE", "WORDS_ONLY", "answered", "asking", "close", "context_for",
           "context_of", "device_refusal", "fastest_card", "forget", "is_learn", "key_for",
           "macros_block", "note", "offered", "open_for", "reference", "refusal_for_fit",
           "remember"]
