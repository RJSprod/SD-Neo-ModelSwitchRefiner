"""What a thread's next prompt is made of: the token bar in Conversation+'s Settings.

Asked for on 2026-12-18: "I want you to build a token visualizer that i can access in
conversation+ settings. I just want a bar that shows how much of the conversation is
taken up in text, or media. Each media should be represented uniquely on the bar.
Right now, i have a long conversation with lots of images."

The prompt counted is the one the thread's next message is added to -- what the context
meter beside the status line counts (``mc_llm_conversation_ops.context_reading``) and
what llama-server's cache of the thread holds -- split into:

* ``instructions``: the system prompt with everything that ends it (the list of macros,
  the emotion, injected words, a summary) and the chat template's markers, which is
  what the meter's total leaves when every message's share is taken out;
* ``text``: your words and the replies;
* ``picture``: a picture the model is shown, at a still's price
  (``mc_llm_vision.still_tokens``), each one apart;
* ``note``: what the character noted of a picture shown earlier, in that picture's
  place (``mc_llm_picture_notes.as_sent``), and the prompt a macro made one from
  (``mc_llm_media.made_line``);
* ``finding``: what ``@deepvision`` found, before the reply that found it;
* ``video``: a video the model watches, or what it wrote down about one.

Every line a prompt puts into a message for a picture or video is kept on the copy as
sent with the picture or video it is about (``mc_llm_media.noted``), so a message's
share is its words and each of those lines apart, counted in the model's own tokens
while a server runs. Counts only: nothing here reads or returns a note's words.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("model_chain")

INSTRUCTIONS, TEXT, PICTURE, NOTE, FINDING, VIDEO = (
    "instructions", "text", "picture", "note", "finding", "video")
KINDS = (INSTRUCTIONS, TEXT, PICTURE, NOTE, FINDING, VIDEO)
LABELS = {
    INSTRUCTIONS: "Instructions",
    TEXT: "Messages",
    PICTURE: "Pictures it sees",
    NOTE: "Picture notes",
    FINDING: "Deep vision findings",
    VIDEO: "Videos",
}
"""Each kind as the bar's legend names it."""
MEDIA = (PICTURE, NOTE, FINDING, VIDEO)


def _words_of(message) -> list:
    """Each picture or video a message carries, as the thread numbers it: ``@image.N``
    or ``@video.N``, ``""`` where it has no number."""
    import mc_llm_media

    found = []
    for record in mc_llm_media.records_in(message):
        video = mc_llm_media.record_is_video(record)
        found.append((video, record))
    return found


def carried_parts(key, message, index: int, still: int, video_tokens) -> list:
    """What a message sent with its pictures costs beyond its words: one part a picture
    at ``still`` tokens, or its video at ``video_tokens(message)``."""
    import mc_llm_media

    parts = []
    for video, record in _words_of(message):
        try:
            word = f"@{'video' if video else 'image'}.{mc_llm_media.number_of(key, record, video)}"
        except Exception:
            word = ""
        if video:
            parts.append({"kind": VIDEO, "word": word, "tokens": int(video_tokens(message) or 0),
                          "at": index})
        else:
            parts.append({"kind": PICTURE, "word": word, "tokens": int(still), "at": index})
    if not parts:
        # An older message whose picture is inline, with no record of it.
        parts.append({"kind": PICTURE, "word": "", "tokens": int(still), "at": index})
    return parts


def breakdown(sent, start: int, carried, counter, media) -> list:
    """Every message of ``sent`` (as sent, from ``start`` in the thread) as parts in the
    order the prompt reads them: its words, each line put in for a picture or video,
    and what it is sent with (``media(message, index)``) when ``index`` is in
    ``carried``. Words of messages in a row are one part."""
    import mc_llm_media

    parts = []
    for offset, message in enumerate(sent):
        index = start + offset
        lines = list(getattr(message, mc_llm_media.PARTS, None) or ())
        whole = int(counter.message(str(getattr(message, "text", "") or ""), still=False))
        own = []
        for line in lines:
            tokens = int(counter.text(str(line.get("text") or "")))
            if tokens:
                own.append({"kind": line.get("kind") if line.get("kind") in MEDIA else NOTE,
                            "word": str(line.get("word") or ""), "tokens": tokens, "at": index})
        words = max(whole - sum(part["tokens"] for part in own), 0)
        if words:
            if parts and parts[-1]["kind"] == TEXT:
                parts[-1]["tokens"] += words
            else:
                parts.append({"kind": TEXT, "word": "", "tokens": words, "at": index})
        parts.extend(own)
        if index in carried:
            parts.extend(media(message, index))
    return parts


def summary(parts, used: int) -> dict:
    """The bar: ``kinds`` -- each kind's tokens in :data:`KINDS` order, ``instructions``
    what ``used`` leaves after the messages' parts -- and ``items``, each picture or
    video with its tokens by kind, in the order the prompt first reads it."""
    totals = {kind: 0 for kind in KINDS}
    for part in parts:
        totals[part["kind"]] = totals.get(part["kind"], 0) + int(part["tokens"])
    counted = sum(totals.values())
    totals[INSTRUCTIONS] = max(int(used) - counted, 0)
    items = {}
    order = []
    for part in parts:
        if part["kind"] not in MEDIA:
            continue
        name = part["word"] or f"a {'video' if part['kind'] == VIDEO else 'picture'} in message {part['at'] + 1}"
        if name not in items:
            items[name] = {"word": name, "at": part["at"], "tokens": 0,
                           "by_kind": {kind: 0 for kind in MEDIA}}
            order.append(name)
        items[name]["tokens"] += int(part["tokens"])
        items[name]["by_kind"][part["kind"]] += int(part["tokens"])
    whole = sum(totals.values())
    return {
        "total": whole,
        "kinds": [{"kind": kind, "label": LABELS[kind], "tokens": totals[kind],
                   "share": (totals[kind] / whole) if whole else 0.0} for kind in KINDS],
        "items": [items[name] for name in order],
        "media": sum(totals[kind] for kind in MEDIA),
    }
