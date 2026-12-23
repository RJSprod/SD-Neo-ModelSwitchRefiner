"""Words for the pictures and videos of a Conversation+ thread (docs/28 §85).

The user's request, 2026-12-19: "when I refer to something as the last image, I am
talking about the chronological order of the last thing added to the conversation,
whether it was generated or if it was added by me as an attachment. Now, if I use the
word my, I might be referring to something I attach specifically ... If I say your, that
is definitely the LLM's work"; "I would like it to be by a message as well. So I can say
2 messages ago, my last image. Or I should be able to say the first and the last";
"If I don't specify anything at all, I would like my last attachments to be
automatically the reference"; "Satisfaction means use what the model returned. Or try
again means my attachments"; "redo from the accepted message"; and "this is about the
image or media notes. We should not be attaching back the raw images".

So a message's words are read for the media they name, and what they name is said to the
model on a line of the message being answered, with the notes of each picture put in
play (:mod:`mc_llm_picture_notes`), never the picture itself; a macro is handed the
pictures (:mod:`mc_plus_jobs`).

**The words.** *my*, *mine* and *attachment* are yours -- what your messages carry;
*your* is the model's -- what its replies' macros made; neither is the conversation, in
order. *image*, *picture*, *photo* are pictures, *video* and *clip* videos, *media*
either. Positions: *last* (*latest*, *newest*, *most recent*, *previous*), *second to
last*, *last 3*, *first*, *second* and on, and several joined: *the first and the last
image*. *last* counts back through the whole conversation; *first*, an ordinal and a
plural with no number (*my last images*) read inside the newest message that has such
media. A message is named by *2 messages ago* (yours and the replies both counted, so 1
is the last reply), *my last message* and *your last reply*, and the media words of the
same sentence read inside it. The message being sent is never *last*: what it carries
is its own.

**Nothing named.** A message that carries nothing, names no picture and says none of
these words is offered two sets (:func:`_default`): what the last reply made -- if the
user is pleased with it -- and what the last request worked from (:func:`_base`), to make
again. The model chooses in its call; a call that names none is given the second.
What the last request worked from is the pictures the message it answered carried or
named, else those its calls named, else the request before it: so "try again" three
times still goes back to your attachments, and after a result is taken further ("that's
perfect, now ...") the next "try again" goes back to that result.

**Each.** *each of them*, *each image*, *one by one*, *separately*: one call a picture,
which a reply's call of several is written as (:func:`mc_plus.settle`). Results are
alternatives, so a call of several of them is one call each too.

Never raises out of :func:`read`; logs counts, never words (``mc_log_privacy``).
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

IMAGE = "image"
VIDEO = "video"
MEDIA = "media"

MINE = "mine"
YOURS = "yours"

MAX_WALK = 400
"""How far back the pictures the last request worked from are looked for, in messages."""

MAX_TALK = 2
"""How many replies that called no macro the walk for what the last request worked from
crosses before it stops: past them the conversation has moved on, and a message that
names nothing offers nothing to make again (an earlier picture's notes stay a lookup
away, ``mc_llm_picture_notes.LOOKUP``)."""

MAX_NAMED = 48
"""The most pictures and videos one message's words name, together."""

MAX_PHRASES = 12
"""The most phrases of one message read."""

NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "a couple of": 2, "couple of": 2, "a few": 3}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
            "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "1st": 1, "2nd": 2, "3rd": 3,
            "4th": 4, "5th": 5, "6th": 6, "7th": 7, "8th": 8, "9th": 9, "10th": 10}

_NUM = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|a\s+couple\s+of|couple\s+of|a\s+few)"
_ORD = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|1st|2nd|3rd|[4-9]th|10th)"
_POS = (r"(?:(?:second|2nd)[\s-]+(?:to[\s-]+)?last|next[\s-]+to[\s-]+last|penultimate"
        r"|(?:third|3rd)[\s-]+(?:to[\s-]+)?last"
        rf"|last(?:\s+{_NUM})?|latest(?:\s+{_NUM})?|newest(?:\s+{_NUM})?"
        rf"|most\s+recent(?:\s+{_NUM})?|previous(?:\s+{_NUM})?"
        rf"|(?:first|earliest|oldest)(?:\s+{_NUM})?|{_ORD})")
_PICTURE_WORDS = r"images?|pictures?|photos?|photographs?|pics?"
_VIDEO_WORDS = r"videos?|clips?"
_YOURS_WORDS = r"results?|outputs?|generations?|renders?"
_MINE_WORDS = r"attachments?|uploads?"
_KIND = rf"(?:{_PICTURE_WORDS}|{_VIDEO_WORDS}|media|{_YOURS_WORDS}|{_MINE_WORDS})"
_DOER = (r"(?:\s+(?:that\s+|which\s+)?(?P<doer>i|you)\s+(?:just\s+)?"
         r"(?:attached|sent|gave(?:\s+you)?|uploaded|shared|added|made|generated|created|rendered|"
         r"produced|returned|drew|did)|\s+of\s+(?P<of>mine|yours))?")

PHRASE = re.compile(
    rf"(?<![\w@.])(?:(?P<owner>my|mine|your|yours|the)\s+(?:(?:very|own)\s+)?)?"
    rf"(?P<positions>{_POS}(?:\s*(?:,|and|&|or)\s*(?:(?:the|my|your)\s+)?(?:{_POS}))*)"
    rf"\s+(?:one\s+of\s+(?:my|your|the)\s+)?(?P<kind>{_KIND})\b{_DOER}",
    re.IGNORECASE)
"""A position and a kind: *my last image*, *your last 2 pictures*, *the first and the last
image*, *the second to last photo you made*."""

BARE = re.compile(
    rf"(?:(?<=\'s)|(?<![\w@.])(?:the|all|both|those|these|its|my|your|all\s+of\s+the|both\s+of\s+the|all\s+the|both\s+the))"
    rf"\s+(?:{_NUM}\s+)?(?P<kind>{_KIND})\b",
    re.IGNORECASE)
"""A kind with no position -- *the images*, *both pictures* -- read only in a sentence that
names its message (:data:`SCOPE`): every one of that kind there."""

SCOPE = re.compile(
    rf"(?<![\w@.])(?:(?P<ago>{_NUM})\s+messages?\s+(?:ago|back|before\s+this(?:\s+one)?)"
    r"|(?P<whose>my|your|the)\s+(?:(?:very|own)\s+)?(?P<which>last|latest|previous|most\s+recent|first)\s+"
    r"(?P<what>message|reply|response|answer|turn|post)s?(?!\w))",
    re.IGNORECASE)
"""A message: *2 messages ago*, *my last message*, *your last reply*, *the previous
message*, *my first message*."""

EACH = re.compile(
    rf"(?<![\w@.])(?:each\s+(?:one|of\s+(?:them|these|those)|{_KIND}"
    rf"|of\s+(?:the|my|your|these|those)\s+(?:[\w-]+\s+){{0,3}}{_KIND})"
    r"|one\s+by\s+one|one\s+at\s+a\s+time|separately|individually"
    r"|(?:them|these|those)\s+each)(?!\w)",
    re.IGNORECASE)
"""One call a picture: *each of them*, *each image*, *one by one*, *separately*."""

SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


# ----------------------------------------------------------------- the media --


def _words_of(key, message) -> list:
    """``[(word, kind)]`` for what a message carries or made, first to last: a message of
    yours its pictures and video (``@image.N``, ``@video.N``); a reply what its result
    lines say its macros made (:func:`mc_plus.result_line`)."""
    role = getattr(message, "role", "")
    if role == "assistant":
        return made_media(getattr(message, "text", "") or "")
    if role != "user":
        return []
    import mc_llm_media

    found = []
    for record in mc_llm_media.records_given(message):
        video = mc_llm_media.record_is_video(record)
        try:
            number = mc_llm_media.number_of(key, record, video)
        except Exception:
            continue
        kind = VIDEO if video else IMAGE
        found.append((f"@{kind}.{number}", kind))
    return found


MADE = re.compile(r"@(image|video)\.(\d{1,5})(?:\s+to\s+@(?:image|video)\.(\d{1,5}))?")


def made_media(text: str) -> list:
    """``[(word, kind)]`` for every picture and video a reply's result lines say it made,
    in order, each once (a range of three or more as one; its newest 48 read)."""
    import mc_plus

    found = []
    for line in mc_plus.RESULT.finditer(str(text or "")):
        said = line.group(0)
        if " made by @" not in said:
            continue
        made = said.split(" made by @", 1)[0]
        for match in MADE.finditer(made):
            kind = match.group(1).lower()
            first = int(match.group(2))
            last = int(match.group(3) or first)
            if last < first or last - first > 10_000:
                last = first
            found.extend((f"@{kind}.{number}", kind)
                         for number in range(max(first, last - 47), last + 1))
    return list(dict.fromkeys(found))


class _Thread:
    """The media of a thread's messages, read once each."""

    def __init__(self, key, history):
        self.key = key
        self.history = list(history or ())
        self._words = {}

    def words(self, index: int) -> list:
        if index not in self._words:
            try:
                self._words[index] = _words_of(self.key, self.history[index])
            except Exception:
                logger.debug("Model Chain: could not read a message's media", exc_info=True)
                self._words[index] = []
        return self._words[index]

    def role(self, index: int) -> str:
        return getattr(self.history[index], "role", "")

    def owner(self, index: int) -> str:
        return MINE if self.role(index) == "user" else YOURS


# ------------------------------------------------------------------ reading --


def _number(said: str) -> int:
    said = " ".join(str(said or "").lower().split())
    if said.isdigit():
        return int(said)
    return NUMBERS.get(said, 0)


def _positions(said: str) -> list:
    """``[(how, n)]`` for each position of a phrase: ``("last", k)`` the k-th from the
    end, ``("first", k)`` the k-th from the start, ``("last_n", n)`` and ``("first_n", n)``
    that many, ``("set", 0)`` a plural's every one."""
    found = []
    for match in re.finditer(_POS, said, re.IGNORECASE):
        part = " ".join(match.group(0).lower().replace("-", " ").split())
        if re.match(r"^(?:second|2nd)( to)? last$|^next to last$|^penultimate$", part):
            found.append(("last", 2))
            continue
        if re.match(r"^(?:third|3rd)( to)? last$", part):
            found.append(("last", 3))
            continue
        head = re.match(r"^(last|latest|newest|most recent|previous|first|earliest|oldest)(?: (.+))?$", part)
        if head:
            counted = _number(head.group(2) or "")
            back = head.group(1) not in ("first", "earliest", "oldest")
            if counted:
                found.append(("last_n" if back else "first_n", counted))
            else:
                found.append(("last" if back else "first", 1))
            continue
        if part in ORDINALS:
            found.append(("first", ORDINALS[part]))
    return found


def _kind_of(word: str) -> tuple:
    """``(kind, owner, plural)`` a kind word says: an attachment is yours, a result the
    model's."""
    word = word.lower()
    plural = word.endswith("s") and word != "media"
    if re.fullmatch(_PICTURE_WORDS, word):
        return IMAGE, "", plural
    if re.fullmatch(_VIDEO_WORDS, word):
        return VIDEO, "", plural
    if re.fullmatch(_MINE_WORDS, word):
        return MEDIA, MINE, plural
    if re.fullmatch(_YOURS_WORDS, word):
        return MEDIA, YOURS, plural
    return MEDIA, "", False


def _owner_of(said: str, kind_owner: str, doer: str) -> str:
    said = (said or "").lower()
    if said in ("my", "mine") or doer == "i":
        return MINE
    if said in ("your", "yours") or doer == "you":
        return YOURS
    return kind_owner


def _scope_index(thread: _Thread, going: int, match) -> int | None:
    """The message a :data:`SCOPE` match names, or None."""
    if match.group("ago"):
        back = _number(match.group("ago"))
        if back < 1:
            return None
        seen = 0
        for index in range(going - 1, -1, -1):
            if thread.role(index) not in ("user", "assistant"):
                continue
            seen += 1
            if seen == back:
                return index
        return None
    whose = match.group("whose").lower()
    which = " ".join(match.group("which").lower().split())
    what = match.group("what").lower()
    if whose == "my":
        role = "user"
    elif whose == "your" or what in ("reply", "response", "answer"):
        role = "assistant"
    else:
        role = ""
    indexes = [index for index in range(going - 1, -1, -1)
               if thread.role(index) in ("user", "assistant")
               and (not role or thread.role(index) == role)]
    if not indexes:
        return None
    return indexes[-1] if which == "first" else indexes[0]


def _pick(items: list, positions: list) -> list:
    """The items each position names, in the order said, each once."""
    picked = []
    for how, n in positions:
        if how == "set":
            chosen = list(items)
        elif how == "last":
            chosen = [items[-n]] if 0 < n <= len(items) else []
        elif how == "first":
            chosen = [items[n - 1]] if 0 < n <= len(items) else []
        elif how == "last_n":
            chosen = items[-n:] if n > 0 else []
        else:
            chosen = items[:n] if n > 0 else []
        picked.extend(item for item in chosen if item not in picked)
    return picked


def _once(words) -> list:
    """``words`` in order, each once at its newest place: a picture named again in a later
    message is not one more picture, and *the last* is the one most lately seen."""
    words = list(words)
    return [word for index, word in enumerate(words) if word not in words[index + 1:]]


def _matching(words: list, kind: str) -> list:
    return [word for word, found in words if kind == MEDIA or found == kind]


def _resolve(thread: _Thread, going: int, positions: list, kind: str, owner: str,
             plural: bool, scope) -> list:
    """The words a phrase names before ``going``: inside message ``scope`` when one is
    named; else *last* through the conversation in order, and *first*, an ordinal or a
    plural with no number inside the newest message that has such media."""
    if scope is not None:
        if owner and thread.owner(scope) != owner:
            return []
        items = _matching(thread.words(scope), kind)
        return _pick(items, positions or [("set", 0)])
    indexes = [index for index in range(going) if not owner or thread.owner(index) == owner]
    if plural and all(how in ("last", "first") and n == 1 for how, n in positions):
        positions = [("set", 0)]
    if all(how in ("last", "last_n") for how, _ in positions):
        items = _once(word for index in indexes for word in _matching(thread.words(index), kind))
        return _pick(items, positions)
    newest = next((index for index in reversed(indexes)
                   if _matching(thread.words(index), kind)), None)
    if newest is None:
        return []
    newest_items = _matching(thread.words(newest), kind)
    every = _once(word for index in indexes for word in _matching(thread.words(index), kind))
    picked = []
    for how, n in positions:
        # *last* through the conversation; every other inside the newest message.
        pool = every if how in ("last", "last_n") else newest_items
        picked.extend(word for word in _pick(pool, [(how, n)]) if word not in picked)
    return picked


SCOPE_GAP = 40
"""How far a message's words may be from a phrase, in characters, to be its message:
*my last image from 2 messages ago*, not a phrase at the other end of a long sentence."""


def _phrases(thread: _Thread, going: int, text: str) -> list:
    """``[{said, words}]`` for each phrase of ``text`` that names media, in order."""
    found = []
    text = str(text or "").replace("\u2019", "'").replace("\u2018", "'")
    for sentence in SENTENCE.split(text):
        if not sentence.strip():
            continue
        scopes = [(match.start(), match.end(), _scope_index(thread, going, match))
                  for match in SCOPE.finditer(sentence)]

        def scope_near(start: int, end: int):
            """``(index, start, end, scoped)``: the message named nearest the phrase,
            within :data:`SCOPE_GAP`."""
            near = [(max(scope[0] - end, start - scope[1], 0), scope) for scope in scopes]
            near = [(gap, scope) for gap, scope in near if gap <= SCOPE_GAP]
            if not near:
                return None, start, end, False
            _, scope = min(near, key=lambda pair: pair[0])
            return scope[2], min(start, scope[0]), max(end, scope[1]), True

        taken = []
        for match in PHRASE.finditer(sentence):
            if any(start <= match.start() < end for start, end, _ in scopes):
                continue
            kind, kind_owner, plural = _kind_of(match.group("kind"))
            doer = (match.group("doer") or {"mine": "i", "yours": "you"}.get(
                (match.group("of") or "").lower(), "")).lower()
            owner = _owner_of(match.group("owner") or "", kind_owner, doer)
            scope, first, last, scoped = scope_near(match.start(), match.end())
            said = _said(sentence[first:last])
            if scoped and scope is None:
                found.append({"said": said, "words": []})
            else:
                found.append({"said": said,
                              "words": _resolve(thread, going, _positions(match.group("positions")),
                                                kind, owner, plural, scope)})
            taken.append((match.start(), match.end()))
        for match in BARE.finditer(sentence) if scopes else ():
            if any(start <= match.start() < end for start, end in taken):
                continue
            if any(start <= match.start() < end for start, end, _ in scopes):
                continue
            scope, first, last, scoped = scope_near(match.start(), match.end())
            if not scoped:
                continue
            kind, kind_owner, _ = _kind_of(match.group("kind"))
            head = match.group(0).strip().split()[0].lower()
            owner = _owner_of(head, kind_owner, "")
            found.append({"said": _said(sentence[first:last]),
                          "words": [] if scope is None else
                          _resolve(thread, going, [("set", 0)], kind, owner, True, scope)})
        if len(found) >= MAX_PHRASES:
            break
    return found[:MAX_PHRASES]


def _said(words: str) -> str:
    return " ".join(str(words or "").split())[:80]


def _forced(thread: _Thread, index: int, cache: dict) -> list:
    """The pictures message ``index`` of yours carried or named in words, first to last:
    what every edit its reply made was handed."""
    if index in cache:
        return cache[index]
    own = [word for word, kind in thread.words(index) if kind == IMAGE]
    named = []
    text = str(getattr(thread.history[index], "text", "") or "")
    if _might_name(text):
        for phrase in _phrases(thread, index, text):
            named.extend(word for word in phrase["words"]
                         if word.startswith("@image.") and word not in named)
    cache[index] = own + [word for word in named if word not in own]
    return cache[index]


def _worked_from(text: str) -> tuple:
    """What a reply's calls named to work from: ``("named", [@image.N])``; ``("none",
    [])`` when it called only macros that take no picture; ``("talk", [])`` when it called
    none; ``("unknown", [])`` when it called pictures' macros naming none, which were given
    what the request before it worked from."""
    import mc_plus
    import mc_plus_macros

    found = mc_plus.calls(text)
    if not found:
        return "talk", []
    takes = False
    named = []
    for call in found:
        record = mc_plus_macros.get(call["name"]) or mc_plus.resolve(call["name"])
        if record is None:
            # A macro since deleted, or a thread's macro of an object: it may have.
            takes = True
            continue
        if not (mc_plus_macros.takes_pictures(record) or mc_plus_macros.needs_picture(record)):
            continue
        given = call.get("inputs") or {}
        if given.get("picture") == mc_plus.NO_PICTURE and not (given.get("first") or given.get("last")):
            continue
        takes = True
        for slot in ("picture", "first", "last"):
            for ref in mc_plus.picture_refs((call.get("inputs") or {}).get(slot) or ""):
                if ref.lower().startswith("@image.") and ref.lower() not in [w.lower() for w in named]:
                    named.append("@image." + ref.split(".", 1)[1])
    if named:
        return "named", named
    return ("unknown", []) if takes else ("none", [])


def _base(thread: _Thread, going: int, cache: dict) -> list:
    """The pictures the last request worked from: going back, the first message of yours
    that carried or named pictures -- or, for a reply to one that did neither, the
    pictures its calls named. A reply that called only macros that take no picture ends
    the walk: it worked from none; and so does the :data:`MAX_TALK`-th reply that called
    nothing."""
    index = going - 1
    walked = 0
    talk = 0
    while index >= 0 and walked < MAX_WALK:
        walked += 1
        role = thread.role(index)
        if role == "user":
            forced = _forced(thread, index, cache)
            if forced:
                return forced
        elif role == "assistant":
            asked = next((at for at in range(index - 1, -1, -1) if thread.role(at) == "user"), None)
            if asked is not None:
                forced = _forced(thread, asked, cache)
                if forced:
                    return forced
            how, named = _worked_from(str(getattr(thread.history[index], "text", "") or ""))
            if how == "named":
                return named
            if how == "none":
                return []
            if how == "talk":
                talk += 1
                if talk >= MAX_TALK:
                    return []
        index -= 1
    return []


def _might_name(text: str) -> bool:
    """Whether ``text`` may hold a phrase (cheap)."""
    return bool(re.search(r"\b(?:last|latest|newest|recent|previous|first|earliest|oldest|"
                          r"second|third|penultimate|ago|\d(?:st|nd|rd|th))\b", text, re.IGNORECASE))


def read(key, history, going=None, default: bool = True) -> dict:
    """What the message at ``going`` (the last of yours, unless given) names in words:

    ``named``: ``[{said, words}]`` a phrase each, in order; ``pictures``: the pictures they
    name, in order, each once; ``media``: every picture and video they name; ``own``: the
    pictures the message carries; ``each``: it asks for one call a picture; ``default``:
    when it carries and names nothing, ``{results, base}`` -- what the last reply made, and
    what the last request worked from (:func:`_base`) -- or None. Never raises."""
    found = {"named": [], "pictures": [], "media": [], "own": [], "each": False, "default": None}
    try:
        history = list(history or ())
        if going is None:
            going = next((index for index in range(len(history) - 1, -1, -1)
                          if getattr(history[index], "role", "") == "user"), None)
        if going is None or not 0 <= going < len(history):
            return found
        thread = _Thread(key, history)
        text = str(getattr(history[going], "text", "") or "")
        found["own"] = [word for word, kind in thread.words(going) if kind == IMAGE]
        if _might_name(text):
            found["named"] = _phrases(thread, going, text)
        media = []
        for phrase in found["named"]:
            media.extend(word for word in phrase["words"] if word not in media)
        found["media"] = media[:MAX_NAMED]
        found["pictures"] = [word for word in found["media"] if word.startswith("@image.")]
        found["each"] = bool(EACH.search(text))
        if (default and not found["named"] and not thread.words(going)
                and not _names_media(text)):
            results = []
            if going >= 1 and thread.role(going - 1) == "assistant":
                results = [word for word, kind in thread.words(going - 1) if kind == IMAGE]
            base = _base(thread, going, {})
            if results or base:
                # What the last request worked from were results of an earlier one, taken
                # further: alternatives still, each its own call.
                made = {word for index in range(going) if thread.role(index) == "assistant"
                        for word, _ in thread.words(index)}
                apart = len(base) >= 2 and all(word in made for word in base)
                found["default"] = {"results": results, "base": base, "apart": apart}
    except Exception:
        logger.warning("Model Chain: Conversation+ could not read which pictures a message's "
                       "words name", exc_info=True)
    return found


def _names_media(text: str) -> bool:
    """Whether ``text`` names a picture or video by its number (``@image.N``)."""
    import mc_llm_media

    return bool(mc_llm_media.references(text))


def forced(found: dict) -> list:
    """The pictures every edit of the reply is handed (``mc_plus_jobs._only_your_pictures``):
    the message's own, then those its words name."""
    own = list(found.get("own") or ())
    return own + [word for word in found.get("pictures") or () if word not in own]


def each_of(found: dict) -> tuple:
    """``(pictures, unnamed)``: the pictures a call naming several of is written as one
    call each (:func:`mc_plus.settle`), and those a call naming none is -- your *each*
    (the pictures every edit is handed); else, when nothing is named, the last reply's
    results, which are alternatives, and what the last request worked from when that was
    results too."""
    if found.get("each"):
        pictures = forced(found)
        if len(pictures) >= 2:
            return pictures, pictures
    default = found.get("default") or {}
    results = list(default.get("results") or ())
    base = list(default.get("base") or ()) if default.get("apart") else []
    pictures = (results if len(results) >= 2 else []) + [word for word in base if word not in results]
    return pictures, base


# ------------------------------------------------------------------- the lines --


def _listed(words: list) -> str:
    words = list(words)
    if len(words) <= 2:
        return " and ".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def lines(found: dict) -> list:
    """What the model reads of ``found`` (:func:`read`) on the message being answered,
    before the notes: what each phrase names, one call each, or the two sets a message that
    names nothing is offered."""
    said = []
    named = found.get("named") or []
    if named:
        parts = []
        for phrase in named:
            words = phrase.get("words") or []
            quoted = f"“{phrase.get('said')}”"
            if not words:
                parts.append(f"{quoted} names nothing in this conversation")
            elif len(words) == 1:
                parts.append(f"{quoted} is {words[0]}")
            else:
                parts.append(f"{quoted} are {_listed(words)}")
        said.append("[In this message " + "; ".join(parts) + ".]")
    pictures, unnamed = each_of(found)
    if found.get("each") and unnamed and not found.get("default"):
        said.append(f"[One call for each of {_listed(pictures)}, each naming its picture.]")
    default = found.get("default")
    if default:
        results = list(default.get("results") or ())
        base = list(default.get("base") or ())
        one_each = "one call for each, naming it" if len(results) > 1 else "naming it in your call"
        if default.get("apart"):
            again = "one call for each, as the last request did"
            given = f"made one call for each of {_listed(base)}"
        else:
            again = "together, as the last request did" if len(base) > 1 else "as the last request did"
            given = f"given {_listed(base)}"
        if results and base:
            said.append(
                "[No picture is named. If the user is pleased with your last result, work "
                f"from what it made: {_listed(results)}, {one_each}. If not, work again "
                f"from {_listed(base)}, {again}. A call that names no picture is "
                f"{given}.]")
        elif base:
            how = ("one call for each" if default.get("apart")
                   else "together" if len(base) > 1 else "")
            said.append(
                "[No picture is named. To change or make again what was asked before, "
                f"work from {_listed(base)}{', ' + how if how else ''}. "
                f"A call that names no picture is {given}.]")
        elif results:
            said.append(
                "[No picture is named. If the user is pleased with your last result, work "
                f"from what it made: {_listed(results)}, {one_each}. A call that names no "
                "picture is given none.]")
    return said


def in_play(found: dict) -> list:
    """The pictures whose notes go with the message for ``found`` (:func:`read`): those its
    words name, then the two sets offered when it names none, each once."""
    words = list(found.get("pictures") or ())
    default = found.get("default") or {}
    for word in list(default.get("base") or ()) + list(default.get("results") or ()):
        if word not in words:
            words.append(word)
    return words


def counts(found: dict) -> str:
    """``found`` for a log line: counts alone, never a word of the message."""
    named = found.get("named") or []
    default = found.get("default") or {}
    return (f"{len(named)} phrase(s) naming {len(found.get('media') or [])} picture(s) or "
            f"video(s), each {'on' if found.get('each') else 'off'}, "
            f"{len(default.get('results') or [])} result(s) and "
            f"{len(default.get('base') or [])} picture(s) to make again offered")


__all__ = ["read", "lines", "in_play", "forced", "each_of", "made_media", "counts"]
