"""A thread's context window: which of its messages the model is sent.

llama-server keeps a conversation's prompt cached and reads only what is new --
as long as the prompt still begins the way the cached one did. Once a thread is
longer than the context has room for, its oldest messages have to go, and the
moment the first message sent changes, everything after the system prompt is
read again. From the user's logs (2026-11-09) that was 3,300 tokens at about
100 a second on the Intel Arc -- 33 seconds before the first word, on about
every second message of a long thread, because the old trimmer moved the front
a quarter of an estimated window at a time and that thread's replies run 2,000
characters. "i get a lot of delay still between reply ... why did it take so
long between my submitted message and time to first token?"

What changed, and where each part lives:

* **The window's start is kept** (:class:`Window`, ``window.json`` beside the
  threads, never in the conversation's own file, for the emotion's reason: a
  write there is a new revision). The builder no longer works the front out
  afresh for every request; it starts where the thread's window starts, and
  moves that start only when the window no longer fits (:func:`plan`). So a
  restart, a Regenerate or an edit near the end sends the window the cache
  holds.
* **It moves after a reply, not before your message.** When the next message
  would not fit, the start is moved as soon as the reply is saved
  (:func:`lookahead`) and the conversation is read again in the background
  (``mc_llm_conversation_ops``, the cache update), while the reply is being
  read aloud. A message of yours then reads only itself.
* **It is counted in the model's tokens** (:mod:`mc_llm_tokens`), not at 3.2
  characters a token, so the window holds what the context has room for.
* **The room kept for the reply follows the thread's replies**
  (:func:`reserve`): a little more than the longest of its last few, never more
  than its Reply tokens. Oobabooga keeps 512 by default and lets a reply run on
  into what is left; a thread whose replies are 500 tokens was keeping two or
  three thousand for one.
* **You can move it yourself**, between whole messages and never into the last
  exchange: keep the latest so many tokens (:func:`keep_latest`, *Trim*), or
  have the model summarize what goes into a hidden summary sent after the
  system prompt in its place (:mod:`mc_llm_compact`, *Compact*).

When the start does have to move by itself, it moves far enough that the window
is three quarters of the room (:data:`STEP`), so it does not move again for
several messages.

**Which pictures the model sees** is the thread's too (2026-12-06: "an option
that lets the model see all images in a thread, or just the last one ive
shared. By default, it should be just the last"): ``pictures`` is ``last`` -- the
newest picture in the window, with every message until a newer one -- or
``every`` one, and a thread that has not chosen follows Setup's *Show the model
every picture* (off: the last). And a picture can be put **out of view**
(``sight``): the pictures on messages before it are no longer shown to the
model, which the composer's chip does ("the next message has it already
attached, but its no visible in the UI ... so it does not get mistakenly
attached").
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "window.json"
"""Under the LLM data root, beside ``generation.json`` and ``emotions.json``."""

VERSION = 1

STEP = 0.25
"""When the window has to move by itself, it is cut to (1 - STEP) of the room,
so the next several messages fit without another move."""

RESERVE_FLOOR = 256
"""The least room kept for a reply, in tokens."""

RESERVE_NEW = 512
"""The room kept for a reply in a thread with no reply yet: Oobabooga's
default ``max_new_tokens``."""

RESERVE_MARGIN = 1.25
"""The room kept for a reply is this much more than the longest recent reply."""

RECENT_REPLIES = 5

ALLOWANCE_FLOOR = 192
"""Tokens kept free for your next message when deciding, after a reply, whether
the window has to move before it -- at least this, or twice the longest of
your last few messages."""

ONCE, LAST, EVERY = "message", "last", "every"
PICTURE_CHOICES = (ONCE, LAST, EVERY)
"""Which of a thread's pictures its requests carry: the pictures of the message being
answered alone, each other picture as its note (*Only with its message*, the default
since 2026-12-15, :mod:`mc_llm_picture_notes`); the newest; or every one."""

SUMMARY_HEAD = "[What happened earlier in this conversation]"
"""The line a compacted thread's summary is sent under, at the end of the system
prompt and before the thread's emotion."""

_lock = threading.Lock()


@dataclass
class Window:
    """One thread's window.

    ``front`` is the first message sent. ``summary`` stands in for the messages
    before ``upto``. ``ratio`` is the thread's own tokens a character, from the
    last exact count, for estimating while no server is running. ``pictures`` is
    the thread's choice of :data:`PICTURE_CHOICES`, ``""`` while it has not
    chosen; the pictures on messages before ``sight`` are out of view.
    """

    front: int = 0
    summary: str = ""
    upto: int = 0
    summary_tokens: int = 0
    ratio: float = 0.0
    pictures: str = ""
    sight: int = 0

    def to_dict(self) -> dict:
        found = {}
        if self.front:
            found["front"] = int(self.front)
        if self.summary:
            found.update(summary=self.summary, upto=int(self.upto),
                         summary_tokens=int(self.summary_tokens))
        if self.ratio:
            found["ratio"] = round(float(self.ratio), 5)
        if self.pictures in PICTURE_CHOICES:
            found["pictures"] = self.pictures
        if self.sight:
            found["sight"] = int(self.sight)
        return found

    @classmethod
    def from_dict(cls, data) -> "Window":
        if not isinstance(data, dict):
            return cls()

        def whole(name):
            value = data.get(name)
            return max(int(value), 0) if isinstance(value, (int, float)) \
                and not isinstance(value, bool) else 0

        summary = data.get("summary") if isinstance(data.get("summary"), str) else ""
        ratio = data.get("ratio")
        ratio = float(ratio) if isinstance(ratio, (int, float)) \
            and not isinstance(ratio, bool) and 0 < ratio < 4 else 0.0
        pictures = data.get("pictures")
        return cls(front=whole("front"), summary=summary.strip(),
                   upto=whole("upto") if summary.strip() else 0,
                   summary_tokens=whole("summary_tokens") if summary.strip() else 0,
                   ratio=ratio, pictures=pictures if pictures in PICTURE_CHOICES else "",
                   sight=whole("sight"))


# -- the file ---------------------------------------------------------------- #


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def _key(character, thread_id) -> str:
    return f"{str(character or '').strip()}/{str(thread_id or '').strip()}"


def _read() -> dict:
    where = path()
    if not where.is_file():
        return {}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: the threads' context windows could not be read; each "
                       "thread starts from its newest messages that fit until one is set "
                       "again")
        return {}
    threads = data.get("threads") if isinstance(data, dict) else None
    return dict(threads) if isinstance(threads, dict) else {}


def _write(threads: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"version": VERSION, "threads": threads})


def for_thread(character, thread_id) -> Window:
    """This thread's window; the default one for a thread that has none."""
    with _lock:
        return Window.from_dict(_read().get(_key(character, thread_id)))


def _update(character, thread_id, change) -> Window:
    """Read, change and write one thread's window under the lock. Never raises
    for a thread with no name; answers the window as kept."""
    if not str(character or "").strip() or not str(thread_id or "").strip():
        return Window()
    name = _key(character, thread_id)
    with _lock:
        threads = _read()
        window = Window.from_dict(threads.get(name))
        before = window.to_dict()
        change(window)
        after = window.to_dict()
        if after != before:
            if after:
                threads[name] = after
            else:
                threads.pop(name, None)
            _write(threads)
        return window


def set_front(character, thread_id, front: int) -> Window:
    """The thread's window starts at message ``front`` from now on."""
    def change(window):
        window.front = max(int(front), 0)

    return _update(character, thread_id, change)


def set_summary(character, thread_id, summary: str, upto: int, tokens: int) -> Window:
    """``summary`` stands in for the messages before ``upto``, and the window
    starts there."""
    def change(window):
        window.summary = str(summary or "").strip()
        window.upto = max(int(upto), 0) if window.summary else 0
        window.summary_tokens = max(int(tokens), 0) if window.summary else 0
        window.front = window.upto

    return _update(character, thread_id, change)


def clear(character, thread_id) -> Window:
    """No summary, and the window back to the newest messages that fit. The
    measured ratio is kept: it is about the thread's words, not its window; and
    so are the pictures it shows, which are the reader's choice."""
    def change(window):
        window.front, window.summary, window.upto, window.summary_tokens = 0, "", 0, 0

    return _update(character, thread_id, change)


def remember_ratio(character, thread_id, ratio: float) -> None:
    """Keep the thread's measured tokens a character, when it moved enough to
    matter. Never fails a caller."""
    try:
        if not ratio or ratio <= 0 or ratio >= 4:
            return
        current = for_thread(character, thread_id).ratio
        if current and abs(current - ratio) / current < 0.02:
            return

        def change(window):
            window.ratio = float(ratio)

        _update(character, thread_id, change)
    except Exception:
        logger.debug("Model Chain: could not keep a thread's measured token ratio",
                     exc_info=True)


def set_pictures(character, thread_id, choice: str) -> Window:
    """The thread's requests carry its newest picture (``last``) or every one."""
    if choice not in PICTURE_CHOICES:
        raise ValueError(f"pictures must be one of {', '.join(PICTURE_CHOICES)}")

    def change(window):
        window.pictures = choice

    return _update(character, thread_id, change)


def set_sight(character, thread_id, sight: int) -> Window:
    """The pictures on messages before ``sight`` are out of view from now on;
    ``0`` brings every picture back."""
    def change(window):
        window.sight = max(int(sight), 0)

    return _update(character, thread_id, change)


def sees_every(window: Window) -> bool:
    """Whether this thread's requests carry every picture in the window: its own
    choice, else Setup's *Show the model every picture*."""
    return mode(window) == EVERY


def mode(window: Window) -> str:
    """How this thread's requests carry pictures (:data:`PICTURE_CHOICES`): its own
    choice, else Setup's *Show the model every picture* -- on, every one; off, each
    only with its message (2026-12-15: "I like that third option you mention and i
    want it to be default")."""
    if window.pictures in PICTURE_CHOICES:
        return window.pictures
    return default_mode()


def default_mode() -> str:
    """A thread's way of showing pictures until it chooses one: Setup's *Show the model
    every picture* on, every one; off, each only with its message."""
    import mc_llm_vision

    return EVERY if mc_llm_vision.every_picture() else ONCE


def sees_once(window: Window) -> bool:
    """Whether a picture reaches only the reply to its message, its note after."""
    return mode(window) == ONCE


def carry(character, source_thread, made_thread, index) -> None:
    """Give a branch -- the source's messages through ``index`` -- what of the
    source's window still describes it. Never fails a caller."""
    try:
        source = for_thread(character, source_thread)
        if source == Window():
            return
        last = int(index) if isinstance(index, int) else -1
        # The thread's choice of pictures goes with it, and so does what was
        # out of view -- of the messages the branch has.
        made = Window(ratio=source.ratio, pictures=source.pictures,
                      sight=min(source.sight, max(last + 1, 0)))
        if source.summary and source.upto <= last + 1:
            made.summary, made.upto = source.summary, source.upto
            made.summary_tokens = source.summary_tokens
        if source.front <= last:
            made.front = max(source.front, made.upto)
        else:
            made.front = made.upto

        def change(window):
            window.front, window.summary = made.front, made.summary
            window.upto, window.summary_tokens = made.upto, made.summary_tokens
            window.ratio = made.ratio
            window.pictures, window.sight = made.pictures, made.sight

        _update(character, made_thread, change)
    except Exception:
        logger.debug("Model Chain: could not carry a thread's context window", exc_info=True)


def removed(character, thread_id, index: int, count: int, remaining: int) -> None:
    """Messages ``index`` to ``index + count`` were deleted, ``remaining`` are left.

    The window keeps pointing at the same messages. A summary that described
    messages deleted from the end -- Delete from here, into what it covers --
    describes a conversation that did not happen, and goes. Never fails a
    caller.
    """
    try:
        index, count = max(int(index), 0), max(int(count), 0)
        if not count:
            return

        def change(window):
            to_end = index + count >= remaining + count
            if window.summary and index < window.upto:
                if to_end:
                    window.front, window.summary, window.upto = 0, "", 0
                    window.summary_tokens = 0
                    return
                window.upto -= min(count, window.upto - index)
            if index < window.front:
                window.front -= min(count, window.front - index)
            if window.summary:
                window.front = max(window.front, window.upto)
            if index < window.sight:
                window.sight -= min(count, window.sight - index)

        _update(character, thread_id, change)
    except Exception:
        logger.debug("Model Chain: could not keep a thread's window after a delete",
                     exc_info=True)


def forget(character, thread_id) -> None:
    """Drop a deleted thread's window. Never fails a caller."""
    try:
        name = _key(character, thread_id)
        with _lock:
            threads = _read()
            if name in threads:
                del threads[name]
                _write(threads)
    except Exception:
        logger.debug("Model Chain: could not forget a deleted thread's window", exc_info=True)


# -- what is sent -------------------------------------------------------------- #


def summary_block(window: Window) -> str:
    """What the system prompt ends with for a compacted thread, or ``""``."""
    if not window.summary:
        return ""
    return f"{SUMMARY_HEAD}\n{window.summary}"


def floor(window: Window) -> int:
    """The first message that can be sent: the one after the summary, if any."""
    return window.upto if window.summary else 0


def last_kept(history) -> int:
    """The latest a window may start: your last message, so the last exchange is
    always sent whole. The last message for a thread with none of yours."""
    from prompt_master.chat.history import USER

    for index in range(len(history) - 1, -1, -1):
        if history[index].role == USER:
            return index
    return max(len(history) - 1, 0)


def start_of(window: Window, history) -> int:
    """Where this history's window starts, as kept, and kept within it."""
    if not history:
        return 0
    return min(max(window.front, floor(window)), last_kept(history))


def pictured(message) -> bool:
    """Whether a message has a picture: kept on disk, or inline in an old chat."""
    return bool(getattr(message, "image_path", "") or getattr(message, "image", ""))


def stills(history, every_picture: bool = False, sight: int = 0, carry: bool = True) -> set:
    """Which messages are sent with their picture: the newest picture, or every
    one (``prompt_master.chat.prompt.stills_carried``) -- of those in view, from
    ``sight`` on -- and the video your last message carries, if it does.

    A video is no part of *last picture or every picture* (2026-12-09: "Video
    takes up more space, I never want it to be apart of that list of everything
    or even last"): the model is shown one only with the message it goes with
    and that message's reply (:func:`mc_llm_media.carried`), and every other is
    sent as what the character wrote down about it (:func:`mc_llm_media.as_sent`).
    ``carry`` off leaves that video out too: what a *new* message of yours carries
    (:func:`in_view`), which is never a video of an earlier one.

    Asked of a message's picture whether it is on disk or inline. It asked of
    the inline copy alone, which a message whose picture is on disk never holds
    until its request is built, so a window counted every picture at nothing.
    """
    from prompt_master.chat.prompt import stills_carried

    import mc_llm_media

    sight = max(int(sight), 0)
    found = [index for index, message in enumerate(history)
             if index >= sight and pictured(message) and not mc_llm_media.is_video(message)]
    chosen = set(found[len(found) - stills_carried(len(found), every_picture):])
    going = mc_llm_media.carried(history) if carry else None
    if going is not None and going >= sight:
        chosen.add(going)
    return chosen


def in_view(history, window: Window, every_picture: bool | None = None) -> list:
    """The messages whose pictures the next request carries, oldest first: the
    stills in view that are in the window. Never a video: a new message of yours
    is sent with no earlier video (:mod:`mc_llm_media`)."""
    every = sees_every(window) if every_picture is None else bool(every_picture)
    first = start_of(window, history)
    return sorted(index for index in stills(history, every, window.sight, carry=False)
                  if index >= first)


def costs(history, counter, every_picture: bool = False, start: int = 0,
          sight: int = 0) -> list:
    """Every message's tokens, from ``start``; 0 before it, where nothing is sent.

    A video's picture carried as a video costs its clip (:mod:`mc_llm_video`),
    which is a still's price for every pair of its frames, and carried as its
    frames a still's price for each frame sent; how it goes is asked once, and
    only of a window carrying one.
    """
    import mc_llm_vision

    # A still at the detail Setup chooses (mc_llm_vision.still_tokens).
    still = mc_llm_vision.still_tokens()
    carried = stills(history, every_picture, sight)
    found = [0] * len(history)
    how = None
    for index in range(max(start, 0), len(history)):
        message = history[index]
        media = None
        if index in carried:
            media, how = _video_cost(message, how)
            # A message of several pictures goes with every one: a still's price each.
            if media is None and len(_more_of(message)):
                media = still * (1 + len(_more_of(message)))
            elif media is None:
                media = still
        if media is None:
            found[index] = counter.message(message.text, still=False)
        else:
            found[index] = counter.message(message.text, still=True, media=media)
    return found


def _more_of(message) -> list:
    """A message's second and later pictures (``Message.more_images``)."""
    more = getattr(message, "more_images", None)
    return more if isinstance(more, list) else []


def _video_cost(message, how):
    """A carried message's video's tokens, or ``None`` for a picture; and how a
    clip goes to the model running (:func:`mc_llm_video.way`), once asked."""
    try:
        import mc_llm_video

        if not mc_llm_video.is_video(message):
            return None, how
        if how is None:
            how = mc_llm_video.way()
        return mc_llm_video.message_tokens(message, how), how
    except Exception:
        logger.debug("Model Chain: could not price a video in the window", exc_info=True)
        return None, how


def reserve(history, reply_limit: int, counter) -> int:
    """The room kept for the reply: a little more than the longest of the
    thread's last few replies, never more than ``reply_limit``."""
    from prompt_master.chat.history import ASSISTANT

    limit = max(int(reply_limit or 0), 1)
    replies = [message for message in history if message.role == ASSISTANT]
    replies = replies[-RECENT_REPLIES:]
    if not replies:
        return min(limit, RESERVE_NEW)
    longest = max(counter.text(message.text) for message in replies)
    return min(limit, max(RESERVE_FLOOR, int(math.ceil(longest * RESERVE_MARGIN))))


def allowance(history, counter) -> int:
    """Tokens kept free for the next message of yours."""
    from prompt_master.chat.history import USER

    yours = [message for message in history if message.role == USER][-3:]
    longest = max((counter.text(message.text) for message in yours), default=0)
    return max(ALLOWANCE_FLOOR, 2 * longest)


@dataclass
class Plan:
    """What one request sends: the window's start, and what it costs."""

    front: int
    total: int
    room: int
    reserve: int
    context: int
    moved: bool = False
    exact: bool = False
    costs: list = field(default_factory=list)
    sight: int = 0


def _cut(spent: list, front: int, fixed: int, target: float, last: int) -> tuple[int, int]:
    total = fixed + sum(spent[front:])
    while front < last and total > target:
        total -= spent[front]
        front += 1
    return front, total


def plan(history, window: Window, counter, fixed: int, context_size: int,
         reply_limit: int, every_picture: bool = False, ahead: int = 0,
         carried: int = 0) -> Plan:
    """Where this request's window starts, and what it costs.

    ``fixed`` is what every request in the thread sends besides its messages:
    the system prompt with the summary and the emotion, and an instruction.
    ``ahead`` is room kept for a message that is not in ``history`` yet
    (:func:`lookahead`). ``carried`` is what goes with your message for this
    request alone, besides its words: in a Conversation+ thread the macros'
    how-to-prompt guides and BBox's rules (2026-12-24: 3,100 tokens of them went
    uncounted, and a 16,384-token context left a reply 75). It counts, and the
    step is taken from what is left beside it, or a small context would drop the
    whole conversation to make a quarter free. The window starts where it is kept; only when it no
    longer fits does it move -- far enough that it fills ``1 - STEP`` of the
    room -- and never past your last message.
    """
    context = max(int(context_size or 0), 1)
    kept = reserve(history, reply_limit, counter)
    room = max(context - kept, 1)
    front = start_of(window, history)
    spent = costs(history, counter, every_picture, start=front, sight=window.sight)
    carried = max(int(carried or 0), 0)
    total = fixed + carried + sum(spent[front:])
    moved = False
    if total + ahead > room:
        front, total = _cut(spent, front, fixed + carried + ahead,
                            carried + (room - carried) * (1 - STEP),
                            last_kept(history))
        total -= ahead
        moved = front != start_of(window, history)
    return Plan(front=front, total=total, room=room, reserve=kept, context=context,
                moved=moved, exact=counter.exact, costs=spent, sight=window.sight)


def lookahead(history, window: Window, counter, fixed: int, context_size: int,
              reply_limit: int, every_picture: bool = False, carried: int = 0) -> Plan:
    """:func:`plan` after a reply: would your next message still fit? If not, the
    window moves now -- before you have written it. ``carried``: what the next
    message is expected to bring with it, which the plan's total leaves out."""
    found = plan(history, window, counter, fixed, context_size, reply_limit, every_picture,
                 ahead=allowance(history, counter), carried=carried)
    found.total -= max(int(carried or 0), 0)
    return found


def keep_latest(history, window: Window, counter, keep_tokens: int,
                every_picture: bool = False) -> tuple[int, int]:
    """Where a window keeping the latest ``keep_tokens`` of messages starts, and
    what they cost: between whole messages, after any summary, and never into
    the last exchange. Further back than the window starts now, when asked."""
    if not history:
        return 0, 0
    first = floor(window)
    spent = costs(history, counter, every_picture, start=first, sight=window.sight)
    last = last_kept(history)
    front = len(history)
    kept = 0
    while front > first and kept + spent[front - 1] <= max(int(keep_tokens), 0):
        kept += spent[front - 1]
        front -= 1
    # And the last exchange whatever it costs.
    front = min(max(front, first), last)
    return front, sum(spent[front:])


__all__ = ["ALLOWANCE_FLOOR", "EVERY", "LAST", "ONCE", "PICTURE_CHOICES", "Plan", "RESERVE_FLOOR",
           "RESERVE_NEW", "STEP", "SUMMARY_HEAD", "Window", "allowance", "carry", "clear",
           "costs", "floor", "for_thread", "forget", "in_view", "keep_latest", "last_kept",
           "lookahead", "pictured", "plan", "remember_ratio", "removed", "reserve",
           "default_mode", "mode", "sees_every", "sees_once", "set_front", "set_pictures", "set_sight", "set_summary", "start_of",
           "stills", "summary_block"]
