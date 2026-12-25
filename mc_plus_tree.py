"""Conversation+'s threads as one conversation with branches (docs/28 §116).

A thread of the room is a file of its own, and so is every branch of it: your message
edited, an earlier reply written again, a version gone on from. The user (2026-12-25), of
an edited message sent again: "I don't want the conversation that took place after to
disapear ... I should see that ability to switch between the different versions of the
message I sent, with the same control to switch between them that the replies have"; and:
"need a way to navigate all of these internal to thread branches ... a special tree /
branch layout I can trigger to see all the branches and I can tap at once each node to see
what message that branch spawned from".

So the threads of a family (:func:`mc_plus.family`) are read into one tree. A node is a
message as it stands after the messages before it: two threads that read the same share
its nodes, and part where their messages differ. A reply's versions nothing goes on from
are nodes too. From the tree come

* :func:`ways`: for the thread on screen, at each message that has more than one way to
  go, all of them in one order that is the same from every branch -- the ‹ n/m › beside a
  message; and
* :func:`tree`: the Branches view, a row a stretch of messages between one parting and the
  next.

Nothing is kept: both are read from the threads' files, each parsed again only once it has
changed. Nothing here raises to its caller, or puts a word of a conversation in the log.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from prompt_master.chat.history import FileMemo

logger = logging.getLogger("model_chain")

TEXT_MOST = 600
"""How much of a message a row of the Branches view shows when it is opened."""

LINE_MOST = 160
"""How much of the message a branch goes on from is said beside it."""

NOTHING_YET = "Nothing written here yet"


@dataclass
class Said:
    """One message of a thread, as the tree reads it: its versions, each ``(known, loose,
    text, job ids)`` -- ``known`` what makes two of them the same message, ``loose`` the
    same without the calls, for the part a branch copied."""

    role: str
    active: int
    versions: list


@dataclass
class Line:
    thread: str
    title: str
    created: float
    updated: float
    revision: object
    said: list
    at: int = -1
    """The last message it copied from the thread it was branched from; -1 for none."""


@dataclass
class Node:
    role: str = ""
    index: int = -1
    known: str = ""
    loose: str = ""
    text: str = ""
    jobs: list = field(default_factory=list)
    parent: "Node | None" = None
    children: list = field(default_factory=list)
    places: list = field(default_factory=list)
    """``(thread, version, whether that thread shows it)``."""
    ends: list = field(default_factory=list)
    """The threads whose last message this is."""

    def shown_in(self) -> list:
        return [thread for thread, _, active in self.places if active]


_lines = FileMemo()


def _hash(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(part) for part in parts).encode("utf-8")).hexdigest()[:20]


def _line(conversation, revision=None) -> Line:
    """``conversation`` as the tree reads it."""
    import mc_plus

    kept = mc_plus.kept_jobs(conversation)
    said = []
    for message in conversation.messages:
        pictures = [str(getattr(message, "image_path", "") or "")]
        pictures += [str(more.get("path") or "") for more in getattr(message, "more_images", None) or ()
                     if isinstance(more, dict)]
        versions = []
        for text in message.versions:
            # What its macros made is written into a reply later, in one thread and not in
            # its copies: never what tells two messages apart.
            words = " ".join(mc_plus.RESULT.sub("", str(text or "")).split())
            loose = " ".join(mc_plus.CALL.sub("", words).split())
            shown = loose or words
            versions.append((_hash(message.role, words, *pictures), _hash(message.role, loose, *pictures),
                             shown[:TEXT_MOST], list(kept.get(mc_plus.digest(text)) or ())))
        active = message.active if 0 <= message.active < len(versions) else 0
        said.append(Said(message.role, active, versions))
    return Line(thread=str(conversation.identifier), title=str(conversation.title or ""),
                created=float(conversation.created or 0.0), updated=float(conversation.updated or 0.0),
                revision=revision, said=said)


def _read(key) -> Line | None:
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module

    def read():
        conversation, raw = store_module.read(service.chats(), key)
        return None if conversation.damaged else _line(conversation, store_module.token_of(conversation, raw))

    try:
        return _lines.get(store_module.canonical(service.chats(), key), read)
    except Exception:
        return None


def _family(key, conversation=None) -> list:
    """The :class:`Line` of every thread of ``key``'s family that can be read, the oldest
    first; ``conversation`` stands for ``key``'s own, as the caller holds it."""
    import mc_llm_conversation_store as store_module
    import mc_plus

    came = mc_plus.copied_through(key.character)
    found = []
    for thread in mc_plus.family(key):
        if conversation is not None and thread == key.thread_id:
            line = _line(conversation)
        else:
            line = _read(store_module.Key(character=key.character, thread_id=thread))
        if line is None:
            continue
        line.at = came.get(thread, -1)
        found.append(line)
    # A thread's id begins with the second it was made in: what settles a tie.
    return sorted(found, key=lambda line: (line.created, line.thread))


def _grown(lines) -> Node:
    """``lines`` as one tree."""
    root = Node()
    for line in lines:
        at = root
        for index, said in enumerate(line.said):
            here = None
            for version, (known, loose, text, jobs) in enumerate(said.versions):
                node = next((child for child in at.children if child.known == known), None)
                if node is None and index <= line.at:
                    # A message it copied, whose call was written again since in one of them.
                    node = next((child for child in at.children if child.loose == loose), None)
                if node is None:
                    node = Node(role=said.role, index=index, known=known, loose=loose, text=text,
                                parent=at)
                    at.children.append(node)
                node.jobs = node.jobs or jobs
                active = version == said.active
                node.places.append((line.thread, version, active))
                if active:
                    here = node
            if here is None:
                break
            at = here
        at.ends.append(line.thread)
    return root


def _path(root: Node, thread: str) -> list:
    """The nodes ``thread`` shows, first to last."""
    found, at = [], root
    while True:
        at = next((child for child in at.children if thread in child.shown_in()), None)
        if at is None:
            return found
        found.append(at)


def _newest(threads, updated: dict) -> str:
    return max(threads, key=lambda thread: (updated.get(thread, 0.0), thread))


def ways(key, conversation) -> dict:
    """``{"at": {index: [way]}, "branches": n}`` for the thread on screen: each message of
    it that goes more than one way, and how many branches its family has. A way is
    ``{here}`` for the one on screen, and otherwise where to go for it: ``thread`` when
    another thread shows it, with ``version`` when that thread has it and shows another;
    ``own`` is its place among this message's own versions, when it is one of them. Never
    raises."""
    try:
        lines = _family(key, conversation)
        updated = {line.thread: line.updated for line in lines}
        root = _grown(lines)
        at = {}
        for node in _path(root, key.thread_id):
            if len(node.parent.children) < 2:
                continue
            at[str(node.index)] = [_way(other, node, key.thread_id, updated)
                                   for other in node.parent.children]
        return {"at": at, "branches": sum(1 for row in _rows(root) if not row["children"])}
    except Exception:
        logger.debug("Model Chain: a thread's branches could not be read", exc_info=True)
        return {"at": {}, "branches": 1}


def _way(node: Node, here: Node, thread: str, updated: dict) -> dict:
    own = next((version for name, version, _ in node.places if name == thread), None)
    found = {} if own is None else {"own": own}
    if node is here:
        return {**found, "here": True}
    shown = node.shown_in()
    if shown:
        return {**found, "thread": _newest(shown, updated)}
    if own is not None:
        return found
    name, version, _ = max(node.places, key=lambda place: (updated.get(place[0], 0.0), place[0]))
    return {"thread": name, "version": version}


def _rows(root: Node) -> list:
    """The tree as rows, each a stretch of messages with no parting in it, a parent before
    its children: ``{nodes, end, parent, depth, children}``. A thread that ends where others
    go on -- a branch nothing has been written in yet -- is a row of its own, with no
    messages and that thread as its ``end``."""
    rows = []

    def grow(node, parent, depth):
        nodes = [node] if node.parent is not None else []
        while not node.ends and len(node.children) == 1:
            node = node.children[0]
            nodes.append(node)
        alone = len(node.ends) == 1 and not node.children
        row = {"nodes": nodes, "end": node.ends[0] if alone else "", "parent": parent,
               "depth": depth, "children": 0}
        if nodes:
            rows.append(row)
        under = row if nodes else parent
        deeper = depth + 1 if nodes else depth
        if not alone:
            for thread in node.ends:
                rows.append({"nodes": [], "end": thread, "parent": under, "depth": deeper, "children": 0})
                if under is not None:
                    under["children"] += 1
        for child in node.children:
            if under is not None:
                under["children"] += 1
            grow(child, under, deeper)

    grow(root, None, 0)
    return rows


def tree(key) -> dict:
    """The Branches view of ``key``'s family: ``{rows, threads}``. ``rows``, in the order
    drawn, a parent before its children: ``{id, parent, depth, index, role, text, count,
    children, thread, here, now, pictures}`` -- the first message of a stretch, how many
    there are, and the thread that shows it (the one on screen where it does), with
    ``version`` where that thread shows another. ``from`` is the message it branches from,
    ``{role, text, index}``. ``only`` is the thread that alone shows it, when there are others: what
    Delete this branch deletes, going to ``instead``. ``threads``: each one's title, when it
    last changed and its revision."""
    import mc_plus_api

    lines = _family(key)
    updated = {line.thread: line.updated for line in lines}
    root = _grown(lines)
    rows = _rows(root)
    shown = []
    for number, row in enumerate(rows):
        row["id"] = f"n{number}"
        nodes = row["nodes"]
        parent = row["parent"]
        first = nodes[0] if nodes else None
        active = first.shown_in() if first else [row["end"]]
        version = None
        if key.thread_id in active:
            thread = key.thread_id
        elif active:
            thread = _newest(active, updated)
        else:
            thread, version, _ = first.places[0]
        before = parent["nodes"][-1] if parent and parent["nodes"] else None
        found = {"id": row["id"], "parent": parent["id"] if parent else "", "depth": row["depth"],
                 "index": first.index if first else (before.index if before else 0),
                 "role": first.role if first else "", "text": first.text if first else NOTHING_YET,
                 "count": len(nodes), "children": row["children"], "thread": thread,
                 "here": key.thread_id in active, "now": row["end"] == key.thread_id,
                 "updated": updated.get(thread, 0.0),
                 "pictures": mc_plus_api._samples([node.jobs for node in reversed(nodes) if node.jobs],
                                                  lambda: [])}
        if version is not None:
            found["version"] = version
        if before is not None:
            found["from"] = {"role": before.role, "text": before.text[:LINE_MOST], "index": before.index}
        if len(active) == 1 and len(lines) > 1:
            found["only"] = active[0]
            found["instead"] = _instead(first.parent if first else before, found["only"], updated)
        shown.append(found)
    return {"rows": shown,
            "threads": {line.thread: {"title": line.title, "updated": line.updated,
                                      "revision": line.revision} for line in lines}}


def _instead(node: Node | None, gone: str, updated: dict) -> str:
    """The thread to show once ``gone`` is deleted: the newest of those that read as it does
    furthest down, else the newest of the family."""
    while node is not None and node.parent is not None:
        others = [thread for thread in node.shown_in() if thread != gone]
        if others:
            return _newest(others, updated)
        node = node.parent
    others = [thread for thread in updated if thread != gone]
    return _newest(others, updated) if others else ""
