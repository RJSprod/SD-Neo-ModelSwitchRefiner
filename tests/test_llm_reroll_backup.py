"""A re-roll's backup: the conversation's cache kept on the RAM disk through a re-roll
and given back after it (mc_llm_reroll_backup).

2026-12-17: "I'm starting to think that reroll takes too long. especially when I have
image data in the cache that's being re-rolled ... like a backup cache, such that
whenever there is a re-roll, that it can return back to the original cache really
quickly without having to rebuild it"; and "I'm okay with reroll pushing a save of the
cache to my system RAM, and it should not compete with any other of my cached LLM RAM.
It's a whole new container per se." Then, the same day: "I don't want this to touch
my SSD" -- so the backup is a file on the RAM disk the conversation caches are kept
on, and nothing at all without one.

A stand-in llama-server keeps what each slot holds -- the prompt last read into it --
and writes and reads a slot as a file, as llama-server's slot save and restore do, so a
test can ask what the conversation's slot holds after a re-roll.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import pytest

import mc_llm_cache_update as cache_update
import mc_llm_paths
import mc_llm_reroll_backup as backup
import mc_llm_sessions as sessions
import mc_llm_slot_cache as cache
from test_character_emotion import Client, Warm, real_update, request_for  # noqa: F401
from conftest import keep_caches_on_ram_disk
from test_llm_slot_cache import FakeLlamaServer, FakeResponse, a_server, rendered, wait_for

GB = 1024 ** 3
MB = 1024 ** 2
ADA = "Ada/thread-1"
BO = "Bo/thread-2"


class Holding(FakeLlamaServer):
    """llama-server, keeping what each slot holds and handing a slot over as a file."""

    def __init__(self, folder: Path):
        super().__init__()
        self.folder = Path(folder)
        self.state: dict[int, str] = {}
        self.pad = 0
        self.files_while_saving: list[bool] = []
        self.partial = False
        """Leave part of a file behind when a save is refused, as a write cut short does."""

    def chat(self, body):
        slot = body.get("id_slot", -1)
        slot = self.answering if slot == -1 else slot
        self.state[slot] = rendered(body["messages"])
        return super().chat(body)

    def handle(self, method, url, body, headers):
        path = url[url.index("/", len("http://")):]
        if method == "POST" and path.startswith("/slots/"):
            slot = int(path[len("/slots/"):].split("?")[0])
            target = self.folder / body["filename"]
            if path.endswith("action=save") and (self.save_status == 200 or self.partial):
                target.write_bytes(self.state.get(slot, "").encode() + b"\0" * self.pad)
            if path.endswith("action=restore") and self.restore_status == 200:
                if not target.is_file():
                    self.requests.append((method, url, body, dict(headers or {})))
                    return FakeResponse(400, {"error": {"message": "no file"}})
                self.state[slot] = target.read_bytes().rstrip(b"\0").decode()
        return super().handle(method, url, body, headers)


@pytest.fixture
def folder(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(cache, "free_bytes", lambda where: 1024 * GB)
    return keep_caches_on_ram_disk(host, monkeypatch, tmp_path / "ram-disk")


@pytest.fixture
def llama(folder, monkeypatch):
    fake = Holding(folder)

    class FakeHttp:
        def __init__(self, *args, headers=None, timeout=None, **kwargs):
            self.headers = dict(headers or {})

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, **kwargs):
            return fake.handle("GET", url, None, self.headers)

        def post(self, url, json=None, **kwargs):
            return fake.handle("POST", url, json, self.headers)

        def stream(self, method, url, json=None, **kwargs):
            return fake.handle(method, url, json, self.headers)

    monkeypatch.setattr(httpx, "Client", FakeHttp)
    return fake


@pytest.fixture(autouse=True)
def fresh():
    """No backup left from another test."""
    backup.reset()
    yield
    backup.reset()


def talk(client, conversation, text, cache_kind=None, cancel=None, saved=False):
    """One request of ``conversation``'s, as the session sends it.

    ``saved``: a reply that saves its slot, as a reply does with conversation caches
    on. Off unless asked, so a re-roll's backup is a file of its own: a saved cache
    of the same turn is the backup (2026-12-18), which :class:`TestTheSavedCacheIsTheBackup`
    holds."""
    # A request beside the conversation keeps no file of its slot, as the session asks.
    extra = {"cache": cache_kind, "save": False} if cache_kind else {}
    if not cache_kind and not saved:
        extra["save"] = False
    return client.stream_conversation(conversation, [{"role": "user", "content": text}], 64, 7,
                                      lambda _text: None, cancel, **extra)


@pytest.fixture
def client(folder, llama):
    return cache.client("http://127.0.0.1:58915", "k", None, a_server(folder))


def saves(llama):
    """The slots handed over for a re-roll, not the saved prompt caches."""
    return [url for url, body in llama.posted("save") if body["filename"].endswith(backup.SUFFIX)]


def reroll_files(folder):
    return sorted(path.name for path in folder.glob(f"*{backup.SUFFIX}"))


# --------------------------------------------------------------------------- #
# Holding the conversation's slot through a re-roll
# --------------------------------------------------------------------------- #


class TestHeldThroughAReroll:
    def test_a_reroll_is_sent_to_the_conversations_slot_once_its_state_is_held(
            self, client, llama, folder):
        talk(client, ADA, "the conversation")
        held = llama.state[3]

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == ["http://127.0.0.1:58915/slots/3?action=save"]
        assert llama.chats()[-1]["id_slot"] == 3
        assert backup.held()["conversations"] == 1
        assert backup.held_bytes() == len(held.encode())
        # The backup is a file on the RAM disk, and only there.
        assert len(reroll_files(folder)) == 1
        assert list(folder.parent.parent.glob(f"*{backup.SUFFIX}")) == []

    def test_given_back_the_slot_holds_the_conversation_again(self, client, llama, folder):
        talk(client, ADA, "the conversation")
        held = llama.state[3]
        talk(client, ADA, "the re-roll", cache.ASIDE)
        assert llama.state[3] != held

        assert backup.put_back(client.saved_caches, ADA) is True

        assert llama.state[3] == held
        assert llama.posted("restore")[-1][0] == "http://127.0.0.1:58915/slots/3?action=restore"
        assert len(reroll_files(folder)) == 1, "kept for the next re-roll of the count"
        assert client.saved_caches.clean_slot(ADA)[0] == 3

    def test_a_second_reroll_saves_nothing_more(self, client, llama):
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)
        backup.put_back(client.saved_caches, ADA)

        talk(client, ADA, "the re-roll again", cache.ASIDE)

        assert len(saves(llama)) == 1
        assert llama.chats()[-1]["id_slot"] == 3

    def test_a_count_of_rerolls_in_a_row_is_given_back_once_after_them(self, client, llama):
        talk(client, ADA, "the conversation")
        held = llama.state[3]
        talk(client, ADA, "re-roll one", cache.ASIDE)
        talk(client, ADA, "re-roll two", cache.ASIDE)

        assert backup.put_back(client.saved_caches, ADA) is True
        assert llama.state[3] == held
        assert len(saves(llama)) == 1

    def test_a_reply_in_between_makes_it_stale_and_the_next_reroll_saves_afresh(
            self, client, llama):
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)
        backup.put_back(client.saved_caches, ADA)
        talk(client, ADA, "the conversation, a message further")
        newer = llama.state[3]

        assert backup.put_back(client.saved_caches, ADA) is False
        talk(client, ADA, "the re-roll", cache.ASIDE)
        backup.put_back(client.saved_caches, ADA)

        assert len(saves(llama)) == 2
        assert llama.state[3] == newer

    def test_a_reply_in_between_is_never_overwritten_by_an_older_backup(self, client, llama):
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)
        talk(client, ADA, "your next message")
        newer = llama.state[3]

        assert backup.put_back(client.saved_caches, ADA) is False
        assert llama.state[3] == newer
        assert [body for _, body in llama.posted("restore")
                if body["filename"].endswith(backup.SUFFIX)] == []


class TestNothingHeldThatIsNotTheConversation:
    def test_another_conversation_in_that_slot_since(self, client, llama):
        talk(client, ADA, "the conversation")
        talk(client, BO, "another conversation")

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []
        assert "id_slot" not in llama.chats()[-1]
        assert backup.put_back(client.saved_caches, ADA) is False

    def test_a_question_beside_it_in_that_slot_since(self, client, llama):
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the refine pass", cache.STIRRED)

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []

    def test_a_question_beside_it_in_another_slot_leaves_it_whole(self, client, llama):
        talk(client, ADA, "the conversation")
        llama.answering = 4
        talk(client, ADA, "the refine pass", cache.STIRRED)

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == ["http://127.0.0.1:58915/slots/3?action=save"]

    def test_a_reply_cut_short(self, client, llama):
        talk(client, ADA, "the conversation")
        stop = sessions.Cancellation()
        stop.cancel()
        talk(client, ADA, "a reply stopped", cancel=stop.event)

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []

    def test_a_conversation_this_process_has_not_answered(self, client, llama):
        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []
        assert "id_slot" not in llama.chats()[-1]

    def test_one_read_back_from_disk_after_a_restart_is_held(self, client, llama, folder):
        """A conversation's saved prompt cache read back is the conversation as it
        stands, in the slot it was read into."""
        (folder / client.saved_caches.file_name(ADA)).write_bytes(b"the conversation")

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == ["http://127.0.0.1:58915/slots/0?action=save"]
        assert llama.chats()[-1]["id_slot"] == 0


class TestItsRoomOnTheRamDisk:
    def test_a_cache_larger_than_the_space_given_is_not_kept(self, client, llama, host,
                                                            monkeypatch):
        talk(client, ADA, "the conversation")
        monkeypatch.setattr(cache.Server, "_expected", lambda self, slot: 2 * GB)
        host.shared.opts.set(cache.OPT_BUDGET_GB, 1)

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []

    def test_the_saved_caches_make_room_for_the_backups(self, folder):
        """One space for both: what the backups take is taken off the saved caches'
        budget, so the RAM disk holds no more than the user gave them."""
        for name, age in (("a", 2), ("b", 1)):
            path = folder / f"{name}-abc{cache.SUFFIX}"
            path.write_bytes(b"\0" * MB)
            stamp = time.time() - age
            import os
            os.utime(path, (stamp, stamp))

        assert cache.beyond_budget(folder, budget=2 * MB) == []
        doomed = cache.beyond_budget(folder, budget=2 * MB, reserved=MB)
        assert [path.name for path, _size in doomed] == [f"a-abc{cache.SUFFIX}"]

    def test_a_drive_too_full_to_hand_it_over(self, client, llama, monkeypatch):
        talk(client, ADA, "the conversation")
        monkeypatch.setattr(cache, "free_bytes", lambda where: cache.FREE_LEFT_BYTES)

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []

    def test_the_conversation_used_least_recently_goes_first(self, client, llama, host,
                                                            monkeypatch, folder):
        monkeypatch.setattr(cache.Server, "_expected", lambda self, slot: 0)
        host.shared.opts.set(cache.OPT_BUDGET_GB, 30 * MB / GB)
        llama.pad = 20 * MB
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)
        backup.put_back(client.saved_caches, ADA)
        llama.answering = 4
        talk(client, BO, "another conversation")
        monkeypatch.setattr(cache.Server, "_expected", lambda self, slot: 20 * MB)

        talk(client, BO, "its re-roll", cache.ASIDE)

        assert backup.held()["conversations"] == 1
        assert len(reroll_files(folder)) == 1, "the first one's file went with it"
        assert backup.put_back(client.saved_caches, BO) is True
        assert backup.put_back(client.saved_caches, ADA) is False

    def test_it_is_not_counted_as_a_saved_prompt_cache(self, folder):
        """The saved caches' budget, prune and sweep count ``.slot`` files only."""
        left = folder / f"Ada-thread-1-abc{backup.SUFFIX}"
        left.write_bytes(b"\0" * 1024)

        assert cache.beyond_budget(folder, budget=0) == []

    def test_a_file_a_stopped_process_left_is_swept_at_the_next_start(self, folder):
        left = folder / f"Ada-thread-1-abc{backup.SUFFIX}"
        left.write_bytes(b"\0" * 16)
        process = type("P", (), {"port": 58915, "api_key": "k"})()

        cache.started(process, [cache.SLOT_SAVE_FLAG, str(folder)], "abc")

        assert not left.exists()


class TestWhenItCannotBeDone:
    def test_a_save_refused_sends_the_reroll_where_llama_server_sends_it(self, client, llama):
        talk(client, ADA, "the conversation")
        llama.save_status = 500

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert "id_slot" not in llama.chats()[-1]
        assert backup.held()["conversations"] == 0

    def test_a_save_cut_short_leaves_nothing_on_the_ram_disk(self, client, llama, folder):
        talk(client, ADA, "the conversation")
        llama.save_status, llama.partial = 500, True

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert reroll_files(folder) == []
        assert backup.held()["conversations"] == 0

    def test_a_backup_whose_file_is_gone_is_not_given_back(self, client, llama, folder):
        """The RAM disk emptied under it -- a reboot of the disk, a user's delete."""
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)
        for path in folder.glob(f"*{backup.SUFFIX}"):
            path.unlink()

        assert backup.put_back(client.saved_caches, ADA) is False
        assert backup.held()["conversations"] == 0
        assert [body for _, body in llama.posted("restore")
                if body["filename"].endswith(backup.SUFFIX)] == []

    def test_a_restore_refused_says_so_and_holds_nothing_more(self, client, llama, folder):
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)
        llama.restore_status = 400

        assert backup.put_back(client.saved_caches, ADA) is False
        assert backup.held()["conversations"] == 0
        assert reroll_files(folder) == []

    def test_a_stopped_server_takes_its_backups_with_it(self, client, llama, folder):
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)

        backup.let_go(client.saved_caches)

        assert backup.held()["conversations"] == 0
        assert reroll_files(folder) == []

    def test_another_server_never_takes_this_ones_backup(self, client, llama, folder):
        talk(client, ADA, "the conversation")
        talk(client, ADA, "the re-roll", cache.ASIDE)
        # A server started since, which has answered the conversation as often.
        other = a_server(folder)
        other.note(ADA, 3, cache.KEPT)

        assert backup.put_back(other, ADA) is False
        assert backup.held()["conversations"] == 0
        assert reroll_files(folder) == []

    def test_the_runtime_lets_go_when_its_server_stops(self, monkeypatch):
        import mc_llm_runtime as runtime

        gone = []
        monkeypatch.setattr(backup, "let_go", gone.append)
        marker = object()

        runtime._let_go_of_backups(marker)
        runtime._let_go_of_backups(None)

        assert gone == [marker]


# --------------------------------------------------------------------------- #
# The session says which requests set the cache aside
# --------------------------------------------------------------------------- #


class TestTheSessionSaysSo:
    def test_what_each_request_leaves(self):
        plain = sessions.ChatRequest(messages=[], conversation=ADA)

        assert sessions._leaves(plain) == ""
        assert sessions._leaves(sessions.ChatRequest(messages=[], aside=True,
                                                     prefilled=True)) == cache.ASIDE
        assert sessions._leaves(sessions.ChatRequest(messages=[], prefilled=True)) == cache.STIRRED
        assert sessions._leaves(sessions.ChatRequest(messages=[], prefilled=True,
                                                     start_with="Yes")) == ""

    class Saving:
        def __init__(self):
            self.asked = []

        def stream_conversation(self, conversation, messages, max_tokens, seed, on_text,
                                cancel=None, temperature=0.85, top_p=0.95, save=True,
                                cache=cache.KEPT):
            self.asked.append(cache)
            on_text("ok")
            return "ok"

    class Older:
        def __init__(self):
            self.asked = []

        def stream_conversation(self, conversation, messages, max_tokens, seed, on_text,
                                cancel=None, temperature=0.85, top_p=0.95, save=True):
            self.asked.append(save)
            on_text("ok")
            return "ok"

    @pytest.fixture
    def installed(self, monkeypatch, host):
        import mc_broker

        mc_broker.clear()
        monkeypatch.setattr(mc_broker, "host_busy", lambda: False)
        found = {}

        def client_(needs_vision=False, reserve=0, role="", cancel=None):
            return found["client"]

        monkeypatch.setattr(sessions, "_client", client_)
        monkeypatch.setattr(sessions, "_placement_notes", lambda role="": [])
        yield found
        mc_broker.clear()

    def test_a_reroll_is_sent_as_one_set_aside_and_a_reply_as_it_always_was(self, installed):
        installed["client"] = saving = self.Saving()

        list(sessions.conversation(sessions.ChatRequest(
            messages=[{"role": "user", "content": "hi"}], conversation=ADA, prefilled=True,
            aside=True), sessions.Cancellation()))
        list(sessions.conversation(sessions.ChatRequest(
            messages=[{"role": "user", "content": "hi"}], conversation=ADA),
            sessions.Cancellation()))

        assert saving.asked == [cache.ASIDE, cache.KEPT]

    def test_a_client_from_before_the_word_is_called_as_it_was(self, installed):
        installed["client"] = older = self.Older()

        events = list(sessions.conversation(sessions.ChatRequest(
            messages=[{"role": "user", "content": "hi"}], conversation=ADA, prefilled=True,
            aside=True), sessions.Cancellation()))

        assert older.asked == [False]
        assert events[-1].kind == sessions.DONE


# --------------------------------------------------------------------------- #
# The cache update gives it back
# --------------------------------------------------------------------------- #


class Backed(Client):
    saved_caches = object()


@pytest.fixture
def given(monkeypatch):
    """What ``put_back`` is asked and answers."""
    found = {"answer": True, "asked": []}

    def put_back(server, conversation):
        found["asked"].append((server, conversation))
        return found["answer"]

    monkeypatch.setattr(backup, "put_back", put_back)
    return found


def settled(timeout=5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with cache_update._guard:
            if not cache_update._pending:
                return True
        time.sleep(0.01)
    return False


class TestTheCacheUpdateGivesItBack:
    def resolve(self, monkeypatch, runtime):
        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": sessions._Resolved(runtime, None, None))

    def test_given_back_nothing_is_read_again(self, real_update, given):
        client = Backed()
        self.resolve(real_update, Warm(client))
        update = cache_update._Update()
        update.name, update.restore = "Ada/one", True
        built = []

        said = cache_update._update(lambda: built.append(1) or request_for(), update)

        assert given["asked"] == [(Backed.saved_caches, "Ada/one")]
        assert said.startswith("the conversation's cache was given back from the RAM disk")
        assert built == [] and client.streamed == []

    def test_not_given_back_it_is_read_again(self, real_update, given):
        client = Backed()
        self.resolve(real_update, Warm(client))
        given["answer"] = False
        update = cache_update._Update()
        update.name, update.restore = "Ada/one", True

        said = cache_update._update(request_for, update)

        assert said.startswith("the cache update read the conversation again")
        assert len(client.streamed) == 1

    def test_an_update_that_is_no_reroll_never_asks(self, real_update, given):
        self.resolve(real_update, Warm(Backed()))

        cache_update._update(request_for, cache_update._Update())

        assert given["asked"] == []

    def test_a_message_waits_for_it_rather_than_taking_its_place(self):
        cache_update.reset()
        update = cache_update._Update()
        update.holds = True
        with cache_update._guard:
            cache_update._pending["Ada/one"] = update
        heard, answer = [], {}

        def consume():
            answer["went"] = yield from cache_update.wait("Ada/one", sessions.Cancellation())

        walker = consume()
        heard.append(next(walker))
        threading.Timer(0.05, update.done.set).start()
        with pytest.raises(StopIteration):
            next(walker)

        assert not update.cancel.is_set()
        assert answer["went"] is True
        cache_update.reset()

    def test_a_second_reroll_while_it_waits_is_the_same_giving_back(self, monkeypatch, host):
        import mc_llm_conversation_service as service
        import mc_llm_conversation_store as store_module

        cache_update.reset()
        waiting, release, ran = threading.Event(), threading.Event(), []

        def update_(build, update):
            if not waiting.is_set():
                waiting.set()
                release.wait(5)
            ran.append((update.restore, build()))
            return ""

        monkeypatch.setattr(cache_update, "_update", update_)
        monkeypatch.setattr(service, "publish", lambda *args, **kwargs: None)
        key = store_module.Key(character="Ada", thread_id="one")
        cache_update.schedule(key, lambda: "first", restore=True)
        assert waiting.wait(5)
        with cache_update._guard:
            first = next(iter(cache_update._pending.values()))

        assert cache_update.schedule(key, lambda: "second", restore=True) is False
        with cache_update._guard:
            assert first.again is None
        assert cache_update.schedule(key, lambda: "a change", said="") is False
        release.set()

        assert settled()
        assert not first.cancel.is_set()
        assert ran == [(True, "first"), (True, "a change")]
        cache_update.reset()

    def test_rewarm_asks_for_the_giving_back(self, monkeypatch):
        import mc_llm_conversation_ops as ops

        asked = []
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        monkeypatch.setattr(cache_update, "schedule",
                            lambda key, build, said="", start=False, restore=False:
                            asked.append((said, restore)) or True)

        ops.rewarm("key", said=cache_update.RESTORE, restore=True)
        ops.rewarm("key")

        assert asked == [(cache_update.RESTORE, True), ("", False)]


# --------------------------------------------------------------------------- #
# One write at a time, never the same bytes twice (2026-12-18)
# --------------------------------------------------------------------------- #


def saved_once(client, folder, conversation=ADA):
    """The reply's save, made on a thread of its own, written and recorded."""
    server = client.saved_caches
    saved = folder / server.file_name(conversation)
    assert wait_for(saved.is_file)
    with server._saving:
        pass
    return saved


class TestTheSavedCacheIsTheBackup:
    """From the user's logs: a re-roll pass that had waited for the cache update began as
    it ended, and the update's save and the re-roll's backup -- the same two gigabytes --
    were asked of llama-server at once. It never answered again."""

    def test_a_saved_cache_of_the_same_turn_is_the_backup_and_nothing_more_is_written(
            self, client, llama, folder):
        talk(client, ADA, "the conversation", saved=True)
        held = llama.state[3]
        saved = saved_once(client, folder)
        posted_before = len(llama.posted("save"))

        talk(client, ADA, "the re-roll", cache.ASIDE)

        assert len(llama.posted("save")) == posted_before, "no second write"
        assert reroll_files(folder) == []
        assert llama.chats()[-1]["id_slot"] == 3
        assert backup.held()["conversations"] == 1
        assert backup.held_bytes() == 0, "the saved cache is the saves' room, not a backup's"

        assert backup.put_back(client.saved_caches, ADA) is True
        assert llama.state[3] == held
        assert llama.posted("restore")[-1][1]["filename"] == saved.name

    def test_letting_the_backup_go_leaves_the_saved_cache(self, client, llama, folder):
        talk(client, ADA, "the conversation", saved=True)
        saved = saved_once(client, folder)
        talk(client, ADA, "the re-roll", cache.ASIDE)

        backup.forget(ADA)

        assert saved.is_file()

    def test_a_save_still_settling_is_made_at_once_and_only_once(
            self, client, llama, folder, monkeypatch):
        monkeypatch.setattr(cache, "SAVE_SETTLE_SECONDS", 0.4)
        talk(client, ADA, "the conversation", saved=True)
        assert llama.posted("save") == [], "still settling"

        talk(client, ADA, "the re-roll", cache.ASIDE)

        made = llama.posted("save")
        assert [body["filename"] for _url, body in made] == [
            client.saved_caches.file_name(ADA)]
        time.sleep(0.8)
        assert len(llama.posted("save")) == 1, "the settled save was taken, not made twice"
        assert reroll_files(folder) == []

    def test_a_reply_after_the_save_makes_the_next_reroll_write_its_own(
            self, client, llama, folder):
        talk(client, ADA, "the conversation", saved=True)
        saved_once(client, folder)
        talk(client, ADA, "the re-roll", cache.ASIDE)
        backup.put_back(client.saved_caches, ADA)
        talk(client, ADA, "a message further")

        talk(client, ADA, "the re-roll again", cache.ASIDE)

        assert len(saves(llama)) == 1, "the saved cache is a turn behind: a file of its own"

    def test_a_backup_waits_for_a_save_being_made(self, client, llama, folder):
        talk(client, ADA, "the conversation")
        server = client.saved_caches
        done = []

        def reroll():
            talk(client, ADA, "the re-roll", cache.ASIDE)
            done.append(True)

        with server._saving:
            worker = threading.Thread(target=reroll, daemon=True)
            worker.start()
            time.sleep(0.3)
            assert saves(llama) == [] and not done, "nothing is written beside a save"
        worker.join(5)
        assert done and len(saves(llama)) == 1


class TestNothingIsAskedOfAServerOrDriveThatDoesNotAnswer:
    def test_a_server_that_does_not_answer_gets_no_backup(self, client, llama, folder,
                                                          monkeypatch, caplog):
        talk(client, ADA, "the conversation")
        real = llama.handle

        def silent(method, url, body, headers):
            if method == "GET" and url.endswith("/slots"):
                raise httpx.ReadTimeout("timed out")
            return real(method, url, body, headers)

        monkeypatch.setattr(llama, "handle", silent)
        with caplog.at_level("INFO", logger="model_chain"):
            talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []
        assert backup.held()["conversations"] == 0
        assert "did not answer" in caplog.text

    def test_a_drive_that_does_not_answer_gets_no_backup(self, client, llama, folder,
                                                         monkeypatch, caplog):
        talk(client, ADA, "the conversation")

        def stalled(where, timeout=None):
            raise cache.DriveStalled("the drive did not answer in 5 s")

        monkeypatch.setattr(cache, "free_bytes", stalled)
        with caplog.at_level("INFO", logger="model_chain"):
            talk(client, ADA, "the re-roll", cache.ASIDE)

        assert saves(llama) == []
        assert "did not say how much room" in caplog.text
