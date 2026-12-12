"""Learn's conversation: the character you are talking to, asked how Conversation+ works.

``mc_plus_learn`` and the guards it puts on the conversation (docs/28 §43): one hidden
thread a character, the character's own prompt with the detailed guide and the user's
macros after it, words only, nothing made, never branched, deleted or saved to disk.
The real conversation service, store and prompt builder; the model is a stand-in
(test_plus_conversation).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_api
import mc_plus_jobs as jobs
import mc_plus_learn as learn
import mc_plus_macros as macros
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, png,  # noqa: F401
                                    send, snapshot, store, thread)

GUIDE = "# Conversation+ in detail\n\nPress **Snapshot as macro** in the ⋯ menu."


@pytest.fixture(autouse=True)
def guide(store, monkeypatch):
    """The detailed guide, as a file of the test's own: the real one is checked against
    the code by test_plus_reference."""
    found = store / "reference.md"
    found.write_text(GUIDE, encoding="utf-8")
    monkeypatch.setattr(learn, "REFERENCE_FILE", found)
    monkeypatch.setattr(learn.reference, "_said", False, raising=False)
    return found


@pytest.fixture(autouse=True)
def on_the_fastest_card(monkeypatch, store):
    """LLM Studio's model on the card Learn may run on (mc_plus_learn.device_refusal):
    the rule itself is test_plus_learn_card's. And the room these tests were written with
    for an answer, 512 tokens of the 8,192 the conversation tests run at -- where nothing
    names one it is 8,192 since 2026-12-12 -- kept where Learn reads it: its character's
    Conversation+ settings (mc_llm_generation.for_character)."""
    import mc_llm_generation

    monkeypatch.setattr(learn, "device_refusal", lambda: "")
    for name in ("Ada", "Bo"):
        mc_llm_generation.choose_for_character(name, "reply_tokens", 512)


def learning(character="Ada"):
    """The character's Learn conversation, opened as Ask about this opens it."""
    answer = learn.open_for(character)
    return SimpleNamespace(character=answer["character"], identifier=answer["thread_id"])


def submitted(conversation, text, operation_id="op-9", **extra):
    from test_conversation_service import envelope

    return service.submit(envelope("send", current(conversation),
                                   payload=dict({"text": text}, **extra),
                                   operation_id=operation_id))


def acted(action, conversation, *, index=None, payload=None, operation_id="op-7"):
    from test_conversation_service import envelope

    return service.submit(envelope(action, current(conversation), index=index,
                                   payload=payload, operation_id=operation_id))


# --------------------------------------------------------------- the thread --


class TestOneConversationACharacter:
    def test_ask_about_this_makes_it_empty_the_first_time(self, chats):
        answer = learn.open_for("Ada")

        assert answer == {"ok": True, "character": "Ada", "thread_id": ".learn",
                          "title": "Learn", "created": True}
        found = current(learning())
        assert (found.identifier, found.character, found.title) == (".learn", "Ada", "Learn")
        assert found.messages == []
        assert (chats.folder("Ada") / ".learn.json").is_file()

    def test_and_finds_it_again_after(self, monkeypatch):
        Model(monkeypatch)
        send(learning(), "what is a macro?")

        again = learn.open_for("Ada")

        assert again["created"] is False
        assert [message.text for message in current(learning()).messages] == [
            "what is a macro?", "A reply."]

    def test_the_making_is_said_once_in_the_log_and_names_nothing(self, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            learn.open_for(" Ada ")
            learn.open_for("Ada")

        made = [record.getMessage() for record in caplog.records
                if "Learn's conversation was made" in record.getMessage()]
        assert len(made) == 1
        assert made[0].endswith(": Conversation+ — Learn's conversation was made for a character")
        assert "Ada" not in made[0]

    def test_a_character_llm_studio_does_not_have_is_refused(self, chats):
        for who in ("Nobody", "", None, "  "):
            with pytest.raises(learn.Refused) as refused:
                learn.open_for(who)
            assert str(refused.value) == ("Choose who you are talking to in LLM Studio's "
                                          "Conversation first.")
        assert not (chats.folder("Nobody") / ".learn.json").exists()

    def test_each_character_has_its_own(self, store, chats):
        from prompt_master.chat.characters import Character, CharacterStore

        CharacterStore(store / "characters").save(Character(name="Bo", context="a sailor"))

        assert learn.open_for("Bo")["created"] is True
        assert learn.open_for("Ada")["created"] is True
        assert (chats.folder("Bo") / ".learn.json").is_file()

    def test_no_list_of_threads_shows_it(self, thread, chats):
        learn.open_for("Ada")

        listed = [row["thread_id"] for row in service.threads("Ada")]
        assert listed == [thread.identifier]
        assert [info.identifier for info in chats.listing("Ada")] == [thread.identifier]
        status, body = mc_plus_api.threads({"character": "Ada"})
        assert status == 200
        assert ".learn" not in body["threads"]
        assert ".learn" not in [row["thread_id"] for row in body["listed"]]

    def test_its_name_is_known_by_its_id_alone(self):
        assert learn.is_learn(learn.key_for("Ada"))
        assert learn.is_learn(store_module.Key(character="Bo", thread_id=".learn"))
        assert not learn.is_learn(store_module.Key(character="Ada", thread_id="learn"))
        assert not learn.is_learn(None)
        assert not learn.is_learn(store_module.Key(character="Ada", thread_id=".other")), \
            "another of the folder's own records is not Learn's"


class TestTheRoute:
    def test_it_opens_the_characters_conversation(self):
        status, body = mc_plus_api.learn({"character": "Ada"})

        assert status == 200
        assert body["ok"] is True and body["thread_id"] == ".learn"

    def test_a_refusal_is_its_sentence(self):
        status, body = mc_plus_api.learn({"character": "Nobody"})

        assert status == 409
        assert body["error"]["code"] == "refused"
        assert body["error"]["message"] == ("Choose who you are talking to in LLM Studio's "
                                            "Conversation first.")

    def test_anything_else_says_the_log_has_it(self, monkeypatch, caplog):
        def broken(character):
            raise RuntimeError("no")

        monkeypatch.setattr(learn, "open_for", broken)
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            status, body = mc_plus_api.learn({})

        assert (status, body["error"]["code"]) == (500, "failed")
        assert body["error"]["message"] == ("Learn's conversation could not be opened; "
                                            "the log says why.")
        assert any("Learn's conversation could not be opened" in record.getMessage()
                   for record in caplog.records)

    def test_it_is_one_of_the_routes(self):
        assert mc_plus_api.LEARN_ROUTE.endswith("/learn")
        assert mc_plus_api.LEARN_ROUTE in mc_plus_api.ROUTES


# ------------------------------------------------------- what it is told --


class TestWhatTheCharacterIsTold:
    def test_its_own_prompt_then_learn_then_the_guide_then_the_macros(self, monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat", label="cats on a sofa")

        send(learning(), "how do I make a macro?")

        system = model.system
        own = system.index("You are Ada")
        assert own == 0
        said = system.index("[Learn]")
        guide = system.index("[The guide]\n" + GUIDE)
        macros_at = system.index("[Their macros]")
        assert own < said < guide < macros_at
        assert system.rstrip().endswith(learn.macros_block())
        assert "@krea.cat: " in system and "For: cats on a sofa" in system

    def test_the_question_is_the_message_as_written(self, monkeypatch):
        model = Model(monkeypatch)

        send(learning(), "what does @krea.cat do with @image.2?")

        assert model.last_user() == "what does @krea.cat do with @image.2?"

    def test_the_guide_is_read_at_every_question(self, monkeypatch, guide):
        model = Model(monkeypatch)
        conversation = learning()
        send(conversation, "one", "op-1")
        guide.write_text("# Conversation+ in detail\n\nPress **Gallery**.", encoding="utf-8")

        send(conversation, "two", "op-2")

        assert "Press **Gallery**." in model.system
        assert "Snapshot as macro" not in model.system

    def test_the_front_stays_the_same_from_one_question_to_the_next(self, monkeypatch):
        model = Model(monkeypatch)
        conversation = learning()
        send(conversation, "one", "op-1")
        first = model.system

        send(conversation, "two", "op-2")

        assert model.system == first

    def test_a_new_macro_changes_only_the_end(self, monkeypatch):
        model = Model(monkeypatch)
        conversation = learning()
        send(conversation, "one", "op-1")
        first = model.system
        macro("moss.dog")

        send(conversation, "two", "op-2")

        cut = first.index("[Their macros]")
        assert model.system[:cut] == first[:cut]
        assert "@moss.dog: " in model.system[cut:]

    def test_an_unreadable_guide_leaves_the_macros_and_says_so_once(self, monkeypatch, guide,
                                                                     caplog):
        model = Model(monkeypatch)
        guide.unlink()
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            send(learning(), "one", "op-1")
            send(learning(), "two", "op-2")

        assert "[The guide]" not in model.system
        assert "[Learn]" in model.system and "[Their macros]" in model.system
        said = [record for record in caplog.records
                if "Learn's detailed guide could not be read" in record.getMessage()]
        assert len(said) == 1

    def test_no_other_thread_is_told_any_of_it(self, thread, plus, monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat")

        send(plus, "draw a cat", "op-1")

        assert "[Learn]" not in model.system and "[The guide]" not in model.system
        assert learn.note(key_of(plus)) == ""


class TestTheMacrosList:
    def test_none_yet(self):
        assert learn.macros_block() == "[Their macros]\nThey have no macros yet."

    def test_one_line_each_with_what_it_does(self):
        macro("krea.cat", label="cats", prompt={"mode": macros.FIXED, "text": "a cat"},
              size={"mode": "fixed", "width": 1024, "height": 768})

        (line,) = learn.macros_block().splitlines()[1:]

        assert line.startswith("@krea.cat: ")
        assert ". For: cats" in line
        assert ". A fixed prompt: it runs its own" in line
        assert ". 1024×768" in line
        assert line.endswith(".")

    def test_the_model_writes_its_prompt_and_a_pictures_shape(self):
        macro("krea.edit", target="img2img", kind="edit",
              size={"mode": "picture", "width": 1024, "height": 1024})

        (line,) = learn.macros_block().splitlines()[1:]

        assert ". The model writes its prompt" in line
        assert ". Its picture's shape at 1024×1024's area" in line

    def test_its_loras_literals_and_what_the_model_may_change(self):
        long = "word " * 60
        macro("krea.cat", loras=[{"name": "ink", "weight": 0.7}],
              literals={"positive": "__mood__ photo", "negative": long},
              sheet=[{"key": "steps", "name": "Steps", "value": 12, "type": "int", "at": 2}],
              editable=["steps"])

        (line,) = learn.macros_block().splitlines()[1:]

        assert ". LoRAs: ink at 0.7" in line
        assert ". Positive Literal: __mood__ photo" in line
        cut = " ".join(long.split())[:learn.LITERAL_WORDS]
        assert ". Negative Literal: " + cut + "…" in line
        assert ". The model may change: steps" in line

    def test_a_macro_that_cannot_be_read_is_none(self, monkeypatch):
        def broken():
            raise RuntimeError("no")

        monkeypatch.setattr(macros, "catalog", broken)

        assert learn.macros_block() == "[Their macros]\nThey have no macros yet."


# ----------------------------------------------------------- nothing acts --


class TestNothingActsInIt:
    def test_a_picture_is_refused_in_a_sentence(self, monkeypatch):
        model = Model(monkeypatch)
        import mc_llm_attachment_staging as staging

        staged = staging.stage(png(), "photo.png")
        outcome = submitted(learning(), "what is this?", attachment_token=staged.token)

        assert outcome["ok"] is False
        assert outcome["error"]["message"] == learn.WORDS_ONLY
        assert model.requests == []
        assert current(learning()).messages == []

    def test_so_is_one_held_from_the_thread(self, monkeypatch):
        Model(monkeypatch)

        outcome = submitted(learning(), "and this?", media=[{"kind": "image", "number": 1}])

        assert outcome["ok"] is False
        assert outcome["error"]["message"] == learn.WORDS_ONLY

    def test_a_macros_name_is_a_word_and_runs_nothing(self, monkeypatch, caplog):
        model = Model(monkeypatch, reply='Like this: <krea.cat prompt="a cat on a sofa">')
        macro("krea.cat")
        conversation = learning()

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "what does @krea.cat make?")

        assert not [record for record in caplog.records if record.levelno >= logging.WARNING], \
            "a name asked about is no thread that could not be turned on"

        assert jobs.for_thread(key_of(conversation)) == []
        assert mc_plus.is_plus(key_of(conversation)) is False
        assert snapshot(conversation)["plus"]["on"] is False
        assert model.checks == []
        assert current(conversation).messages[-1].text == (
            'Like this: <krea.cat prompt="a cat on a sofa">')

    def test_an_update_a_lora_and_an_object_are_words_too(self, monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat")
        asked = ("what does @krea.cat.update do, and @forge.lora.detail@0.5 with @krea.cat, "
                 "or @object.manual.txt?")

        outcome = submitted(learning(), asked)

        assert outcome["ok"] is True, outcome
        assert ops.drain(timeout=10)
        assert model.last_user() == asked
        assert current(learning()).messages[0].loras in (None, [], ())

    def test_the_rooms_word_does_not_turn_it_on(self, monkeypatch):
        Model(monkeypatch)
        conversation = learning()

        send(conversation, "hello", plus=True)

        assert mc_plus.is_plus(key_of(conversation)) is False

    def test_nor_can_its_switch(self):
        with pytest.raises(ValueError) as refused:
            mc_plus.set_state(learn.key_for("Ada"), on=True)

        assert str(refused.value) == learn.NOT_PLUS

    def test_a_pictures_number_is_a_word_too(self, monkeypatch):
        model = Model(monkeypatch)

        send(learning(), "how do I send @image.3 again?")

        assert model.last_user() == "how do I send @image.3 again?"
        found = current(learning()).messages[0]
        assert not found.image_path and not found.more_images

    def test_it_does_not_branch(self, monkeypatch):
        Model(monkeypatch)
        conversation = learning()
        send(conversation, "one")

        outcome = acted(service.BRANCH, conversation, index=1)

        assert outcome["ok"] is False
        assert outcome["error"]["message"] == learn.NO_BRANCH
        assert [row["thread_id"] for row in service.threads("Ada")] == []

    def test_it_is_not_deleted_and_start_over_empties_it(self, monkeypatch, chats):
        Model(monkeypatch)
        conversation = learning()
        send(conversation, "one")

        refused = acted(service.DELETE_THREAD, conversation, operation_id="op-7")
        assert refused["ok"] is False
        assert refused["error"]["message"] == learn.NO_DELETE
        assert (chats.folder("Ada") / ".learn.json").is_file()

        emptied = acted(service.DELETE_FROM, conversation, index=0, operation_id="op-8")
        assert emptied["ok"] is True, emptied
        assert current(conversation).messages == []
        assert learn.open_for("Ada")["created"] is False


# ------------------------------------------------------ never saved to disk --


class TestNeverSavedToDisk:
    def test_its_replies_ask_for_no_saved_cache(self, thread, monkeypatch):
        model = Model(monkeypatch)

        send(learning(), "one", "op-1")
        send(thread, "two", "op-2")

        assert [request.saved for request in model.requests] == [False, True]
        assert model.requests[0].conversation == "Ada/.learn"

    def test_the_reply_runtime_passes_it_on(self, monkeypatch):
        calls = []

        class Client:
            def stream_conversation(self, *args, **kwargs):
                calls.append(kwargs)
                return "ok"

        def acquire(self):
            return True
            yield  # pragma: no cover

        monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
        monkeypatch.setattr(sessions, "_client", lambda *args, **kwargs: Client())
        monkeypatch.setattr(sessions, "_preparing", lambda role="": "Preparing…")
        monkeypatch.setattr(sessions, "_placement_notes", lambda role="": [])

        for saved in (False, True):
            request = sessions.ChatRequest(messages=[{"role": "user", "content": "hi"}],
                                           conversation="Ada/.learn", saved=saved)
            list(sessions._conversation(request, sessions.Cancellation()))

        assert calls[0].get("save") is False
        assert "save" not in calls[1]

    def test_the_threads_requests_read_again_ask_for_none_either(self, monkeypatch):
        Model(monkeypatch)
        conversation = learning()
        send(conversation, "one")
        key = key_of(conversation)

        assert ops._thread_request(key).saved is False


class TestTheCacheUpdateSavesNothingEither:
    def test_its_request_after_a_reply_is_built_unsaved(self, thread, monkeypatch):
        Model(monkeypatch)
        conversation = learning()
        send(conversation, "one", "op-1")
        send(thread, "two", "op-2")

        built = []
        for each in (conversation, thread):
            plan = {"key": key_of(each), "character": ops._character("Ada"),
                    "persona": ops._persona(), "history": list(current(each).messages),
                    "request": SimpleNamespace(temperature=0.7, top_p=0.9, seed=1)}
            built.append(ops._cache_request(plan, "A reply.").saved)

        assert built == [False, True]

    def test_its_reading_of_learn_is_unsaved(self, monkeypatch):
        import mc_broker
        import mc_llm_cache_update as cache_update

        from test_character_emotion import ENDING, Client, TestTheUpdate, Warm

        monkeypatch.setattr(cache_update, "_update", TestTheUpdate.original)
        monkeypatch.setattr(cache_update, "continues", lambda client, messages: True)
        monkeypatch.setattr(sessions, "WAIT_POLL_SECONDS", 0.02)
        monkeypatch.setattr(sessions._Gpu, "_domain",
                            lambda self: mc_broker.UNKNOWN_CUDA_EXECUTION)
        monkeypatch.setattr(sessions._Gpu, "_blocked_by_the_image_job",
                            staticmethod(lambda domain: False))
        monkeypatch.setattr(sessions._Gpu, "_blocked_by_a_guest",
                            staticmethod(lambda domain, ours: ""))
        client = Client()
        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": sessions._Resolved(Warm(client), None, None))

        for saved in (False, True):
            cache_update._update(
                lambda: sessions.ChatRequest(messages=list(ENDING), max_tokens=1, seed=3,
                                             conversation="Ada/.learn", saved=saved),
                cache_update._Update())

        assert client.streamed[0][3].get("save") is False
        assert "save" not in client.streamed[1][3]


# ------------------------------------------------------------------ the fit --


class TestTheFit:
    def test_a_question_the_model_cannot_read_at_all_is_refused(self, monkeypatch, guide):
        model = Model(monkeypatch)
        guide.write_text("# Conversation+ in detail\n\n" + "A sentence of the guide. " * 400,
                         encoding="utf-8")
        monkeypatch.setattr(ops, "_native_context", lambda: 2048)

        outcome = submitted(learning(), "what is a macro?")

        assert outcome["ok"] is False
        said = outcome["error"]["message"]
        assert said.startswith("Learn's guide and your question need about ")
        assert said.endswith("tokens, and this model reads at most 2,048. Choose a model that "
                             "reads more in Setup to ask Learn.")
        assert model.requests == []

    def test_a_model_whose_own_context_is_smaller_is_asked_at_learns_own(self, monkeypatch,
                                                                        guide):
        # The user's report (2026-12-12): "it said I didn't have enough tokens to even start
        # the chat". The model's own context stays as it is; Learn's question runs at its own.
        model = Model(monkeypatch)
        guide.write_text("# Conversation+ in detail\n\n" + "A sentence of the guide. " * 400,
                         encoding="utf-8")
        monkeypatch.setattr(ops, "_context_size", lambda: 2048)

        send(learning(), "what is a macro?")

        (asked,) = model.requests
        own = learn.context_of(learn.key_for("Ada"))
        assert asked.context == own
        assert own in learn.CONTEXT_STEPS and own > 2048
        assert ops._context_size() == 2048

    def test_one_it_holds_is_asked(self, monkeypatch):
        model = Model(monkeypatch)
        monkeypatch.setattr(ops, "_context_size", lambda: 8192)

        send(learning(), "what is a macro?")

        assert len(model.requests) == 1

    def test_the_log_says_the_counts_and_never_the_words(self, monkeypatch, caplog):
        Model(monkeypatch)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(learning(), "my secret question")

        (line,) = [record.getMessage() for record in caplog.records
                   if "a Learn question" in record.getMessage()]
        assert ": Conversation+ — a Learn question: the guide and the macros take " in line
        # 859 tokens and the conversation's 16,384 of room: the next step up.
        assert "; Learn runs the model at 32,768 of its own" in line
        assert line.endswith("(its own context: 8,192)")
        assert "secret" not in line and "Snapshot" not in line

    def test_it_weighs_the_question_and_the_answers_room_together(self, monkeypatch, caplog):
        import re

        import mc_llm_tokens
        import mc_llm_window

        model = Model(monkeypatch)
        monkeypatch.setattr(ops, "_reply_tokens", lambda chosen, settings=None: 1000)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(learning(), "hello")
        (line,) = [record.getMessage() for record in caplog.records
                   if "a Learn question" in record.getMessage()]
        fixed = int(re.search(r"macros take ([\d,]+) tokens", line).group(1).replace(",", ""))
        question = "How does Ask first decide what waits for Run? " * 60
        counted = mc_llm_tokens.for_server(mc_llm_window.for_thread("Ada", ".learn").ratio).message(question)
        assert 300 < counted < 1000, counted
        # More than either alone, less than both together: the most the model reads.
        monkeypatch.setattr(ops, "_native_context", lambda: fixed + 1000 + counted // 2)

        outcome = submitted(learning(), question, operation_id="op-10")

        assert outcome["ok"] is False
        assert outcome["error"]["message"].startswith(
            f"Learn's guide and your question need about {fixed + counted + 1000:,} tokens")
        assert len(model.requests) == 1

    def test_the_sentence_itself(self):
        assert learn.refusal_for_fit(100, 100) == ""
        assert learn.refusal_for_fit(9000, 0) == ""
        assert learn.refusal_for_fit(9000, 8192) == (
            "Learn's guide and your question need about 9,000 tokens, and this model reads "
            "at most 8,192. Choose a model that reads more in Setup to ask Learn.")

    def test_a_plain_thread_is_never_weighed_for_it(self, thread, monkeypatch, caplog):
        Model(monkeypatch)
        monkeypatch.setattr(ops, "_context_size", lambda: 64)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            outcome = submitted(thread, "hello")

        assert outcome["ok"] is True
        assert not any("a Learn question" in record.getMessage() for record in caplog.records)


class TestItsOwnContextSizesTheConversation:
    """Learn's conversation runs at its own context, and so does everything that sizes it:
    its window, its meter, its answer's length -- never the model's own, which every other
    thread keeps (round 112)."""

    @staticmethod
    def small_own(monkeypatch, own=2048):
        monkeypatch.setattr(ops, "_context_size", lambda: own)

    def test_its_window_and_meter_are_learn_s_size(self, monkeypatch):
        Model(monkeypatch)
        self.small_own(monkeypatch)
        conversation = learning()

        send(conversation, "what is a macro?")

        key = key_of(conversation)
        reading = ops.context_reading(key)
        assert reading["limit"] == learn.context_of(key) == 32_768
        assert reading["front"] == 0 and reading["sent"] == 2

    def test_its_meter_follows_its_size_when_a_question_moves_it(self, monkeypatch):
        Model(monkeypatch)
        self.small_own(monkeypatch)
        conversation = learning()
        send(conversation, "what is a macro?")
        key = key_of(conversation)
        assert ops.context_reading(key)["limit"] == 32_768

        learn.remember(key, 65_536)

        assert ops.context_reading(key)["limit"] == 65_536

    def test_its_answer_may_be_longer_than_the_model_s_own_context(self, monkeypatch):
        import mc_llm_generation

        model = Model(monkeypatch)
        self.small_own(monkeypatch)
        mc_llm_generation.choose_for_character("Ada", "reply_tokens", 4096)

        send(learning(), "what is a macro?")

        (asked,) = model.requests
        assert asked.max_tokens == 4096

    def test_a_long_question_is_asked_at_the_size_it_needs(self, monkeypatch):
        """Its size is worked out at Send from the question too, and kept for the request:
        worked out again for an empty question, it would be a step too small."""
        import mc_llm_tokens
        import mc_llm_window

        model = Model(monkeypatch)
        counter = mc_llm_tokens.for_server(mc_llm_window.for_thread("Ada", ".learn").ratio)
        question = "How does Ask first decide what waits for Run? " * 1500
        assert 16_000 < counter.message(question) < 40_000

        send(learning(), question)

        (asked,) = model.requests
        assert asked.context == learn.context_of(learn.key_for("Ada")) == 65_536

    def test_the_size_llama_cpp_granted_is_what_sizes_it(self, monkeypatch):
        import mc_llm_runtime

        Model(monkeypatch)
        self.small_own(monkeypatch)
        conversation = learning()
        send(conversation, "what is a macro?")
        monkeypatch.setattr(mc_llm_runtime.runtime, "context_for",
                            lambda asked=0: asked - 512 if asked else 2048)

        assert ops.context_reading(key_of(conversation))["limit"] == 32_768 - 512

    def test_the_most_a_model_reads_is_its_file_s_own_length(self, monkeypatch):
        import mc_llm_model_settings
        import mc_llm_runtime

        lengths = {"qwen4.gguf": 262_144}
        monkeypatch.setattr(mc_llm_model_settings, "native_context",
                            lambda model: lengths.get(model, 0))
        monkeypatch.setattr(mc_llm_runtime, "config",
                            lambda *a, **k: SimpleNamespace(model="qwen4.gguf"))
        assert ops._native_context() == 262_144

        monkeypatch.setattr(mc_llm_runtime, "config", lambda *a, **k: SimpleNamespace(model=None))
        assert ops._native_context() == 0


class TestItsSize:
    """:func:`mc_plus_learn.context_for`: the smallest of the Setup's sizes that holds what
    Learn needs and room for the conversation, never past what the model reads."""

    def test_a_need_that_fills_a_size_exactly_is_that_size(self):
        assert learn.context_for(32_768 - learn.ROOM_TOKENS) == 32_768
        assert learn.context_for(32_768 - learn.ROOM_TOKENS + 1) == 65_536

    def test_past_the_largest_size_it_is_the_need_in_whole_kilotokens(self):
        found = learn.context_for(2_000_000)

        assert found == 2_017_280 and found % 1024 == 0
        assert found >= 2_000_000 + learn.ROOM_TOKENS

    def test_only_learn_s_conversation_has_one(self):
        plain = SimpleNamespace(character="Ada", thread_id="t1")
        learn.remember(learn.key_for("Ada"), 32_768)

        learn.remember(plain, 1_048_576)

        assert learn.context_of(learn.key_for("Ada")) == 32_768
        assert learn.context_of(plain) == 0
