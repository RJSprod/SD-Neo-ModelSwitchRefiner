"""What reaches the conversation of a macro's settings and a picture's, through the
conversation itself (docs/28 §55).

The user, 2026-12-12: "I don't want the model to store any of its settings or data in our
cache if it's not requested to be changed or read. So simply attaching an image that has
info should not cause its info to appear in our cache, only if I reference it"; "If I don't
ever ask about the seed, the model should never put it into the history of my
conversation"; and "A prompt, text, raw, should be seen ... But that's the only thing that
gets seen by default." So no request carries a seed, a size or a setting's value unless its
message asks, and a message that asked carries it for its own request alone.

The real service, store and job runner; the model and Forge are stand-ins, as
``test_plus_attached`` and ``test_plus_jobs`` have them.
"""

from __future__ import annotations

import re

import mc_llm_conversation_service as service
import mc_plus
import mc_plus_jobs as jobs
from test_plus_attached import INFOTEXT, forge, png, you  # noqa: F401
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    store, thread)
from test_plus_jobs import Forge
from test_plus_seeds import drawn  # noqa: F401

SEED = 913377

SHEET = [
    {"key": "size", "name": "Size", "value": "1024x768", "type": "size"},
    {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 27},
    {"key": "seed", "name": "Seed", "value": -1, "type": "int", "at": 31},
]


def conversation_words(request) -> str:
    """Every word a request sends but its system prompt's: the conversation as the model
    reads it, history and all."""
    found = []
    for message in request.messages:
        if message.get("role") == "system":
            continue
        content = message.get("content")
        if isinstance(content, list):
            found += [str(part.get("text") or "") for part in content if part.get("type") == "text"]
        else:
            found.append(str(content or ""))
    return "\n".join(found)


def ran(conversation):
    """The newest job of the thread run to its end, its line written into the reply."""
    done = jobs._next("forge")
    jobs._work(done)
    jobs.write_pending()
    return jobs._jobs[done["id"]]


class TestASeedReachesTheConversationOnlyWhenAsked:
    def test_a_run_and_the_messages_after_it(self, plus, monkeypatch):
        model = Model(monkeypatch, reply='<macro name="krea.cat">a cat</macro>')
        Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        mc_plus.fix_seed(key_of(plus), record["id"], SEED)
        send(plus, "@krea.cat a cat", "op-1")
        # Named, its guide names what it may change; no value goes with it.
        assert "You may change its size and seed" in model.last_user()
        assert str(SEED) not in model.last_user() and "1024x768" not in model.last_user()
        done = ran(plus)
        assert (done["state"], done["seed"]) == (jobs.DONE, SEED)
        # What the reply keeps of the run says which picture and which macro, no more.
        kept = current(plus).messages[-1].text
        assert re.search(r"\[@image\.\d+ made by @krea\.cat\]", kept), kept
        assert str(SEED) not in kept and "1024x768" not in kept
        model.reply = "Lovely."
        send(plus, "thanks", "op-2")
        everything = conversation_words(model.requests[-1])
        assert str(SEED) not in everything and "1024x768" not in everything
        # Asked: told, for that request alone.
        send(plus, "which seed was that?", "op-3")
        assert f"@krea.cat {SEED}, fixed in this conversation" in model.last_user()
        assert you(plus).text == "which seed was that?"
        send(plus, "ok", "op-4")
        assert str(SEED) not in conversation_words(model.requests[-1])

    def test_a_size_as_a_seed(self, plus, monkeypatch):
        model = Model(monkeypatch, reply='<macro name="krea.cat">a cat</macro>')
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET, size={"width": 1344, "height": 768, "mode": "fixed"})
        send(plus, "@krea.cat a cat", "op-1")
        ran(plus)
        model.reply = "Lovely."
        # Asked about a size, naming no macro: the size the newest was made at, that once.
        send(plus, "make it bigger", "op-2")
        assert re.search(r"\[The newest, @image\.\d+ by @krea\.cat, was made at 1344x768 "
                         r"\(16:9\)\.\]", model.last_user()), model.last_user()
        assert you(plus).text == "make it bigger"
        send(plus, "ok", "op-3")
        assert "1344x768" not in conversation_words(model.requests[-1])

    def test_a_reply_saved_before_is_read_without_the_size_and_seed_it_said(self, plus, monkeypatch):
        from prompt_master.chat.history import ASSISTANT, USER

        model = Model(monkeypatch, reply="Lovely.")
        found = current(plus)
        found.append(USER, "@krea.cat a cat")
        found.append(ASSISTANT, f'<macro name="krea.cat">a cat</macro>\n[@image.1 made by @krea.cat '
                                f"at 1344x768 (16:9), seed {SEED} (fixed)]")
        service.chats().save(found)
        send(plus, "thanks", "op-1")
        everything = conversation_words(model.requests[-1])
        assert "[@image.1 made by @krea.cat]" in everything
        assert str(SEED) not in everything and "1344x768" not in everything
        # The thread keeps what was saved.
        assert str(SEED) in [message.text for message in current(plus).messages][-3]


class TestAnAttachedPicturesSettings:
    def test_only_its_prompt_goes_and_a_setting_when_asked(self, plus, monkeypatch, forge):
        model = Model(monkeypatch, reply="Here it is.")
        send(plus, "@object.info.attach.photo.png is lovely", "op-1", attachment=png(INFOTEXT))
        said = model.last_user()
        assert "Its prompt: a cat\n" in said
        # Its seed (42), LoRA, negative prompt, checkpoint, size, steps and sampler: its
        # macro keeps them, and none of them goes with a message that does not ask.
        assert not re.search(r"\b42\b", said)
        for kept in ("Fur", "blurry", "krea2_dev", "1024x1024", "Euler", "Steps: 12"):
            assert kept not in said, kept
        send(plus, "@object.info.attach.photo.png make another one of these with a random seed",
             "op-2")
        said = model.last_user()
        # Asked about a seed: the seed the picture it names was made with goes with it.
        assert said.rstrip().endswith("[Seeds they were made with: @image.1 42.]")
        assert "Fur" not in said and "blurry" not in said and "1024x1024" not in said
        model.reply = "Done."
        send(plus, "thanks", "op-3")
        assert not re.search(r"\b42\b", conversation_words(model.requests[-1]))

    def test_another_one_of_these_runs_its_own_prompt_at_a_new_seed(self, plus, monkeypatch, forge,
                                                                     drawn):
        Model(monkeypatch, reply='<macro name="object.info.attach.photo.png"/>')
        runner = Forge(monkeypatch)
        send(plus, "@object.info.attach.photo.png make another one of these", "op-1",
             attachment=png(INFOTEXT))
        done = ran(plus)
        assert done["state"] == jobs.DONE, done
        (prepared,) = runner.prepared
        assert prepared["prompt"] == "a cat"
        assert done["seed"] == 500 and done["seed"] != 42
