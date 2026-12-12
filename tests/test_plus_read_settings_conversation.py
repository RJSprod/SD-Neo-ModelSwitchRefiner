"""What the model reads of seeds and settings, through the conversation (docs/28 §55).

The user, 2026-12-12: "I need the LLM to be able to read the current seed of the macro if
there's one set, or to read the current seed of a info of an image i attached applied via
attach". The real service and store; the model and Forge are stand-ins, as
``test_plus_attached`` has them.
"""

from __future__ import annotations

import mc_plus
from test_plus_attached import INFOTEXT, forge, png, you  # noqa: F401
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    store, thread)

SHEET = [
    {"key": "size", "name": "Size", "value": "1024x768", "type": "size"},
    {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 27},
    {"key": "seed", "name": "Seed", "value": -1, "type": "int", "at": 31},
]


class TestTheSeedsNowGoWithTheMessage:
    def test_a_message_that_speaks_of_a_seed_is_told_them(self, plus, monkeypatch):
        model = Model(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        mc_plus.fix_seed(key_of(plus), record["id"], 1234)
        send(plus, "which seed are you using now?")
        said = model.last_user()
        assert said.endswith("[Seeds now: @krea.cat 1234, fixed in this conversation. Every other "
                             "macro draws a new seed each run.]")
        # For that request alone: the thread keeps your words as you wrote them.
        assert you(plus).text == "which seed are you using now?"

    def test_one_that_does_not_is_sent_as_it_was(self, plus, monkeypatch):
        model = Model(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        mc_plus.fix_seed(key_of(plus), record["id"], 1234)
        send(plus, "hello again")
        assert "[Seeds now" not in model.last_user()

    def test_a_named_macros_guide_says_its_seed_and_what_is_locked(self, plus, monkeypatch):
        model = Model(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        mc_plus.fix_seed(key_of(plus), record["id"], 1234)
        send(plus, "@krea.cat a cat")
        said = model.last_user()
        assert "seed=1234 (fixed in this conversation)" in said
        assert "Locked, as they are now: steps=30." in said
        assert "[Seeds now" not in said


class TestAnAttachedPicturesSeed:
    def test_its_settings_say_the_seed_it_was_made_with(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "what seed made @object.info.attach.photo.png?", attachment=png(INFOTEXT))
        said = model.last_user()
        # In what the model is told of its macro, after where and how it was made.
        about = said.split("[object 1: photo.png, the macro object.info.attach.photo.png]")[1]
        assert about.splitlines()[2] == ('It was made with seed 42: a call that gives seed="42" '
                                         'makes it with that seed.')
        # The message speaks of a seed: the seeds now come with it, last; the macro it names
        # is left to its own guide.
        assert said.rstrip().splitlines()[-1] == ("[Seeds now: no macro runs at a fixed seed in "
                                                  "this conversation; every run draws a new one.]")

    def test_seed_at_image_n_reads_the_seed_it_carried(self, plus, monkeypatch, forge):
        import mc_plus_jobs as jobs

        Model(monkeypatch)
        send(plus, "keep this one", attachment=png(INFOTEXT))
        (number,) = mc_plus.number_pictures(key_of(plus), [you(plus).image_path]).values()
        assert jobs.picture_seed(key_of(plus), number) == 42
