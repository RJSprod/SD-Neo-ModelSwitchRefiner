"""``@.`` for ``@forge.lora``, and a model named before a LoRA (2026-12-27).

The user: "typing "@." should be the same as @forge.lora, and start populating the lora for
the macros checkpoint I'm currently activated in. I was thinking as well that syntax needs to
have another for something like @forge.lora.moss or @forge.lora.krea ... This gives me the
ability to override whatever I'm prompting in to build a new prompt by referencing a
checkpoint that is not the current ... If I don't include the checkpoint in the @forge.lora
or @. tool call, then it should just work like it does today".
"""

from __future__ import annotations

import pytest

import mc_plus
import mc_plus_api as api
import mc_plus_history
import mc_plus_loras as loras
from test_plus_loras import card, data, folder, key, macro, networks, reply, you  # noqa: F401
from test_plus_loras_offered import KREA_ONLY, MOSS_ONLY, cards, names, ran  # noqa: F401


def read(text):
    return [(ref.name, ref.weight, ref.model, ref.status) for ref in loras.references(text)]


def goes(found):
    return [(entry["file"], entry["macro"], entry["weight"]) for entry in found]


class TestReading:
    @pytest.mark.parametrize("text, found", [
        ("@.realism.safetensors @0.8", [("realism.safetensors", 0.8, "", "ok")]),
        ('a cat @."photo real".safetensors@-.5 now', [("photo real.safetensors", -0.5, "", "ok")]),
        ("@.moss.skin.safetensors", [("skin.safetensors", None, "moss", "ok")]),
        ("@forge.lora.KREA.realism @1", [("realism", 1.0, "krea2", "ok")]),
        ('@forge.lora.moss."my skin".safetensors', [("my skin.safetensors", None, "moss", "ok")]),
        ("@.a.safetensors @.5 @.b.safetensors", [("a.safetensors", 0.5, "", "ok"),
                                                 ("b.safetensors", None, "", "ok")]),
        ("@.mossy.safetensors", [("mossy.safetensors", None, "", "ok")]),
        # Only these two models are words.
        ("@.sdxl.look.safetensors", [("sdxl.look.safetensors", None, "", "ok")]),
        # No LoRA: a strength on its own, dots, an address, an "@." with nothing after it.
        ("at @.5 now", []), ("@.75.", []), ("well @... no", []), ("me@.home", []), ("@. ", []),
    ])
    def test_what_a_message_names(self, text, found):
        assert read(text) == found
        assert loras.names_in(text) is bool(found)

    def test_it_is_taken_out_of_the_words(self):
        assert loras.without("a cat @.moss.skin.safetensors @0.8 at dusk") == "a cat at dusk"
        assert mc_plus.your_words("a cat @.skin.safetensors @0.8 at dusk") == "a cat at dusk"

    def test_a_file_whose_own_name_begins_with_the_word_is_that_file(self, networks):
        networks.add("krea.look.safetensors")
        ref = loras.settled(loras.references("@forge.lora.krea.look.safetensors")[0], networks)
        assert (ref.name, ref.model) == ("krea.look.safetensors", "")
        # Unless the rest is a file too; quoted, it is always the file.
        networks.add("look.safetensors")
        ref = loras.settled(loras.references("@forge.lora.krea.look.safetensors")[0], networks)
        assert (ref.name, ref.model) == ("look.safetensors", "krea2")
        assert read('@."krea.look".safetensors') == [("krea.look.safetensors", None, "", "ok")]

    @pytest.mark.parametrize("text", ["@forge.lora.moss", "@.moss", "@.krea.", "@forge.lora.moss. a cat"])
    def test_a_model_with_no_lora_after_it_is_unfinished(self, key, networks, text):
        # Never the one LoRA whose name begins so (moss_skin).
        macro("krea.photo"), macro("moss.cat", family="moss")
        with pytest.raises(loras.LoraRefused, match="Choose a LoRA after"):
            loras.plan(key, text, networks=networks, history=ran("krea.photo"),
                       last_forge=loras.last_forge(key, ran("krea.photo")))

    def test_the_history_counts_one_lora_however_it_is_written(self):
        for text in ("@forge.lora.a.safetensors", "@.a.safetensors @0.5", "@.moss.a.safetensors"):
            assert mc_plus_history.used(text, ())[0] == ["forge.lora.a.safetensors"]
        assert mc_plus_history.used('@.krea."my look".safetensors', ())[0] == [
            'forge.lora."my look".safetensors']


class TestWhichMacro:
    @pytest.fixture(autouse=True)
    def here(self, cards):
        self.krea = macro("krea.photo")

    def plan(self, key, text, networks, history=(), **more):
        return goes(loras.plan(key, text, networks=networks, history=history,
                               last_forge=loras.last_forge(key, history), **more))

    def test_the_short_form_goes_where_the_long_one_does(self, key, networks):
        assert self.plan(key, "@.realism @0.8", networks, ran("krea.photo")) == [
            ("realism.safetensors", "krea.photo", 0.8)]

    def test_a_model_goes_to_its_own_macro_not_the_one_the_thread_is_on(self, key, networks):
        macro("moss.cat", family="moss")
        history = ran("moss.cat") + ran("krea.photo")
        macro("moss.dog", family="moss")
        assert self.plan(key, "@.moss.moss_skin and @.realism", networks, history) == [
            ("moss_skin.safetensors", "moss.cat", 0.5), ("realism.safetensors", "krea.photo", 0.5)]

    def test_in_a_thread_that_never_ran_it_your_one_macro_of_the_model(self, key, networks):
        macro("moss.cat", family="moss")
        assert self.plan(key, "@.moss.moss_skin", networks, ran("krea.photo")) == [
            ("moss_skin.safetensors", "moss.cat", 0.5)]

    def test_of_several_the_one_used_most_lately_else_it_asks(self, key, networks):
        macro("moss.cat", family="moss"), macro("moss.dog", family="moss")
        with pytest.raises(loras.LoraRefused) as said:
            self.plan(key, "@.moss.moss_skin", networks, ran("krea.photo"))
        assert str(said.value).startswith("Name the MOSS-Image macro the LoRA is for, such as @moss.")
        mc_plus_history.record(key, "@moss.dog a dog")
        assert self.plan(key, "@.moss.moss_skin", networks, ran("krea.photo")) == [
            ("moss_skin.safetensors", "moss.dog", 0.5)]

    def test_the_pin_when_it_is_that_model_s(self, key, networks):
        cat = macro("moss.cat", family="moss")
        macro("moss.dog", family="moss")
        assert self.plan(key, "@.moss.moss_skin", networks, ran("moss.dog"), pinned=cat)[0][1] == "moss.cat"
        assert self.plan(key, "@.moss.moss_skin", networks, ran("moss.dog"), pinned=self.krea)[0][1] == "moss.dog"

    def test_of_the_macros_named_only_that_model_s(self, key, networks):
        cat = macro("moss.cat", family="moss")
        assert self.plan(key, "@.moss.moss_skin", networks, named_records=[self.krea, cat])[0][1] == "moss.cat"
        with pytest.raises(loras.LoraRefused, match="is for a MOSS-Image macro, and this message names @krea"):
            self.plan(key, "@.moss.moss_skin", networks, named_records=[self.krea])

    def test_a_model_you_have_no_macro_of(self, key, networks):
        with pytest.raises(loras.LoraRefused, match="needs a MOSS-Image macro, and you have none"):
            self.plan(key, "@.moss.moss_skin", networks, ran("krea.photo"))

    def test_the_lora_still_has_to_be_that_model_s(self, key, networks):
        macro("moss.cat", family="moss")
        with pytest.raises(loras.LoraRefused, match="cannot go to @moss.cat"):
            self.plan(key, "@.moss.realism", networks, ran("krea.photo"))


class TestTheList:
    def test_it_is_the_model_s_whatever_the_thread_is_on(self, key, cards, folder):
        macro("krea.photo"), macro("moss.cat", family="moss")
        history = ran("krea.photo")
        plain = loras.offered(key, "@.", history, networks=cards, roots=[folder])
        assert names(plain["loras"]) == KREA_ONLY
        found = loras.offered(key, "@.moss.", history, networks=cards, roots=[folder], model="moss")
        assert names(found["loras"]) == MOSS_ONLY and found["for"][0]["name"] == "moss.cat"

    def test_where_send_would_ask_which_macro_it_still_lists(self, key, cards, folder):
        macro("moss.cat", family="moss"), macro("moss.dog", family="moss")
        found = loras.offered(key, "@.moss.", networks=cards, roots=[folder], model="moss")
        assert names(found["loras"]) == MOSS_ONLY
        assert found["for"] == [] and found["note"] == ""

    def test_with_no_macro_of_it_it_says_so(self, key, cards, folder):
        macro("krea.photo")
        found = loras.offered(key, "@.moss.", networks=cards, roots=[folder], model="moss")
        assert found["loras"] == [] and "you have none" in found["note"]

    def test_the_route_hands_the_model_over(self, key, cards, folder, monkeypatch):
        asked = {}
        monkeypatch.setattr(loras, "offered", lambda *args, **more: asked.update(more) or {
            "loras": [], "for": [], "note": ""})
        assert api.loras({"character": "Ada", "thread": "t1", "text": "@.moss.", "model": "moss"})[0] == 200
        assert asked == {"model": "moss"}


class TestTheReplyMakesIt:
    """A model named and no macro: that model's macro is what the message asks for."""

    def asks(self, key, text, history=(), **more):
        added = loras.plan(key, text, history=history, last_forge=loras.last_forge(key, history))
        return mc_plus.decide(key, list(history) + [you(text, added, **more)], "")

    def test_the_other_model_s_macro_is_called_over_the_pin(self, key, cards):
        macro("krea.photo"), macro("moss.cat", family="moss")
        mc_plus.set_state(key, pin="krea.photo")
        found = self.asks(key, "a cat at dusk @.moss.moss_skin @0.7", ran("krea.photo"))
        assert found["named"] == ["moss.cat"] and found["mentioned"] == ["moss.cat"]
        assert found["pinned"] == "" and found["check"] is False
        assert found["words"] == "a cat at dusk" and "@moss.cat" in found["guides"]

    def test_without_a_model_the_choice_stays_as_it_was(self, key, cards):
        macro("krea.photo"), macro("moss.cat", family="moss")
        found = self.asks(key, "a cat at dusk @.realism", ran("krea.photo"))
        assert found["named"] == [] and found["check"] is True

    def test_only_the_model_named_is_asked_for_and_only_the_macro_its_lora_went_to(self, key, cards):
        macro("krea.photo"), macro("moss.dog", family="moss"), macro("moss.cat", family="moss")
        history = ran("moss.cat") + ran("krea.photo")
        found = self.asks(key, "a cat @.realism and @.moss.moss_skin", history)
        assert found["named"] == ["moss.cat"]

    def test_what_it_added_before_stays_as_nothing_named_the_macro(self, key, cards):
        cat = macro("moss.cat", family="moss")
        history = []
        for text in ("one @.moss.moss_skin @0.7", "two @.moss.realistic_eyes @0.2"):
            history.append(you(text, loras.plan(key, text, history=history)))
        assert [(one["name"], one["weight"]) for one in loras.layer(key, history)[cat["id"]]] == [
            ("moss_skin", 0.7), ("realistic_eyes", 0.2)]

    def test_the_model_reads_what_it_did(self, key, cards):
        macro("moss.cat", family="moss")
        text = "a cat @.moss.moss_skin.safetensors @0.7"
        sent = loras.as_sent(key, [you(text, loras.plan(key, text))])
        assert sent[0].text == ("a cat [LoRA moss_skin.safetensors at 0.7, added to @moss.cat for "
                                "this conversation]")
