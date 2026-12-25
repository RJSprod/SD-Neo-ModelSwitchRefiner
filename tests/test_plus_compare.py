"""``@lora.compare``: two macros' LoRAs side by side in a reply, chosen from, applied and
run; and the Lora Viewer of a macro in a conversation.

2026-12-22, the user's words: "I want you to create a new tool for like LoRa compare ... I
need to attach two different macros that have the exact same base model. Maybe I do it by
having 2 different images, or I call the macro out exactly ... I should see a component
that comes back in the sub component of the reply that lets me choose which to keep and
apply to my current run. So I might want to keep all the LoRa of the first macro and 2 of
the LoRa from a image that contains a macro"; "so I can directly edit or add LoRA while
still in the conversation+ mode"; and of the mock, "Yes, build it like the mock".

The real conversation service, store and job runner; the model, Forge and Forge's LoRA
registry are stand-ins (test_plus_conversation, test_plus_jobs, test_plus_loras).
"""

from __future__ import annotations

import logging

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_plus
import mc_plus_api as api
import mc_plus_compare as compare
import mc_plus_history
import mc_plus_jobs as jobs
import mc_plus_loras as loras
import mc_plus_macros as macros
from prompt_master.chat.history import Message, compare_of
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, run, send,  # noqa: F401
                                    snapshot, store, thread)
from test_plus_jobs import Forge
from test_plus_loras import Networks, card

FILES = ["turbo.safetensors", "detail.safetensors", "film.safetensors", "neon.safetensors",
         "wet.safetensors", "wide.safetensors", "krea_skin.safetensors"]


@pytest.fixture(autouse=True)
def networks(store, monkeypatch, lora_root):
    import mc_lora_viewer

    folder = store / "Lora"
    folder.mkdir()
    found = Networks(folder, FILES)
    monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: found)
    monkeypatch.setattr(loras, "_roots", lambda: [folder])
    monkeypatch.setattr(loras, "_from_folders", lambda entry: "")
    monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "")
    monkeypatch.setattr(loras, "_panel_rules", lambda preset: None)
    monkeypatch.setattr(loras, "_held_by_another_preset", lambda entry, preset: "")
    return found


def weights(**given):
    return [{"name": name, "weight": weight} for name, weight in given.items()]


SHEET = [{"key": "size", "name": "Size", "value": "1024x1024", "type": "size"},
         {"key": "seed", "name": "Seed", "value": 7, "type": "int", "at": 31}]
"""What a snapshot's Size and Seed rows are, which a call may change."""


@pytest.fixture
def photo():
    return macro("moss.photo", family="moss", loras=weights(turbo=1.0, detail=0.5, film=0.7), sheet=SHEET)


@pytest.fixture
def city():
    return macro("moss.city", family="moss", loras=weights(turbo=1.0, detail=0.8, neon=0.65, wet=0.4))


@pytest.fixture
def forge(monkeypatch):
    return Forge(monkeypatch)


def submitted(conversation, text, operation_id="op-9", **extra):
    from test_conversation_service import envelope

    return service.submit(envelope("send", current(conversation), payload=dict({"text": text}, **extra),
                                   operation_id=operation_id))


def refused(conversation, text, **extra):
    outcome = submitted(conversation, text, **extra)
    assert outcome["ok"] is False
    return outcome["error"]["message"]


def yours(conversation):
    return [message for message in current(conversation).messages if message.role == "user"][-1]


def work():
    """The newest queued job run, and its result written into its reply."""
    job = jobs._next("forge")
    assert job is not None
    jobs._work(job)
    jobs.write_pending()
    return job


def made_by_city(plus, monkeypatch, forge, prompt="a street at night"):
    """``@image.N`` by @moss.city, as a reply made it."""
    Model(monkeypatch, reply=f'<macro name="moss.city">{prompt}</macro>')
    send(plus, "@moss.city a street", "op-city")
    return work()


def ask(plus, monkeypatch, text, operation_id="op-ask", reply="They share the speed LoRA.", **extra):
    model = Model(monkeypatch, reply=reply)
    send(plus, text, operation_id, **extra)
    return model


def use(plus, do="apply", **body):
    return api.lora_use(dict({"character": plus.character, "thread": plus.identifier, "do": do}, **body))


def shown(plus):
    """The compare the page draws in the newest reply."""
    return [view["lora_compare"] for view in snapshot(plus)["messages"] if view.get("lora_compare")][-1]


def names(row_list, side):
    return [(row["name"], row[side]) for row in row_list if row[side] is not None]


class TestReadingAMessage:
    @pytest.mark.parametrize("text, asks", [
        ("@lora.compare @moss.photo @image.7", True), ("(@lora.compare) those", True),
        ("@LORA.Compare them", True), ("@lora.compare.", True), ("me@lora.compare", False),
        ("@lora.compared", False), ("@lora.compare.new", False), ("@lora", False)])
    def test_it_is_read_as_a_name_and_nothing_else(self, text, asks):
        assert compare.names_in(text) is asks

    def test_every_prompt_says_what_it_did(self):
        assert compare.labelled("@lora.compare @moss.photo") == "[LoRA compare] @moss.photo"

    def test_it_counts_in_the_at_lists_history_and_a_macro_of_that_kind_of_name_does_too(self):
        assert mc_plus_history.used("@lora.compare @moss.photo @image.7", ["moss.photo"]) == (
            ["lora.compare", "moss.photo"], ["image.7"])
        assert mc_plus_history.used("@lora.mine", ["lora.mine"]) == (["lora.mine"], [])

    def test_no_new_macro_takes_its_word(self):
        with pytest.raises(macros.Refused):
            macro("lora.compare")


class TestTwoMacros:
    def test_each_lora_of_either_is_a_row_with_its_strength_on_each_side(self, plus, photo, city,
                                                                         monkeypatch):
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city what should I keep?")
        kept = yours(plus).compare
        assert (kept["a"]["word"], kept["b"]["word"]) == ("@moss.photo", "@moss.city")
        assert (kept["a"]["macro_id"], kept["b"]["macro_id"]) == (photo["id"], city["id"])
        assert [(row["name"], row["a"], row["b"]) for row in kept["rows"]] == [
            ("turbo", 1.0, 1.0), ("detail", 0.5, 0.8), ("film", 0.7, None), ("neon", None, 0.65),
            ("wet", None, 0.4)]
        assert kept["rows"][0]["file"] == "turbo.safetensors"

    def test_the_order_is_the_one_written(self, plus, photo, city, monkeypatch):
        ask(plus, monkeypatch, "keep the best of @moss.city and @moss.photo @lora.compare")
        assert yours(plus).compare["a"]["word"] == "@moss.city"

    def test_the_rows_both_have_come_first(self, networks):
        rows = compare.rows_of(weights(film=0.7, turbo=1.0), weights(neon=0.6, turbo=0.9), networks)
        assert [(row["name"], row["a"], row["b"]) for row in rows] == [
            ("turbo", 1.0, 0.9), ("film", 0.7, None), ("neon", None, 0.6)]

    def test_a_text_edit_and_a_reference_of_one_model_compare(self, plus, photo, monkeypatch):
        # "Moss image, ref, or edit. They all share the same base model."
        macro("moss.edit", target="img2img", family="moss", kind="edit", loras=weights(wide=0.3))
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.edit")
        assert yours(plus).compare["b"]["what"] == macros.kind_label("edit")

    def test_trigger_words_come_with_a_lora(self, plus, photo, city, monkeypatch, networks):
        card(networks, "film", **{"activation text": "film photo, soft light"})
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        assert yours(plus).compare["rows"][2]["words"] == ["film photo", "soft light"]

    def test_a_macro_is_compared_as_it_runs_here(self, plus, photo, city, monkeypatch):
        # Added by @forge.lora earlier in the conversation, and not taken off by naming it.
        Model(monkeypatch, reply="ok")
        send(plus, "@moss.photo with @forge.lora.wide @0.9", "op-0")
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        assert ("wide", 0.9) in names(yours(plus).compare["rows"], "a")
        assert loras.layer(key_of(plus), current(plus).messages)[photo["id"]] == [
            {"name": "wide", "file": "wide.safetensors", "weight": 0.9}]


class TestAPicture:
    def test_one_a_macro_made_is_that_run_and_its_macro(self, plus, photo, city, monkeypatch, forge):
        job = made_by_city(plus, monkeypatch, forge)
        # The macro changed since: the picture is what it ran with.
        macros.update(city["id"], {"loras": weights(wide=1.0)})
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
        side = yours(plus).compare["b"]
        assert side["word"] == "@image.1" and side["job"] == job["id"] and side["what"] == "By @moss.city"
        assert side["macro_id"] == city["id"]
        assert names(yours(plus).compare["rows"], "b") == [
            ("turbo", 1.0), ("detail", 0.8), ("neon", 0.65), ("wet", 0.4)]

    def test_a_picture_held_from_the_conversation_is_one_of_the_two(self, plus, photo, city,
                                                                    monkeypatch, forge):
        made_by_city(plus, monkeypatch, forge)
        ask(plus, monkeypatch, "@lora.compare @moss.photo", media=[{"kind": "image", "number": 1}])
        assert yours(plus).compare["b"]["word"] == "@image.1"

    def test_a_picture_named_and_held_is_one(self, plus, photo, city, monkeypatch, forge):
        made_by_city(plus, monkeypatch, forge)
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1",
            media=[{"kind": "image", "number": 1}])
        assert yours(plus).compare["b"]["word"] == "@image.1"

    def attach(self, plus, monkeypatch, store, networks, text, families="moss"):
        import mc_lora_viewer
        from test_plus_attached import png
        from test_plus_objects import INFOTEXT, Checkpoints, Generate, infotext_of

        networks.add("Fur.safetensors")
        Checkpoints(monkeypatch, store, family=families)
        monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: networks)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        monkeypatch.setattr("mc_plus_objects.family_of", lambda info, title: families)
        return ask(plus, monkeypatch, text, attachment=png(INFOTEXT))

    def test_one_attached_says_its_loras_in_its_settings(self, plus, photo, monkeypatch, store, networks):
        self.attach(plus, monkeypatch, store, networks, "@lora.compare @moss.photo")
        side = yours(plus).compare["b"]
        # The picture is a picture of the conversation from now on.
        assert side["word"] == "@image.1" and side["record"] == yours(plus).image_path
        assert side["macro"] == "object.info.attach.photo.png"
        assert names(yours(plus).compare["rows"], "b") == [("Fur", 0.7)]
        target = shown(plus)["targets"][1]
        assert target["temporary"] and target["word"] == "@image.1's settings" and target["runs"]

    def test_its_settings_named_and_it_attached_are_one(self, plus, photo, monkeypatch, store, networks):
        self.attach(plus, monkeypatch, store, networks,
                    "@lora.compare @moss.photo @object.info.attach.photo.png")
        assert yours(plus).compare["b"]["macro"] == "object.info.attach.photo.png"
        assert yours(plus).compare["b"]["record"] == yours(plus).image_path

    def test_one_with_no_settings_is_refused(self, plus, photo, monkeypatch):
        import mc_llm_attachment_staging as staging
        from test_plus_conversation import png

        Model(monkeypatch)
        staged = staging.stage(png(), "photo.png")
        assert refused(plus, "@lora.compare @moss.photo", attachment_token=staged.token) == (
            '"photo.png" holds no settings it was made with, so its LoRAs cannot be read.')
        assert len(current(plus).messages) == 2


class TestRefusedAtSend:
    def test_a_video_attached_and_a_picture_of_another_conversation_are_said(self, plus, photo):
        from types import SimpleNamespace

        clip = SimpleNamespace(name="clip.mp4", video=object(), info="", info_text="", token="t1")
        for given, said in (({"uploads": [clip]}, "What you attached is a video"),
                            ({"held": [{"kind": "video", "number": 1}]}, "What you attached is a video"),
                            ({"held": [{"kind": "image", "number": 1, "thread": "elsewhere"}]},
                             "A picture of another conversation cannot be compared here")):
            with pytest.raises(compare.CompareRefused, match=said):
                compare.plan(key_of(plus), "@lora.compare @moss.photo", **given)

    def test_two_models_are_refused_as_the_mock_says(self, plus, photo, monkeypatch):
        Model(monkeypatch)
        macro("krea.scene")
        assert refused(plus, "@lora.compare @moss.photo @krea.scene") == (
            "@krea.scene is Krea 2 and @moss.photo is MOSS-Image. Compare two of the same model.")
        assert len(current(plus).messages) == 2

    @pytest.mark.parametrize("text", ["@lora.compare", "@lora.compare @moss.photo",
                                      "@lora.compare @moss.photo @moss.photo"])
    def test_it_needs_two(self, plus, photo, monkeypatch, text):
        Model(monkeypatch)
        assert refused(plus, text) == compare.NEEDS_TWO

    def test_and_takes_no_more(self, plus, photo, city, monkeypatch):
        Model(monkeypatch)
        macro("moss.third", family="moss")
        assert refused(plus, "@lora.compare @moss.photo @moss.city @moss.third") == (
            "@lora.compare compares two at a time: this message names 3.")

    def test_a_wangp_macro_and_a_video_are_not_for_it(self, plus, photo, monkeypatch):
        Model(monkeypatch)
        macros.create(target="wangp", family="ltx23", kind="video", name="ltx.clip",
                      settings={"snapshot": {"model_type": "ltx23"}, "target": {"model": "ltx23"},
                                "model": "ltx23"})
        assert "@ltx.clip makes its videos in WanGP" in refused(plus, "@lora.compare @moss.photo @ltx.clip")
        assert "@video.1 is a video" in refused(plus, "@lora.compare @moss.photo @video.1",
                                                operation_id="op-10")

    def test_a_lora_to_add_goes_in_its_own_message(self, plus, photo, city, monkeypatch):
        Model(monkeypatch)
        assert refused(plus, "@lora.compare @moss.photo @moss.city @forge.lora.wide") == compare.WITH_LORAS

    def test_elsewhere_it_is_words(self, thread, photo, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@lora.compare @moss.photo")
        assert model.last_user() == "@lora.compare @moss.photo" and yours(thread).compare is None


class TestTheReply:
    def test_a_call_in_it_is_never_started_as_it_is_written(self, plus, photo, city, monkeypatch, forge):
        import mc_llm_sessions as sessions

        monkeypatch.setattr(sessions, "apart_from_images", lambda role="": True)
        seen = []
        from test_plus_chosen_guides import Model as Written

        model = Written(monkeypatch, ['<macro name="moss.photo">a cat</macro>', " There."],
                        between=lambda index: seen.append(dict(jobs._jobs)))
        send(plus, "@lora.compare @moss.photo @moss.city", "op-ask")
        assert model.replies and seen and not any(seen) and not jobs._jobs
        assert current(plus).messages[-1].text == "There."

    def test_the_model_is_told_both_and_to_answer_in_words(self, plus, photo, city, monkeypatch,
                                                           networks):
        card(networks, "neon", **{"activation text": "neon glow"})
        model = ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city which?")
        said = model.last_user()
        assert said.startswith("[LoRA compare] @moss.photo @moss.city which?\n")
        assert "A is @moss.photo; B is @moss.city. Both are MOSS-Image." in said
        assert "In both:\n- turbo: A at 1 and B at 1\n- detail: A at 0.5 and B at 0.8" in said
        assert "Only in A:\n- film: A at 0.7" in said
        assert "Only in B:\n- neon: B at 0.65 -- neon glow" in said
        assert "never call a macro in this reply" in said
        # Naming them brings no guide: nothing is made by this reply.
        assert "How to prompt" not in said

    def test_nothing_runs_from_it_whatever_the_model_writes(self, plus, photo, city, monkeypatch):
        mc_plus.set_state(key_of(plus), batch_count=3, pin="moss.photo")
        model = ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city",
                    reply='Keep the film. <macro name="moss.photo">a cat</macro>')
        reply = current(plus).messages[-1]
        assert reply.text == "Keep the film." and reply.versions == ["Keep the film."]
        assert not jobs._jobs and not model.checks and len(model.requests) == 1

    def test_a_reply_that_was_only_a_call_still_says_something(self, plus, photo, city, monkeypatch):
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city",
            reply='<macro name="moss.photo">a cat</macro>')
        assert current(plus).messages[-1].text == compare.WRITTEN

    def test_a_later_message_reads_neither_sides_loras(self, plus, photo, city, monkeypatch):
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        model = ask(plus, monkeypatch, "thanks", "op-2")
        wire = "\n".join(str(message["content"]) for message in model.requests[-1].messages[1:])
        assert "[LoRA compare] @moss.photo @moss.city" in wire and "Only in A" not in wire

    def test_a_model_that_sees_nothing_compares_a_picture_all_the_same(self, plus, photo, city,
                                                                       monkeypatch, forge):
        made_by_city(plus, monkeypatch, forge)
        monkeypatch.setattr(ops, "_sees", lambda: False)
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
        assert yours(plus).compare["b"]["word"] == "@image.1" and not yours(plus).image_path

    def test_written_again_it_is_a_compare_again(self, plus, photo, city, monkeypatch):
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        model = Model(monkeypatch, reply="Again, the film.")
        run("regenerate", current(plus), index=3, operation_id="op-again")
        assert "Only in A" in model.last_user() and not model.checks

    def test_the_page_draws_it_with_the_message_that_asked(self, plus, photo, city, monkeypatch, forge):
        made_by_city(plus, monkeypatch, forge)
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
        found = shown(plus)
        assert found["label"] == "MOSS-Image" and found["chosen"] is None
        assert found["a"]["what"] == "New image" and found["a"]["url"] == ""
        assert found["b"]["url"].endswith("/1?small=1")
        assert [target["word"] for target in found["targets"]] == ["@moss.photo", "@moss.city"]
        assert found["rows"][0]["url"].endswith("/plus/loras/picture?name=turbo.safetensors")

    def test_one_macro_on_both_sides_is_one_to_apply_to(self, plus, photo, monkeypatch, forge):
        Model(monkeypatch, reply='<macro name="moss.photo">a cat</macro>')
        send(plus, "@moss.photo a cat", "op-1")
        work()
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
        assert [target["macro"] for target in shown(plus)["targets"]] == ["moss.photo"]


CHOSEN = [{"name": "turbo", "weight": 1.0, "from": "a"}, {"name": "detail", "weight": 0.5, "from": "a"},
          {"name": "film", "weight": 0.7, "from": "a"}, {"name": "neon", "weight": 0.65, "from": "b"}]


class TestApplying:
    @pytest.fixture
    def asked(self, plus, photo, city, monkeypatch, forge):
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        return yours(plus).compare["id"]

    def next_run(self, plus, monkeypatch, forge, text="@moss.photo a cat", operation_id="op-run"):
        Model(monkeypatch, reply='<macro name="moss.photo">a cat</macro>')
        send(plus, text, operation_id)
        work()
        return {one["name"]: one["weight"] for one in forge.prepared[-1]["loras"]}

    def test_every_run_uses_exactly_those_and_naming_the_macro_again_keeps_them(
            self, plus, photo, asked, monkeypatch, forge):
        status, found = use(plus, macro=photo["id"], loras=CHOSEN[1:], compare=asked)
        assert status == 200 and found["said"] == "@moss.photo uses 3 LoRAs in this conversation now."
        assert found["ran"] is False
        assert self.next_run(plus, monkeypatch, forge) == {"detail": 0.5, "film": 0.7, "neon": 0.65}
        assert self.next_run(plus, monkeypatch, forge, operation_id="op-r2") == {
            "detail": 0.5, "film": 0.7, "neon": 0.65}
        # The macro itself is as it was, and so is it in every other conversation.
        assert macros.get("moss.photo")["loras"] == weights(turbo=1.0, detail=0.5, film=0.7)

    def test_one_named_twice_goes_once_and_a_compare_that_is_gone_is_said(self, plus, photo, asked):
        use(plus, macro=photo["id"], loras=CHOSEN[:1] + [{"name": "turbo", "weight": 0.2}], compare=asked)
        assert mc_plus.lora_set(key_of(plus), photo["id"])["loras"] == [
            {"name": "turbo", "file": "turbo.safetensors", "weight": 1.0}]
        status, found = use(plus, macro=photo["id"], loras=[], compare="c000000000000")
        assert status == 409 and found["error"]["message"] == (
            "The message that asked for that compare is gone.")
        assert len(mc_plus.lora_set(key_of(plus), photo["id"])["loras"]) == 1

    def test_none_at_all_is_a_choice(self, plus, photo, asked, monkeypatch, forge):
        assert use(plus, macro=photo["id"], loras=[], compare=asked)[1]["said"] == (
            "@moss.photo uses no LoRAs in this conversation now.")
        assert self.next_run(plus, monkeypatch, forge) == {}
        assert shown(plus)["chosen"]["state"] == "now"

    def test_a_lora_added_in_a_message_after_it_goes_on_top_until_the_macro_is_named(
            self, plus, photo, asked, monkeypatch, forge):
        use(plus, macro=photo["id"], loras=CHOSEN[:1], compare=asked)
        assert self.next_run(plus, monkeypatch, forge, "@moss.photo and @forge.lora.wide @0.3") == {
            "turbo": 1.0, "wide": 0.3}
        assert self.next_run(plus, monkeypatch, forge, "@moss.photo", "op-r2") == {"turbo": 1.0}

    def test_what_was_added_before_it_is_among_the_choice_and_not_twice(self, plus, photo, city,
                                                                        monkeypatch, forge):
        Model(monkeypatch, reply="ok")
        send(plus, "@moss.photo with @forge.lora.wide @0.9", "op-0")
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        use(plus, macro=photo["id"], loras=CHOSEN[:1], compare=yours(plus).compare["id"])
        assert loras.running(key_of(plus), photo, current(plus).messages) == weights(turbo=1.0)

    def test_its_own_are_put_back(self, plus, photo, asked, monkeypatch, forge):
        use(plus, macro=photo["id"], loras=CHOSEN[:1], compare=asked)
        assert shown(plus)["chosen"]["state"] == "now"
        status, found = use(plus, "own", macro=photo["id"], compare=asked)
        assert found["said"] == "@moss.photo uses its own 3 LoRAs again."
        assert shown(plus)["chosen"] is None
        assert self.next_run(plus, monkeypatch, forge) == {"turbo": 1.0, "detail": 0.5, "film": 0.7}

    def test_the_other_side_can_be_the_one_that_changes(self, plus, photo, city, asked):
        use(plus, macro=city["id"], loras=CHOSEN, compare=asked)
        assert mc_plus.lora_set(key_of(plus), photo["id"]) is None
        assert [one["name"] for one in mc_plus.lora_set(key_of(plus), city["id"])["loras"]] == [
            "turbo", "detail", "film", "neon"]
        assert shown(plus)["chosen"]["macro_id"] == city["id"]

    def test_a_later_choice_makes_an_earlier_reply_say_so(self, plus, photo, asked):
        use(plus, macro=photo["id"], loras=CHOSEN, compare=asked)
        use(plus, macro=photo["id"], loras=CHOSEN[:2])
        assert shown(plus)["chosen"]["state"] == "before"
        assert [one["name"] for one in shown(plus)["chosen"]["picks"]] == ["turbo", "detail", "film", "neon"]
        # Nor is the same LoRA at another strength.
        use(plus, macro=photo["id"], loras=[dict(CHOSEN[0], weight=0.9)] + CHOSEN[1:])
        assert shown(plus)["chosen"]["state"] == "before"
        # The same again, from anywhere, is what it says once more.
        use(plus, macro=photo["id"], loras=list(reversed(CHOSEN)))
        assert shown(plus)["chosen"]["state"] == "now"

    def test_what_cannot_be_is_said_and_changes_nothing(self, plus, photo, asked, networks):
        card(networks, "krea_skin", **{"sd version": "krea"})
        for raw, said in (([{"name": "nowhere", "weight": 1}], 'Forge has no LoRA named "nowhere"'),
                          ([{"name": "turbo", "weight": 11}], "a LoRA's strength is from -10 to 10."),
                          ([{"name": "turbo", "weight": "x"}], "a LoRA's strength is from -10 to 10."),
                          ([{"weight": 1}], "Those LoRAs could not be read."),
                          ("turbo", "Those LoRAs could not be read."),
                          ([{"name": "krea_skin", "weight": 1}],
                           "\"krea_skin.safetensors\" cannot go to @moss.photo, which makes its "
                           "pictures with MOSS-Image: its card's Preset is krea.")):
            status, found = use(plus, macro=photo["id"], loras=raw, compare=asked)
            assert status == 409 and said in found["error"]["message"]
        assert mc_plus.lora_set(key_of(plus), photo["id"]) is None

    def test_one_it_has_already_goes_whatever_its_card_says(self, plus, photo, asked, networks):
        card(networks, "film", **{"sd version": "krea"})
        assert use(plus, macro=photo["id"], loras=CHOSEN, compare=asked)[0] == 200

    def test_one_from_the_other_side_goes_whatever_its_card_says(self, plus, photo, asked, networks):
        card(networks, "neon", **{"sd version": "krea"})
        assert use(plus, macro=photo["id"], loras=CHOSEN, compare=asked)[0] == 200

    def test_only_in_a_conversation_plus_thread_and_only_a_forge_macro(self, plus, photo, asked):
        assert use(plus, macro="moss.gone", loras=[])[1]["error"]["message"] == "That macro is gone."
        assert use(plus, "nothing", macro=photo["id"])[0] == 400
        mc_plus.set_state(key_of(plus), on=False)
        assert use(plus, macro=photo["id"], loras=[])[0] == 409

    def test_a_branch_carries_it_and_goes_its_own_way(self, plus, photo, asked, monkeypatch):
        use(plus, macro=photo["id"], loras=CHOSEN, compare=asked)
        made = service.submit(__import__("test_conversation_service").envelope(
            "branch", current(plus), index=3, operation_id="op-branch"))
        there = mc_plus.lora_set(type(key_of(plus))(character="Ada", thread_id=made["resulting_conversation"]["thread_id"]),
                                 photo["id"])
        assert len(there["loras"]) == 4
        use(plus, "own", macro=photo["id"])
        assert mc_plus.lora_set(type(key_of(plus))(
            character="Ada", thread_id=made["resulting_conversation"]["thread_id"]), photo["id"]) is not None


class TestSaving:
    @pytest.fixture
    def asked(self, plus, photo, city, monkeypatch, forge):
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        return yours(plus).compare["id"]

    def test_into_the_macro_for_every_conversation(self, plus, photo, asked):
        use(plus, macro=photo["id"], loras=CHOSEN[:1], compare=asked)
        status, found = use(plus, "save", macro=photo["id"], loras=CHOSEN, compare=asked)
        assert found["said"] == "@moss.photo keeps 4 LoRAs now, in every conversation."
        assert macros.get("moss.photo")["loras"] == weights(turbo=1.0, detail=0.5, film=0.7, neon=0.65)
        # Its own now: nothing is left chosen for it here, and the reply says what it uses.
        assert mc_plus.lora_set(key_of(plus), photo["id"]) is None
        assert shown(plus)["chosen"]["state"] == "now"

    def test_as_a_new_macro_under_the_name_given_or_one_chosen(self, plus, photo, asked):
        status, found = use(plus, "new", macro=photo["id"], loras=CHOSEN, name="@Moss.Both", compare=asked)
        assert found["said"] == "Saved @moss.both, a new macro with 4 LoRAs."
        assert len(macros.get("moss.both")["loras"]) == 4 and len(macros.get("moss.photo")["loras"]) == 3
        assert use(plus, "new", macro=photo["id"], loras=CHOSEN)[1]["macro"] not in ("moss.photo", "moss.both")
        assert use(plus, "new", macro=photo["id"], loras=CHOSEN, name="moss.both")[0] == 409
        assert mc_plus.lora_set(key_of(plus), photo["id"]) is None

    def test_a_pictures_settings_are_no_macro_to_save_into(self, plus, photo, monkeypatch, store, networks):
        TestAPicture().attach(plus, monkeypatch, store, networks, "@lora.compare @moss.photo")
        compared = yours(plus).compare
        status, found = use(plus, "save", macro=compared["b"]["macro_id"], loras=[], compare=compared["id"])
        assert status == 409 and found["error"]["message"].endswith(
            "is a picture's settings, for this conversation alone: save them as a new macro.")
        assert use(plus, "new", macro=compared["b"]["macro_id"], loras=weights(film=0.4), name="moss.fur",
                   compare=compared["id"])[0] == 200
        assert macros.get("moss.fur")["loras"] == weights(film=0.4)

    def test_update_saves_what_was_chosen_since_the_last_run(self, plus, photo, asked, monkeypatch):
        Model(monkeypatch, reply='<macro name="moss.photo">a cat</macro>')
        send(plus, "@moss.photo a cat", "op-run")
        work()
        use(plus, macro=photo["id"], loras=CHOSEN[:1], compare=asked)
        status, found = api.lora_save({"character": "Ada", "thread": plus.identifier, "name": "moss.photo"})
        assert status == 200 and macros.get("moss.photo")["loras"] == weights(turbo=1.0)
        assert mc_plus.lora_set(key_of(plus), photo["id"]) is None

    def test_update_saves_the_last_run_when_it_is_the_newer(self, plus, photo, asked, monkeypatch):
        use(plus, macro=photo["id"], loras=CHOSEN[:2], compare=asked)
        Model(monkeypatch, reply='<macro name="moss.photo">a cat</macro>')
        send(plus, "@moss.photo with @forge.lora.wide @0.2", "op-run")
        work()
        send(plus, "@moss.photo again", "op-run2")
        api.lora_save({"character": "Ada", "thread": plus.identifier, "name": "moss.photo"})
        assert macros.get("moss.photo")["loras"] == weights(turbo=1.0, detail=0.5, wide=0.2)


class TestApplyAndRun:
    @pytest.fixture
    def asked(self, plus, photo, city, monkeypatch, forge):
        """@moss.photo ran once, @moss.city once, then the two compared."""
        Model(monkeypatch, reply='<macro name="moss.photo" size="1344x768">a woman by the sea</macro>')
        send(plus, "@moss.photo a woman, wide", "op-1")
        self.first = work()
        made_by_city(plus, monkeypatch, forge)
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.2")
        return yours(plus).compare["id"]

    def reply(self, plus):
        return current(plus).messages[-1]

    def test_its_last_prompt_and_seed_in_the_same_reply(self, plus, photo, asked, forge):
        status, found = use(plus, macro=photo["id"], loras=CHOSEN, compare=asked, run=True)
        assert found["ran"] is True and found["job"]["note"] == jobs.CHOSEN_LORAS
        assert '<macro name="moss.photo" size="1344x768">a woman by the sea</macro>' in self.reply(plus).text
        assert self.reply(plus).text.startswith("They share the speed LoRA.")
        job = work()
        assert {one["name"]: one["weight"] for one in forge.prepared[-1]["loras"]} == {
            "turbo": 1.0, "detail": 0.5, "film": 0.7, "neon": 0.65}
        assert job["seed"] == self.first["seed"] and job["size"]["width"] == self.first["size"]["width"]
        assert "[@image.3 made by @moss.photo]" in self.reply(plus).text
        view = snapshot(plus)["messages"][-1]
        assert view["plus_jobs"] == [job["id"]]

    def test_pressed_again_it_is_one_more_run_of_the_same_card(self, plus, photo, asked, forge):
        use(plus, macro=photo["id"], loras=CHOSEN, compare=asked, run=True)
        first = work()
        status, found = use(plus, macro=photo["id"], loras=CHOSEN[:1], compare=asked, run=True)
        second = work()
        assert self.reply(plus).text.count("<macro") == 1
        assert found["job"]["call"] == first["id"] and second["seed"] == first["seed"]
        assert [one["name"] for one in second["ran_loras"]] == ["turbo"]
        assert snapshot(plus)["messages"][-1]["plus_jobs"] == [first["id"], second["id"]]

    def test_the_pictures_own_macro_runs_the_pictures_prompt(self, plus, photo, city, asked, forge):
        use(plus, macro=photo["id"], loras=CHOSEN, compare=asked, run=True)
        work()
        use(plus, macro=city["id"], loras=CHOSEN, compare=asked, run=True)
        job = work()
        assert job["macro"] == "moss.city" and job["prompt"] == "a street at night"
        assert self.reply(plus).text.count("<macro") == 2 and job["step"] == 2
        assert "[@image.4 made by @moss.city]" in self.reply(plus).text

    def test_a_macro_that_never_ran_takes_the_other_pictures_prompt(self, plus, photo, city,
                                                                    monkeypatch, forge):
        made = made_by_city(plus, monkeypatch, forge)
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
        use(plus, macro=photo["id"], loras=CHOSEN, compare=yours(plus).compare["id"], run=True)
        job = work()
        assert job["macro"] == "moss.photo" and job["prompt"] == "a street at night"
        assert job["seed"] == made["seed"]

    def test_the_other_pictures_settings_do_not_come_with_its_prompt(self, plus, photo, monkeypatch, forge):
        macro("moss.city", family="moss", loras=weights(turbo=1.0), sheet=SHEET)
        Model(monkeypatch, reply='<macro name="moss.city" size="1344x768">a street</macro>')
        send(plus, "@moss.city a street, wide", "op-city")
        work()
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
        compared = yours(plus).compare
        assert compare.source_of(key_of(plus), photo, compared)["changes"] == {}
        # The macro whose picture it is keeps them.
        assert "size" in compare.source_of(key_of(plus), macros.get("moss.city"), compared)["changes"]

    def test_a_compared_picture_is_the_one_run_again_not_the_newest(self, plus, photo, city, monkeypatch,
                                                                     forge):
        Model(monkeypatch, reply='<macro name="moss.photo">a cat</macro>')
        send(plus, "@moss.photo a cat", "op-1")
        work()
        Model(monkeypatch, reply='<macro name="moss.photo">a dog</macro>')
        send(plus, "@moss.photo a dog", "op-2")
        work()
        ask(plus, monkeypatch, "@lora.compare @image.1 @moss.city")
        use(plus, macro=photo["id"], loras=CHOSEN, compare=yours(plus).compare["id"], run=True)
        assert work()["prompt"] == "a cat"

    def test_a_macro_that_needs_a_picture_waits_for_one(self, plus, photo, city, monkeypatch, forge):
        reference = macro("moss.ref", family="moss", kind="ref", loras=weights(wide=0.3))
        made_by_city(plus, monkeypatch, forge)
        ask(plus, monkeypatch, "@lora.compare @moss.ref @image.1")
        assert compare.source_of(key_of(plus), reference, yours(plus).compare) is None
        assert [target["runs"] for target in shown(plus)["targets"]] == [False, True]
        status, found = use(plus, macro=reference["id"], loras=[], compare=yours(plus).compare["id"], run=True)
        assert status == 200 and found["ran"] is False and "nothing here to run again yet" in found["said"]
        # Once it has run on one, it runs on that one again.
        Model(monkeypatch, reply='<macro name="moss.ref" picture="@image.1">running</macro>')
        send(plus, "@moss.ref running, of @image.1", "op-ref")
        work()
        assert compare.source_of(key_of(plus), reference, yours(plus).compare or None)["inputs"] == {
            "picture": "@image.1"}

    def test_the_prompt_is_the_same_to_the_letter(self, plus, photo, asked):
        # A reply keeps no "<" of a prompt's: the run does.
        made = jobs.add_run(key_of(plus), photo, len(current(plus).messages) - 1, {"prompt": "a cat <3"})
        assert jobs.get(made["id"])["prompt"] == "a cat <3" and "a cat \u20393" in self.reply(plus).text

    def test_again_on_such_a_run_draws_a_new_seed(self, plus, photo, asked, forge):
        use(plus, macro=photo["id"], loras=CHOSEN, compare=asked, run=True)
        kept = work()
        assert kept["seed"] == self.first["seed"]
        jobs.again(kept["id"], thread=plus.identifier)
        again = work()
        assert again["seed"] != kept["seed"] and "seed_kept" not in again

    def test_in_a_branch_it_runs_what_the_copied_reply_shows(self, plus, photo, asked, forge):
        made = service.submit(__import__("test_conversation_service").envelope(
            "branch", current(plus), index=len(current(plus).messages) - 1, operation_id="op-branch"))
        there = made["resulting_conversation"]["thread_id"]
        status, found = api.lora_use({"character": plus.character, "thread": there, "do": "apply",
                                      "macro": photo["id"], "loras": CHOSEN[:1], "run": True})
        assert found["ran"] is True and work()["prompt"] == "a woman by the sea"

    def test_with_no_prompt_anywhere_it_is_applied_and_says_so(self, plus, photo, city, monkeypatch):
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        assert [target["runs"] for target in shown(plus)["targets"]] == [False, False]
        status, found = use(plus, macro=photo["id"], loras=CHOSEN, compare=yours(plus).compare["id"], run=True)
        assert status == 200 and found["ran"] is False
        assert found["said"] == ("Applied, and not run: @moss.photo has nothing here to run again yet. Ask "
                                 "for a picture with it.")
        assert mc_plus.lora_set(key_of(plus), photo["id"]) is not None

    def test_an_edit_keeps_the_pictures_it_edited_not_the_ones_compared(self, plus, city, monkeypatch,
                                                                         forge):
        edit = macro("moss.edit", target="img2img", family="moss", kind="edit", loras=weights(wide=0.3))
        made_by_city(plus, monkeypatch, forge)
        Model(monkeypatch, reply='<macro name="moss.edit" picture="@output.last">at dusk</macro>')
        send(plus, "@moss.edit at dusk", "op-edit")
        work()
        ask(plus, monkeypatch, "@lora.compare @moss.edit @image.1", attachment=b"")
        use(plus, macro=edit["id"], loras=[], compare=yours(plus).compare["id"], run=True)
        job = work()
        # "@output.last" was @image.1 when it ran, and is not the newest any more.
        assert job["inputs"] == {"picture": "@image.1"} and 'picture="@image.1"' in self.reply(plus).text
        jobs.again(job["id"], thread=plus.identifier)
        assert work()["inputs"] == {"picture": "@image.1"}

    def test_a_layout_goes_as_the_layout_it_was(self, plus, photo, city, monkeypatch, forge):
        layout = '{"caption": "a street", "boxes": [{"box": [0, 0, 500, 500], "caption": "a car"}]}'
        monkeypatch.setattr("mc_plus_layout.read", lambda prompt: {"caption": "a street", "items": []}
                            if str(prompt).startswith("{") else None)
        made_by_city(plus, monkeypatch, forge, prompt=layout)
        ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
        source = compare.source_of(key_of(plus), photo, yours(plus).compare)
        assert source["bbox"] is True and source["prompt"] == layout
        edit = macro("moss.edit", target="img2img", family="moss", kind="edit")
        monkeypatch.setattr("mc_plus_layout.described", lambda draft: "a street, in words")
        assert compare.source_of(key_of(plus), edit, yours(plus).compare)["prompt"] == "a street, in words"

    def test_a_card_of_a_reply_from_before_runs_again_with_them_too(self, plus, photo, asked, forge):
        use(plus, macro=photo["id"], loras=CHOSEN[:1], compare=asked)
        jobs.again(self.first["id"], thread=plus.identifier)
        assert work()["ran_loras"] == weights(turbo=1.0)
        use(plus, "own", macro=photo["id"])
        newest = max(jobs._jobs.values(), key=lambda job: job["created"])
        jobs.again(newest["id"], thread=plus.identifier)
        again = work()
        assert again["ran_loras"] == weights(turbo=1.0, detail=0.5, film=0.7)
        assert again["seed"] != self.first["seed"] and "seed_kept" not in again

    def test_from_a_card_it_runs_on_that_card(self, plus, photo, asked, forge):
        status, found = use(plus, macro=photo["id"], loras=CHOSEN[:1], run=True, job=self.first["id"])
        job = work()
        assert found["job"]["call"] == self.first["id"] and job["seed"] == self.first["seed"]

    def test_from_the_bar_it_runs_on_the_newest_runs_card(self, plus, photo, asked, forge):
        status, found = use(plus, macro=photo["id"], loras=CHOSEN[:1], run=True)
        assert found["job"]["call"] == self.first["id"]

    def test_while_a_reply_is_written_it_is_applied_and_not_run(self, plus, photo, asked, monkeypatch):
        import mc_llm_conversation_store as store_module

        def busy(*given, **more):
            raise store_module.ThreadBusy("busy")

        monkeypatch.setattr(store_module, "transaction", busy)
        status, found = use(plus, macro=photo["id"], loras=CHOSEN, compare=asked, run=True)
        assert status == 200 and found["said"] == (
            "Applied, and not run: A reply is being written in this conversation. Press again when it "
            "is done.")

    def test_one_waiting_for_run_takes_them_when_it_runs(self, plus, photo, monkeypatch, forge):
        mc_plus.set_state(key_of(plus), ask_first=True)
        Model(monkeypatch, reply='<macro name="moss.photo">a cat</macro>')
        send(plus, "a cat please", "op-1")
        waiting = next(iter(jobs._jobs.values()))
        assert waiting["state"] == jobs.PROPOSED
        use(plus, macro=photo["id"], loras=CHOSEN[:1])
        jobs.run(waiting["id"])
        assert work()["ran_loras"] == weights(turbo=1.0)


class TestTheViewer:
    def read(self, plus, macro):
        return api.lora_macro({"character": "Ada", "thread": plus.identifier, "macro": macro})

    def test_it_lists_what_the_macro_runs_with_here_and_whose_each_is(self, plus, photo, monkeypatch,
                                                                      networks):
        card(networks, "wide", **{"activation text": "wide angle"})
        Model(monkeypatch, reply="ok")
        send(plus, "@moss.photo with @forge.lora.wide @0.55")
        status, found = self.read(plus, "moss.photo")
        assert [(one["name"], one["weight"], one["from"]) for one in found["loras"]] == [
            ("turbo", 1.0, "macro"), ("detail", 0.5, "macro"), ("film", 0.7, "macro"), ("wide", 0.55, "added")]
        assert found["loras"][3]["words"] == ["wide angle"]
        assert [one["name"] for one in found["own"]] == ["turbo", "detail", "film"]
        assert found["runs"] is False and found["chosen"] is False and found["label"] == "MOSS-Image"

    def test_its_add_box_offers_what_its_model_loads_alone(self, plus, photo, networks):
        card(networks, "krea_skin", **{"sd version": "krea"})
        found = self.read(plus, photo["id"])[1]
        assert "krea_skin" not in [one["name"] for one in found["fits"]]
        (wide,) = [one for one in found["fits"] if one["name"] == "wide"]
        assert wide == {"name": "wide", "tag": "wide", "file": "wide.safetensors",
                        "url": "/model-chain/conversation/v2/plus/loras/picture?name=wide.safetensors"}

    def test_a_macro_that_is_gone_is_said(self, plus):
        assert self.read(plus, "moss.gone")[0] == 409

    def test_the_bar_says_the_macro_in_use_and_how_many(self, plus, photo, city, monkeypatch, forge):
        assert snapshot(plus)["plus"]["loras"] is None
        made_by_city(plus, monkeypatch, forge)
        assert snapshot(plus)["plus"]["loras"] == {"macro": "moss.city", "macro_id": city["id"], "count": 4,
                                                   "chosen": False}
        mc_plus.set_state(key_of(plus), pin="moss.photo")
        use(plus, macro=photo["id"], loras=CHOSEN[:1])
        assert snapshot(plus)["plus"]["loras"] == {"macro": "moss.photo", "macro_id": photo["id"],
                                                   "count": 1, "chosen": True}

    def test_asked_about_its_loras_the_model_is_told_what_it_runs_with_here(self, plus, photo):
        use(plus, macro=photo["id"], loras=CHOSEN[:1])
        said = mc_plus.data_lines(macros.get("moss.photo"), key_of(plus), {"loras"}, current(plus).messages)
        assert said == ["Its LoRAs: turbo at 1.0."]


class TestThePagesList:
    def offered(self, plus, text, **more):
        return api.lora_compare(dict({"character": "Ada", "thread": plus.identifier, "text": text}, **more))[1]

    def test_everything_of_forges_until_one_is_named(self, plus, photo, monkeypatch):
        macro("krea.scene")
        found = self.offered(plus, "@lora.compare ")
        assert found["with"] == "" and {one["name"] for one in found["items"]} == {"moss.photo", "krea.scene"}

    def test_then_only_what_shares_its_model(self, plus, photo, city, monkeypatch, forge):
        macro("krea.scene")
        made_by_city(plus, monkeypatch, forge)
        Model(monkeypatch, reply='<macro name="krea.scene">a hill</macro>')
        send(plus, "@krea.scene a hill", "op-krea")
        work()
        assert {one["name"] for one in self.offered(plus, "@lora.compare ")["items"]} >= {"image.1", "image.2"}
        found = self.offered(plus, "@lora.compare @moss.photo ")
        assert found["with"] == "@moss.photo" and found["label"] == "MOSS-Image" and not found["full"]
        assert [(one["name"], one["detail"]) for one in found["items"]] == [
            ("moss.city", "New image, 4 LoRAs"), ("image.1", "By @moss.city, 4 LoRAs")]
        assert found["items"][1]["url"].endswith("?small=1")

    def test_a_picture_first_says_whose_model_it_is(self, plus, photo, city, monkeypatch, forge):
        macro("krea.scene")
        made_by_city(plus, monkeypatch, forge)
        found = self.offered(plus, "@lora.compare @image.1 ")
        assert found["with"] == "@image.1"
        assert {one["name"] for one in found["items"]} == {"moss.photo", "moss.city"}

    def test_nothing_more_once_two_are_named(self, plus, photo, city):
        assert self.offered(plus, "@lora.compare @moss.photo @moss.city ")["full"] is True


class TestKept:
    GOOD = {"id": "c0123456789ab", "family": "moss",
            "a": {"kind": "macro", "word": "@a", "macro_id": "m1"},
            "b": {"kind": "picture", "word": "@image.1", "macro_id": "m2"},
            "rows": [{"name": "x", "a": 1, "b": None}]}

    def test_a_message_keeps_it_through_its_file(self):
        message = Message(role="user", versions=["hi"], compare=self.GOOD)
        assert Message.from_dict(message.to_dict()).compare == compare_of(self.GOOD)
        assert "compare" not in Message(role="user", versions=["hi"]).to_dict()

    @pytest.mark.parametrize("change", [
        {"id": "../x"}, {"a": None}, {"b": {"kind": "video", "macro_id": "m2"}},
        {"a": {"kind": "macro", "macro_id": ""}}])
    def test_one_damaged_is_none(self, change):
        assert compare_of(dict(self.GOOD, **change)) is None

    def test_a_row_with_no_strength_in_range_is_left_out(self):
        rows = [{"name": "x", "a": 1}, {"name": "y", "a": 99}, {"name": "", "a": 1}, {"name": "z", "b": True}]
        assert [row["name"] for row in compare_of(dict(self.GOOD, rows=rows))["rows"]] == ["x"]

    def test_an_edited_message_compares_what_it_says_now(self, plus, photo, city, monkeypatch, forge):
        macro("moss.third", family="moss", loras=weights(wide=1.0))
        ask(plus, monkeypatch, "@lora.compare @moss.photo @moss.city")
        Model(monkeypatch, reply="ok")

        def edited(text, operation_id):
            made = run("resend_from_user", current(plus), index=2, operation_id=operation_id,
                       payload={"text": text})["resulting_conversation"]["thread_id"]
            return service.store_module.read(service.chats(), type(key_of(plus))(
                character="Ada", thread_id=made))[0].messages[2]

        assert edited("@lora.compare @moss.photo @moss.third", "op-e1").compare["b"]["word"] == "@moss.third"
        assert edited("never mind", "op-e2").compare is None

    def test_an_edit_in_a_branch_compares_too_its_pictures_with_it(self, plus, photo, city, monkeypatch,
                                                                    forge):
        made_by_city(plus, monkeypatch, forge)
        ask(plus, monkeypatch, "@lora.compare @moss.photo", media=[{"kind": "image", "number": 1}])
        Model(monkeypatch, reply="ok")
        outcome = run("resend_from_user", current(plus), index=4, operation_id="op-e1",
                      payload={"text": "@lora.compare it with @moss.photo please"})
        found, _ = service.store_module.read(service.chats(), type(key_of(plus))(
            character="Ada", thread_id=outcome["resulting_conversation"]["thread_id"]))
        assert found.messages[4].compare["b"]["word"] == "@image.1"
        # Its new words name two: the picture it has is not a third, and they are the two.
        outcome = run("resend_from_user", current(plus), index=4, operation_id="op-e2",
                      payload={"text": "@lora.compare @moss.city @moss.photo"})
        found, _ = service.store_module.read(service.chats(), type(key_of(plus))(
            character="Ada", thread_id=outcome["resulting_conversation"]["thread_id"]))
        assert [found.messages[4].compare[side]["word"] for side in ("a", "b")] == ["@moss.city", "@moss.photo"]

    def test_no_log_line_names_a_macro_a_lora_or_a_prompt(self, plus, photo, city, monkeypatch, forge,
                                                          caplog):
        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            made_by_city(plus, monkeypatch, forge, prompt="a secret street")
            ask(plus, monkeypatch, "@lora.compare @moss.photo @image.1")
            use(plus, macro=photo["id"], loras=CHOSEN, compare=yours(plus).compare["id"], run=True)
            work()
            use(plus, "new", macro=photo["id"], loras=CHOSEN, name="moss.both")
            use(plus, "save", macro=photo["id"], loras=CHOSEN)
            use(plus, "own", macro=photo["id"])
        lines = "\n".join(record.getMessage() for record in caplog.records)
        for word in ("moss.photo", "moss.city", "moss.both", "secret", "neon", "film.safetensors"):
            assert word not in lines
