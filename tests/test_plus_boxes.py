"""``@bbox``: a picture's boxes opened in a reply, moved by hand, a new one described by the
model from your prompt for it, applied to the next message and run.

2026-12-28, the user's words: "if that image was made with a box prompt, I can visualize and
directly move around the box ! It would them have an apply and generate button"; "option to
lock or group in the editor (I don't think it needs to impact the prompt if I group ...)";
"I can drop a box prompt and the LLM has to come up with a box description that matches the
detail and style of others and them create the new composite prompt when want to generate";
"I would like to have to provide an input prompt for every new bbox I draw that the model
will then create its own replacement in an attempt to match style of others".

The real conversation service, store and job runner; the model and Forge are stand-ins.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import time

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_api as api
import mc_plus_boxes as boxes
import mc_plus_history
import mc_plus_jobs as jobs
import mc_plus_layout as layouts
import mc_plus_macros as macros
from prompt_master.chat.history import Message, boxes_of
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, run, send,  # noqa: F401
                                    snapshot, store, thread)
from test_plus_jobs import Forge

NUMBERS = itertools.count()
LAYOUT = {"caption": "A woman beside a red car on the left of a wet street at night, film photo",
          "background": "neon shop fronts in the rain",
          "items": [
              {"label": "character", "person": 1, "caption": "a woman in a long green coat, wet hair, calm",
               "box": [100, 200, 400, 950]},
              {"label": "character", "person": 1, "part": "head", "caption": "short dark hair, looking left",
               "box": [200, 200, 300, 320]},
              {"label": "object", "caption": "a red saloon car, rain on its bonnet, headlights on",
               "box": [450, 500, 950, 900]},
              {"label": "text", "caption": "pink neon tubing", "text": "OPEN", "box": [600, 50, 800, 150]}]}


@pytest.fixture
def photo():
    return macro("krea.photo")


@pytest.fixture
def forge(monkeypatch):
    return Forge(monkeypatch)


def work(job_id=None):
    job = jobs._next("forge")
    assert job is not None
    jobs._work(job)
    jobs.write_pending()
    return job


@pytest.fixture
def made(plus, photo, monkeypatch, forge):
    """``@image.1``, made from :data:`LAYOUT` by @krea.photo."""
    mc_plus.set_state(key_of(plus), bbox=True)
    Model(monkeypatch, reply=f'<macro name="krea.photo">{json.dumps(LAYOUT)}</macro>')
    send(plus, "@krea.photo a street", "op-made")
    job = work()
    assert job["outputs"][0]["number"] == 1
    mc_plus.set_state(key_of(plus), bbox=False)
    return job


def refused(conversation, text, **extra):
    from test_conversation_service import envelope

    outcome = service.submit(envelope("send", current(conversation), payload=dict({"text": text}, **extra),
                                      operation_id=f"op-no-{next(NUMBERS)}"))
    assert outcome["ok"] is False
    return outcome["error"]["message"]


def ask(plus, monkeypatch, text="@bbox @image.1", reply="A quiet street.", operation_id="op-ask", **extra):
    model = Model(monkeypatch, reply=reply)
    send(plus, text, operation_id, **extra)
    return model


def shown(plus):
    return [view["boxes"] for view in snapshot(plus)["messages"] if view.get("boxes")][-1]


def press(plus, do, edit=None, **more):
    return api.boxes(dict({"character": plus.character, "thread": plus.identifier, "do": do,
                           "id": shown(plus)["id"], "edit": edit}, **more))


def new_box(**fields):
    return dict({"id": "n1", "label": "object", "caption": "", "text": "", "person": 0, "part": "",
                 "box": [20, 700, 90, 900], "locked": False, "group": "", "new": True,
                 "words": "a black cat"}, **fields)


class Writer:
    """The model asked for boxes: what it is asked, and its answer."""

    def __init__(self, monkeypatch, *answers):
        self.requests, self.answers = [], list(answers)
        monkeypatch.setattr(sessions, "conversation", self.conversation)

    def conversation(self, request, cancel):
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, tuple):
            yield sessions.Event(sessions.FAILED, answer[0])
            return
        yield sessions.Event(sessions.DONE, answer if isinstance(answer, str) else json.dumps(answer))

    @property
    def asked(self):
        return self.requests[-1].messages[-1]["content"]


class TestReadingAMessage:
    @pytest.mark.parametrize("text, asks", [
        ("@bbox @image.7", True), ("(@BBOX) it", True), ("@bbox.", True), ("me@bbox", False),
        ("@bboxes", False), ("@bbox.new", False), ("bbox", False)])
    def test_it_is_a_name_and_nothing_else(self, text, asks):
        assert boxes.names_in(text) is asks

    def test_its_picture_its_macro_and_its_layout_are_kept_with_the_message(self, plus, photo, made,
                                                                             monkeypatch):
        ask(plus, monkeypatch)
        kept = [message for message in current(plus).messages if message.role == "user"][-1].boxes
        assert (kept["word"], kept["job"], kept["macro_id"]) == ("@image.1", made["id"], photo["id"])
        assert [item["box"] for item in kept["layout"]["items"]] == [item["box"] for item in LAYOUT["items"]]
        assert (kept["width"], kept["height"]) == (made["size"]["width"], made["size"]["height"]) \
            if made["size"] else kept["width"] > 0

    def test_with_no_picture_it_is_the_newest_one_made_from_boxes(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch, "@bbox")
        assert shown(plus)["word"] == "@image.1"

    def test_with_none_here_it_says_how_to_name_one(self, plus, photo):
        assert refused(plus, "@bbox") == boxes.NO_PICTURE

    def test_a_picture_made_from_words_has_none(self, plus, photo, monkeypatch, forge):
        Model(monkeypatch, reply='<macro name="krea.photo">a cat</macro>')
        send(plus, "@krea.photo a cat", "op-words")
        work()
        assert refused(plus, "@bbox @image.1") == boxes.NO_BOXES.format(word="@image.1")

    def test_the_macro_named_beside_it_runs_them_whatever_made_it(self, plus, photo, made, monkeypatch):
        other = macro("moss.street", family="moss")
        ask(plus, monkeypatch, "@bbox @image.1 @moss.street")
        assert (shown(plus)["macro"], shown(plus)["label"]) == ("@moss.street", "MOSS-Image")
        assert boxes._found(current(plus).messages, shown(plus)["id"])[1]["macro_id"] == other["id"]

    def test_a_macro_whose_model_reads_no_boxes_is_refused(self, plus, photo, made):
        macro("sdxl.street", family="sdxl")
        assert refused(plus, "@bbox @image.1 @sdxl.street") == boxes.NOT_FOR.format(name="sdxl.street")

    def test_two_pictures_two_macros_a_video_and_another_tool_are_refused(self, plus, photo, made):
        macro("moss.street", family="moss")
        key = key_of(plus)
        mc_plus.number_pictures(key, ["a.png"])
        assert refused(plus, "@bbox @image.1 @image.2") == boxes.TOO_MANY.format(count=2)
        assert refused(plus, "@bbox @image.1 @krea.photo @moss.street") == boxes.TWO_MACROS.format(count=2)
        assert refused(plus, "@bbox @video.1") == boxes.A_VIDEO.format(word="@video.1")
        assert refused(plus, "@bbox @image.1 @lora.compare") == boxes.WITH_OTHERS

    def test_one_attached_opens_the_boxes_its_own_settings_hold(self, plus, monkeypatch, store, tmp_path):
        from test_plus_attached import png
        from test_plus_objects import Checkpoints, Generate, infotext_of

        prompt = layouts.prompt_for("krea2", LAYOUT, 1344, 768)
        Checkpoints(monkeypatch, store, family="krea2")
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        monkeypatch.setattr("mc_plus_objects.family_of", lambda info, title: "krea2")
        text = (f"{prompt}\nSteps: 8, Sampler: Euler, CFG scale: 1, Seed: 77, Size: 1344x768, "
                "Model hash: abc, Model: krea")
        ask(plus, monkeypatch, "@bbox", attachment=png(text))
        opened = shown(plus)
        assert opened["word"] == "@image.1"
        assert [one["box"] for one in opened["base"]["items"]] == [one["box"] for one in LAYOUT["items"]]

    def test_a_picture_held_from_another_conversation_is_not_opened_here(self, plus, photo, made):
        held = [{"kind": "image", "number": 1, "thread": "20260101-000000-abcdef"}]
        assert refused(plus, "@bbox", media=held) == boxes.ELSEWHERE

    def test_a_plain_thread_reads_it_as_a_word(self, thread, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "what is @bbox")
        assert "what is @bbox" in model.last_user()

    def test_no_new_macro_takes_its_word_and_the_history_counts_it(self):
        with pytest.raises(macros.Refused):
            macro("bbox")
        assert mc_plus_history.used("@bbox @image.7", []) == (["bbox"], ["image.7"])

    def test_a_damaged_record_is_none_and_a_whole_one_comes_back(self):
        whole = {"id": "x0123456789ab", "word": "@image.1", "record": "r", "job": "", "macro": "m",
                 "macro_id": "m1", "family": "krea2", "width": 10, "height": 20, "layout": LAYOUT}
        read = Message.from_dict(json.loads(json.dumps(Message(role="user", versions=["x"], boxes=whole).to_dict())))
        assert read.boxes == whole
        for broken in (dict(whole, id="x1"), dict(whole, macro_id=""), dict(whole, layout={"items": []}),
                       dict(whole, layout={"items": [dict(LAYOUT["items"][0], box=[5, 0, 5, 9])]})):
            assert boxes_of(broken) is None


class TestALayoutReadBack:
    """A picture's own settings hold the finished prompt its model read."""

    @pytest.mark.parametrize("family", ["krea2", "moss"])
    def test_both_models_finished_prompts_give_their_boxes_back(self, family):
        whole = layouts.read(json.dumps(LAYOUT))
        found = layouts.made(layouts.prompt_for(family, whole, 1344, 768), 1344, 768)
        assert [(one["label"], one["caption"], one.get("part"), one.get("person"), one.get("text"))
                for one in found["items"]] == [
            (one["label"], one["caption"], one.get("part"), one.get("person"), one.get("text"))
            for one in LAYOUT["items"]]
        for one, other in zip(found["items"], LAYOUT["items"]):
            assert all(abs(a - b) <= 2 for a, b in zip(one["box"], other["box"]))
        assert found["background"] == LAYOUT["background"]
        assert found["caption"].rstrip(".") == LAYOUT["caption"]

    def test_words_and_a_layout_with_no_box_are_none(self):
        assert layouts.made("a cat on a roof") is None
        assert layouts.made('{"caption": "a cat"}') is None
        assert layouts.made(layouts.prompt_for("moss", layouts.read(json.dumps(LAYOUT)), 1344, 768)) is None


class TestTheReply:
    def test_nothing_but_names_is_answered_without_the_model(self, plus, photo, made, monkeypatch):
        model = ask(plus, monkeypatch)
        assert model.requests == [] and model.checks == []
        assert snapshot(plus)["messages"][-1]["text"] == boxes.canned(
            {"word": "@image.1", "layout": LAYOUT})

    def test_with_words_the_character_answers_and_runs_nothing(self, plus, photo, made, monkeypatch):
        model = ask(plus, monkeypatch, "@bbox @image.1 is she too low?",
                    reply='A little.\n\n<macro name="krea.photo">a cat</macro>')
        assert "[Boxes]" in model.last_user() and "@bbox" not in model.last_user()
        assert '"box": [100, 200, 400, 950]' in model.last_user()
        assert snapshot(plus)["messages"][-1]["text"] == "A little."
        assert not snapshot(plus)["messages"][-1].get("plus_jobs") and model.checks == []

    def test_the_editor_has_every_box_a_person_with_their_parts_in_one_group(self, plus, photo, made,
                                                                              monkeypatch):
        ask(plus, monkeypatch)
        found = shown(plus)
        assert [(one["id"], one["group"], one["locked"], one["new"]) for one in found["base"]["items"]] == [
            ("b1", "p1", False, False), ("b2", "p1", False, False), ("b3", "", False, False),
            ("b4", "", False, False)]
        assert found["pictures"][0]["url"].startswith("/model-chain/conversation/v2/plus/output/")
        assert (found["edit"], found["applied"], found["macro"]) == (None, False, "@krea.photo")


class TestAnEdit:
    def edit(self, **changes):
        return dict(boxes.edit_of(LAYOUT), **changes)

    def test_locks_and_groups_never_reach_the_prompt(self):
        edit = self.edit()
        edit["items"][2].update(locked=True, group="g9")
        read = boxes.read(edit)
        assert read["items"][2]["locked"] is True and read["items"][2]["group"] == "g9"
        assert boxes.layout_of(read) == LAYOUT

    def test_a_new_box_needs_a_prompt(self):
        edit = self.edit()
        edit["items"].append(new_box(words="  "))
        with pytest.raises(boxes.BoxesRefused, match="needs a prompt"):
            boxes.read(edit)

    @pytest.mark.parametrize("broken", [None, {}, {"items": [{"id": "b1", "box": [1, 2, 1, 4]}]},
                                        {"items": [new_box(id="../x")]}, {"items": [new_box(), new_box()]}])
    def test_what_cannot_be_read_is_refused(self, broken):
        with pytest.raises(boxes.BoxesRefused):
            boxes.read(broken)

    def test_no_boxes_and_too_many_are_refused(self):
        with pytest.raises(boxes.BoxesRefused, match="no boxes left"):
            boxes.read({"items": []})
        with pytest.raises(boxes.BoxesRefused, match="at most 24"):
            boxes.read({"items": [new_box(id=f"n{at}") for at in range(25)]})

    def test_a_small_move_leaves_the_whole_description_and_a_far_one_does_not(self):
        base, near, far = self.edit(), self.edit(), self.edit()
        near["items"] = copy.deepcopy(near["items"])
        near["items"][2]["box"] = [470, 500, 970, 900]
        far["items"] = copy.deepcopy(far["items"])
        far["items"][2]["box"] = [0, 500, 500, 900]
        assert boxes.whole_needed(base, base) is False
        assert boxes.whole_needed(base, near) is False
        assert boxes.whole_needed(base, far) is True
        # Words that say no place stay true wherever a box goes.
        assert boxes.whole_needed(dict(base, caption="a film photo"), dict(far, caption="a film photo")) is False

    def test_a_box_added_removed_or_reworded_does_and_your_own_words_never_do(self):
        base, gone, other = self.edit(), self.edit(), self.edit()
        gone["items"] = gone["items"][:-1]
        other["items"] = copy.deepcopy(other["items"])
        other["items"][2]["caption"] = "a blue van"
        assert boxes.whole_needed(base, gone) and boxes.whole_needed(base, other)
        assert boxes.whole_needed(base, dict(gone, caption="mine")) is False


class TestTheModelsDescription:
    def write(self, plus, edit, **more):
        status, answer = press(plus, "write", edit)
        assert status == 200, answer
        for _ in range(200):
            found = api.boxes({"do": "written", "token": answer["token"]})[1]
            if found["state"] != "writing":
                return found
            time.sleep(0.01)
        raise AssertionError("still writing")

    def drawn(self, plus, **fields):
        edit = copy.deepcopy(shown(plus)["base"])
        edit["items"].append(new_box(**fields))
        return edit

    def test_it_takes_the_place_of_your_words_and_is_asked_in_the_others_style(self, plus, photo, made,
                                                                                monkeypatch):
        ask(plus, monkeypatch)
        writer = Writer(monkeypatch, {"boxes": [{"caption": "a sleek black cat, rain beading on its fur"}]})
        found = self.write(plus, self.drawn(plus))
        cat = found["items"][-1]
        assert (cat["caption"], cat["words"], cat["new"]) == (
            "a sleek black cat, rain beading on its fur", "a black cat", True)
        assert found["items"][:-1] == shown(plus)["base"]["items"]
        assert "a black cat" in writer.asked and "a red saloon car" in writer.asked
        assert "[20, 700, 90, 900]" in writer.asked and "the same style" in writer.asked
        assert "description of the whole picture" not in writer.asked
        assert writer.requests[-1].fields["response_format"]["json_schema"]["schema"]["required"] == ["boxes"]

    def test_a_new_person_gets_the_next_number_and_parts_inside_their_box(self, plus, photo, made,
                                                                           monkeypatch):
        ask(plus, monkeypatch)
        Writer(monkeypatch, {"boxes": [{"caption": "a tall man in a grey suit", "parts": [
            {"part": "head", "caption": "grey beard", "box": [500, 100, 700, 300]},
            {"part": "head", "caption": "again", "box": [550, 200, 600, 300]},
            {"part": "body", "caption": "suit jacket", "box": [0, 0, 100, 100]}]}]})
        found = self.write(plus, self.drawn(plus, label="character", words="a man", box=[550, 200, 700, 900]))
        man, head = found["items"][-2:]
        assert (man["person"], man["group"]) == (2, "gn1")
        assert (head["part"], head["person"], head["group"], head["box"]) == ("head", 2, "gn1",
                                                                              [550, 200, 700, 300])
        assert len(found["items"]) == len(LAYOUT["items"]) + 2

    def test_no_parts_are_asked_for_where_the_others_have_none(self, plus):
        edit = boxes.edit_of({"caption": "", "items": [LAYOUT["items"][0]]})
        man = new_box(label="character", person=2)
        edit["items"].append(man)
        assert "give parts" not in boxes.question(edit, [man], False)
        edit["items"].insert(1, dict(boxes.edit_of(LAYOUT)["items"][1]))
        assert "give parts" in boxes.question(edit, [man], False)

    def test_a_schema_refused_is_asked_once_more_without_it(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        writer = Writer(monkeypatch, ("bad schema",), {"boxes": [{"caption": "a cat"}]})
        assert self.write(plus, self.drawn(plus))["state"] == "done"
        assert [bool(request.fields) for request in writer.requests] == [True, False]

    def test_a_failure_says_why_and_leaves_your_words(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        Writer(monkeypatch, ("the model is not there",))
        found = self.write(plus, self.drawn(plus))
        assert (found["state"], found["said"]) == ("failed", "The model could not write it: the model is not there.")

    def test_a_token_from_before_a_restart_is_said(self):
        assert api.boxes({"do": "written", "token": "nope"})[1]["state"] == "failed"

    def test_the_question_leaves_the_conversations_slot_alone(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        writer = Writer(monkeypatch, {"boxes": [{"caption": "a cat"}]})
        self.write(plus, self.drawn(plus))
        assert writer.requests[0].prefilled is True


class TestApply:
    def moved(self, plus):
        edit = copy.deepcopy(shown(plus)["base"])
        edit["items"][2]["box"] = [0, 500, 440, 900]
        return edit

    def test_the_next_message_goes_with_them_as_a_layout_until_a_picture_is_made(
            self, plus, photo, made, monkeypatch, forge):
        ask(plus, monkeypatch)
        status, answer = press(plus, "apply", self.moved(plus))
        assert status == 200 and answer["boxes"]["applied"] is True
        assert answer["said"] == "Applied: ask for a change and @krea.photo works from these boxes."
        layout = json.dumps(dict(LAYOUT, caption="the same at dawn"))
        model = Model(monkeypatch, reply=f'<macro name="krea.photo">{layout}</macro>')
        send(plus, "make it dawn", "op-dawn")
        said = model.last_user()
        assert "[Boxes the user set]" in said and '"box": [0, 500, 440, 900]' in said
        assert "BBox is on" in said and "BBox is off" not in said
        job = work()
        assert job["layout"] is True
        again = Model(monkeypatch, reply="Yes.")
        send(plus, "thanks", "op-thanks")
        assert "[Boxes the user set]" not in again.last_user()

    def test_nothing_of_it_goes_before_it_is_applied_or_once_it_is_put_back(self, plus, photo, made,
                                                                             monkeypatch):
        ask(plus, monkeypatch)
        history = current(plus).messages
        assert boxes.applied_block(key_of(plus), history) == ""
        press(plus, "apply", self.moved(plus))
        assert boxes.applied_block(key_of(plus), history)
        rev = shown(plus)["rev"]
        status, answer = press(plus, "reset")
        assert (status, answer["boxes"]["edit"], answer["boxes"]["applied"]) == (200, None, False)
        assert answer["boxes"]["rev"] > rev
        assert boxes.applied_block(key_of(plus), history) == ""

    def test_a_box_not_described_yet_is_not_applied(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        edit = self.moved(plus)
        edit["items"].append(new_box())
        assert press(plus, "apply", edit)[1]["error"]["message"] == boxes.UNWRITTEN

    def test_a_message_or_a_macro_gone_is_said(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        assert press(plus, "apply", self.moved(plus), id="x000000000000")[1]["error"]["message"] == boxes.GONE
        macros.delete(photo["id"])
        assert press(plus, "apply", self.moved(plus))[1]["error"]["message"] == boxes.MACRO_GONE


class TestGenerate:
    def moved(self, plus, box=(460, 500, 960, 900)):
        edit = copy.deepcopy(shown(plus)["edit"] or shown(plus)["base"])
        edit["items"][2]["box"] = list(box)
        return edit

    def test_a_moved_box_runs_at_once_at_the_same_seed_in_the_same_reply(self, plus, photo, made,
                                                                          monkeypatch, forge):
        ask(plus, monkeypatch)
        writer = Writer(monkeypatch, "never asked")
        status, answer = press(plus, "run", self.moved(plus))
        assert status == 200, answer
        job = work()
        assert writer.requests == [] and job["layout"] is True
        assert job["seed"] == made["outputs"][0].get("seed", made["seed"])
        assert layouts.read(job["prompt"])["items"][2]["box"] == [460, 500, 960, 900]
        assert boxes.RAN_AGAIN in job["note"]
        last = snapshot(plus)["messages"][-1]
        assert last["plus_jobs"] == [job["id"]] and "[460, 500, 960, 900]" in last["text"]
        assert [one["name"] for one in shown(plus)["pictures"]] == ["@image.1", "Newest"]

    def test_pressed_again_it_is_one_more_run_on_that_card(self, plus, photo, made, monkeypatch, forge):
        ask(plus, monkeypatch)
        press(plus, "run", self.moved(plus))
        first = work()
        press(plus, "run", self.moved(plus, (470, 500, 970, 900)))
        second = work()
        assert snapshot(plus)["messages"][-1]["plus_jobs"] == [first["id"], second["id"]]
        assert layouts.read(second["prompt"])["items"][2]["box"] == [470, 500, 970, 900]
        assert second["seed"] == first["seed"]

    def test_a_new_box_is_described_and_the_whole_written_again_before_it_runs(self, plus, photo, made,
                                                                               monkeypatch, forge):
        ask(plus, monkeypatch)
        writer = Writer(monkeypatch, {"boxes": [{"caption": "a sleek black cat"}],
                                      "caption": "A woman, a red car and a black cat, film photo"})
        edit = self.moved(plus)
        edit["items"] = [item for item in edit["items"] if item["id"] != "b4"] + [new_box()]
        status, answer = press(plus, "run", edit)
        assert status == 200 and "boxes" not in answer["job"]
        job = work()
        ran = layouts.read(job["prompt"])
        assert ran["caption"] == "A woman, a red car and a black cat, film photo"
        assert [item["caption"] for item in ran["items"]][-1] == "a sleek black cat"
        assert "They took these out of the picture: pink neon tubing" in writer.asked
        assert len(writer.requests) == 1
        found = shown(plus)["edit"]
        assert found["caption"].startswith("A woman, a red car") and found["items"][-1]["caption"]

    def test_the_whole_is_not_written_again_for_what_a_run_wrote_already(self, plus, photo, made,
                                                                          monkeypatch, forge):
        ask(plus, monkeypatch)
        writer = Writer(monkeypatch, {"boxes": [{"caption": "a cat"}], "caption": "with a cat"})
        edit = self.moved(plus)
        edit["items"].append(new_box())
        press(plus, "run", edit)
        work()
        press(plus, "run", self.moved(plus, (480, 500, 980, 900)))
        assert layouts.read(work()["prompt"])["caption"] == "with a cat" and len(writer.requests) == 1

    def test_a_description_of_the_whole_you_changed_runs_as_you_wrote_it(self, plus, photo, made,
                                                                          monkeypatch, forge):
        ask(plus, monkeypatch)
        writer = Writer(monkeypatch, {"boxes": [{"caption": "a cat"}]})
        edit = dict(self.moved(plus), caption="mine alone")
        edit["items"].append(new_box())
        press(plus, "run", edit)
        assert layouts.read(work()["prompt"])["caption"] == "mine alone" and len(writer.requests) == 1

    def test_one_the_model_cannot_write_is_not_run_from_your_words(self, plus, photo, made, monkeypatch,
                                                                    forge):
        ask(plus, monkeypatch)
        Writer(monkeypatch, ("no model",))
        edit = self.moved(plus)
        edit["items"].append(new_box())
        before = len(forge.runs) if hasattr(forge, "runs") else None
        press(plus, "run", edit)
        job = work()
        assert job["state"] == jobs.FAILED and "no model" in job["error"]
        if before is not None:
            assert len(forge.runs) == before

    def test_the_boxes_changed_while_it_was_written_are_not_put_back(self, plus, photo, made, monkeypatch,
                                                                     forge):
        ask(plus, monkeypatch)
        Writer(monkeypatch, {"boxes": [{"caption": "a cat"}], "caption": "with a cat"})
        edit = self.moved(plus)
        edit["items"].append(new_box())
        press(plus, "run", edit)
        later = self.moved(plus, (0, 0, 100, 100))
        later["items"] = later["items"][:3]
        press(plus, "apply", later)
        work()
        assert shown(plus)["edit"] == later

    def test_another_macro_runs_them_at_the_pictures_own_size(self, plus, photo, made, monkeypatch):
        macro("moss.street", family="moss")
        ask(plus, monkeypatch, "@bbox @image.1 @moss.street")
        opened = dict(boxes._found(current(plus).messages, shown(plus)["id"])[1], width=1344, height=768)
        source = boxes._source(opened, macros.get("moss.street"), boxes.edit_of(LAYOUT))
        assert source["changes"]["size"] == "1344x768"
        assert "size" not in boxes._source(opened, photo, boxes.edit_of(LAYOUT))["changes"]

    def test_a_picture_the_message_opened_is_not_handed_to_an_edit(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        conversation = current(plus)
        assert jobs._pictures_before(key_of(plus), conversation, conversation.messages[-1]) == []


class TestTheListAndTheLog:
    def offer(self, plus, text, **more):
        return api.boxes(dict({"character": plus.character, "thread": plus.identifier, "do": "list",
                               "text": text}, **more))[1]

    def test_it_lists_pictures_made_from_boxes_and_the_macros_that_take_them(self, plus, photo, made):
        macro("sdxl.street", family="sdxl")
        found = self.offer(plus, "@bbox ")
        assert [one["name"] for one in found["items"]] == ["krea.photo", "image.1"]
        assert found["items"][1]["detail"] == "4 boxes, by @krea.photo"
        assert [one["name"] for one in self.offer(plus, "@bbox @image.1 ")["items"]] == ["krea.photo"]
        assert self.offer(plus, "@bbox @image.1 @krea.photo ")["items"] == []

    def test_an_unknown_press_and_a_plain_thread_are_refused(self, thread, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        assert press(plus, "dance")[1]["ok"] is False

    def test_the_log_holds_no_words_of_yours(self, plus, photo, made, monkeypatch, forge, caplog):
        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            ask(plus, monkeypatch)
            Writer(monkeypatch, {"boxes": [{"caption": "a sleek cat"}], "caption": "with a cat"})
            edit = copy.deepcopy(shown(plus)["base"])
            edit["items"].append(new_box())
            press(plus, "run", edit)
            work()
        said = "\n".join(record.getMessage() for record in caplog.records)
        assert "a picture from 5 boxes set by hand" in said
        for words in ("cat", "green coat", "krea.photo", "OPEN"):
            assert words not in said

    def test_a_branch_keeps_them_and_a_copy_of_the_message_opens_them(self, plus, photo, made, monkeypatch):
        ask(plus, monkeypatch)
        press(plus, "apply", shown(plus)["base"])
        source = key_of(plus)
        other = type(source)(character=source.character, thread_id="other")
        mc_plus.carry(source, other)
        assert mc_plus.box_edits(other) == mc_plus.box_edits(source)
