"""``@mask`` in Conversation+ (:mod:`mc_plus_mask`, :mod:`mc_sam2`), and edits and macros kept to one.

2026-12-31: "I was thinking about segment anything (SAM2), could you? I could use that as a mask?"
The conversation, the store, the jobs and the pictures are the real ones; the language model is a
list of events, SAM2 fills the box it is given and Forge makes a flat colour. SAM2's own network was
checked against its authors' weights (docs/28 §132).
"""

from __future__ import annotations

import logging

import numpy
import pytest
from PIL import Image

import mc_llm_sessions as sessions
import mc_moss_ref_upscale as network
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_mask as mask
import mc_sam2
import mc_seedvr2_queue as queue
import mc_seedvr2_runtime as runtime
from test_plus_attach import refused
from test_plus_conversation import Model, chats, key_of, macro, plus, send, snapshot, store, thread  # noqa: F401
from test_plus_edit import calls_of, drawn, made_picture, opened, read, scene, worked

REAL = mc_sam2.outlined
SQUARE = (80, 25, 120, 75)
"""The white square in the middle of the scene, 200 by 100."""


class Seeing(Model):
    """The model, which finds the square whenever it is asked for a box."""

    def __init__(self, monkeypatch, reply="A reply.", boxes='{"boxes": [[400, 250, 600, 750]]}'):
        super().__init__(monkeypatch, reply)
        self.boxes, self.asked = boxes, []

    def conversation(self, request, cancel):
        said = request.messages[-1].get("content") if request.messages else ""
        words = "\n".join(part.get("text", "") for part in said if isinstance(part, dict)) if isinstance(said, list) else ""
        if "Answer with the box" not in words:
            yield from super().conversation(request, cancel)
            return
        self.asked.append((words, request))
        answer = self.boxes(len(self.asked)) if callable(self.boxes) else self.boxes
        if isinstance(answer, sessions.Event):
            yield answer
            return
        yield sessions.Event(sessions.DONE, answer)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    traced = []

    def outlined(picture, boxes, tick=None, say=None):
        traced.append((picture.size, [tuple(round(side) for side in box) for box in boxes]))
        made = Image.new("L", picture.size, 0)
        for at, box in enumerate(boxes):
            if tick is not None and tick(at, len(boxes)):
                raise runtime.Stopped()
            made.paste(255, tuple(round(side) for side in box))
        return made

    monkeypatch.setattr(mc_sam2, "outlined", outlined)
    monkeypatch.setattr(mc_sam2, "ready", lambda: True)
    monkeypatch.setattr(network, "ready", lambda: True)
    return traced


def array(picture):
    return numpy.array(picture.convert("RGB")).astype(int)


class TestItsWords:
    def test_what_to_look_for_and_what_is_done_to_it(self):
        assert mask.options("the jacket; grow 10; soften 5%; cutout transparent; invert") == ("the jacket", [
            {"do": "grow", "by": 10.0, "share": False}, {"do": "soften", "by": 5.0, "share": True},
            {"do": "cutout", "colour": "transparent"}, {"do": "invert"}])
        assert mask.options("") == ("", []) and mask.options("cutout") == ("", [{"do": "cutout", "colour": "white"}])
        for one in mask.options("x; grow 10; soften 5%; cutout black; invert")[1]:
            assert mask.option(mask.said(one)) == one
        with pytest.raises(mask.MaskRefused):
            mask.options("the jacket; the hat")

    @pytest.mark.parametrize("words, wanted", [
        ("the jacket", ("the jacket", False)), ("", (mask.MAIN, False)), ("the background", (mask.MAIN, True)),
        ("everything except the dog", ("the dog", True)), ("the background dancers", ("the background dancers", False))])
    def test_the_background_is_all_but_the_subject(self, words, wanted):
        assert mask.sought(words) == wanted

    @pytest.mark.parametrize("answer, wanted", [
        ('{"boxes": [[1, 2, 30, 40]]}', [[1, 2, 30, 40]]), ("json\n[[30, 40, 1, 2], [0, 0, 1200, 9]]", [[1, 2, 30, 40], [0, 0, 1000, 9]]),
        ('It is here: {"boxes": [{"bbox_2d": [1, 2, 30, 40], "label": "cat"}]}', [[1, 2, 30, 40]]),
        ("[1, 2, 30, 40]", [[1, 2, 30, 40]]), ('{"boxes": []}', []), ('{"boxes": [[5, 5, 5, 5]]}', []),
        ("On the left.", None), ('{"boxes": ["left"]}', None), ("", None)])
    def test_an_answer_is_read_however_a_model_writes_it(self, answer, wanted):
        assert mask.read_boxes(answer) == wanted

    @pytest.mark.parametrize("text, wanted", [
        ("@mask the jacket", ['<macro name="mask" picture="@image.9">the jacket</macro>']),
        ("@mask.cutout the dog on a transparent background",
         ['<macro name="mask" picture="@image.9">the dog; cutout transparent</macro>']),
        ("@mask.grow 10 @mask.1", ['<macro name="mask" picture="@image.4" mask="@mask.1">grow 10</macro>']),
        ("@edit.blur 30% outside @mask.1", ['<macro name="edit" picture="@image.4" mask="@mask.1">blur 30% outside</macro>']),
        ("@edit.blur 30% @mask the sky", ['<macro name="mask" picture="@image.9">the sky</macro>',
                                          '<macro name="edit" picture="@image.9" mask="@step.1">blur 30% inside</macro>']),
        ("@krea.edit make it red leather @mask the jacket",
         ['<macro name="mask" picture="@image.9">the jacket</macro>',
          '<macro name="krea.edit" picture="@image.9" mask="@step.1">make it red leather</macro>']),
        ("@mask.cutout the dog, then @krea.edit put it on a beach",
         ['<macro name="mask" picture="@image.9">the dog; cutout white</macro>',
          '<macro name="krea.edit" picture="@step.1">put it on a beach</macro>'])])
    def test_a_message_that_says_it_all_is_its_calls(self, text, wanted):
        assert read(text) == wanted

    @pytest.mark.parametrize("text", [
        "@mask the jacket and make it red", "@krea.edit turn that square green. Use @mask",
        "@krea.edit make @mask the jacket red leather", "@krea.edit @mask the jacket make it red leather",
        "@edit.blur 30% outside @mask the dog and sharpen it"])
    def test_a_mask_with_something_asked_of_it_in_plain_words_is_the_models(self, text):
        assert read(text) is None

    def test_what_to_look_for_ends_where_the_picture_is_named(self):
        assert read("@mask the jacket on @image.2") == ['<macro name="mask" picture="@image.2">the jacket</macro>']
        assert read("@krea.edit put a hat on her @mask her head")[0] == '<macro name="mask" picture="@image.9">her head</macro>'

    def test_an_edit_after_it_that_says_inside_is_what_it_is_for(self):
        assert read("@krea.edit make it night. Then @mask the moon and @edit.brightness 30% inside it") == [
            '<macro name="krea.edit" picture="@image.9">make it night</macro>',
            '<macro name="mask" picture="@step.1">the moon</macro>',
            '<macro name="edit" picture="@step.1" mask="@step.2">brightness +30% inside</macro>']

    @pytest.mark.parametrize("text", ["@mask", "@mask it", "please @mask that"])
    def test_with_nothing_said_it_is_the_main_subject(self, text):
        assert read(text) == ['<macro name="mask" picture="@image.9">the main subject</macro>']


class TestTheMask:
    def test_it_grows_shrinks_and_turns_round(self):
        one = Image.new("L", (200, 100), 0)
        one.paste(255, SQUARE)
        sizes = {name: mask.share(mask.worked(one, mask.options(name)[1])) for name in ("grow 10", "shrink 10", "invert")}
        assert sizes["shrink 10"] < 0.1 < sizes["grow 10"] and sizes["invert"] == pytest.approx(0.9)
        soft = numpy.array(mask.worked(one, mask.options("soften 10")[1]))
        assert ((soft > 0) & (soft < 255)).any() and mask.worked(one, []) is one
        assert mask.worked(one, mask.options("grow 60")[1]).getpixel((100, 50)) == 255

    def test_a_cutout_is_the_thing_alone(self):
        one = Image.new("L", (200, 100), 0)
        one.paste(255, SQUARE)
        white = mask.cut_out(scene(), one, "black")
        assert white.getpixel((0, 0)) == (0, 0, 0) and white.getpixel((100, 50)) == (255, 255, 255)
        clear = mask.cut_out(scene(), one, "transparent")
        assert clear.getpixel((0, 0))[3] == 0 and clear.getpixel((100, 50)) == (255, 255, 255, 255)

    def test_what_a_macro_made_is_kept_inside_it_alone(self):
        one = Image.new("L", (200, 100), 0)
        one.paste(255, SQUARE)
        made = Image.new("RGB", (400, 200), (10, 200, 10))
        made.info["parameters"] = "a jacket\nSteps: 8"
        kept, note = mask.put_back(scene(), made, one)
        assert kept.size == (200, 100) and note == "" and kept.info["parameters"].startswith("a jacket")
        assert kept.getpixel((100, 50)) == (10, 200, 10)
        far = numpy.ones((100, 200), bool)
        far[15:85, 70:130] = False
        assert numpy.array_equal(array(kept)[far], array(scene())[far])

    def test_a_picture_of_another_shape_is_answered_whole_and_says_so(self):
        made = Image.new("RGB", (100, 100), (10, 200, 10))
        assert mask.put_back(scene(), made, Image.new("L", (200, 100), 0)) == (made, mask.OTHER_SHAPE)

    def test_one_of_another_picture_is_refused(self):
        assert mask.fitted(Image.new("L", (100, 50)), scene()).size == (200, 100)
        with pytest.raises(mask.MaskRefused):
            mask.fitted(Image.new("L", (100, 100)), scene())


class TestAMessage:
    def test_a_mask_is_found_kept_and_shown(self, plus, monkeypatch, quick):
        model = Seeing(monkeypatch)
        number = made_picture(plus)
        send(plus, "@mask the white square")
        assert model.requests == []
        (job,) = worked(plus)
        assert job["state"] == "done", job["error"]
        assert job["mask"] == {"number": 1, "of": f"@image.{number}", "width": 200, "height": 100,
                               "url": jobs.output_url(job["id"], 0)}
        assert job["outputs"] == [] and quick == [((200, 100), [SQUARE])]
        ((words, request),) = model.asked
        assert '"the white square"' in words and request.temperature == 0.0
        assert request.fields["response_format"]["type"] == "json_schema"
        shown = opened(job, 0)
        assert shown.getpixel((100, 50)) == (255, 255, 255) and sum(shown.getpixel((5, 5))) < 200
        assert jobs.small(job["id"], 0)[1] == "image/jpeg"
        # It is no picture of the conversation's: the newest is still the one it is of.
        assert mc_plus.result_line(jobs._jobs[job["id"]]) == f"[@mask.1 made by @mask of @image.{number}]"
        assert mc_plus.RESULT.fullmatch(mc_plus.result_line(jobs._jobs[job["id"]]))
        send(plus, "@edit.scale 50%", "op-2")
        assert calls_of(plus)[0]["inputs"]["picture"] == f"@image.{number}"

    def test_it_is_used_by_its_number_later(self, plus, monkeypatch, quick):
        Seeing(monkeypatch)
        number = made_picture(plus)
        send(plus, "@mask the white square")
        worked(plus)
        made_picture(plus, Image.new("RGB", (64, 64)), "krea.dog")
        send(plus, "@edit.grayscale outside @mask.1", "op-2")
        (job,) = worked(plus)
        assert job["inputs"] == {"picture": f"@image.{number}", "mask": "@mask.1"}
        made = array(opened(job))
        assert len(set(made[5, 5])) == 1 and len(quick) == 1
        send(plus, "@mask.grow 20 @mask.1", "op-3")
        (grown,) = worked(plus)
        assert grown["mask"]["number"] == 2 and len(quick) == 1
        assert mask.share(jobs._mask(jobs._jobs[grown["id"]], "@mask.2")[0]) > 0.15

    def test_an_edit_and_its_mask_in_one_message(self, plus, monkeypatch):
        Seeing(monkeypatch)
        made_picture(plus)
        send(plus, "@edit.brightness -50% outside @mask the white square")
        found, edited = worked(plus)
        assert (found["macro"], edited["macro"], edited["state"]) == ("mask", "edit", "done"), edited["error"]
        made = opened(edited)
        assert made.getpixel((100, 50)) == (255, 255, 255) and made.getpixel((5, 5))[0] < 150

    def test_a_cutout_is_a_picture_too(self, plus, monkeypatch):
        Seeing(monkeypatch)
        number = made_picture(plus)
        send(plus, "@mask.cutout the white square on black, then @edit.scale 50%")
        cut, half = worked(plus)
        assert cut["outputs"][0]["number"] == number + 1 and cut["mask"]["number"] == 1
        assert opened(cut).getpixel((0, 0)) == (0, 0, 0) and opened(half).size == (100, 50)
        assert mc_plus.result_line(jobs._jobs[cut["id"]]) == (
            f"[@image.{number + 1}, @mask.1 made by @mask of @image.{number}]")

    def test_the_background_is_everything_else(self, plus, monkeypatch):
        model = Seeing(monkeypatch)
        made_picture(plus)
        send(plus, "@mask the background")
        (job,) = worked(plus)
        assert mask.MAIN in model.asked[0][0]
        assert mask.share(jobs._mask(jobs._jobs[job["id"]], "@mask.1")[0]) == pytest.approx(0.9)

    def test_a_crop_to_something_is_the_box_alone(self, plus, monkeypatch, quick):
        monkeypatch.setattr(mc_sam2, "ready", lambda: False)
        Seeing(monkeypatch)
        made_picture(plus)
        send(plus, "@edit.crop to the white square")
        (job,) = worked(plus)
        width, height = opened(job).size
        assert 40 <= width <= 60 and 50 <= height <= 75 and quick == []

    def test_one_the_model_does_not_find(self, plus, monkeypatch, quick):
        Seeing(monkeypatch, boxes='{"boxes": []}')
        made_picture(plus)
        send(plus, "@edit.blur 30% outside @mask the giraffe")
        found, edited = calls_of(plus)
        jobs._work(jobs._next(jobs.UPSCALE))
        assert jobs._next(jobs.QUICK) is None or jobs._work(jobs._jobs[edited["id"]]) is None
        found, edited = calls_of(plus)
        assert (found["state"], found["error"]) == ("failed", mask.NOT_SEEN) and quick == []
        assert edited["outputs"] == [] and "did not make its mask" in edited["error"]

    def test_a_server_that_refuses_the_schema_is_asked_without_it(self, plus, monkeypatch):
        model = Seeing(monkeypatch, boxes=lambda time: sessions.Event(sessions.FAILED, "no grammar") if time == 1
                       else "[400, 250, 600, 750]")
        made_picture(plus)
        send(plus, "@mask the white square")
        (job,) = worked(plus)
        assert job["state"] == "done" and [bool(request.fields) for _words, request in model.asked] == [True, False]

    def test_a_model_that_cannot_be_asked_says_why(self, plus, monkeypatch):
        Seeing(monkeypatch, boxes=lambda time: sessions.Event(sessions.FAILED, "It cannot see pictures."))
        made_picture(plus)
        send(plus, "@mask the white square")
        (job,) = worked(plus)
        assert job["state"] == "failed" and job["error"].endswith("could not be asked where that is: It cannot see pictures.")

    def test_a_failure_is_a_sentence_and_the_log_has_none_of_your_words(self, plus, monkeypatch, caplog):
        def broken(*_, **__):
            raise MemoryError("no")

        Seeing(monkeypatch)
        monkeypatch.setattr(mc_sam2, "outlined", broken)
        made_picture(plus)
        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            send(plus, "@mask the zebra crossing")
            (job,) = worked(plus)
        assert job["state"] == "failed" and "could not be outlined (MemoryError)" in job["error"]
        assert "mask failed (MemoryError)" in caplog.text and "zebra" not in caplog.text

    def test_a_cancel_stops_it(self, plus, monkeypatch):
        Seeing(monkeypatch)
        made_picture(plus)
        send(plus, "@mask the white square")
        job = jobs._next(jobs.UPSCALE)
        real = mc_sam2.outlined
        monkeypatch.setattr(mc_sam2, "outlined", lambda *given: (jobs.cancel(job["id"]), real(*given))[1])
        jobs._work(job)
        assert job["state"] == "cancelled" and "mask" not in job

    def test_its_card_says_what_it_waits_for_and_why_it_could_not(self, plus, monkeypatch):
        def outlined(picture, boxes, tick, say):
            say("Waiting for the NVIDIA GeForce RTX 5090 (WanGP is working)")
            tick(0, 1)
            raise runtime.Failed("SAM2 needs an NVIDIA graphics card, and none was found.")

        Seeing(monkeypatch)
        monkeypatch.setattr(mc_sam2, "outlined", outlined)
        made_picture(plus)
        send(plus, "@mask the white square")
        seen, real = [], jobs._live
        monkeypatch.setattr(jobs, "_live", lambda one, **changes: (real(one, **changes), seen.append(changes)))
        (job,) = worked(plus)
        assert seen[0]["progress"]["text"] == "Waiting for the NVIDIA GeForce RTX 5090 (WanGP is working)"
        assert job["error"] == ("It could not be outlined. SAM2 needs an NVIDIA graphics card, and none was found. "
                                "model_chain.log has the details.")

    def test_one_that_waits_for_a_card_holds_no_edit_up(self, plus, monkeypatch):
        Seeing(monkeypatch)
        made_picture(plus)
        send(plus, "@mask the white square")
        send(plus, "@edit.scale 50%", "op-2")
        mask = jobs._next(jobs.UPSCALE)
        assert mask["macro"] == "mask" and jobs._next(jobs.QUICK)["macro"] == "edit"
        # On the processor it waits for no card, nor behind an upscale that does.
        monkeypatch.setattr(queue, "chosen", lambda work=None: queue.PROCESSOR)
        assert jobs._lane_of(mask) == jobs.QUICK

    def test_it_goes_with_its_conversations_pictures(self, plus, monkeypatch):
        Seeing(monkeypatch)
        made_picture(plus)
        send(plus, "@mask the white square")
        (job,) = worked(plus)
        jobs.small(job["id"], 0)
        kept = list(jobs.outputs_root().glob(f"{job['id']}-mask*"))
        assert len(kept) == 3
        jobs.forget(key_of(plus))
        assert not list(jobs.outputs_root().glob(f"{job['id']}-mask*"))

    def test_one_that_cannot_go_is_refused_in_a_sentence(self, plus, monkeypatch):
        Seeing(monkeypatch)
        made_picture(plus)
        assert refused(plus, {"text": "@edit.blur 30% outside @mask.4"})["message"] == mask.NOT_HERE.format(number=4)
        monkeypatch.setattr(mc_sam2, "ready", lambda: False)
        assert refused(plus, {"text": "@mask the jacket"}, "op-2")["message"] == mask.NOT_READY


class TestAMacroKeptToOne:
    @pytest.fixture
    def edits(self, plus, monkeypatch):
        macro("krea.edit", target="img2img", kind="edit")
        return drawn(monkeypatch)

    def test_only_what_the_mask_holds_is_changed(self, plus, monkeypatch, edits):
        Seeing(monkeypatch, "A green jacket.")
        number = made_picture(plus)
        send(plus, "@krea.edit make it green @mask the white square")
        found, green = worked(plus)
        assert green["state"] == "done", green["error"]
        assert green["draft"] == "make it green" and green["prompt"] == "A green jacket."
        assert edits[0]["picture"].size == (200, 100)
        made = opened(green)
        assert made.getpixel((100, 50)) == (10, 200, 10) and made.getpixel((5, 5)) == (200, 30, 30)
        assert "Only what the mask holds was changed." in green["note"]
        assert jobs.named_inputs(jobs._jobs[green["id"]]) == {"picture": f"@image.{number}", "mask": "@mask.1"}

    def test_the_model_may_call_it_so(self, plus, monkeypatch, edits):
        number = made_picture(plus)
        model = Seeing(monkeypatch, f'<macro name="mask" picture="@image.{number}">the white square</macro> '
                       f'<macro name="krea.edit" picture="@image.{number}" mask="@step.1">Green.</macro>')
        send(plus, "@krea.edit could you turn that square green for me? Use @mask")
        assert "[@mask]" in model.last_user() and 'mask="@step.1"' in model.last_user()
        found, green = worked(plus)
        assert green["state"] == "done" and opened(green).getpixel((5, 5)) == (200, 30, 30)

    def test_a_mask_with_no_picture_named_is_of_its_own(self, plus, monkeypatch, edits):
        Seeing(monkeypatch)
        number = made_picture(plus)
        send(plus, "@mask the white square")
        worked(plus)
        made_picture(plus, Image.new("RGB", (64, 64)), "krea.dog")
        Seeing(monkeypatch, '<macro name="krea.edit" mask="@mask.1">Green.</macro>')
        send(plus, "@krea.edit that one, in green, would be lovely", "op-2")
        (green,) = worked(plus)
        assert green["state"] == "done" and green["inputs"]["picture"] == f"@image.{number}"

    def test_a_picture_that_came_back_in_another_shape_is_whole(self, plus, monkeypatch, edits):
        drawn(monkeypatch, size=(100, 100))
        Seeing(monkeypatch, "Green.")
        made_picture(plus)
        send(plus, "@krea.edit make it green @mask the white square")
        green = worked(plus)[1]
        assert opened(green).size == (100, 100) and mask.OTHER_SHAPE in green["note"]
        assert "Only what" not in green["note"]

    def test_a_macro_of_new_pictures_takes_none(self, plus, monkeypatch, edits):
        macro("krea.bird")
        made_picture(plus)
        Seeing(monkeypatch)
        assert refused(plus, {"text": "@krea.bird a bird @mask the sky"})["message"] == (
            mask.ONLY_EDITS.format(name="krea.bird"))
        send(plus, "@mask the white square", "op-2")
        worked(plus)
        Seeing(monkeypatch, '<macro name="krea.bird" mask="@mask.1">A bird.</macro>')
        send(plus, "@krea.bird a bird just there please", "op-3")
        (bird,) = worked(plus)
        assert (bird["state"], bird["error"]) == ("failed", mask.ONLY_EDITS.format(name="krea.bird"))


def test_its_weights_are_whole_or_not_there(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(mc_sam2, "folder", lambda: str(tmp_path))
    assert mc_sam2.ready() is False
    (tmp_path / mc_sam2.FILE).write_bytes(b"half")
    assert mc_sam2.ready() is False
    monkeypatch.setattr(mc_sam2, "SIZE", 4)
    assert mc_sam2.ready() is True
    assert macros.get("mask")["target"] == mask.TARGET


class TestWhereItRuns:
    """By SeedVR2's rules (tests/test_seedvr2_queue.py), or on the processor where that is chosen."""

    SURE = numpy.full((256, 256), -3, numpy.float32)
    SURE[64:192, 102:154] = 3

    @pytest.fixture(autouse=True)
    def real(self, monkeypatch, quick):
        monkeypatch.setattr(mc_sam2, "outlined", REAL)

    def test_on_the_processor_only_where_that_is_chosen(self, monkeypatch):
        ran, wanted, said = [], ["Automatic"], []
        monkeypatch.setattr(queue, "chosen", lambda work: wanted[0])
        monkeypatch.setattr(mc_sam2, "_here", lambda *_: ran.append("here") or self.SURE)
        monkeypatch.setattr(mc_sam2, "_on_a_card", lambda *_: ran.append("card") or self.SURE)
        found = mc_sam2.outlined(scene(), [SQUARE], say=said.append)
        wanted[0] = queue.PROCESSOR
        mc_sam2.outlined(scene(), [SQUARE], say=said.append)
        assert ran == ["card", "here"] and said == ["Tracing its outline on the processor"]
        # The whole picture's size, white inside, black outside to the last pixel but for the edge.
        assert found.size == (200, 100) and found.getpixel((100, 50)) == 255 and found.getpixel((60, 50)) == 0
        edge = numpy.array(found)
        assert 0 < ((edge > 0) & (edge < 255)).sum() < 400

    def test_no_card_is_no_reason_to_go_there(self, monkeypatch):
        monkeypatch.setattr(queue, "cards", lambda: [])
        monkeypatch.setattr(mc_sam2, "_here", lambda *_: pytest.fail("it fell to the processor"))
        with pytest.raises(runtime.Failed, match="SAM2 needs an NVIDIA graphics card.*can put it on the processor"):
            mc_sam2.outlined(scene(), [SQUARE])
