"""``@concatenate`` in Conversation+ (:mod:`mc_plus_concatenate`).

2026-12-31: "I also want a new @concatenate option where i can pass in two or more images and tell it to
stack horizontally or stack vertically ... My plan is to concatenate the cut out images to a sheet!"
The conversation, the store, the jobs and the pictures are the real ones; the language model is a list of
events, SAM2 fills the box it is given and SeedVR2 is a plain resize.
"""

from __future__ import annotations

import logging

import pytest
from PIL import Image

import mc_moss_ref_upscale as network
import mc_plus
import mc_plus_chain as chain
import mc_plus_concatenate as sheet
import mc_plus_edit as edit
import mc_plus_history
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_made_with as made_with
import mc_seedvr2_runtime as runtime
from test_plus_attach import refused
from test_plus_conversation import Model, chats, key_of, macro, plus, send, snapshot, store, thread  # noqa: F401
from test_plus_edit import calls_of, made_picture, opened, scene, worked
from test_plus_mask import Seeing, quick as outlines  # noqa: F401

RED, BLUE, GREEN = (200, 0, 0), (0, 0, 200), (0, 200, 0)


@pytest.fixture(autouse=True)
def grown(monkeypatch, outlines):  # noqa: F811
    import mc_upscale_blur

    given = []

    def enlarged(picture, size, tick=None, say=None):
        given.append((picture.size, tuple(size)))
        if tick is not None and tick(0, 1):
            raise runtime.Stopped()
        return picture.resize(size)

    monkeypatch.setattr(network, "enlarged", enlarged)
    monkeypatch.setattr(mc_upscale_blur, "softness", lambda picture: 0.0)
    return given


def flat(colour, size):
    return Image.new("RGB", size, colour)


def two(conversation):
    return [made_picture(conversation, flat(RED, (200, 100)), "krea.red"),
            made_picture(conversation, flat(BLUE, (50, 50)), "krea.blue")]


@pytest.mark.parametrize("words, wanted", [
    ("", "horizontal"), ("vertical", "vertical"), ("side by side", "horizontal"), ("on top of each other", "vertical"),
    ("upscale vertically with a 10px gap to 4mp", "vertical; upscale; gap 10px; to 4mp"),
    ("horizontal; upscale; gap 12px black; to 1024 tall", "horizontal; upscale; gap 12px black; to 1024 tall"),
    ("these images in a row, on transparent", "horizontal; on transparent"), ("gap of 5", "horizontal; gap 5px"),
    ("to at most 2mp", "horizontal; to at most 2mp")])
def test_how_it_is_said(words, wanted):
    found = sheet.options(words)
    assert sheet.said(found) == wanted and sheet.options(wanted) == found


@pytest.mark.parametrize("message, wrote, wanted", [
    ("@concatenate.vertical the cats, then @concatenate.horizontal the dogs", ["horizontal", "horizontal"], ["vertical", "horizontal"]),
    # Two named two ways and one call: whose it is cannot be told.
    ("@concatenate.vertical the cats, then @concatenate.horizontal the dogs", ["horizontal"], ["horizontal"]),
    ("@concatenate.vertical each pair", ["horizontal", ""], ["vertical", "vertical"]),
    ("@concatenate.vertical", ["the cat first"], ["the cat first"]), ("@concatenate the vertical one", ["horizontal"], ["horizontal"]),
    ("no tool", ["horizontal"], ["horizontal"])])
def test_a_reply_keeps_to_the_way_a_message_names(message, wrote, wanted):
    assert sheet.as_asked(wrote, message) == wanted


@pytest.mark.parametrize("words", ["the cat to the right of the dog", "diagonal", "50%", "to 100x100"])
def test_what_it_does_not_know_is_refused(words):
    with pytest.raises(edit.EditRefused):
        sheet.options(words)


class TestTheSheet:
    def test_side_by_side_each_is_as_tall_as_the_first(self):
        made = sheet.joined([flat(RED, (200, 100)), flat(BLUE, (50, 50)), flat(GREEN, (400, 200))], sheet.options(""))
        assert made.size == (200 + 100 + 200, 100) and made.mode == "RGB"
        assert [made.getpixel((x, 50)) for x in (199, 200, 299, 300)] == [RED, BLUE, BLUE, GREEN]

    def test_stacked_each_is_as_wide_as_the_first(self):
        made = sheet.joined([flat(RED, (200, 100)), flat(BLUE, (50, 50))], sheet.options("vertical; gap 10px black"))
        assert made.size == (200, 100 + 10 + 200)
        assert [made.getpixel((100, y)) for y in (99, 105, 110)] == [RED, (0, 0, 0), BLUE]

    @pytest.mark.parametrize("words, size", [
        ("to 50 tall", (150, 50)), ("to 600 wide", (600, 200)), ("vertical; to 100 wide", (100, 150)),
        ("vertical; to 600 tall", (400, 600)), ("to at most 5000 tall", (300, 100))])
    def test_its_size(self, words, size):
        given = [flat(RED, (200, 100)), flat(BLUE, (50, 50))]
        assert sheet.joined(given, sheet.options(words)).size == size

    @pytest.mark.parametrize("words", ["to 0.5mp", "vertical; to 0.5mp; gap 40px"])
    def test_a_target_is_the_whole_sheets(self, words):
        made = sheet.joined([flat(RED, (200, 100)), flat(BLUE, (50, 50))], sheet.options(words))
        assert abs(made.width * made.height / 1024 / 1024 - 0.5) < 0.005

    def test_only_one_that_grows_is_upscaled(self):
        asked = []

        def enlarge(picture, size, place):
            asked.append((picture.size, size, place))
            return picture.resize(size)

        given = [flat(RED, (200, 100)), flat(BLUE, (50, 50)), flat(GREEN, (400, 200)), flat(GREEN, (98, 98))]
        assert sheet.joined(given, sheet.options("upscale"), enlarge).size == (600, 100)
        assert asked == [((50, 50), (100, 100), 1)]
        asked.clear()
        sheet.joined(given, sheet.options(""), enlarge)
        assert asked == []

    def test_what_is_see_through_stays_so_upscaled_too(self):
        hole = Image.new("RGBA", (50, 50), (0, 0, 200, 255))
        hole.paste((0, 0, 0, 0), (0, 0, 25, 50))
        given = [flat(RED, (200, 100)), hole]
        made = sheet.joined(given, sheet.options("upscale; gap 10px"), lambda picture, size, place: picture.resize(size))
        assert made.mode == "RGBA" and [made.getpixel((x, 50))[3] for x in (5, 205, 215, 300)] == [255, 0, 0, 255]
        white = sheet.joined(given, sheet.options("on white"))
        assert white.mode == "RGB" and white.getpixel((205, 50)) == (255, 255, 255)

    def test_one_too_large_is_refused(self):
        with pytest.raises(edit.EditRefused, match="64 megapixels"):
            sheet.joined([flat(RED, (200, 100))] * 2, sheet.options("to 9000 tall"))


def read(text, attached=(), row=(), newest="@image.9"):
    found = chain.read(text, list(attached), newest, lambda number: "@image.7", lambda name: None, row=row)
    return None if found is None else [(call["name"], call["inputs"].get("picture"), call["prompt"])
                                       for call in mc_plus.calls("\n".join(found["calls"]))]


class TestItsWords:
    def test_the_attached_and_the_named_in_their_order(self):
        assert read("@concatenate.vertical", ["@image.1", "@image.2"]) == [("concatenate", "@image.1 @image.2", "vertical")]
        assert read("@concatenate @image.4 and @image.3") == [("concatenate", "@image.4 @image.3", "horizontal")]
        assert read("@concatenate.upscale.vertical @image.4 @image.3 with a 10px gap") == [
            ("concatenate", "@image.4 @image.3", "vertical; upscale; gap 10px")]
        assert read("@concatenate with @image.3", ["@image.1"]) == [("concatenate", "@image.1 @image.3", "horizontal")]

    def test_with_none_named_it_is_what_the_last_reply_made(self):
        assert read("@concatenate", row=["@image.5", "@image.6"]) == [("concatenate", "@image.5 @image.6", "horizontal")]
        assert read("@concatenate") is None and read("@concatenate", row=["@image.5"]) is None

    def test_a_sheet_of_one_cutout_from_each_picture(self):
        assert read("@mask.cutout.fit the girl, then @concatenate.upscale", ["@image.1", "@image.2"]) == [
            ("mask", "@image.1", "the girl; cutout fit white"), ("mask", "@image.2", "the girl; cutout fit white"),
            ("concatenate", "@step.1 @step.2", "horizontal; upscale")]

    def test_a_sheet_of_several_things_from_one_picture(self):
        assert read("@mask.cutout.fit the lamp, @mask.cutout.fit the chair, then @concatenate and @upscale to 4mp", ["@image.1"]) == [
            ("mask", "@image.1", "the lamp; cutout fit white"), ("mask", "@image.1", "the chair; cutout fit white"),
            ("concatenate", "@step.1 @step.2", "horizontal"), ("upscale", "@step.3", "to 4mp")]

    def test_a_sheet_of_a_thing_from_each_picture_named(self):
        assert read("@mask.cutout.fit the lamp @image.1, @mask.cutout.fit the chair @image.2 and @concatenate") == [
            ("mask", "@image.1", "the lamp; cutout fit white"), ("mask", "@image.2", "the chair; cutout fit white"),
            ("concatenate", "@step.1 @step.2", "horizontal")]

    def test_what_was_made_beside_one_that_was_there(self):
        # A picture a message names comes with it, as one attached does.
        for attached in ([], ["@image.2", "@image.3"]):
            assert read("@edit.grayscale then @concatenate with @image.2 and @image.3", attached) == [
                ("edit", "@image.9", "grayscale"), ("concatenate", "@step.1 @image.2 @image.3", "horizontal")]
        # The one picture a message names is the one it begins with: before and after.
        assert read("@edit.grayscale then @concatenate with @image.2", ["@image.2"]) == [
            ("edit", "@image.2", "grayscale"), ("concatenate", "@step.1 @image.2", "horizontal")]

    def test_everything_made_before_it_and_not_used_since(self):
        assert read("@mask.cutout.fit the lamp @image.1, @edit.grayscale @image.2, then @concatenate") == [
            ("mask", "@image.1", "the lamp; cutout fit white"), ("edit", "@image.2", "grayscale"),
            ("concatenate", "@step.1 @step.2", "horizontal")]

    def test_what_a_cutout_goes_on_into_is_each_of_them(self):
        assert read("@mask.cutout.fit the lamp, @mask.cutout.fit the chair, @edit.grayscale, @concatenate")[2:] == [
            ("edit", "@step.1", "grayscale"), ("edit", "@step.2", "grayscale"), ("concatenate", "@step.3 @step.4", "horizontal")]

    def test_anything_else_is_the_models_and_a_wrong_name_is_refused(self):
        assert read("@concatenate the cat to the right of the dog", ["@image.1", "@image.2"]) is None
        with pytest.raises(chain.ChainRefused, match="@concatenate.sideways"):
            read("@concatenate.sideways", ["@image.1", "@image.2"])


class TestAMessage:
    def test_two_pictures_side_by_side(self, plus, monkeypatch, grown):
        model = Model(monkeypatch)
        first, second = two(plus)
        send(plus, f"@concatenate.horizontal @image.{first} @image.{second}")
        assert model.requests == []
        (job,) = worked(plus)
        assert (job["state"], job["lane"], job["error"]) == ("done", jobs.QUICK, "")
        assert opened(job).size == (300, 100) and grown == []
        assert job["outputs"][0]["number"] == second + 1

    def test_upscale_waits_for_a_card_and_makes_the_small_one_large(self, plus, monkeypatch, grown):
        Model(monkeypatch)
        first, second = two(plus)
        send(plus, f"@concatenate.upscale @image.{first} @image.{second}")
        (job,) = worked(plus)
        assert (job["state"], job["lane"]) == ("done", jobs.UPSCALE), job["error"]
        assert opened(job).size == (300, 100) and grown == [((50, 50), (100, 100))]

    def test_cutouts_onto_a_sheet_in_one_message(self, plus, monkeypatch):
        Seeing(monkeypatch)
        first, second = made_picture(plus), made_picture(plus, name="krea.dog")
        send(plus, f"@image.{first} @image.{second} @mask.cutout.fit the white square on black, then @concatenate gap 10px white")
        *cuts, whole = worked(plus)
        assert [cut["state"] for cut in cuts] == ["done"] * 2 and whole["state"] == "done", whole["error"]
        made = opened(whole)
        assert made.size == (60 + 10 + 60, 70)
        assert [made.getpixel((x, 35)) for x in (2, 30, 65, 72, 100)] == [
            (0, 0, 0), (255, 255, 255), (255, 255, 255), (0, 0, 0), (255, 255, 255)]

    def test_what_the_last_reply_made(self, plus, monkeypatch):
        Seeing(monkeypatch)
        first, second = made_picture(plus), made_picture(plus, name="krea.dog")
        send(plus, f"@image.{first} @image.{second} @mask.cutout.fit the white square")
        cuts = worked(plus)
        for cut in cuts:
            assert jobs._write_result(jobs._jobs[cut["id"]]) == "written"
        send(plus, "@concatenate.vertical", "op-2")
        (job,) = worked(plus)
        assert job["inputs"]["picture"] == " ".join(f"@image.{cut['outputs'][0]['number']}" for cut in cuts)
        assert opened(job).size == (60, 140)

    def test_the_model_makes_one_call_of_them_all(self, plus, monkeypatch):
        first, second = two(plus)
        model = Model(monkeypatch, f'<macro name="concatenate" picture="@image.{second} @image.{first}">horizontal</macro>')
        send(plus, f"@concatenate @image.{first} and @image.{second}, the blue one on the left")
        assert "[@concatenate]" in str(model.requests[-1].messages)
        (job,) = worked(plus)
        assert job["inputs"]["picture"] == f"@image.{second} @image.{first}" and opened(job).size == (150, 50)

    @pytest.mark.parametrize("name, wrote, ran", [
        (".vertical", "horizontal", "vertical"), (".vertical", "", "vertical"), (".horizontal", "vertical; gap 5px", "horizontal; gap 5px"),
        (".upscale.vertical", "horizontal", "vertical; upscale"), (" vertically,", "horizontal", "vertical"),
        ("", "vertical", "vertical"), (".vertical", "vertical; to 1mp", "vertical; to 1mp")])
    def test_the_way_you_name_is_the_way_they_stand(self, plus, monkeypatch, name, wrote, ran):
        """2026-12-31: "I dont want to stack from left to rigth when i choose @concatenate.vertical, it should
        stack vertically with the second image below vertically with matched width"."""
        first, second = two(plus)
        Model(monkeypatch, f'Here. <macro name="concatenate" picture="@image.{first} @image.{second}">{wrote}</macro>')
        send(plus, f"@concatenate{name} the two of them, nicely please")
        (job,) = worked(plus)
        assert (job["state"], job["prompt"]) == ("done", ran), job["error"]
        if ran == "vertical":
            made = opened(job)
            assert made.size == (200, 100 + 200)
            assert [made.getpixel(at) for at in ((0, 0), (199, 99), (0, 100), (199, 299))] == [RED, RED, BLUE, BLUE]

    def test_one_picture_is_a_sentence_on_its_card(self, plus, monkeypatch):
        first, _ = two(plus)
        Model(monkeypatch, f'<macro name="concatenate" picture="@image.{first}">horizontal</macro>')
        send(plus, "@concatenate the red one with something nice")
        (job,) = worked(plus)
        assert (job["state"], job["error"]) == ("failed", sheet.TOO_FEW)

    def test_a_failure_is_a_sentence(self, plus, monkeypatch, caplog):
        Model(monkeypatch)
        first, second = two(plus)

        def broken(picture, size, tick=None, say=None):
            raise RuntimeError("no")

        monkeypatch.setattr(network, "enlarged", broken)
        with caplog.at_level(logging.INFO):
            send(plus, f"@concatenate.upscale @image.{first} @image.{second}")
            (job,) = worked(plus)
        assert job["state"] == "failed" and job["error"].startswith("The pictures could not be joined (RuntimeError)")

    def test_a_cancel_stops_it(self, plus, monkeypatch):
        Model(monkeypatch)
        first, second = two(plus)
        send(plus, f"@concatenate.upscale @image.{first} @image.{second}")
        job = jobs._next(jobs.UPSCALE)
        real = network.enlarged
        monkeypatch.setattr(network, "enlarged", lambda *given, **named: (jobs.cancel(job["id"]), real(*given, **named))[1])
        jobs._work(job)
        assert job["state"] == "cancelled" and not job["outputs"]

    def test_without_seedvr2_only_upscale_is_refused(self, plus, monkeypatch):
        import mc_plus_upscale

        Model(monkeypatch)
        monkeypatch.setattr(network, "ready", lambda: False)
        first, second = two(plus)
        assert refused(plus, {"text": f"@concatenate.upscale @image.{first} @image.{second}"})["message"] == mc_plus_upscale.NOT_READY
        send(plus, f"@concatenate @image.{first} @image.{second}", "op-2")
        (job,) = worked(plus)
        assert job["state"] == "done"

    def test_the_gallery_knows_the_models_of_every_picture_in_it(self, plus, monkeypatch):
        Model(monkeypatch)
        first, second = two(plus)
        monkeypatch.setattr(made_with, "_named_in", lambda where: ("one",) if where.endswith(
            f"{first_id}-1.png") else ("two",) if where.endswith(f"{second_id}-1.png") else ())
        found = {output["number"]: job["id"] for job in jobs.for_thread(key_of(plus)) for output in job["outputs"]}
        first_id, second_id = found[first], found[second]
        send(plus, f"@concatenate @image.{first} @image.{second}")
        (job,) = worked(plus)
        said = made_with.about(f"{jobs.OUTPUT_PREFIX}{job['id']}:1")
        assert said == {"upscaled": False, "family": "", "models": ["one", "two"]}


def test_it_is_nobodys_macro(plus):
    assert macros.get("concatenate")["target"] == "concatenate"
    assert "concatenate" in macros.RESERVED and "concatenate" in mc_plus.RESERVED
    assert mc_plus.resolve("concatenate") is None
    assert mc_plus_history.TOOL_WORDS[-1] == "concatenate"
