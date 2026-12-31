"""``@edit`` in Conversation+ (:mod:`mc_plus_edit`, :mod:`mc_plus_chain`).

2026-12-31: "@edit.scale by 50% to reduce the image but keep the aspect ratio. Or @edit.noise 20% to
add noise. That edited image could be output or sent directly into an @upscale or even other macro!"
The conversation, the store, the jobs and the pictures are the real ones; the language model is a
list of events, SeedVR2 a plain resize and Forge a flat colour.
"""

from __future__ import annotations

import numpy
import pytest
from PIL import Image

import mc_moss_ref_upscale as network
import mc_plus
import mc_plus_chain as chain
import mc_plus_edit as edit
import mc_plus_forge
import mc_plus_history
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_tools as tools
from test_plus_attach import made_picture as made_job, refused
from test_plus_conversation import Model, chats, key_of, macro, plus, send, snapshot, store, thread  # noqa: F401


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    given = []

    def enlarged(picture, size, tick=None, say=None):
        given.append(picture.size)
        return picture.resize(size)

    monkeypatch.setattr(network, "enlarged", enlarged)
    monkeypatch.setattr(network, "ready", lambda: True)
    return given


def scene(size=(200, 100)):
    """Left half red, right half blue, a white square in its middle."""
    made = Image.new("RGB", size, (200, 30, 30))
    made.paste((30, 30, 200), (size[0] // 2, 0, *size))
    made.paste((255, 255, 255), (size[0] * 2 // 5, size[1] // 4, size[0] * 3 // 5, size[1] * 3 // 4))
    return made


def made_picture(conversation, picture=None, name="krea.cat") -> int:
    """A picture of the conversation's, by its number."""
    job_id, number = made_job(conversation, name=name)
    (picture or scene()).save(jobs.outputs_root() / f"{job_id}-1.png")
    return number


def calls_of(conversation) -> list:
    found = snapshot(conversation)
    return [found["plus"]["jobs"][each] for each in found["messages"][-1]["plus_jobs"]]


def worked(conversation) -> list:
    """The last reply's jobs, each run when its lane would."""
    for one in calls_of(conversation):
        lane = jobs._lane_of(jobs._jobs[one["id"]])
        found = jobs._next(lane)
        assert found is not None and found["id"] == one["id"], (lane, one["macro"])
        jobs._work(jobs._jobs[one["id"]])
    return calls_of(conversation)


def opened(job, index=1):
    with Image.open(jobs.served(job["id"], index)[0]) as found:
        return found.copy()


def drawn(monkeypatch, colour=(10, 200, 10), size=None) -> list:
    """Forge, making one flat picture of the size of the one it is given."""
    given = []

    def prepared(tab, frozen, **said):
        given.append(said)
        return [said]

    monkeypatch.setattr(mc_plus_forge, "wired", lambda tab: True)
    monkeypatch.setattr(mc_plus_forge, "prepared", prepared)
    monkeypatch.setattr(mc_plus_forge, "shape_words", lambda tab, args: "")
    monkeypatch.setattr(mc_plus_forge, "run", lambda tab, args, *rest, **named: [
        Image.new("RGB", size or args[0]["picture"].size, colour)])
    return given


@pytest.mark.parametrize("words, wanted", [
    ("scale by 50% to reduce it", "scale 50%"), ("scale 0.5x", "scale 50%"), ("scale to 1024 wide", "scale to 1024 wide"),
    ("scale to 1mp", "scale to 1mp"), ("scale it to .5 MP", "scale to 0.5mp"), ("scale this image down to 0.5mp", "scale to 0.5mp"),
    ("scale to 500k pixels", "scale to 0.5mp"), ("scale to under 2 megapixels", "scale to at most 2mp"),
    ("scale to at most 800 wide", "scale to at most 800 wide"), ("scale down by half", "scale 50%"),
    ("scale up 2x", "scale 200%"), ("crop to the face", "crop to the face"), ("crop 16:9", "crop 16:9"),
    ("rotate 90 left", "rotate 90 left"), ("flip horizontally", "flip horizontal"), ("noise 20", "noise 20%"),
    ("blur 30% outside", "blur 30% outside"), ("brightness -10%", "brightness -10%"), ("grayscale", "grayscale")])
def test_a_step_is_said_one_way(words, wanted):
    tool, _, rest = words.partition(" ")
    step, _left = edit.read(tool, rest)
    assert edit.said(step) == wanted
    assert edit.steps(edit.written([step])) == [step]


@pytest.mark.parametrize("words", ["", "sparkle 10%", "scale smaller", "crop to 1024 wide", "scale 50% banana",
                                   "scale up 50%", "scale down by 30%", "scale to 0mp"])
def test_what_is_no_step_is_refused(words):
    with pytest.raises(edit.EditRefused):
        edit.steps(words)


class TestWhatItMakes:
    @pytest.mark.parametrize("steps, size", [
        ("scale 50%", (100, 50)), ("scale to 400 wide", (400, 200)), ("crop 1:1", (100, 100)),
        ("crop left half", (100, 100)), ("crop 10%", (160, 80)), ("rotate 90", (100, 200)), ("pad 10 px", (220, 120)),
        ("pad 1:1", (200, 200)), ("scale to at most 1mp", (200, 100)), ("scale to at most 400 wide", (200, 100)),
        ("scale to at most 100 wide", (100, 50)), ("scale to 0.5mp", (1024, 512)), ("scale 50%; rotate 90; pad 10 px", (70, 120))])
    def test_its_size(self, steps, size):
        assert edit.edited(scene(), edit.steps(steps)).size == size

    def test_a_flip_and_a_quarter_turn_lose_nothing(self):
        picture = scene()
        assert edit.edited(picture, edit.steps("flip horizontal")).getpixel((5, 5)) == (30, 30, 200)
        there = edit.edited(picture, edit.steps("rotate 90; rotate 90 left; flip vertical; flip vertical"))
        assert numpy.array_equal(numpy.array(there), numpy.array(picture))

    def test_the_colours(self):
        def middle(steps):
            return edit.edited(Image.new("RGB", (8, 8), (100, 120, 140)), edit.steps(steps)).getpixel((4, 4))

        assert min(middle("brightness 20%")) > 100 and max(middle("brightness -20%")) < 140
        assert len(set(middle("grayscale"))) == 1
        warm = middle("warmth 50%")
        assert warm[0] > 100 and warm[2] < 140

    def test_noise_is_there_and_a_seed_repeats_it(self):
        flat = Image.new("RGB", (64, 64), (128, 128, 128))
        once, twice = (numpy.array(edit.edited(flat, edit.steps("noise 20%"), seed=5)) for _ in range(2))
        assert numpy.array_equal(once, twice) and once.std() > 5
        assert numpy.array(edit.edited(flat, edit.steps("noise 40%"), seed=5)).std() > once.std()

    def test_only_inside_or_outside_a_mask(self):
        mask = Image.new("L", (200, 100), 0)
        mask.paste(255, (0, 0, 100, 100))
        flat = numpy.array(scene())
        inside = numpy.array(edit.edited(scene(), edit.steps("noise 40% inside"), mask, seed=1))
        outside = numpy.array(edit.edited(scene(), edit.steps("noise 40% outside"), mask, seed=1))
        assert numpy.array_equal(inside[:, 100:], flat[:, 100:]) and not numpy.array_equal(inside[:, :100], flat[:, :100])
        assert numpy.array_equal(outside[:, :100], flat[:, :100]) and not numpy.array_equal(outside, flat)
        # A mask goes where the picture goes.
        turned = numpy.array(edit.edited(scene(), edit.steps("flip horizontal; noise 40% inside"), mask, seed=1))
        assert numpy.array_equal(turned[:, :100], flat[:, ::-1][:, :100])
        with pytest.raises(edit.EditRefused, match="need a mask"):
            edit.edited(scene(), edit.steps("noise 40% inside"))

    def test_what_is_see_through_stays_so(self):
        picture = Image.new("RGBA", (40, 40), (200, 30, 30, 0))
        made = edit.edited(picture, edit.steps("scale 50%; brightness 10%; noise 10%"))
        assert made.mode == "RGBA" and made.getchannel("A").getextrema() == (0, 0)

    def test_a_picture_too_large_is_refused(self):
        with pytest.raises(edit.EditRefused):
            edit.edited(scene(), edit.steps("scale 1000%; scale 1000%; scale 1000%"))


RECORDS = {
    "krea.edit": {"name": "krea.edit", "kind": "edit", "target": "img2img", "prompt": {"mode": "written"}},
    "krea.cat": {"name": "krea.cat", "kind": "image", "target": "txt2img", "prompt": {"mode": "written"}},
    "film": {"name": "film", "kind": macros.FRAME_VIDEO, "target": "wangp", "prompt": {"mode": "written"}}}


def read(text, attached=(), newest="@image.9"):
    found = chain.read(text, attached, newest, {1: "@image.4"}.get, RECORDS.get)
    return found and found["calls"]


@pytest.mark.parametrize("text, wanted", [
    ("@edit.scale 50% @edit.noise 10% @upscale.image2",
     ['<macro name="edit" picture="@image.2">scale 50%; noise 10%</macro>', '<macro name="upscale" picture="@step.1"/>']),
    ("@edit.scale by 50% to reduce the image but keep the aspect ratio",
     ['<macro name="edit" picture="@image.9">scale 50%</macro>']),
    ("@edit.noise 20% to add noise", ['<macro name="edit" picture="@image.9">noise 20%</macro>']),
    ("@edit.crop to the face, then @krea.edit make her smile",
     ['<macro name="edit" picture="@image.9">crop to the face</macro>',
      '<macro name="krea.edit" picture="@step.1">make her smile</macro>']),
    ("@krea.cat a cat on a beach, then @edit.grayscale",
     ['<macro name="krea.cat">a cat on a beach</macro>', '<macro name="edit" picture="@step.1">grayscale</macro>']),
    ("@edit.scale 50% @film she waves",
     ['<macro name="edit" picture="@image.9">scale 50%</macro>', '<macro name="film" first="@step.1">she waves</macro>']),
    ("@edit.scale 50% of @image.2 and @edit.scale 50% of @image.3",
     ['<macro name="edit" picture="@image.2">scale 50%</macro>', '<macro name="edit" picture="@image.3">scale 50%</macro>'])])
def test_a_message_that_says_it_all_is_its_calls(text, wanted):
    assert read(text) == wanted


def test_an_edit_macro_first_works_on_the_newest():
    assert read("@krea.edit make it night, then @edit.grayscale") == [
        '<macro name="krea.edit" picture="@image.9">make it night</macro>', '<macro name="edit" picture="@step.1">grayscale</macro>']


def test_several_attached_go_through_one_by_one_and_a_macro_takes_them_all():
    assert read("@edit.scale 50% @krea.edit side by side", ["@image.1", "@image.2"]) == [
        '<macro name="edit" picture="@image.1">scale 50%</macro>',
        '<macro name="edit" picture="@image.2">scale 50%</macro>',
        '<macro name="krea.edit" picture="@step.1 @step.2">side by side</macro>']


@pytest.mark.parametrize("text", [
    "@edit.brightness a bit", "@edit make it brighter", "@edit.scale 50% What do you think of it?",
    "How does @edit.scale work?", "@edit.brightness 20% warmer", "@edit.scale 50% and make it brighter",
    "@edit.noise 20% then @krea.edit a painting of @image.3 beside her", "@edit.scale 50% @deepvision", "scale it by 50%"])
def test_anything_else_is_the_models_to_read(text):
    assert read(text) is None


@pytest.mark.parametrize("text", [
    "@edit.sparkle 10%", "@edit.blur 30% outside", "@mask.7 @edit.blur 10%", "@mask.banana", "@krea.cat a cat @mask the cat"])
def test_what_there_is_none_of_is_refused(text):
    with pytest.raises(chain.ChainRefused):
        read(text)


class TestAMessage:
    def test_that_says_it_all_needs_no_model(self, plus, monkeypatch, quick):
        model = Model(monkeypatch)
        number = made_picture(plus)
        made_picture(plus, name="krea.dog")
        send(plus, f"@edit.scale 50% @edit.noise 10% @upscale.image{number}")
        assert model.requests == [] and model.checks == []
        edited, larger = worked(plus)
        assert (edited["state"], edited["prompt"], edited["lane"]) == (
            "done", "scale 50%; scale to at most 1mp; noise 10%", "quick")
        assert opened(edited).size == (100, 50) and quick == [(100, 50)]
        assert larger["state"] == "done" and opened(larger).size == (400, 200)
        # The original is as it was.
        assert opened(jobs._jobs[next(iter(jobs._jobs))]).size == (200, 100)

    def test_the_picture_before_the_upscale_is_brought_down_before_its_noise(self, plus, monkeypatch, quick):
        Model(monkeypatch)
        made_picture(plus, scene((3000, 1500)))
        send(plus, "@edit.noise 10%, then @upscale")
        worked(plus)
        assert quick[0][0] * quick[0][1] <= 1024 * 1024
        send(plus, "@edit.noise 10%", "op-2")
        assert "1mp" not in calls_of(plus)[0]["prompt"]

    def test_goes_on_into_a_macro_whose_prompt_the_model_writes(self, plus, monkeypatch):
        macro("krea.edit", target="img2img", kind="edit")
        given = drawn(monkeypatch)
        made_picture(plus)
        model = Model(monkeypatch, "A calm, cool night scene.")
        send(plus, "@edit.crop left half, then @krea.edit make it night")
        assert model.requests == []
        cropped, night = worked(plus)
        assert (cropped["state"], night["state"]) == ("done", "done"), night["error"]
        assert given[0]["picture"].size == (100, 100)
        assert night["draft"] == "make it night" and night["prompt"] == "A calm, cool night scene."
        assert "did not call" not in night["note"]

    def test_with_a_picture_attached_the_macro_is_still_given_the_edited_one(self, plus, monkeypatch):
        macro("krea.edit", target="img2img", kind="edit")
        given = drawn(monkeypatch)
        yours = made_picture(plus)
        Model(monkeypatch, "Night.")
        send(plus, "@edit.crop left half, then @krea.edit make it night", media={"kind": "image", "number": yours})
        cropped, night = worked(plus)
        assert night["state"] == "done" and given[0]["picture"].size == (100, 100)

    def test_the_picture_you_attached_is_the_one(self, plus, monkeypatch):
        Model(monkeypatch)
        first = made_picture(plus)
        made_picture(plus, name="krea.dog")
        send(plus, "@edit.flip.horizontal", media={"kind": "image", "number": first})
        (job,) = worked(plus)
        assert job["inputs"]["picture"] == f"@image.{first}" and opened(job).getpixel((5, 5)) == (30, 30, 200)

    def test_in_plain_words_is_the_models(self, plus, monkeypatch):
        number = made_picture(plus)
        model = Model(monkeypatch, f'<macro name="edit" picture="@image.{number}">brightness +10%</macro>')
        send(plus, "@edit make it a bit brighter")
        assert "[@edit]" in model.last_user()
        (job,) = worked(plus)
        assert (job["state"], job["prompt"]) == ("done", "brightness +10%")

    def test_a_reply_that_made_no_call_makes_no_steps_of_your_words(self, plus, monkeypatch):
        made_picture(plus)
        Model(monkeypatch, "How much brighter?")
        send(plus, "@edit make it a bit brighter")
        assert not snapshot(plus)["messages"][-1].get("plus_jobs")

    def test_a_step_that_cannot_be_read_is_said_on_its_card(self, plus, monkeypatch):
        number = made_picture(plus)
        Model(monkeypatch, f'<macro name="edit" picture="@image.{number}">sparkle 10%</macro>')
        send(plus, "@edit make it sparkle")
        (job,) = worked(plus)
        assert job["state"] == "failed" and "sparkle" in job["error"]

    def test_one_that_cannot_go_is_refused_in_a_sentence(self, plus, monkeypatch):
        Model(monkeypatch)
        assert refused(plus, {"text": "@edit.scale 50%"})["message"] == edit.NO_PICTURE
        made_picture(plus)
        assert refused(plus, {"text": "@edit.sparkle 10%"}, "op-2")["message"].startswith("There is no @edit.sparkle.")
        assert refused(plus, {"text": "@edit.scale 50% @image.99"}, "op-3")["message"] == (
            "There is no @image.99 in this conversation.")

    def test_in_an_ordinary_conversation_it_is_a_word(self, thread, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@edit.sparkle is a thing I typed")
        assert "[@edit]" not in model.last_user()

    def test_it_holds_no_card_and_stops_with_the_pictures(self, plus, monkeypatch):
        macro("krea.bird")
        Model(monkeypatch, '<macro name="krea.bird">A bird</macro>')
        made_picture(plus)
        send(plus, "@krea.bird a bird")
        send(plus, "@edit.scale 50%", "op-2")
        assert jobs._next(jobs.FORGE)["macro"] == "krea.bird"
        job = jobs._next(jobs.QUICK)
        assert job["macro"] == "edit"
        jobs.stop_lane(jobs.FORGE)
        jobs._work(job)
        assert (job["state"], job["outputs"]) == ("cancelled", [])


def test_the_tools_are_nobodys_macros(plus, monkeypatch):
    model = Model(monkeypatch)
    macro("krea.cat")
    send(plus, "hi")
    assert "@edit" not in model.system and "@mask" not in model.system
    assert not {"edit", "mask"} & {each["name"] for each in macros.catalog()}
    for name in tools.NAMES:
        with pytest.raises(macros.Refused):
            macro(name)
    assert mc_plus_history.used("@edit.scale 50% @mask.2", macros=())[0]
    assert mc_plus.resolve("krea.cat")["name"] == "krea.cat"
