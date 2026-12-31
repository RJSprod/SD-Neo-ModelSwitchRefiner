"""``@upscale`` in Conversation+ (:mod:`mc_plus_upscale`).

2026-12-29: "I can just pass that call to have the LLM upscale an image based on context of
conversation, or I can do something like @upscale.image2 and get a upscaled image returned".
The conversation, the store and the jobs are the real ones; the model is a list of events and
SeedVR2 a plain resize that ticks as it does.
"""

from __future__ import annotations

import logging

import pytest
from PIL import Image

import mc_moss_ref_upscale as network
import mc_plus
import mc_plus_history
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_upscale as upscale
import mc_seedvr2_runtime as runtime
from test_plus_attach import made_picture as made_job, refused
from test_plus_conversation import Model, chats, key_of, macro, plus, send, snapshot, store, thread  # noqa: F401


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    given = []

    def enlarged(picture, size, tick=None, say=None):
        given.append(picture.size)
        for done in range(5):
            if tick is not None and tick(done, 4):
                raise runtime.Stopped()
            if say is not None:
                say("Upscaling on the NVIDIA GeForce RTX 5090")  # its turn has come
        return picture.resize(size)

    monkeypatch.setattr(network, "enlarged", enlarged)
    monkeypatch.setattr(network, "ready", lambda: True)
    return given


def made_picture(conversation, **said) -> int:
    """A picture of the conversation's, by its number."""
    return made_job(conversation, **said)[1]


def calls_of(conversation):
    found = snapshot(conversation)
    return [found["plus"]["jobs"][each] for each in found["messages"][-1]["plus_jobs"]]


def worked(conversation) -> list:
    """The last reply's jobs, run as their lane runs them."""
    for one in calls_of(conversation):
        assert jobs._next(jobs.UPSCALE)["id"] == one["id"]
        jobs._work(jobs._jobs[one["id"]])
    return calls_of(conversation)


@pytest.mark.parametrize("text, pictures", [
    ("@upscale", []), ("please @upscale.", []), ("@upscale.image2", ["@image.2"]), ("@Upscale.image.2!", ["@image.2"]),
    ("@upscale.2 and @upscale.image3 @upscale.@image.2", ["@image.2", "@image.3"])])
def test_how_it_is_written(text, pictures):
    assert upscale.names_in(text) and upscale.pictures_in(text) == pictures


@pytest.mark.parametrize("text", ["upscale it", "@upscaler", "me@upscale.com", "@upscale-it", "x@upscale"])
def test_what_is_not_it(text):
    assert not upscale.names_in(text)


class TestAMessage:
    @pytest.mark.parametrize("text", ["@upscale.image{n}", "@upscale @image.{n}"])
    def test_of_nothing_but_names_needs_no_model(self, plus, monkeypatch, text):
        model = Model(monkeypatch)
        number = made_picture(plus)
        made_picture(plus, name="krea.dog")
        send(plus, text.format(n=number))
        assert model.requests == [] and model.checks == []
        (job,) = worked(plus)
        assert (job["state"], job["inputs"], job["lane"]) == ("done", {"picture": f"@image.{number}"}, "upscale")
        (output,) = job["outputs"]
        assert (output["kind"], output["number"], output["width"], output["height"]) == ("image", number + 2, 128, 96)

    def test_several_are_a_call_each(self, plus, monkeypatch):
        Model(monkeypatch)
        numbers = [made_picture(plus), made_picture(plus, name="krea.dog")]
        send(plus, " ".join(f"@upscale.{number}" for number in numbers))
        assert [job["inputs"]["picture"] for job in worked(plus)] == [f"@image.{number}" for number in numbers]

    def test_with_words_the_model_answers_and_chooses(self, plus, monkeypatch):
        number = made_picture(plus)
        made_picture(plus, name="krea.dog")
        model = Model(monkeypatch, f'The cat, then. <macro name="upscale" picture="@image.{number}"/>')
        send(plus, "@upscale the one with the cat")
        assert upscale.guide() in model.last_user() and model.checks == []
        (job,) = worked(plus)
        assert (job["state"], job["inputs"]["picture"]) == ("done", f"@image.{number}")

    def test_the_model_is_told_which_one_you_wrote(self, plus, monkeypatch):
        number = made_picture(plus)
        model = Model(monkeypatch, "On it.")
        send(plus, f"@upscale.image{number} please, it is lovely")
        assert f"The user named @image.{number}: upscale that." in model.last_user()
        # And when its reply calls nothing, it is upscaled all the same.
        (job,) = worked(plus)
        assert (job["state"], job["inputs"]["picture"]) == ("done", f"@image.{number}")

    def test_two_you_wrote_that_the_reply_did_not_call_are_two(self, plus, monkeypatch):
        first, second = made_picture(plus), made_picture(plus, name="krea.dog")
        Model(monkeypatch, "On it.")
        send(plus, f"@upscale.{first} and @upscale.{second} please")
        assert [job["inputs"]["picture"] for job in worked(plus)] == [f"@image.{first}", f"@image.{second}"]

    def test_another_picture_than_the_one_attached_may_be_chosen(self, plus, monkeypatch):
        first, second = made_picture(plus), made_picture(plus, name="krea.dog")
        Model(monkeypatch, f'<macro name="upscale" picture="@image.{first}"/>')
        send(plus, "@upscale the cat this dog looks at", media={"kind": "image", "number": second})
        assert [job["inputs"]["picture"] for job in worked(plus)] == [f"@image.{first}"]

    def test_a_call_with_no_picture_after_an_edit_is_the_edits_result(self, plus, monkeypatch):
        macro("krea.edit", target="img2img", kind="edit")
        yours = made_picture(plus)
        model = Model(monkeypatch, f'<macro name="krea.edit" picture="@image.{yours}">Night.</macro>')
        send(plus, "@krea.edit make it night", media={"kind": "image", "number": yours})
        (edit,) = calls_of(plus)
        newest = mc_plus.number_pictures(key_of(plus), [f"plus:{edit['id']}:1"])[f"plus:{edit['id']}:1"]
        with jobs._lock:
            jobs._jobs[edit["id"]].update(state=jobs.DONE, outputs=[
                {"kind": "image", "number": newest, "width": 32, "height": 24, "file": f"{edit['id']}-1.png"}])
        Image.new("RGB", (32, 24)).save(jobs.outputs_root() / f"{edit['id']}-1.png")
        model.reply = '<macro name="upscale"/>'
        send(plus, "@upscale", "op-2")
        (job,) = worked(plus)
        assert (job["state"], job["inputs"]["picture"]) == ("done", f"@image.{newest}")

    def test_with_nothing_said_and_no_call_it_is_the_newest(self, plus, monkeypatch):
        made_picture(plus)
        newest = made_picture(plus, name="krea.dog")
        model = Model(monkeypatch, "On it.")
        send(plus, "@upscale")
        assert len(model.requests) == 1
        (job,) = worked(plus)
        assert job["inputs"]["picture"] == f"@image.{newest}"
        assert f"the newest was used: @image.{newest}." in job["note"]

    def test_a_call_of_two_pictures_is_two(self, plus, monkeypatch):
        first, second = made_picture(plus), made_picture(plus, name="krea.dog")
        Model(monkeypatch, f'<macro name="upscale" picture="@image.{first} @image.{second}"/>')
        send(plus, "@upscale them both")
        assert [job["inputs"]["picture"] for job in worked(plus)] == [f"@image.{first}", f"@image.{second}"]

    def test_a_macros_new_picture_is_upscaled_after_it(self, plus, monkeypatch):
        macro("krea.bird")
        Model(monkeypatch, '<macro name="krea.bird">A bird</macro> <macro name="upscale" picture="@step.1"/>')
        send(plus, "@krea.bird a bird, then @upscale it")
        bird, larger = calls_of(plus)
        assert (bird["macro"], larger["macro"], larger["inputs"]) == ("krea.bird", "upscale", {"picture": "@step.1"})
        # It waits for the bird, on a lane of its own.
        assert jobs._next(jobs.UPSCALE) is None

    def test_one_that_cannot_go_is_refused_in_a_sentence(self, plus, monkeypatch):
        Model(monkeypatch)
        number = made_picture(plus)
        assert refused(plus, {"text": "@upscale.image99"})["message"] == "There is no @image.99 in this conversation."
        monkeypatch.setattr(network, "ready", lambda: False)
        assert refused(plus, {"text": f"@upscale.image{number}"}, "op-r2")["message"] == upscale.NOT_READY

    def test_in_an_ordinary_conversation_it_is_a_word(self, thread, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@upscale.image99 is a thing I typed")
        assert "[@upscale]" not in model.last_user()

    def test_it_is_none_of_your_macros(self, plus, monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat")
        send(plus, "hi")
        assert "upscale" not in model.system
        assert "upscale" not in [each["name"] for each in macros.catalog()]
        with pytest.raises(macros.Refused):
            macro("upscale")

    def test_the_at_list_remembers_the_tool_alone(self):
        assert mc_plus_history.used("@upscale.image2 @upscale", macros=())[0] == ["upscale", "upscale"]


class TestTheRun:
    def test_a_picture_is_brought_down_to_a_megapixel_and_never_up(self, quick):
        for size, wanted in (((4000, 3000), (1182, 886)), ((1024, 1024), (1024, 1024)), ((400, 300), (400, 300))):
            assert upscale.upscaled(Image.new("RGB", size)).size == (wanted[0] * 4, wanted[1] * 4)
            assert quick.pop() == wanted

    def test_what_it_was_made_with_goes_on_with_it(self):
        picture = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
        picture.info["parameters"] = "a cat\nSteps: 8, Seed: 5"
        made = upscale.upscaled(picture)
        assert made.info["parameters"] == ("a cat\nSteps: 8, Seed: 5, Postprocess upscale by: 4, "
                                           "Postprocess upscaler: SeedVR2 3B")
        assert made.getpixel((10, 10)) == (255, 255, 255)
        assert "parameters" not in upscale.upscaled(Image.new("RGB", (8, 8))).info

    def started(self, plus, monkeypatch):
        Model(monkeypatch)
        send(plus, f"@upscale.{made_picture(plus)}")
        return jobs._next(jobs.UPSCALE)

    def test_its_card_says_how_far_it_is(self, plus, monkeypatch):
        job = self.started(plus, monkeypatch)
        seen = []
        real = jobs._live
        monkeypatch.setattr(jobs, "_live", lambda one, **changes: (real(one, **changes), seen.append(changes)))
        jobs._work(job)
        shares = [each["progress"]["fraction"] for each in seen if each.get("progress")]
        assert shares == [0, 0.25, 0.5, 0.75, 1] and [each["progress"]["text"] for each in seen
                                                      if each.get("progress")][:2] == [
            "Waiting to upscale", "Upscaling on the NVIDIA GeForce RTX 5090"]
        assert job["progress"] is None

    @pytest.mark.parametrize("how", [lambda job: jobs.cancel(job["id"]), lambda job: jobs.stop_lane(jobs.FORGE)])
    def test_cancel_and_stop_all_images_stop_it(self, plus, monkeypatch, how):
        job = self.started(plus, monkeypatch)
        how(job)
        jobs._work(job)
        assert (job["state"], job["outputs"]) == ("cancelled", [])

    def test_a_failure_is_a_sentence_on_its_card(self, plus, monkeypatch, caplog):
        def broken(*_, **__):
            raise MemoryError("no")

        job = self.started(plus, monkeypatch)
        monkeypatch.setattr(network, "enlarged", broken)
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            jobs._work(job)
        assert job["state"] == "failed" and "could not be upscaled (MemoryError)" in job["error"]
        assert "upscale failed (MemoryError)" in caplog.text

    def test_what_kept_it_from_a_card_is_said_as_it_is(self, plus, monkeypatch):
        def broken(*_, **__):
            raise runtime.Failed("SeedVR2 needs an NVIDIA graphics card, and none was found.")

        job = self.started(plus, monkeypatch)
        monkeypatch.setattr(network, "enlarged", broken)
        jobs._work(job)
        assert job["state"] == "failed" and job["error"] == (
            "The picture could not be upscaled. SeedVR2 needs an NVIDIA graphics card, and none was found. "
            "model_chain.log has the details.")

    def test_it_waits_for_no_picture_and_holds_none_up(self, plus, monkeypatch):
        macro("krea.bird")
        Model(monkeypatch, '<macro name="krea.bird">A bird</macro>')
        send(plus, "@krea.bird a bird")
        send(plus, f"@upscale.{made_picture(plus)}", "op-2")
        assert jobs._next(jobs.FORGE)["macro"] == "krea.bird"
        assert jobs._next(jobs.UPSCALE)["macro"] == "upscale"
        assert set(jobs.LANES) == {"forge", "wangp", "upscale", "quick"}

    def test_a_blurry_one_says_what_was_done_on_its_card(self, plus, monkeypatch):
        import mc_upscale_blur

        job = self.started(plus, monkeypatch)
        monkeypatch.setattr(mc_upscale_blur, "made_at", lambda picture, size, least: (picture.width * 2, picture.height * 2))
        jobs._work(job)
        assert job["state"] == "done" and "it was made 2 times" in job["note"]


class TestToASize:
    """2026-12-31: "id like to set a target megapixel for @upscale ... I need to be able to tell LLM pixel
    budget as a target"."""

    @pytest.mark.parametrize("text, words", [
        ("@upscale to 0.5mp", "to 0.5mp"), ("@upscale.image2 to 4 megapixels", "to 4mp"), ("@upscale @image.2 to 4mp", "to 4mp"),
        ("then @upscale it to 2048 wide", "to 2048 wide"), ("@upscale 2x", "200%"), ("to 4mp", "to 4mp"),
        ("@upscale", ""), ("@upscale the cat", ""), ("make it sharper", ""), ("to 4mp and prettier", "")])
    def test_how_it_is_said(self, text, words):
        assert upscale.sized(text) == words

    @pytest.fixture(autouse=True)
    def sharp(self, monkeypatch):
        import mc_upscale_blur

        monkeypatch.setattr(mc_upscale_blur, "softness", lambda picture: 0.0)

    @pytest.mark.parametrize("size, words, wanted", [
        ((200, 100), "to 0.5mp", (1024, 512)), ((2000, 1000), "to 0.5mp", (1024, 512)),
        ((1024, 1024), "to 4mp", (2048, 2048)), ((200, 100), "to 1000 wide", (1000, 500)), ((200, 100), "2x", (400, 200))])
    def test_it_is_that_size(self, quick, size, words, wanted):
        picture = Image.new("RGB", size)
        asked, said = upscale.asked_size(picture, words)
        assert (upscale.upscaled(picture, wanted=asked).size, said) == (wanted, "")
        assert quick[0][0] * quick[0][1] <= upscale.MOST

    def test_what_seedvr2_cannot_do_is_scaled_plainly_and_said(self, monkeypatch):
        made, notes = [], []
        monkeypatch.setattr(network, "enlarged", lambda picture, size, tick=None, say=None: (
            made.append(size), picture.resize(size))[1])
        assert upscale.upscaled(Image.new("RGB", (100, 100)), blurred=notes.append, wanted=(1000, 1000)).size == (1000, 1000)
        assert made == [(400, 400)] and notes == [upscale.PLAINLY.format(400, 400)]

    def test_sixteen_megapixels_is_the_most(self):
        size, said = upscale.asked_size(Image.new("RGB", (1000, 1000)), "to 40mp")
        assert size == (4096, 4096) and said == upscale.TOO_MANY.format(4096, 4096)

    def test_a_message_that_says_it_needs_no_model(self, plus, monkeypatch):
        model = Model(monkeypatch)
        number = made_picture(plus)
        send(plus, f"@upscale.image{number} to 0.25mp")
        assert model.requests == []
        (job,) = worked(plus)
        assert (job["state"], job["prompt"], job["inputs"]["picture"]) == ("done", "to 0.25mp", f"@image.{number}")
        with Image.open(jobs.outputs_root() / f"{job['id']}-1.png") as made:
            assert abs(made.width * made.height / 1024 / 1024 - 0.25) < 0.005

    def test_the_model_writes_it_in_its_call(self, plus, monkeypatch):
        number = made_picture(plus)
        model = Model(monkeypatch, f'Here. <macro name="upscale" picture="@image.{number}">to 0.25mp</macro>')
        send(plus, "@upscale the one with the cat to 0.25mp")
        assert "to 4mp" in str(model.requests[-1].messages)
        (job,) = calls_of(plus)
        assert job["prompt"] == "to 0.25mp"

    def test_words_that_are_no_size_are_left_out_of_its_call(self, plus, monkeypatch):
        number = made_picture(plus)
        Model(monkeypatch, f'<macro name="upscale" picture="@image.{number}">make it crisp</macro>')
        send(plus, "@upscale the one with the cat")
        (job,) = worked(plus)
        assert (job["state"], job["prompt"]) == ("done", "")

    def test_a_reply_that_forgot_it_keeps_your_size(self, plus, monkeypatch):
        made_picture(plus)
        Model(monkeypatch, "Sure.")
        send(plus, "Please @upscale to 0.25mp the one with the cat")
        (job,) = calls_of(plus)
        assert job["prompt"] == "to 0.25mp"
