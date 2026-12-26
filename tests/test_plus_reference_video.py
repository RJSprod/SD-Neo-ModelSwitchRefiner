"""Reference to video: MiniMax H3's Ref2VA model as a macro (docs/28 §106).

2026-12-23: "I want to support minimax h3 input image as reference (not first or last
image) ... it should support only one image input ... i should be able to attach a first
and / or last image, but i would need to tell the LLM explicitly. So if i just pass one
image and don't declare ... the model should know to choose the most relevant single image
as a reference. BUT ... "create a new video with the reference image 1, and make image 2
the last image"."
"""

from __future__ import annotations

import types

import pytest

import mc_plus
import mc_plus_api as api
import mc_plus_guides as guides
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_objects as objects
from prompt_master.chat.history import Message
from test_plus_api import a_wangp_snapshot
from test_plus_jobs import Mini, call, data, job, key  # noqa: F401
from test_plus_pictures_in_order import pictures

FORM = {"prompt": "a cat walks", "resolution": "832x480", "seed": 5, "image_prompt_type": "SV",
        "video_prompt_type": "V-UKI"}


def settings(target="ref2va", **form):
    return {"target": target, "model": {"type": "minimax_h3_ref2va"},
            "snapshot": {"model_type": "minimax_h3_ref2va", "settings": dict(FORM, **form)}}


def made(name="mini.ref", kind="ref_video", target="ref2va", **fields):
    return macros.create(target="wangp", family="minimax_h3", kind=kind, name=name,
                         settings=settings(target), **fields)


def run(key, monkeypatch, given="", carried=(), offered=None, prompt="she dances", **inputs):
    """``(job, what Mini Paint was handed)`` for one call, run to its end."""
    mini = Mini(monkeypatch, ["done"], [])
    (found,) = jobs.create(key, [call("mini.ref", prompt, **inputs)], [jobs.new_id()],
                           named=["mini.ref"], given=given, pictures=list(carried), offered=offered)
    jobs._work(jobs._next("wangp"))
    return job(found["id"]), (mini.submitted[0] if mini.submitted else None)


def widths(sent):
    """Each picture handed over by its width, which :func:`pictures` gives by number."""
    return {slot: [each.size[0] // 10 for each in value] if isinstance(value, list)
            else value.size[0] // 10 for slot, value in (sent["images"] or {}).items()}


def flags(sent):
    held = sent["macro"]["snapshot"]["settings"]
    return held["image_prompt_type"], held["video_prompt_type"]


def you(text, *files):
    more = [{"path": name} for name in files[1:]]
    return Message(role="user", versions=[text], image_path=files[0] if files else "",
                   **({"more_images": more} if more else {}))


def decide(key, *messages):
    return mc_plus.decide(key, list(messages), "send")


class TestTheKind:
    def test_only_the_model_that_takes_references_makes_it(self):
        assert macros.kinds_for("wangp", reference=True) == ("ref_video", "video", "frame_video")
        assert macros.reads_reference("wangp", settings()) is True
        assert macros.reads_reference("wangp", settings("fl2va")) is False
        assert macros.reads_reference("txt2img", settings()) is False
        with pytest.raises(macros.Refused):
            made(target="fl2va")

    def test_a_snapshot_of_it_starts_on_a_reference_and_of_fl2va_on_a_first_frame(self, monkeypatch):
        import mc_wangp

        found = a_wangp_snapshot(target="ref2va", family="minimax_h3", fields=["start", "end", "references"])
        monkeypatch.setattr(mc_wangp, "macros_module",
                            lambda: types.SimpleNamespace(snapshot=lambda model=None: found))
        status, shown = api.snapshot_wangp()
        assert status == 200 and shown["kind"] == "ref_video" and shown["name"] == "minimax.ref"
        assert shown["kinds"][0] == {"value": "ref_video", "label": "Reference to video"}
        assert shown["size_modes"] is True and shown["note_words"]["limit"] == 1
        found["target"] = "fl2va"
        shown = api.snapshot_wangp()[1]
        assert shown["kind"] == "frame_video"
        assert [each["value"] for each in shown["kinds"]] == ["video", "frame_video"]

    def test_it_is_read_back_and_a_macro_of_before_can_be_made_one(self):
        record = made()
        assert macros.get("mini.ref")["kind"] == "ref_video"
        assert macros.public(record)["picture_limit"] == 1
        old = made("mini.old", kind="frame_video")
        assert "ref_video" in macros.public(old)["kinds"]
        assert macros.update(old["id"], {"kind": "ref_video"})["kind"] == "ref_video"
        other = made("mini.fl", kind="frame_video", target="fl2va")
        with pytest.raises(macros.Refused):
            macros.update(other["id"], {"kind": "ref_video"})

    def test_its_snapshot_is_taken_again_of_the_same_model_alone(self):
        record = made()
        macros.retake(record["id"], target="wangp", family="minimax_h3", settings=settings(), sheet=[])
        with pytest.raises(macros.Refused, match="Ref2VA"):
            macros.retake(record["id"], target="wangp", family="minimax_h3",
                          settings=settings("fl2va"), sheet=[])

    def test_its_guide_is_its_own(self):
        text = guides.system_guide("minimax_h3", "ref_video")
        assert text == made()["guide"] and "<Subject 1>" in text and "\n" not in text
        assert text not in (guides.system_guide("minimax_h3", "video"),
                            guides.system_guide("minimax_h3", "frame_video"), guides.FALLBACK)


class TestWhatWanGPIsHanded:
    def test_one_picture_is_the_reference_and_no_frame(self, key, monkeypatch):
        made()
        carried = pictures(key, 1)
        done, sent = run(key, monkeypatch, carried=carried, picture="@image.1")
        assert widths(sent) == {"references": [1]}
        # The video the snapshot continued stays, and its shape is the video's: its KI, which
        # would stretch the reference to it, is I.
        assert flags(sent) == ("V", "V-UI")

    def test_reference_image_1_and_make_image_2_the_last_image(self, key, monkeypatch):
        made()
        carried = pictures(key, 2)
        done, sent = run(key, monkeypatch, carried=carried, picture="@image.1", last="@image.2")
        assert widths(sent) == {"references": [1], "end": 2}
        assert flags(sent) == ("VE", "V-UI")     # an S with no first frame is refused by WanGP
        assert "left out" not in done["note"]

    def test_a_first_a_last_and_a_reference(self, key, monkeypatch):
        made()
        done, sent = run(key, monkeypatch, carried=pictures(key, 3), first="@image.1",
                         last="@image.3", picture="@image.2")
        assert widths(sent) == {"start": 1, "end": 3, "references": [2]}
        assert flags(sent) == ("SE", "V-UI")

    def test_a_frame_alone_runs_with_no_reference(self, key, monkeypatch):
        made()
        done, sent = run(key, monkeypatch, carried=pictures(key, 1), first="@image.1")
        assert widths(sent) == {"start": 1} and flags(sent) == ("S", "V-U")

    def test_a_picture_injected_as_a_frame_by_the_snapshot_is_a_reference_here(self):
        own = {"settings": {"image_prompt_type": "", "video_prompt_type": "FI"}}
        found = jobs.with_picture_places(own, {"references": [object()]})
        assert found["settings"]["video_prompt_type"] == "I"
        assert own["settings"]["video_prompt_type"] == "FI"

    def test_the_macros_own_snapshot_is_left_as_it_is(self, key, monkeypatch):
        made()
        run(key, monkeypatch, carried=pictures(key, 1), picture="@image.1")
        assert macros.get("mini.ref")["settings"] == settings()

    def test_another_wangp_macro_is_handed_its_flags_as_they_were(self, key, monkeypatch):
        made("mini.go", kind="frame_video")
        mini = Mini(monkeypatch, ["done"], [])
        jobs.create(key, [call("mini.go", "x", first="@image.1")], [jobs.new_id()], named=["mini.go"],
                    pictures=pictures(key, 1))
        jobs._work(jobs._next("wangp"))
        assert flags(mini.submitted[0]) == ("SV", "V-UKI")

    def test_its_shape_is_the_first_frames_before_the_references(self):
        record = {"target": "wangp", "size": {"width": 832, "height": 480, "mode": "picture"}}
        tall, wide = types.SimpleNamespace(size=(480, 832)), types.SimpleNamespace(size=(832, 480))
        found = jobs._size_for(record, {"first": tall, "picture": wide})
        assert found["width"] < found["height"]
        found = jobs._size_for(record, {"picture": wide, "last": tall})
        assert found["width"] > found["height"]


class TestWhichPictureIsWhich:
    def test_a_picture_left_without_a_place_is_the_reference(self, key, monkeypatch):
        made()
        done, sent = run(key, monkeypatch, carried=pictures(key, 2), last="@image.2")
        assert widths(sent) == {"end": 2, "references": [1]}

    def test_a_frame_named_among_the_references_is_none(self, key, monkeypatch):
        made()
        done, sent = run(key, monkeypatch, carried=pictures(key, 2), picture="@image.2 @image.1",
                         last="@image.2")
        assert widths(sent) == {"end": 2, "references": [1]} and "left out" not in done["note"]

    def test_the_one_the_model_chose_of_several_is_kept(self, key, monkeypatch):
        made()
        done, sent = run(key, monkeypatch, carried=pictures(key, 3), picture="@image.3")
        assert widths(sent) == {"references": [3]}

    def test_several_named_run_the_first_and_the_card_says_so(self, key, monkeypatch):
        made()
        done, sent = run(key, monkeypatch, carried=pictures(key, 3), picture="@image.2 @image.3")
        assert widths(sent) == {"references": [2]}
        assert done["note"] == ("It takes one reference picture, so @image.2 went to it and @image.3 "
                                "was left out.")

    def test_a_picture_your_message_did_not_carry_gives_way_to_yours(self, key, monkeypatch):
        made()
        names = pictures(key, 3)
        done, sent = run(key, monkeypatch, carried=names[1:], picture="@image.1")
        assert widths(sent) == {"references": [2]}

    def test_the_same_picture_may_be_both(self, key, monkeypatch):
        made()
        done, sent = run(key, monkeypatch, carried=pictures(key, 1), picture="@image.1",
                         first="@image.1")
        assert widths(sent) == {"start": 1, "references": [1]}

    def test_with_none_carried_the_newest_of_yours_and_with_none_at_all_a_sentence(self, key, monkeypatch):
        made()
        pictures(key, 2)
        done, sent = run(key, monkeypatch, given="@image.2")
        assert widths(sent) == {"references": [2]}
        done, sent = run(key, monkeypatch)
        assert sent is None and done["state"] == "failed"
        assert done["error"] == (
            '@mini.ref works from a reference picture, and none was given or named. Say "prompt only" '
            "to make it without one.")

    def test_offered_pictures_leave_a_frame_where_it_is(self, key, monkeypatch):
        made()
        pictures(key, 2)
        done, sent = run(key, monkeypatch, last="@image.2", offered={"base": ["@image.1"], "results": []})
        assert widths(sent) == {"end": 2, "references": [1]}


class TestWhatTheModelIsTold:
    def test_the_list_says_what_it_is_and_the_note_which_picture_is_which(self, key):
        made(label="Mia")
        assert mc_plus.macro_note(macros.get("mini.ref")) == (
            '@mini.ref: new video of who or what a reference picture shows, MiniMax H3, "Mia", takes '
            'that one picture, as picture="@image.N", or picture="none" when the user wants none')
        assert "only when the user says which picture the video starts or ends on" in mc_plus.plus_note(key)

    def test_with_no_such_macro_the_note_is_as_it_was(self, key):
        made(kind="frame_video")
        assert "reference picture shows" not in mc_plus.plus_note(key)
        assert mc_plus.check_question(macros.catalog()) == mc_plus.check_question()
        assert "first" not in str(mc_plus.check_schema())

    def test_its_reference_says_the_roles_and_how_the_prompt_numbers_them(self):
        block = mc_plus.guide_block(made())
        assert "choose the one that shows best what the video is of" in block
        assert "with both, the first frame is <Picture 1>, the last <Picture 2> and the reference " \
               "<Picture 3>" in block
        # The call is the last line: what goes with a call already opened leaves it out.
        assert block.splitlines()[-1] == ('Call it in your reply as <macro name="mini.ref" '
                                          'picture="@image.N">the prompt</macro>.')
        assert mc_plus.without_guides(block + "\nHere it is.") == "Here it is."

    def test_h3s_labels_stay_in_a_call_written_again(self):
        words = '<Subject 1> is Mia from <Picture 1>. <b>Bold</b> <macro name="x">'
        text = mc_plus.written("mini.ref", words, {"picture": "@image.1"})
        (found,) = mc_plus.calls(text)
        assert found["prompt"] == '<Subject 1> is Mia from <Picture 1>. ‹b›Bold‹/b› ‹macro name="x"›'


class TestYouSayWhichIsAFrame:
    @pytest.mark.parametrize("text, asked", [
        ("create a new video with the reference image 1, and make image 2 the last image", True),
        ("start on image 1", True), ("it should end with image 2", True),
        ("image 2 is the closing shot", True), ("use this as the opening", True),
        ("make a video of her dancing", False), ("make an image", False),
        ("she opens her arms", True), ("open the door", False), ("with @last.macro please", False)])
    def test_the_words(self, text, asked):
        assert mc_plus.frames_asked([you(text)]) is asked

    def test_a_few_messages_back_still_count_and_a_replys_words_never(self):
        said = you("end on image 2")
        assert mc_plus.frames_asked([said, you("slower"), you("again")]) is True
        assert mc_plus.frames_asked([said] + [you("again")] * 4) is False
        assert mc_plus.frames_asked([Message(role="assistant", versions=["the last frame"]),
                                     you("again")]) is False

    @pytest.mark.parametrize("attrs", ['first="@image.1"', 'last="@image.1"',
                                       'first="@image.2" picture="@image.1"'])
    def test_a_frame_you_did_not_ask_for_is_the_reference(self, attrs):
        made()
        text = f'On it.\n\n<macro name="mini.ref" {attrs} seed="4"><Subject 1> walks.</macro>\n\nThere.'
        settled, (found,), notes = mc_plus.settle(text, frames=False)
        assert found["inputs"] == {"picture": "@image.1"} and found["prompt"] == "<Subject 1> walks."
        assert settled.startswith("On it.") and settled.endswith("There.")
        assert any("it is the reference" in note for note in notes)

    def test_one_you_asked_for_stays_and_another_macros_is_never_touched(self):
        made()
        made("mini.go", kind="frame_video")
        text = '<macro name="mini.ref" picture="@image.1" last="@image.2">x</macro>'
        assert mc_plus.settle(text, frames=True)[0] == text
        text = '<macro name="mini.go" first="@image.1">x</macro>'
        assert mc_plus.settle(text, frames=False)[0] == text

    def test_a_message_says_whether_it_asked(self, key):
        made()
        pictures(key, 2)
        assert decide(key, you("@mini.ref she dances", "p1.jpg"))["frames"] is False
        assert decide(key, you("@mini.ref end on image 2", "p1.jpg", "p2.jpg"))["frames"] is True


class TestAFixedPrompt:
    def fixed(self):
        return made(prompt={"mode": "fixed", "text": "she dances"})

    def test_one_picture_runs_at_once_as_the_reference(self, key):
        self.fixed()
        pictures(key, 1)
        found = decide(key, you("@mini.ref", "p1.jpg"))
        assert found["canned"] == '<macro name="mini.ref" picture="@image.1"/>'

    @pytest.mark.parametrize("text, files", [("@mini.ref", ("p1.jpg", "p2.jpg")),
                                             ("@mini.ref end on this", ("p1.jpg",))])
    def test_which_is_which_is_the_models_to_read(self, key, text, files):
        self.fixed()
        pictures(key, 2)
        found = decide(key, you(text, *files))
        assert found["canned"] is None
        assert "It runs its own prompt: write none." in found["guides"]
        assert 'Call it in your reply as <macro name="mini.ref" picture="@image.N"/>.' in found["guides"]
        assert guides.system_guide("minimax_h3", "ref_video") not in found["guides"]


class TestTheCheck:
    def test_the_answer_may_name_a_frame_too(self):
        made()
        every = macros.catalog()
        assert '"last": "@image.N"' in mc_plus.check_question(every)
        form = mc_plus.check_schema(every)["anyOf"][1]
        assert {"first", "last"} <= set(form["properties"]) and "last" not in form["required"]
        found = mc_plus.read_check('{"make": true, "macro": "mini.ref", "prompt": "she dances", '
                                   '"picture": "@image.1", "last": "@image.2"}', every)
        assert found["picture"] == "@image.1" and found["frames"] == {"last": "@image.2"}


class TestAVideosOwnSettings:
    def test_one_made_with_ref2va_works_from_a_reference(self, monkeypatch, tmp_path):
        import mc_wangp

        answer = a_wangp_snapshot(target="ref2va", family="minimax_h3")
        monkeypatch.setattr(mc_wangp, "macros_module",
                            lambda: types.SimpleNamespace(snapshot_of_file=lambda path: answer))
        item = types.SimpleNamespace(name="clip.mp4", path=tmp_path / "clip.mp4", attach="")
        record, about = objects._wangp_macro(item, picture=False)
        assert record["kind"] == "ref_video"
        assert 'picture="@image.N">the prompt</macro>' in about and "never its first or last frame" in about
        assert 'picture="@image.N"/>, it makes another' in about


class TestTheConversation:
    def test_the_users_example_from_reply_to_wangp(self, key, monkeypatch):
        """What a reply saves of the example, run: its frames kept because you asked."""
        made()
        carried = pictures(key, 2)
        plus = decide(key, you("@mini.ref create a new video with the reference image 1, and make "
                               "image 2 the last image", "p1.jpg", "p2.jpg"))
        assert plus["picture"] == "@image.1 @image.2"
        reply = ('Coming up.\n\n<macro name="mini.ref" picture="@image.1" last="@image.2"><Subject 1> is '
                 'Mia from <Picture 2>. The video ends on <Picture 1>.</macro>')
        settled, calls, _ = mc_plus.settle(reply, mentioned=plus["mentioned"], words=plus["words"],
                                           picture=plus["picture"], frames=plus["frames"])
        assert settled == reply
        mini = Mini(monkeypatch, ["done"], [])
        jobs.create(key, calls, [jobs.new_id()], named=plus["named"], pictures=carried)
        jobs._work(jobs._next("wangp"))
        (sent,) = mini.submitted
        assert widths(sent) == {"references": [1], "end": 2}
        assert sent["prompt"] == "<Subject 1> is Mia from <Picture 2>. The video ends on <Picture 1>."


class TestNoReference:
    """2026-12-23: "generate without a reference or any images at all on a ref2v model ... I
    can choose text only input image, and toggle the reference separately"."""

    def test_the_prompt_alone(self, key, monkeypatch):
        made()
        pictures(key, 2)
        # Pictures your message carried, an older one of yours and those offered are left out.
        for more in ({}, {"carried": ["@image.1"], "given": "@image.1"},
                     {"offered": {"results": [], "base": ["@image.2"]}}):
            done, sent = run(key, monkeypatch, picture="none", **more)
            assert sent, done.get("error")
            assert not sent["images"] and flags(sent) == ("", "V-U")

    def test_a_first_frame_and_no_reference(self, key, monkeypatch):
        made()
        pictures(key, 2)
        done, sent = run(key, monkeypatch, carried=["@image.1", "@image.2"], picture="none",
                         first="@image.1")
        assert widths(sent) == {"start": 1} and flags(sent) == ("S", "V-U")

    def test_a_reply_that_says_so_is_kept_whatever_the_words(self):
        made()
        text = '<macro name="mini.ref" picture="none" first="@image.1">x</macro>'
        settled, (found,), _ = mc_plus.settle(text, frames=False,
                                              each=(["@image.1", "@image.2"], ["@image.1", "@image.2"]))
        assert settled == text and found["inputs"] == {"picture": "none", "first": "@image.1"}
        text = '<macro name="mini.ref" picture="none">x</macro>'
        assert mc_plus.settle(text, frames=False, each=([], ["@image.1", "@image.2"]))[0] == text

    def test_a_run_added_keeps_it(self):
        assert jobs.named_inputs({"inputs": {"picture": "none", "first": "@image.1"}}) == {
            "picture": "none", "first": "@image.1"}

    @pytest.mark.parametrize("text, asked", [
        ("prompt only", True), ("text only please", True), ("make it with no image", True),
        ("without a reference picture", True), ("no input image", True), ("just the prompt", True),
        ("make a video of her dancing", False), ("use image 1", False),
        ("no last image, image 1 is the reference", False), ("she reads only the news", False)])
    def test_the_words(self, text, asked):
        assert mc_plus.no_picture_asked(text) is asked

    def test_a_macro_the_reply_did_not_call(self):
        made()
        for words, picture, inputs in (("prompt only: a dog", "", {"picture": "none"}),
                                       ("prompt only: a dog", "@image.1", {"picture": "@image.1"}),
                                       ("a dog", "", {})):
            _, (found,), _ = mc_plus.settle("Sure.", mentioned=["mini.ref"], words=words, picture=picture)
            assert found["inputs"] == inputs

    def test_a_fixed_prompt_is_the_models_to_call(self, key):
        made(prompt={"mode": "fixed", "text": "she dances"})
        assert decide(key, you("@mini.ref no reference"))["canned"] is None
        assert decide(key, you("@mini.ref"))["canned"] == '<macro name="mini.ref"/>'

    def test_the_model_is_told_and_the_check_may_say_it(self, key):
        made()
        every = macros.catalog()
        assert 'write picture="none"' in mc_plus.guide_block(every[0])
        assert 'call it with picture="none"' in mc_plus.plus_note(key)
        assert '"picture": "none"' in mc_plus.check_question(every)
        found = mc_plus.read_check('{"make": true, "macro": "mini.ref", "picture": "none"}', every)
        assert found["picture"] == "none"

    def test_the_next_message_is_not_offered_older_pictures_for_it(self):
        import mc_plus_refer

        made()
        assert mc_plus_refer._worked_from('<macro name="mini.ref" picture="none">x</macro>') == ("none", [])
        assert mc_plus_refer._worked_from('<macro name="mini.ref">x</macro>') == ("unknown", [])


RESOLUTIONS = {"block": 32, "locked": False, "max_width": 1920, "max_height": 1920, "min_pixels": 0,
               "budget": 0, "presets": [
                   {"value": "1024x1024", "label": "1024x1024 (1:1)", "recommended": True},
                   {"value": "1344x768", "label": "1344x768 (16:9)", "recommended": True},
                   {"value": "768x1344", "label": "768x1344 (9:16)", "recommended": True},
                   {"value": "640x640", "label": "640x640 (1:1)", "recommended": True}]}


class TestItsShapeIsItsReferences:
    """2026-12-26: a wide picture came out as a perfect square, and "i want our reference
    macro to use first reference image as output dimensions"."""

    @pytest.fixture
    def wide(self, key):
        """``@image.1``, 2100 by 900."""
        from PIL import Image

        mc_plus.keep_original("wide.jpg", Image.new("RGB", (2100, 900), "red"))
        mc_plus.number_pictures(key, ["wide.jpg"])
        return ["@image.1"]

    @staticmethod
    def square(**fields):
        record = macros.create(target="wangp", family="minimax_h3", kind="ref_video", name="mini.ref",
                               settings=settings(resolution="1024x1024", image_prompt_type=""),
                               sheet=macros.wangp_sheet(settings(resolution="1024x1024")["snapshot"]["settings"]), **fields)
        return macros.update(record["id"], {"resolutions": RESOLUTIONS})

    @staticmethod
    def sent_for(key, monkeypatch, wide, call_, files=()):
        mini = Mini(monkeypatch, ["done"], list(files))
        (found,) = jobs.create(key, [call_], [jobs.new_id()], named=["mini.ref"], pictures=wide)
        jobs._work(jobs._next("wangp"))
        return job(found["id"]), mini.submitted[0]

    def test_a_square_macro_makes_a_wide_picture_a_wide_video(self, key, monkeypatch, wide):
        self.square()
        done, sent = self.sent_for(key, monkeypatch, wide, call("mini.ref", "she dances", picture="@image.1"))
        # WanGP's "First Reference Image ... defines Output Dimensions", the size its pixels.
        assert flags(sent) == ("", "V-UKI") and sent["size"] == {"width": 1024, "height": 1024}
        size = done["size"]
        assert (size["width"], size["height"], size["shape"]) == (1568, 672, "21:9")
        assert done["note"] == ""

    @pytest.mark.parametrize("shaped, flag, sized, shown", [
        (False, "V-UKI", (768, 1344), (1536, 672)),
        (True, "V-UI", (768, 1344), (768, 1344))])
    def test_a_size_the_model_writes_is_pixels_until_you_ask_for_a_shape(
            self, key, monkeypatch, wide, shaped, flag, sized, shown):
        record = self.square()
        assert "size" in record["editable"]
        reply = '<macro name="mini.ref" picture="@image.1" size="768x1344">she dances</macro>'
        text, calls, _ = mc_plus.settle(reply, mentioned=["mini.ref"], shaped=shaped)
        assert text == reply
        done, sent = self.sent_for(key, monkeypatch, wide, calls[0])
        assert flags(sent)[1] == flag
        assert (sent["size"]["width"], sent["size"]["height"]) == sized
        assert (done["size"]["width"], done["size"]["height"]) == shown

    def test_a_size_set_by_hand_runs_as_it_is_and_one_by_the_picture_is_its_pixels(
            self, key, monkeypatch, wide):
        record = self.square()
        asked = call("mini.ref", "she dances", picture="@image.1")
        macros.update(record["id"], {"size": {"width": 640, "height": 640, "mode": "fixed"}})
        done, sent = self.sent_for(key, monkeypatch, wide, asked)
        assert flags(sent)[1] == "V-UI" and (done["size"]["width"], done["size"]["height"]) == (640, 640)
        macros.update(record["id"], {"size": {"width": 640, "height": 640, "mode": "picture"}})
        done, sent = self.sent_for(key, monkeypatch, wide, asked)
        assert flags(sent)[1] == "V-UKI" and sent["size"] == {"width": 640, "height": 640}
        assert done["size"]["shape"] != "1:1"

    def test_beside_a_frame_the_reference_gives_no_size(self, key, monkeypatch, wide):
        self.square()
        for frame in ("first", "last"):
            _, sent = self.sent_for(key, monkeypatch, wide,
                                    call("mini.ref", "she dances", picture="@image.1", **{frame: "@image.1"}))
            assert flags(sent)[1] == "V-UI"

    def test_a_snapshot_of_no_known_size_still_follows_it(self, key, monkeypatch, wide):
        macros.create(target="wangp", family="minimax_h3", kind="ref_video", name="mini.ref",
                      settings=settings(resolution="", image_prompt_type=""))
        done, sent = self.sent_for(key, monkeypatch, wide, call("mini.ref", "she dances", picture="@image.1"))
        assert flags(sent)[1] == "V-UKI" and sent["size"] is None and done["ran"]["size"] is None

    def test_its_card_says_the_size_the_video_really_has(self, key, monkeypatch, wide, tmp_path):
        import mc_llm_video

        self.square()
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"video")
        monkeypatch.setattr(mc_llm_video, "probe", lambda path: {"width": 1600, "height": 672})
        asked = call("mini.ref", "she dances", picture="@image.1")
        done, _ = self.sent_for(key, monkeypatch, wide, asked, [video])
        (output,) = done["outputs"]
        assert (output["width"], output["height"]) == (1600, 672)
        assert (done["size"]["width"], done["size"]["height"]) == (1600, 672)

        def unread(path):
            raise mc_llm_video.VideoError("no")

        monkeypatch.setattr(mc_llm_video, "probe", unread)
        done, _ = self.sent_for(key, monkeypatch, wide, asked, [video])
        assert (done["outputs"][0]["width"], done["outputs"][0]["height"]) == (1568, 672)

    def test_update_saves_the_pixels_and_keeps_the_shape_its_references(self, key, monkeypatch, wide):
        import mc_plus_loras

        record = self.square()
        sized = dict(call("mini.ref", "she dances", picture="@image.1", settings={"size": "640x640"}),
                     size_area=True)
        done, _ = self.sent_for(key, monkeypatch, wide, sized)
        assert done["ran"]["size"] == {"width": 640, "height": 640} and done["ran"]["size_mode"] == "picture"
        said = mc_plus_loras.save_last_run(
            key, "mini.ref", [you("x")], last_run=lambda macro_id: jobs.last_run(key, macro_id))["said"]
        assert "640x640 of area, in its reference's shape" in said
        assert macros.get(record["id"])["size"] == {"width": 640, "height": 640, "mode": "picture"}

    def test_again_reads_the_calls_size_the_same_way(self, key, monkeypatch, wide):
        self.square()
        _, calls, _ = mc_plus.settle('<macro name="mini.ref" picture="@image.1" size="640x640">x</macro>',
                                     mentioned=["mini.ref"], shaped=False)
        done, _ = self.sent_for(key, monkeypatch, wide, calls[0])
        assert jobs._jobs[done["id"]]["size_area"] is True

    @pytest.mark.parametrize("text, asked", [
        ("make it 9:16", True), ("a square one", True), ("at 1280x720", True), ("make it wide", True),
        ("portrait please", True), ("make it tall.", True), ("in another aspect ratio", True),
        ("make it bigger", False), ("in 720p, longer", False), ("a wide shot of a tall man", False),
        ("@krea.portrait she dances", False), ("a wide-angle view", False), ("", False)])
    def test_the_words(self, text, asked):
        assert mc_plus.shape_asked([you(text)]) is asked

    def test_a_few_messages_back_still_count_and_a_message_says_so(self, key):
        self.square()
        assert mc_plus.shape_asked([you("make it 9:16"), you("a"), you("b"), you("slower")]) is True
        assert mc_plus.shape_asked([you("make it 9:16")] + [you("a")] * 4) is False
        assert decide(key, you("@mini.ref she dances", "p.jpg"))["shaped"] is False
        assert decide(key, you("@mini.ref a square one", "p.jpg"))["shaped"] is True

    def test_the_model_is_told_to_leave_size_out(self):
        record = self.square()
        assert mc_plus.SIZE_OF_REFERENCE in mc_plus.guide_block(record)
        fixed = macros.update(record["id"], {"size": {"width": 640, "height": 640, "mode": "fixed"}})
        assert mc_plus.SIZE_OF_REFERENCE not in mc_plus.guide_block(fixed)

    def test_the_arithmetic_is_wangps(self):
        """WanGP's calculate_new_dimensions, dimensions as a pixel budget."""
        import mc_plus_size

        record = {"resolutions": RESOLUTIONS}
        assert mc_plus_size.in_shape_of(record, 1024, 1024, 2100, 900) == (1568, 672)
        assert mc_plus_size.in_shape_of(record, 832, 480, 1000, 1000) == (640, 640)
        assert mc_plus_size.in_shape_of(record, 1920, 1088, 4000, 1000) == (1920, 480)
        assert mc_plus_size.in_shape_of({}, 832, 480, 832, 480) == (832, 480)
