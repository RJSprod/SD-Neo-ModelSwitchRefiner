"""``@object`` in the conversation itself: what a message keeps, what the model reads
for its reply and after it, what Send refuses, and a macro of an object's settings run.

The real conversation service, store and job runner; the model, Forge and Mini Paint
NEO's WanGP are stand-ins (test_plus_conversation, test_plus_jobs).
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_service as service
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_objects as objects
from modules import shared
from test_plus_conversation import (Model, chats, current, key_of, plus, png, send,  # noqa: F401
                                    snapshot, store, thread)
from test_plus_jobs import Forge, job
from test_plus_objects import MANUAL, Checkpoints, Generate, Video, infotext_of


@pytest.fixture(autouse=True)
def folder(store, monkeypatch):
    found = store / "objects"
    (found / "cars").mkdir(parents=True)
    (found / "manual.txt").write_text(MANUAL, encoding="utf-8")
    (found / "cars" / "cary.png").write_bytes(png())
    monkeypatch.setattr(shared.opts, objects.OPT_FOLDER, str(found), raising=False)
    monkeypatch.setattr(objects, "_listing", {"root": None, "at": 0.0, "names": []})
    return found


def you(conversation):
    return [message for message in current(conversation).messages if message.role == "user"][-1]


def submitted(conversation, text, operation_id="op-9", **extra):
    from test_conversation_service import envelope

    return service.submit(envelope("send", current(conversation), payload=dict({"text": text}, **extra),
                                   operation_id=operation_id))


def user_messages(model, at=-1):
    return [item for item in model.requests[at].messages if item["role"] == "user"]


def text_of(message):
    content = message["content"]
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
    return content


class TestATextObject:
    def test_its_words_go_with_the_message_that_names_it(self, plus, monkeypatch):
        model = Model(monkeypatch)
        send(plus, "follow @object.manual.txt step by step")
        assert model.last_user().startswith(
            "follow [object 1: manual.txt, a text file: its words follow this message] step by step")
        assert "Step one: open the box." in model.last_user()
        # The whole of what @object is goes with the message that uses it; the system prompt
        # names it in a line (2026-12-22).
        assert objects.NOTE in model.last_user() and objects.NOTE not in model.system
        assert mc_plus.OBJECTS_LINE in model.system

    def test_the_message_keeps_what_was_typed_and_what_it_named(self, plus, monkeypatch):
        Model(monkeypatch)
        send(plus, "follow @object.manual.txt")
        message = you(plus)
        assert message.text == "follow @object.manual.txt"
        (kept,) = message.objects
        assert (kept["kind"], kept["name"], kept["written"]) == ("text", "manual.txt",
                                                                 "@object.manual.txt")
        assert objects.kept_text(kept["digest"]) == MANUAL

    def test_the_next_reply_reads_a_line_and_never_the_words_again(self, plus, monkeypatch):
        model = Model(monkeypatch)
        send(plus, "follow @object.manual.txt", "op-1")
        send(plus, "and now?", "op-2")
        earlier = [text_of(item) for item in user_messages(model)]
        assert "follow [object manual.txt: a text file the user showed you earlier, read once; " \
               "to read it again the user names it again]" in earlier
        assert not any("Step one" in text for text in earlier)
        assert earlier[-1] == "and now?"

    def test_elsewhere_a_message_goes_as_it_was_typed(self, thread, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@object.manual.txt and @object.nowhere.txt")
        assert model.last_user() == "@object.manual.txt and @object.nowhere.txt"
        assert you(thread).objects == []


class TestRefusedAtSend:
    def test_an_unknown_name_is_said_and_nothing_is_kept(self, plus, monkeypatch):
        Model(monkeypatch)
        outcome = submitted(plus, "look at @object.nowhere.txt")
        assert outcome["ok"] is False
        assert outcome["error"]["message"] == ('There is no object named "nowhere.txt" in the '
                                               'objects folder. Type @object. to choose one.')
        assert [message.text for message in current(plus).messages] == ["hello", "hello to you"]

    def test_a_message_from_the_room_is_held_to_it_too(self, thread, monkeypatch):
        Model(monkeypatch)
        outcome = submitted(thread, "@object.nowhere.txt", plus=True)
        assert outcome["ok"] is False and "nowhere.txt" in outcome["error"]["message"]

    @pytest.mark.parametrize("text, said", [
        # A video goes alone (mc_llm_conversation_ops._one_video_alone).
        ("@object.clip.mp4 and @object.cars/cary.png", "video"),
        # A number the thread has not given, found after the objects were read.
        ("@object.clip.mp4 and @image.99", "@image.99")])
    def test_a_send_refused_after_its_video_was_cut_lets_go_of_the_clip(self, plus, monkeypatch,
                                                                          folder, text, said):
        Model(monkeypatch)
        video = Video(monkeypatch)
        monkeypatch.setattr(shared.opts, objects.OPT_SHARE, 100, raising=False)
        (folder / "clip.mp4").write_bytes(b"a video, as far as the stand-in is concerned")
        outcome = submitted(plus, text)
        assert outcome["ok"] is False and said in outcome["error"]["message"]
        assert len(video.cuts) == 1 and video.forgotten

    def test_objects_past_their_share_are_refused_with_their_sizes(self, plus, monkeypatch, folder):
        Model(monkeypatch)
        (folder / "big.txt").write_text("word " * 20000, encoding="utf-8")
        outcome = submitted(plus, "@object.big.txt")
        assert outcome["ok"] is False
        assert outcome["error"]["message"].startswith("These objects come to about ")
        assert "(2,048 of 8,192 tokens)" in outcome["error"]["message"]


class TestAPictureObject:
    def test_it_is_the_messages_picture_and_has_its_number(self, plus, monkeypatch):
        model = Model(monkeypatch)
        send(plus, "describe @object.cars/cary.png")
        message = you(plus)
        assert message.image_path
        (kept,) = message.objects
        assert kept["record"] == message.image_path
        number = mc_plus.number_pictures(key_of(plus), [message.image_path])[message.image_path]
        (sent,) = user_messages(model)[-1:]
        assert any(part.get("type") == "image_url" for part in sent["content"])
        assert f"the picture @image.{number} with this message" in text_of(sent)

    def test_a_later_prompt_leaves_it_out(self, plus, monkeypatch):
        model = Model(monkeypatch)
        send(plus, "describe @object.cars/cary.png", "op-1")
        send(plus, "thanks", "op-2")
        earlier = user_messages(model)[-2]
        assert isinstance(earlier["content"], str) or not any(
            part.get("type") == "image_url" for part in earlier["content"])
        assert "a picture the user showed you earlier (@image." in text_of(earlier)


INFOTEXT = ("a red cat\nNegative prompt: blurry\n"
            "Steps: 12, Sampler: Euler, CFG scale: 1, Seed: 42, Size: 1024x1024, "
            "Model: krea2_dev, Model hash: abc123, Module 1: qwen_te.safetensors, "
            'msr_prompt_positive: "a __colour__ cat"')


class TestAPicturesSettings:
    def test_the_model_calls_them_and_forge_runs_them(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT)
        model = Model(monkeypatch, reply='<macro name="object.info.cars-cary.png">a grey dog</macro>')
        send(plus, "make one like @object.info.cars/cary.png but a dog")
        assert "the macro object.info.cars-cary.png" in model.last_user()
        # Its prompt as it was typed, without the wildcard its runs put after the prompt.
        assert "Its prompt: a cat\n" in model.last_user()
        assert ("Its wildcards, drawn anew for every picture, are put after the prompt you "
                "write: __colour__") in model.last_user()
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert job(job_id)["macro"] == "object.info.cars-cary.png"
        forge = Forge(monkeypatch)
        jobs._work(jobs._next("forge"))
        assert job(job_id)["state"] == "done", job(job_id)
        (prepared,) = forge.prepared
        assert prepared["checkpoint"] == "krea2_dev.safetensors [abc123]"
        assert prepared["prompt"] == "a grey dog"

    def test_a_checkpoint_gone_before_the_run_fails_it_with_the_reason(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT)
        Model(monkeypatch, reply='<macro name="object.info.cars-cary.png">a grey dog</macro>')
        send(plus, "make one like @object.info.cars/cary.png")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        forge = Forge(monkeypatch)
        jobs._work(jobs._next("forge"))
        assert job(job_id)["state"] == "failed"
        assert job(job_id)["error"] == ('"cars/cary.png" was made with the checkpoint '
                                        '"krea2_dev.safetensors [abc123]", which this Forge does '
                                        'not have now.')
        assert forge.prepared == []

    def test_named_and_not_called_it_runs_with_your_words(self, plus, monkeypatch, tmp_path):
        # The message asked for it: a reply that did not call it is given its call, as a
        # saved macro your message names is (mc_plus.settle's ``mentioned``).
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT)
        model = Model(monkeypatch, reply="Here it comes.")
        send(plus, "one more like @object.info.cars/cary.png")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert job(job_id)["macro"] == "object.info.cars-cary.png"
        assert model.checks == []
        assert '<macro name="object.info.cars-cary.png">' in current(plus).messages[-1].text

    def test_a_missing_lora_is_refused_at_send(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, loras=())
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT)
        Model(monkeypatch)
        outcome = submitted(plus, "like @object.info.cars/cary.png")
        assert outcome["ok"] is False
        assert outcome["error"]["message"] == ('"cars/cary.png" was made with the LoRA "Fur", '
                                               'which this Forge does not have.')
