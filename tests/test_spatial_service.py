"""Enhanced deep vision through the real service, store and builder, with only the
language model and the spatial worker stood in (docs/30-spatial.md §9, §9.1).

"When on, we get all these new tools available and applied, but when off, things should
work like how they do now." -- "I want the switch to be for all thread in conversation+"
(2026-12-18).
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_cache_update as cache_update
import mc_llm_compact as compact
import mc_llm_conversation_feed as feed
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_deep_vision as deep
import mc_llm_paths
import mc_llm_picture_notes as notes
import mc_llm_sessions as sessions
import mc_llm_tokens
import mc_llm_vision
import mc_spatial_runtime
import mc_spatial_store
import mc_spatial_tools as tools
from test_llm_deep_vision import plus
from test_llm_picture_notes import Model
from test_llm_thread_pictures import (  # noqa: F401  (fixtures)
    chats, png, send, store, texts_sent)
from test_spatial_tools import Runtime

pytestmark = pytest.mark.pictures_as_shipped


@pytest.fixture
def worker(monkeypatch):
    stood_in = Runtime()
    monkeypatch.setattr(mc_spatial_runtime, "pose", stood_in.pose)
    monkeypatch.setattr(mc_spatial_runtime, "depth", stood_in.depth)
    monkeypatch.setattr(mc_spatial_runtime, "stop", lambda why="": None)
    mc_spatial_store.reset()
    yield stood_in
    mc_spatial_store.reset()


def words_of(request) -> str:
    return " ".join(texts_sent(request))


def plans(model):
    return [request for request in model.asked
            if ((request.fields or {}).get("response_format") or {}).get(
                "json_schema", {}).get("name") == "deep_vision"]


class TestOn:
    def test_pose_and_depth_reach_the_reply_and_every_later_prompt(
            self, chats, monkeypatch, worker):
        monkeypatch.setattr(deep, "budget", lambda place=None: 1)
        tools.set_enabled(True)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, reply="She is waving with her right arm.")
        send(conversation, "@deepvision what is she doing?", "s-1", attachment=png())

        reply = model.replies()[-1]
        assert reply.saved is False, "the wire differs from the thread"
        assert "[Deep vision: spatial]" in words_of(reply)
        assert "Pose p1 (current) of @image.1" in words_of(reply)
        assert worker.calls == ["depth", "pose"]
        assert "rotate" not in words_of(plans(model)[0]), "a new pose is asked for by you alone"
        found = notes.listing("Ada")[0]["findings"]
        assert [(f["tool"], f["spatial"]["id"]) for f in found] == [("pose", "p1"),
                                                                     ("depth", "m1")]

        send(conversation, "and her left arm?", "s-2")
        later = words_of(model.replies()[-1])
        assert "you found:\nPose p1 (current) of @image.1" in later
        assert "Map m1, compact" in later

        tools.set_enabled(False)
        send(conversation, "and now?", "s-3")
        assert "Pose p1" not in words_of(model.replies()[-1]), "off is off"

    def test_the_dedicated_pose_takes_no_picture_look(self, chats, monkeypatch, worker):
        monkeypatch.setattr(deep, "budget", lambda place=None: 4)
        tools.set_enabled(True)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch)
        send(conversation, "@deepvision.pose how is she standing?", "s-4",
             attachment=png())

        assert plans(model) == [], "answered from the pose, with nothing asked first"
        reply = model.replies()[-1]
        assert "using the pose and depth worked out above" in words_of(reply)
        assert worker.calls == ["pose"]


class TestANewPose:
    """2026-12-23: "I like @deepvision.rotate to tell the LLM that i want it to use a tool
    to rotate the image we are talking about"."""

    POSE = {"picture": 1, "person": 1, "stance": "keep", "facing": "image-right, profile",
            "lean": "keep", "head": "ahead", "right_arm": "raised straight up",
            "left_arm": "keep", "right_leg": "keep", "left_leg": "keep", "camera": "keep"}

    def posed(self, model):
        return [request for request in model.asked if ((request.fields or {}).get(
            "response_format") or {}).get("json_schema", {}).get("name") == "deep_vision_pose"]

    def test_it_is_worked_out_once_and_reaches_the_reply_and_later_prompts(
            self, chats, monkeypatch, worker):
        tools.set_enabled(True)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, reply="A woman in profile, her right arm straight up.")
        answered = model.answer

        def answer(request, cancel):
            if self.posed(SimpleNamespace(asked=[request])):
                model.reply, kept = json.dumps(self.POSE), model.reply
                try:
                    return answered(request, cancel)
                finally:
                    model.reply = kept
            return answered(request, cancel)

        monkeypatch.setattr(sessions, "conversation", answer)
        send(conversation, "@deepvision.rotate her to the side, right arm up", "r-1",
             attachment=png())

        assert len(self.posed(model)) == 1 and plans(model) == [], "one question, no look"
        said = words_of(model.replies()[-1])
        assert "Body: facing image-right (their left), profile." in said
        assert "right arm: raised straight up" in said
        assert "The new pose above is the one to use." in said
        found = notes.listing("Ada")[0]["findings"]
        assert [(f["tool"], f["spatial"]["view"]) for f in found] == [
            ("pose", False), ("depth", False), ("pose", True)]

        send(conversation, "make her smile", "r-2")
        assert "The new pose asked for" in words_of(model.replies()[-1])

    @pytest.mark.parametrize("words, offered", [
        ("turn her 45 degrees to her left", True), ("turn her 45° to her left", True),
        ("turn her to the side", False)])
    def test_degrees_are_offered_to_a_message_that_speaks_of_them(
            self, chats, monkeypatch, worker, words, offered):
        tools.set_enabled(True)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch)
        send(conversation, "@deepvision.rotate " + words, "r-5", attachment=png())

        [asked] = self.posed(model)
        fields = asked.fields["response_format"]["json_schema"]["schema"]["properties"]
        assert ("degrees" in fields) is offered
        assert ("toward their own left" in words_of(asked)) is offered

    def test_beside_another_tool_both_are_done(self, chats, monkeypatch, worker):
        tools.set_enabled(True)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch)
        send(conversation, "@deepvision.rotate @deepvision.zoom her hand", "r-4",
             attachment=png())

        assert len(self.posed(model)) == 1 and len(plans(model)) == 1

    def test_no_other_message_is_offered_it(self, chats, monkeypatch, worker):
        tools.set_enabled(True)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch)
        send(conversation, "@deepvision rotate her to the side", "r-3", attachment=png())

        assert self.posed(model) == []
        assert not any("new pose" in words_of(request) for request in model.asked)


class TestTheReplyGoesOnFromTheLastQuestion:
    """2026-12-18, from the user's llama-server log: the reply was written over the end
    of the deep look's last question, which was longer than the stretch llama-server
    keeps checkpoints in, so it read again from before the picture -- 7,834 tokens."""

    def test_the_replys_prompt_is_the_last_questions_and_the_models_answer_after_it(
            self, chats, monkeypatch, worker):
        monkeypatch.setattr(deep, "budget", lambda place=None: 1)
        tools.set_enabled(True)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, reply="She is waving.")
        send(conversation, "@deepvision what is she doing?", "g-1", attachment=png())

        asked = plans(model)[-1].messages
        reply = model.replies()[-1].messages
        assert reply[:len(asked)] == asked
        assert reply[len(asked)]["role"] == "assistant"
        assert reply[len(asked)]["content"] == '{"looks": []}'
        assert reply[len(asked) + 1] == {"role": "user", "content": deep.answer_words("", "")}

    def test_off_the_reply_is_written_as_before(self, chats, monkeypatch, worker):
        monkeypatch.setattr(deep, "budget", lambda place=None: 1)
        tools.set_enabled(False)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, reply="She is waving.")
        send(conversation, "@deepvision what is she doing?", "g-2", attachment=png())

        assert not any(message["role"] == "assistant" and '"looks"' in str(message["content"])
                       for message in model.replies()[-1].messages)


class TestOff:
    @pytest.mark.parametrize("tool", ["pose", "rotate"])
    def test_a_dedicated_tool_typed_anyway_is_a_plain_look_and_says_so(
            self, chats, monkeypatch, worker, tool):
        monkeypatch.setattr(deep, "budget", lambda place=None: 1)
        said = []
        real = ops._advance

        def advance(operation, phase, status="", **kwargs):
            said.append(status)
            return real(operation, phase, status=status, **kwargs)

        monkeypatch.setattr(ops, "_advance", advance)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch)
        send(conversation, f"@deepvision.{tool} how is she standing?", "s-5",
             attachment=png())

        assert worker.calls == [], "no worker while off"
        assert "Deep vision: spatial" not in words_of(plans(model)[0])
        assert any(words.startswith("Enhanced deep vision is off — ") for words in said)
        assert not mc_spatial_store.root().exists(), "nothing kept"

    def run(self, root, monkeypatch, missing: bool):
        """One thread's three messages, in a data folder of its own: what was asked."""
        from prompt_master.chat.characters import Character, CharacterStore
        from prompt_master.chat.history import ChatStore

        monkeypatch.setattr(mc_llm_paths, "data_root", lambda: root)
        for reset in (service.reset, store_module.registry.reset, ops.reset, feed.reset,
                      compact.reset, cache_update.reset, staging.reset, notes.reset,
                      mc_spatial_store.reset):
            reset()
        mc_llm_tokens.forget()
        CharacterStore(root / "characters").save(Character(name="Ada",
                                                           context="a reader of maps"))
        if missing:
            monkeypatch.setitem(sys.modules, "mc_spatial_tools", None)
        else:
            monkeypatch.setitem(sys.modules, "mc_spatial_tools", tools)
        chats = ChatStore(root / "chats")
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, reply="It has a gold band.", plans=[
            {"looks": [{"tool": "zoom", "picture": 1, "box": [400, 0, 1000, 500]}]}],
            saw=["a gold band with stars"])
        send(conversation, "@deepvision what is on the hat?", "o-1", attachment=png())
        send(conversation, "and its colour?", "o-2")
        send(conversation, "@deepvision.check anything wrong?", "o-3")
        return [(request.messages, request.fields, request.saved, request.max_tokens,
                 request.needs_vision) for request in model.asked]

    def test_off_asks_byte_for_byte_what_a_build_without_it_asks(
            self, tmp_path, monkeypatch, worker):
        monkeypatch.setattr(deep, "budget", lambda place=None: 2)
        without = self.run(tmp_path / "without", monkeypatch, missing=True)
        off = self.run(tmp_path / "off", monkeypatch, missing=False)

        assert len(off) == len(without) > 4
        assert off == without
        assert worker.calls == []


class TestOrder:
    def test_findings_are_kept_before_any_job_starts(self, monkeypatch):
        """docs/30 §9.4: a job's refine pass reads the notes, so what @deepvision found is
        in them before the reply's jobs start."""
        order = []
        for name in ("_advance", "_release", "_remember", "_forget_checkpoint",
                     "_update_cache_after", "_read_ahead"):
            monkeypatch.setattr(ops, name, lambda *a, **k: None)
        monkeypatch.setattr(ops, "_plus_calls", lambda operation, plan, whole, outcome: whole)
        monkeypatch.setattr(ops, "_commit", lambda operation, plan, whole: 7)
        monkeypatch.setattr(ops, "_keep_findings",
                            lambda *a, **k: order.append("findings") or True)
        monkeypatch.setattr(ops, "_stamp_pending", lambda *a, **k: order.append("pending"))
        monkeypatch.setattr(ops, "_plus_jobs", lambda *a, **k: order.append("jobs"))
        monkeypatch.setattr(ops, "_describe", lambda *a, **k: order.append("describe"))
        monkeypatch.setattr(ops, "_write_picture_notes",
                            lambda *a, **k: order.append("notes") or False)
        monkeypatch.setattr(service, "publish", lambda *a, **k: None)
        operation = SimpleNamespace(key=store_module.Key(character="Ada", thread_id="t"),
                                    turn=None, stop_requested=False, fresh_opening=True,
                                    opening="", text="", deep_vision=deep.Record(),
                                    result_revision=None, count_left=0)
        ops._finish(operation, {"character": None, "persona": None}, "She waves.",
                    ops.COMPLETED)

        assert order[:3] == ["findings", "pending", "jobs"]
