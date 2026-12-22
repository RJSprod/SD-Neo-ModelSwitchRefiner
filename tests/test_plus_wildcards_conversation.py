"""@wildcard and BBox in the conversation itself (docs/28 §33 and §34): what a message
keeps, what the model reads, and what a run of a macro is handed.

The real conversation service, store and job runner; the model, Forge and Mini Paint
NEO's WanGP are stand-ins. 2026-12-11: "With bbox off, @wildcard.kangles than it should
be treated as context for that single roll (regardless of batch size or seed) ... If i
instead do @wildcard.kangles.before, or @wildcard.kangles.after, it is applied before or
after the generated prompt"; "when BBOX is on, its just one wildcard selection as
input"; "a re-roll should mean new wildcard when bbox is on".
"""

from __future__ import annotations

import json

import pytest

import mc_llm_conversation_service as service
import mc_plus
import mc_plus_forge
import mc_plus_jobs as jobs
import mc_wildcards
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    snapshot, store, thread)
from test_plus_jobs import Forge, Mini
from test_plus_reroll import Writer, warmed  # noqa: F401

LINES = ("low angle", "high angle", "side view", "worm's-eye view", "bird's-eye view")


@pytest.fixture(autouse=True)
def folder(store, monkeypatch):
    found = store / "wildcards"
    found.mkdir()
    (found / "kangles.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (found / "light.txt").write_text("golden hour\n", encoding="utf-8")
    monkeypatch.setattr(mc_wildcards, "FOLDER", found)
    return found


def you(conversation):
    return [message for message in current(conversation).messages if message.role == "user"][-1]


def submitted(conversation, text, operation_id="op-9", **extra):
    from test_conversation_service import envelope

    return service.submit(envelope("send", current(conversation), payload=dict({"text": text}, **extra),
                                   operation_id=operation_id))


def first_job(conversation):
    (job_id,) = snapshot(conversation)["messages"][-1]["plus_jobs"]
    return job_id


def run_next(lane="forge"):
    jobs._work(jobs._next(lane))


class TestAMessagesLines:
    def test_kept_with_it_and_read_where_its_name_stands(self, plus, monkeypatch):
        model = Model(monkeypatch)
        send(plus, "a knight, @wildcard.kangles, at dusk")
        (drawn,) = you(plus).drawn
        assert drawn["name"] == "kangles" and drawn["place"] == "" and drawn["line"] in LINES
        assert you(plus).text == "a knight, @wildcard.kangles, at dusk"
        # With what a wildcard's line is, for this message alone (2026-12-22).
        assert model.last_user() == (f"a knight, [wildcard kangles: {drawn['line']}], at dusk"
                                     f"\n\n{mc_plus.WILDCARD_RULE}")

    def test_every_later_prompt_reads_the_same_line(self, plus, monkeypatch):
        model = Model(monkeypatch)
        send(plus, "@wildcard.kangles one", "op-1")
        first = model.last_user().replace("\n\n" + mc_plus.WILDCARD_RULE, "")
        send(plus, "two", "op-2")
        earlier = [item["content"] for item in model.requests[-1].messages if item["role"] == "user"]
        assert first in earlier
        # The rule went with that message alone.
        assert not any(mc_plus.WILDCARD_RULE in str(item) for item in earlier)

    def test_a_name_with_no_lines_is_refused_in_a_sentence(self, plus, monkeypatch):
        Model(monkeypatch)
        outcome = submitted(plus, "@wildcard.kangles and @wildcard.nowhere")
        assert outcome["ok"] is False
        assert outcome["error"]["message"] == 'The Wildcards folder has no lines for "@wildcard.nowhere".'
        assert [message.text for message in current(plus).messages] == ["hello", "hello to you"]

    def test_a_message_from_the_room_is_held_to_it_too(self, thread, monkeypatch):
        """Sent from Conversation+'s room it makes its thread Conversation+, so its
        wildcards have to be there."""
        Model(monkeypatch)
        outcome = submitted(thread, "@wildcard.nowhere", plus=True)
        assert outcome["ok"] is False and "@wildcard.nowhere" in outcome["error"]["message"]

    def test_elsewhere_a_message_goes_as_it_was_typed(self, thread, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@wildcard.nowhere and @wildcard.kangles")
        assert model.last_user() == "@wildcard.nowhere and @wildcard.kangles"
        assert you(thread).drawn == []

    def test_an_edited_message_draws_again_in_its_branch(self, plus, chats, monkeypatch):
        from test_plus_conversation import run

        Model(monkeypatch)
        send(plus, "@wildcard.light one", "op-1")
        outcome = run("resend_from_user", current(plus), index=2,
                      payload={"text": "@wildcard.kangles.after one, edited"}, operation_id="op-2")
        made = chats.load("Ada", outcome["resulting_conversation"]["thread_id"])
        edited = made.messages[2]
        assert edited.text == "@wildcard.kangles.after one, edited"
        assert [(one["name"], one["place"]) for one in edited.drawn] == [("kangles", "after")]
        assert edited.drawn[0]["line"] in LINES


class TestARunWithBBoxOff:
    def test_before_and_after_are_drawn_for_every_picture_by_forge(self, plus, monkeypatch):
        macro("krea.cat")
        Model(monkeypatch, reply='<macro name="krea.cat">a knight</macro>')
        send(plus, "@krea.cat @wildcard.kangles.before @wildcard.light.after")
        forge = Forge(monkeypatch)
        run_next()
        (prepared,) = forge.prepared
        assert prepared["prompt"] == "__kangles__, a knight, __light__"
        assert prepared["layout"] is False

    def test_with_the_engine_off_the_rolls_lines_go_in(self, plus, monkeypatch):
        monkeypatch.setattr(jobs, "_engine_draws", lambda: False)
        macro("krea.cat")
        Model(monkeypatch, reply='<macro name="krea.cat">a knight</macro>')
        send(plus, "@krea.cat @wildcard.light.before")
        forge = Forge(monkeypatch)
        run_next()
        assert forge.prepared[0]["prompt"] == "golden hour, a knight"

    def test_a_bare_name_is_the_models_and_goes_nowhere_of_itself(self, plus, monkeypatch):
        macro("krea.cat")
        Model(monkeypatch, reply='<macro name="krea.cat">a knight</macro>')
        send(plus, "@krea.cat @wildcard.light")
        forge = Forge(monkeypatch)
        run_next()
        assert forge.prepared[0]["prompt"] == "a knight"

    def test_a_video_has_the_rolls_line(self, plus, monkeypatch, tmp_path):
        macro("ltx.go", target="wangp", family="ltx23", kind="video")
        Model(monkeypatch, reply='<macro name="ltx.go">a knight rides</macro>')
        send(plus, "@ltx.go @wildcard.light.after")
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"x")
        mini = Mini(monkeypatch, ["done"], [video])
        run_next("wangp")
        assert mini.submitted[0]["prompt"] == "a knight rides, golden hour"


LAYOUT = ('{"caption": "a knight at dusk", "background": "a ruined chapel", "items": ['
          '{"label": "character", "caption": "a knight in armour", "box": [300, 200, 700, 950]}]}')


class TestARunWithBBoxOn:
    def test_a_layout_becomes_krea_2s_own_with_the_rolls_lines_in_its_description(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), bbox=True)
        macro("krea.cat", size={"width": 832, "height": 1216},
              literals={"positive": "masterpiece", "negative": "film grain"})
        Model(monkeypatch, reply=f'<macro name="krea.cat">{LAYOUT}</macro>')
        send(plus, "@krea.cat @wildcard.light.before")
        forge = Forge(monkeypatch)
        run_next()
        (prepared,) = forge.prepared
        found = json.loads(prepared["prompt"])
        assert found["high_level_description"] == "masterpiece, golden hour, a knight at dusk, film grain"
        assert found["compositional_deconstruction"]["background"] == "a ruined chapel"
        # Its literals are in its description: the Literal boxes are left empty, the Krea
        # hook's stages are off, and a "#" cannot cut its one line short.
        assert prepared["literals"] == {"positive": "", "negative": ""}
        assert prepared["layout"] is True
        assert forge.settings[0][mc_plus_forge.COMMENTS_OPTION] is False
        done = jobs._jobs[first_job(plus)]
        assert done["layout"] is True and done["state"] == jobs.DONE

    def test_moss_images_layout_is_in_the_runs_own_pixels(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), bbox=True)
        macro("moss.knight", family="moss", size={"width": 1024, "height": 1024})
        Model(monkeypatch, reply=f'<macro name="moss.knight">{LAYOUT}</macro>')
        send(plus, "@moss.knight")
        forge = Forge(monkeypatch)
        run_next()
        found = json.loads(forge.prepared[0]["prompt"])
        assert found["bbox_format"] == "yxyx" and found["bbox_coord_space"] == "abs_centralized"
        assert found["items"][0]["bbox"] == [-308, -205, 461, 205]
        assert found["summary"]["caption"] == "a knight at dusk. Background: a ruined chapel"

    def test_a_snapshots_own_size_when_the_macro_has_none(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), bbox=True)
        macro("moss.knight", family="moss")
        monkeypatch.setattr(mc_plus_forge, "run_size", lambda tab, frozen: {"width": 512, "height": 512})
        Model(monkeypatch, reply=f'<macro name="moss.knight">{LAYOUT}</macro>')
        send(plus, "@moss.knight")
        forge = Forge(monkeypatch)
        run_next()
        assert json.loads(forge.prepared[0]["prompt"])["items"][0]["bbox"] == [-154, -103, 231, 103]

    def test_words_that_are_no_layout_run_as_words_and_say_so(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), bbox=True)
        macro("krea.cat")
        Model(monkeypatch, reply='<macro name="krea.cat">a knight</macro>')
        send(plus, "@krea.cat @wildcard.light.before")
        forge = Forge(monkeypatch)
        run_next()
        assert forge.prepared[0]["prompt"] == "golden hour, a knight"
        assert forge.prepared[0]["layout"] is False
        assert "not a layout" in jobs._jobs[first_job(plus)]["note"]

    def test_a_macro_that_takes_no_layout_has_the_rolls_lines_round_its_words(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), bbox=True)
        macro("moss.night", target="img2img", family="moss", kind="edit")
        Model(monkeypatch, reply='<macro name="moss.night">make it night</macro>')
        send(plus, "@moss.night @wildcard.light.before")
        forge = Forge(monkeypatch)
        monkeypatch.setattr(jobs, "_inputs", lambda job, record: {})
        run_next()
        assert forge.prepared[0]["prompt"] == "golden hour, make it night"
        assert jobs._jobs[first_job(plus)]["note"] == ""

    def test_the_model_is_told_to_write_a_layout(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), bbox=True)
        macro("krea.cat")
        model = Model(monkeypatch)
        send(plus, "hi")
        # With the message being answered, never in the system prompt (2026-12-22).
        assert "[Layouts]" not in model.system
        assert "[Layouts]" in model.last_user()
        assert "The macros that take a layout: @krea.cat." in model.last_user()


class TestARoll:
    def test_a_rerolled_prompt_draws_new_lines(self, plus, monkeypatch, warmed):
        macro("krea.cat")
        Model(monkeypatch, reply='Here.\n<macro name="krea.cat">a knight</macro>')
        send(plus, "@krea.cat @wildcard.kangles a knight")
        job_id = first_job(plus)
        with jobs._lock:
            jobs._jobs[job_id].update(state=jobs.DONE, prompt="a knight", refine=False)
        before = jobs._jobs[job_id]["wildcards"]
        assert before == you(plus).drawn
        drawn = [{"name": "kangles", "place": "", "line": "a new line"}]
        monkeypatch.setattr(mc_plus, "redrawn", lambda entries, seed: [dict(one) for one in drawn])
        writer = Writer(monkeypatch)
        Forge(monkeypatch)
        fresh = jobs.again(job_id, reroll=True)
        run_next()
        (request,) = writer.requests
        users = [item["content"] for item in request.messages if item["role"] == "user"]
        assert "[wildcard kangles: a new line] a knight" in users[-1]
        assert jobs._jobs[fresh["id"]]["wildcards"] == drawn
        # The message keeps the lines it was sent with; the roll's are the job's.
        assert you(plus).drawn == before

    def test_again_runs_the_same_lines(self, plus, monkeypatch):
        macro("krea.cat")
        Model(monkeypatch, reply='<macro name="krea.cat">a knight</macro>')
        send(plus, "@krea.cat @wildcard.kangles.before")
        job_id = first_job(plus)
        Forge(monkeypatch)
        run_next()
        fresh = jobs.again(job_id)
        assert jobs._jobs[fresh["id"]]["wildcards"] == jobs._jobs[job_id]["wildcards"]

    def test_a_reroll_writes_in_the_shape_the_switch_asks_now(self, plus, monkeypatch):
        macro("krea.cat")
        Model(monkeypatch, reply='<macro name="krea.cat">a knight</macro>')
        send(plus, "@krea.cat")
        job_id = first_job(plus)
        Forge(monkeypatch)
        run_next()
        assert jobs._jobs[job_id]["bbox"] is False
        mc_plus.set_state(key_of(plus), bbox=True)
        assert jobs._jobs[jobs.again(job_id)["id"]]["bbox"] is False
        assert jobs._jobs[jobs.again(job_id, reroll=True)["id"]]["bbox"] is True


class Refiner:
    """The model writing a chosen macro's final prompt: what it is asked, and its answer."""

    def __init__(self, monkeypatch, answer):
        import mc_llm_sessions as sessions

        self.requests = []
        self.answer = answer

        def conversation(request, cancel):
            self.requests.append(request)
            yield sessions.Event(sessions.DONE, self.answer)

        monkeypatch.setattr(sessions, "conversation", conversation)

    def asked(self):
        return self.requests[-1].messages[-1]["content"]


class TestTheRefinePass:
    def test_with_bbox_on_it_asks_for_a_layout_and_the_run_is_one(self, plus, monkeypatch):
        import mc_plus_layout

        mc_plus.set_state(key_of(plus), bbox=True)
        macro("krea.cat")
        # The model chose the macro: its prompt is written again with the macro's guide.
        Model(monkeypatch, reply='<macro name="krea.cat">a knight</macro>')
        send(plus, "draw a knight")
        refiner = Refiner(monkeypatch, LAYOUT)
        forge = Forge(monkeypatch)
        run_next()
        assert refiner.asked().endswith(mc_plus_layout.REFINE)
        assert forge.prepared[0]["layout"] is True
        assert json.loads(forge.prepared[0]["prompt"])["high_level_description"] == "a knight at dusk"

    def test_a_rerolled_prompt_of_the_refine_pass_reads_new_lines(self, plus, monkeypatch, warmed):
        macro("krea.cat")
        # A call with no words: the refine pass writes its prompt.
        Model(monkeypatch, reply='<macro name="krea.cat"/>')
        send(plus, "draw a knight @wildcard.kangles")
        job_id = first_job(plus)
        with jobs._lock:
            jobs._jobs[job_id].update(state=jobs.DONE, prompt="a knight", refine=False)
        assert jobs.wrote(jobs._jobs[job_id]) == jobs.WROTE_REFINE
        drawn = [{"name": "kangles", "place": "", "line": "a new line"}]
        monkeypatch.setattr(mc_plus, "redrawn", lambda entries, seed: [dict(one) for one in drawn])
        refiner = Refiner(monkeypatch, "a knight, from a new line")
        Forge(monkeypatch)
        jobs.again(job_id, reroll=True)
        run_next()
        users = [item["content"] for item in refiner.requests[-1].messages if item["role"] == "user"]
        assert "draw a knight [wildcard kangles: a new line]" in users[-2]
