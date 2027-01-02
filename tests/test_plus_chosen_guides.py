"""A macro the model chooses is prompted from its own guide, and its picture starts early
(2026-12-20).

The user, of a reply whose four pictures started 20 s apart: "If the model chooses the
macro, i want it to use the how to prompt from that macro as well"; of BBox, "When BBOX
is turned, thats when the model should be instructed to build BBOX prompts"; then
"Build it". These hold:

- the system note: a chosen macro's guide comes the moment its call opens, and the
  prompt in a call is the final one; BBox's note: a layout for every call of a macro
  marked layout, whoever chose it;
- the pause: a reply stops where it writes ``<macro name="NAME"`` of a macro no guide
  came with, the guide goes on its wire before the call, and the reply goes on, once a
  macro; the page and the thread never see the guide;
- early start: each call the reply finishes is made into its job at once where the
  language model is not on Forge's card, and the saved reply keeps that job, or it is
  stopped;
- write-ahead: a call that still needs the refine pass has it written ahead of its lane;
- re-rolls: a re-roll reads the guides its reply was written with;
- a guide is in a tag of its own on the wire, and one the model writes itself is never
  shown or kept, nor its example call run (2026-12-21: "i am seeing my "how to prompt"
  system prompt show up in replies more often!").
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_layout
import mc_plus_macros as macros
from test_plus_conversation import (chats, current, key_of, macro, plus, rest_of, send,  # noqa: F401
                                    snapshot, store, thread)

GUIDE_MARK = "[How to prompt @krea.cat"
WIRE_MARK = '<guide of="@krea.cat">'


class Model:
    """The language model: a reply written in ``pieces``, which goes on from where a
    prefill stopped it, as llama-server does; every other question answered with
    ``other``. ``between``: called after each piece is given, with its index."""

    def __init__(self, monkeypatch, pieces, other="A ginger cat", between=None):
        self.pieces = list(pieces)
        self.other = other
        self.between = between
        self.replies = []
        self.others = []
        monkeypatch.setattr(sessions, "conversation", self.answer)

    def answer(self, request, cancel):
        last = request.messages[-1] if request.messages else {}
        if request.fields or (last.get("role") == "user" and self.replies):
            self.others.append(request)
            yield sessions.Event(sessions.CHUNK, self.other)
            yield sessions.Event(sessions.DONE, self.other)
            return
        self.replies.append(request)
        whole = "".join(self.pieces)
        if last.get("role") == "assistant":
            rest = rest_of(whole, str(last.get("content") or ""))
            pieces = [rest] if rest else []
        else:
            pieces = list(self.pieces)
        written = ""
        for index, piece in enumerate(pieces):
            if cancel.is_set():
                yield sessions.Event(sessions.CANCELLED, written)
                return
            written += piece
            yield sessions.Event(sessions.CHUNK, piece)
            if self.between is not None:
                self.between(index)
        yield sessions.Event(sessions.DONE, written)


def saved_reply(conversation) -> str:
    return [message.text for message in current(conversation).messages
            if message.role == "assistant"][-1]


def reply_jobs(conversation) -> list:
    return list(snapshot(conversation)["messages"][-1]["plus_jobs"])


# --------------------------------------------------------------------- the notes --


class TestWhatTheModelIsTold:
    def test_a_chosen_macro_s_guide_comes_as_its_call_opens(self, plus):
        note = mc_plus.plus_note(key_of(plus))
        assert ("Its reference -- how to prompt it, what you may change, its sizes -- comes with "
                "the user's message when they name it, or when a picture or video it made is in "
                'play; and the moment you write <macro name="NAME" when you choose one '
                "yourself") in note
        assert "nothing rewrites it" in note
        assert "you are then asked" not in note

    def test_bbox_asks_a_layout_of_every_call_of_a_layout_macro(self):
        assert "one the user names or one you choose" in mc_plus_layout.NOTE
        assert "never plain words" in mc_plus_layout.NOTE


class TestTheOpening:
    @pytest.mark.parametrize("text", ["Here <", "Here <mac", 'Here <macro name="kre',
                                      "Here <MACRO NAME='a"])
    def test_a_call_s_start_is_held_until_its_name_is_written(self, text):
        assert mc_plus.opening_held(text) == "Here "

    @pytest.mark.parametrize("text", ['Here <macro name="krea.cat"', "so a < b", "Here",
                                      '<macro name="krea.cat">a cat</macro>'])
    def test_anything_else_is_shown(self, text):
        assert mc_plus.opening_held(text) == text

    def test_its_name_is_read_in_either_quotes(self):
        for written in ('<macro name="krea.cat"', "<macro  name = 'krea.cat'"):
            match = mc_plus.OPENING.search(written)
            assert mc_plus.opening_name(match) == "krea.cat"


class TestTheChosenGuide:
    def test_is_the_macro_s_guide(self, plus):
        macro("krea.cat")
        guide = mc_plus.chosen_guide(key_of(plus), "krea.cat")
        # In a tag of its own, which says it is not the reply's: its call follows it.
        assert guide.startswith(f"{WIRE_MARK}\n{mc_plus.GUIDE_SAID}\n{GUIDE_MARK}")
        assert guide.endswith("\n</guide>")
        assert "Call it in your reply" not in guide
        assert mc_plus_layout.LAYOUT_REMINDER not in guide

    def test_with_bbox_a_layout_macro_is_reminded_of_its_layout(self, plus):
        macro("krea.cat")
        guide = mc_plus.chosen_guide(key_of(plus), "krea.cat", bbox=True)
        assert guide.endswith(mc_plus_layout.LAYOUT_REMINDER + "\n</guide>")
        # And one a message brings, before the line that says how to call it.
        block = mc_plus.guide_block(macros.get("krea.cat"), bbox=True).splitlines()
        assert block[-2:] == [mc_plus_layout.LAYOUT_REMINDER,
                              'Call it in your reply as <macro name="krea.cat">the prompt</macro>.']
        assert mc_plus_layout.LAYOUT_REMINDER not in mc_plus.guide_block(macros.get("krea.cat"))

    def test_none_for_a_fixed_prompt_or_no_macro(self, plus):
        macro("krea.fixed", prompt={"mode": macros.FIXED, "text": "a red barn"})
        assert mc_plus.chosen_guide(key_of(plus), "krea.fixed") == ""
        assert mc_plus.chosen_guide(key_of(plus), "nothing.here") == ""


# -------------------------------------------------------------------- the pause --


class TestThePause:
    def test_the_guide_goes_on_the_wire_before_the_call(self, plus, monkeypatch):
        macro("krea.cat")
        reply = 'Here.\n<macro name="krea.cat">a grey cat</macro>\nDone.'
        model = Model(monkeypatch, ["Here.\n<macro na", 'me="krea.cat">a grey cat</macro>',
                                    "\nDone."])
        send(plus, "draw me a cat")

        first, then = model.replies
        assert then.prefilled and then.thinking == {}
        prefill = then.messages[-1]
        assert prefill["role"] == "assistant"
        before, after = prefill["content"].split(WIRE_MARK)
        assert before == "Here.\n"
        assert after.endswith('</guide>\n\n<macro name="krea.cat"')
        # The thread keeps the reply as written: no guide.
        assert saved_reply(plus) == reply
        assert GUIDE_MARK not in saved_reply(plus)

    def test_the_page_never_sees_the_guide(self, plus, monkeypatch):
        macro("krea.cat")
        published = []
        real = ops._publish

        def publish(operation, kind, **fields):
            published.append(str(fields.get("text") or ""))
            return real(operation, kind, **fields)

        monkeypatch.setattr(ops, "_publish", publish)
        Model(monkeypatch, ['Here.\n<macro name="krea.cat">a grey cat</macro>'])
        send(plus, "draw me a cat")
        assert published and not [text for text in published if GUIDE_MARK in text or "<guide" in text]

    def test_once_a_macro_and_never_for_one_your_message_named(self, plus, monkeypatch):
        macro("krea.cat")
        two = '<macro name="krea.cat">a grey cat</macro>\n<macro name="krea.cat">a red cat</macro>'
        model = Model(monkeypatch, [two])
        send(plus, "draw me two cats")
        assert len(model.replies) == 2

        model = Model(monkeypatch, [two])
        send(plus, "@krea.cat two cats", operation_id="op-2")
        assert len(model.replies) == 1

    def test_the_log_names_the_macro_by_its_tag(self, plus, monkeypatch, caplog):
        macro("krea.cat")
        Model(monkeypatch, ['<macro name="krea.cat">a grey cat</macro>'])
        with caplog.at_level("INFO", logger="model_chain"):
            send(plus, "draw me a cat")
        said = [record.getMessage() for record in caplog.records if "chose @" in record.getMessage()]
        assert said and all("krea.cat" not in line and mc_plus.logged("krea.cat") in line
                            for line in said)


# --------------------------------------------------- a guide the model writes --

OWN_BRACKETED = ("[How to prompt @krea.dog (Krea 2, new image)]\nDescribe the dog's coat.\n"
                 'Call it in your reply as <macro name="krea.dog">the prompt</macro>.\n\n')
OWN_TAGGED = ('<guide of="@krea.dog">\nDescribe the dog\'s coat. <macro name="krea.dog">x</macro>\n'
              "</guide>\n\n")


class TestAGuideTheModelWrites:
    """The model, given a guide in its own words before its first call, may write one
    of its own before the next: it is never shown or kept, its example call is not
    called, and the macro's real guide goes before its real call."""

    @pytest.mark.parametrize("own", [OWN_BRACKETED, OWN_TAGGED], ids=["bracketed", "tagged"])
    def test_is_taken_out_of_the_reply(self, plus, monkeypatch, own):
        macro("krea.cat")
        macro("krea.dog")
        published = []
        real = ops._publish

        def publish(operation, kind, **fields):
            published.append(str(fields.get("text") or ""))
            return real(operation, kind, **fields)

        monkeypatch.setattr(ops, "_publish", publish)
        model = Model(monkeypatch, ['Here.\n<macro name="krea.cat">a grey cat</macro>\n', own[:30],
                                    own[30:], '<macro name="krea.dog">a brown dog</macro>\nDone.'])
        send(plus, "draw me a cat and a dog")

        assert saved_reply(plus) == ('Here.\n<macro name="krea.cat">a grey cat</macro>\n'
                                     '<macro name="krea.dog">a brown dog</macro>\nDone.')
        assert not [text for text in published if "How to prompt" in text or "guide" in text]
        # Two guides given, each before its real call: none for the example.
        assert len(model.replies) == 3
        last = model.replies[-1].messages[-1]["content"]
        assert last.endswith('</guide>\n\n<macro name="krea.dog"')
        assert last.count('<guide of="@krea.dog">') == 2 - (own is OWN_BRACKETED)
        assert len(reply_jobs(plus)) == 2

    def test_what_is_held_back_while_it_may_still_be_one(self):
        for text in ("Here.\n<gui", "Here.\n[How to p", "Here.\n[How to prompt @krea.dog (Kr",
                     'Here.\n<guide of="@krea.dog"', 'Here.\n<guide of="@krea.dog">\nDescribe'):
            assert mc_plus.guides_held(text) == "Here.\n", text
        for text in ("a [b] c", "so a < b", "Here [Howl]", "<b>bold</b>"):
            assert mc_plus.guides_held(text) == text

    def test_a_re_roll_reads_no_call_out_of_one(self):
        written = ('<macro name="krea.cat">a grey cat</macro>\n' + OWN_BRACKETED
                   + '<macro name="krea.dog">a brown dog</macro>')
        found = mc_plus.calls(mc_plus.without_guides(written))
        assert [(call["name"], call["prompt"]) for call in found] == [
            ("krea.cat", "a grey cat"), ("krea.dog", "a brown dog")]


# ---------------------------------------------------------------- early start --


@pytest.fixture
def apart(monkeypatch):
    monkeypatch.setattr(sessions, "apart_from_images", lambda role="": True)


class TestEarlyStart:
    def test_a_finished_call_is_a_job_before_the_reply_ends(self, plus, monkeypatch, apart):
        macro("krea.cat")
        seen = []
        model = Model(monkeypatch, ['<macro name="krea.cat">a grey cat</macro>', "\nMore words."],
                      between=lambda index: seen.append(dict(jobs._jobs)))
        send(plus, "@krea.cat a cat")
        (started,) = [job_id for job_id in seen[0]]
        assert seen[0][started][jobs.EARLY] is True
        assert seen[0][started]["draft"] == "a grey cat"
        assert seen[0][started]["refine"] is False
        assert reply_jobs(plus) == [started]
        assert len(model.replies) == 1

    def test_not_while_the_language_model_shares_forge_s_card(self, plus, monkeypatch):
        monkeypatch.setattr(sessions, "apart_from_images", lambda role="": False)
        macro("krea.cat")
        seen = []
        Model(monkeypatch, ['<macro name="krea.cat">a grey cat</macro>', "\nMore."],
              between=lambda index: seen.append(dict(jobs._jobs)))
        send(plus, "@krea.cat a cat")
        assert seen[0] == {}
        assert len(reply_jobs(plus)) == 1

    def test_in_order_and_one_that_cannot_is_passed_over(self, plus, monkeypatch, apart):
        macro("krea.cat")
        macro("ltx.clip", target="wangp", family="ltx23", kind="video")
        seen = []
        Model(monkeypatch, ['<macro name="krea.cat">a grey cat</macro>\n',
                            '<macro name="ltx.clip">a cat walks</macro>\n',
                            '<macro name="krea.cat">a red cat</macro>', "\nDone."],
              between=lambda index: seen.append(sorted(jobs._jobs)))
        send(plus, "@krea.cat @ltx.clip go")
        assert len(seen[-1]) == 2, "the video alone waits for the reply"
        kept = reply_jobs(plus)
        assert sorted([kept[0], kept[2]]) == seen[-1] and len(kept) == 3

    def test_one_the_saved_reply_reads_otherwise_is_stopped(self, plus, monkeypatch, apart):
        macro("krea.cat")
        dropped = []
        monkeypatch.setattr(jobs, "drop_early", lambda ids, why: dropped.extend(ids))
        early = ops._EarlyCalls(type("Operation", (), {"key": key_of(plus), "early": None})(),
                                {"plus": {"plus": True}})
        early.started = [("j1", ("krea.cat", "a cat", (), False, (), ())),
                         ("j2", ("krea.cat", "a dog", (), False, (), ()))]
        calls = [{"name": "krea.cat", "prompt": "a cat", "inputs": {}, "fixed": False,
                  "settings": {}},
                 {"name": "krea.cat", "prompt": "a cow", "inputs": {}, "fixed": False,
                  "settings": {}}]
        assert early.adopt(calls, ["n1", "n2"]) == ["j1", "n2"]
        assert dropped == ["j2"]

    def test_every_one_of_a_reply_not_saved_is_stopped(self, plus, monkeypatch, apart):
        macro("krea.cat")
        dropped = []
        monkeypatch.setattr(jobs, "drop_early", lambda ids, why: dropped.extend(ids))
        monkeypatch.setattr(ops, "_commit", lambda operation, plan, whole: (_ for _ in ()).throw(
            ops.store_module.StoreRefusal("no")))
        Model(monkeypatch, ['<macro name="krea.cat">a grey cat</macro>', "\nMore."])
        send(plus, "@krea.cat a cat")
        assert len(dropped) == 1


class TestStartEarly:
    def context(self, **changes):
        return dict(dict(named=["krea.cat"], ask_first=False, given="", wildcards=[],
                         bbox=False, loras={}, pictures=[], offered=None), **changes)

    def call(self, name="krea.cat", prompt="a grey cat", **inputs):
        return {"name": name, "prompt": prompt, "inputs": inputs, "fixed": False,
                "settings": {}}

    def test_a_forge_call_with_its_prompt_starts(self, plus):
        macro("krea.cat")
        assert jobs.start_early(key_of(plus), self.call(), "j1", 1, ["j1"], **self.context())
        assert jobs._jobs["j1"]["state"] == jobs.QUEUED

    @pytest.mark.parametrize("case", ["video", "no words", "a layout to write", "an earlier call's",
                                      "ask first"])
    def test_one_that_would_wait_does_not(self, plus, case):
        macro("krea.cat")
        macro("ltx.clip", target="wangp", family="ltx23", kind="video")
        call, context = self.call(), self.context()
        if case == "video":
            call, context = self.call("ltx.clip"), self.context(named=["ltx.clip"])
        elif case == "no words":
            call = self.call(prompt="")
        elif case == "a layout to write":
            context = self.context(bbox=True)
        elif case == "an earlier call's":
            macro("krea.edit", target="img2img", kind="edit")
            call, context = self.call("krea.edit", picture="@step.1"), self.context(named=["krea.edit"])
        else:
            context = self.context(named=[], ask_first=True)
        assert not jobs.start_early(key_of(plus), call, "j1", 1, ["j1"], **context)
        assert "j1" not in jobs._jobs

    def test_create_keeps_it_as_the_reply_s_first_job(self, plus):
        macro("krea.cat")
        jobs.start_early(key_of(plus), self.call(), "j1", 1, ["j1"], **self.context())
        created = jobs._jobs["j1"]["created"]
        made = jobs.create(key_of(plus), [self.call(), self.call(prompt="a red cat")], ["j1", "j2"],
                           **self.context())
        assert [job["id"] for job in made] == ["j1", "j2"]
        assert jobs._jobs["j1"]["siblings"] == ["j1", "j2"]
        assert jobs._jobs["j2"]["created"] == created == jobs._jobs["j1"]["created"]

    def test_drop_early_stops_it(self, plus):
        macro("krea.cat")
        jobs.start_early(key_of(plus), self.call(), "j1", 1, ["j1"], **self.context())
        jobs.drop_early(["j1"], "the reply was not saved")
        assert jobs._jobs["j1"]["state"] == jobs.CANCELLED
        assert jobs._jobs["j1"]["written"] is True


class TestApartFromImages:
    def test_reads_whether_the_image_plan_applies(self, monkeypatch):
        class Runtime:
            def __init__(self, applies):
                self.applies = applies

            def _plan_applies(self):
                if isinstance(self.applies, Exception):
                    raise self.applies
                return self.applies

        for applies, apart in ((False, True), (True, False), (RuntimeError("no"), False)):
            monkeypatch.setattr(sessions, "_runtime_for", lambda role="", runtime=Runtime(applies):
                                sessions._Resolved(runtime, None, None))
            assert sessions.apart_from_images() is apart


# --------------------------------------------------------------- write-ahead --


class TestWriteAhead:
    def test_a_call_still_in_words_is_written_ahead_of_its_lane(self, plus, monkeypatch):
        macro("krea.cat")
        mc_plus.set_state(key_of(plus), bbox=True)
        asked = []
        monkeypatch.setattr(jobs, "_refine", lambda job, record, token: (
            asked.append(job["id"]) or ('{"layout": 1}', "")))
        made = jobs.create(key_of(plus), [{"name": "krea.cat", "prompt": "a grey cat",
                                           "inputs": {}, "fixed": False, "settings": {}}],
                           ["j1"], named=["krea.cat"], bbox=True)
        assert made[0]["refine"] is True
        assert jobs._jobs["j1"][jobs.AHEAD] is True
        jobs._write_ahead(jobs._root(jobs._jobs["j1"]))
        job = jobs._jobs["j1"]
        assert asked == ["j1"]
        assert (job["state"], job["refine"], job["prompt"]) == (jobs.QUEUED, False, '{"layout": 1}')

    def test_the_lanes_start_it(self, plus, monkeypatch):
        macro("krea.cat")
        started = []
        monkeypatch.setattr(jobs, "_ensure_ahead_locked", lambda job: started.append(job["id"]))
        monkeypatch.setattr(jobs, "_ensure_threads", _real_ensure_threads)
        jobs.create(key_of(plus), [{"name": "krea.cat", "prompt": "", "inputs": {},
                                    "fixed": False, "settings": {}}], ["j1"])
        assert started == ["j1"]

    def test_one_cancelled_as_it_is_written_is_cancelled(self, plus, monkeypatch):
        macro("krea.cat")

        def refine(job, record, token):
            jobs.cancel(job["id"])
            return job["draft"], "the model took too long"

        monkeypatch.setattr(jobs, "_refine", refine)
        jobs.create(key_of(plus), [{"name": "krea.cat", "prompt": "", "inputs": {},
                                    "fixed": False, "settings": {}}], ["j1"])
        jobs._write_ahead(jobs._root(jobs._jobs["j1"]))
        assert jobs._jobs["j1"]["state"] == jobs.CANCELLED


def _real_ensure_threads():
    """The lanes' start without the lanes: what it starts beside them."""
    with jobs._lock:
        for job in list(jobs._jobs.values()):
            if job.get(jobs.AHEAD) and job.get("refine") and job["state"] == jobs.QUEUED:
                jobs._ensure_ahead_locked(job)


# ------------------------------------------------------------------- re-rolls --


class TestReroll:
    def test_a_chosen_macro_s_guide_is_in_its_words_again(self, plus, monkeypatch):
        macro("krea.cat")
        prefill = 'Here you are.\n<macro name="krea.cat">'
        guided = mc_plus.guided_prefill(key_of(plus), prefill)
        before, after = guided.split(WIRE_MARK)
        assert before == "Here you are.\n"
        assert after.endswith('</guide>\n\n<macro name="krea.cat">')

    def test_not_for_a_macro_the_message_named(self, plus):
        macro("krea.cat")
        prefill = 'Here you are.\n<macro name="krea.cat">'
        assert mc_plus.guided_prefill(key_of(plus), prefill, named=["krea.cat"]) == prefill

    def test_a_macro_written_again_after_the_prefill_has_its_guide_before_the_last_call(self, plus):
        macro("krea.cat")
        macro("krea.dog")
        prefill = '<macro name="krea.cat">'
        guided = mc_plus.guided_prefill(key_of(plus), prefill, named=["krea.cat"],
                                        calling=["krea.cat", "krea.dog"])
        assert guided.startswith('<guide of="@krea.dog">')
        assert guided.endswith('\n\n<macro name="krea.cat">')

    def test_the_request_carries_the_message_s_guides(self, plus, monkeypatch):
        macro("krea.cat")
        Model(monkeypatch, ['Here you are.\n<macro name="krea.cat">a grey cat</macro>'])
        send(plus, "@krea.cat a grey cat")
        text = saved_reply(plus)
        request = ops.plus_request(key_of(plus), None, 100, upto=mc_plus.digest(text),
                                   prefill=mc_plus.before_call(text, 1), calling=["krea.cat"])
        users = [item for item in request.messages if item["role"] == "user"]
        assert GUIDE_MARK in str(users[-1]["content"])
        assert request.messages[-1] == {"role": "assistant",
                                        "content": 'Here you are.\n<macro name="krea.cat">'}
