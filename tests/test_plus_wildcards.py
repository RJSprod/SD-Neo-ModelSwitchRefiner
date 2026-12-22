"""Conversation+'s @wildcard (docs/28 §34): a wildcard file of the user's named in a
message -- ``@wildcard.NAME`` a line the model is given, ``.before`` and ``.after`` a line
put round the prompt -- drawn once when the message is sent, kept with it, and read the
same in every prompt the thread builds.
"""

from __future__ import annotations

import random
import zlib

import pytest

import mc_llm_paths
import mc_plus
import mc_plus_layout
import mc_plus_macros as macros
import mc_wildcards
from mc_llm_conversation_store import Key
from prompt_master.chat.history import Conversation, Message

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k"}


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    folder = tmp_path / "wildcards"
    (folder / "cam").mkdir(parents=True)
    (folder / "kangles.txt").write_text("low angle\nhigh angle\nside view\n# a note\n\n", encoding="utf-8")
    (folder / "light.txt").write_text("golden hour\nblue hour\n", encoding="utf-8")
    (folder / "cam" / "lens.txt").write_text("35mm\n__light__ lens flare\n", encoding="utf-8")
    (folder / "empty.txt").write_text("# nothing here\n", encoding="utf-8")
    monkeypatch.setattr(mc_wildcards, "FOLDER", folder)
    return tmp_path


@pytest.fixture
def key():
    return Key(character="Ada", thread_id="t1")


@pytest.fixture
def plus(key):
    mc_plus.set_state(key, on=True)
    return key


def macro(name, target="txt2img", family="krea2", kind="image", **fields):
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(SETTINGS), **fields)


def message(role, text, drawn=None):
    return Message(role=role, versions=[text], drawn=list(drawn or []))


def entry(name, line, place=""):
    return {"name": name, "place": place, "line": line}


class TestWhatAMessageNames:
    def test_bare_before_after_and_a_folder(self):
        found = mc_plus.wildcard_refs("make @wildcard.kangles and @wildcard.cam/lens.before, "
                                      "then @wildcard.light.after.")
        assert [(ref["name"], ref["place"]) for ref in found] == \
            [("kangles", ""), ("cam/lens", "before"), ("light", "after")]

    def test_a_sentences_full_stop_is_no_part_of_a_name(self):
        (ref,) = mc_plus.wildcard_refs("Use @wildcard.kangles.")
        assert ref["name"] == "kangles"
        text = "Use @wildcard.kangles."
        assert text[ref["span"][0]:ref["span"][1]] == "@wildcard.kangles"

    def test_what_is_no_name(self):
        assert mc_plus.wildcard_refs("@wildcard. alone") == []
        assert mc_plus.wildcard_refs("mail@wildcard.kangles") == []
        assert mc_plus.wildcard_refs("@wildcards.kangles") == []
        assert [ref["name"] for ref in mc_plus.wildcard_refs("(@wildcard.kangles)")] == ["kangles"]

    def test_its_case_is_kept_and_the_place_read_in_any_case(self):
        (ref,) = mc_plus.wildcard_refs("@Wildcard.Kangles.AFTER")
        assert (ref["name"], ref["place"]) == ("Kangles", "after")

    def test_at_most_eight(self):
        text = " ".join("@wildcard.w%d" % at for at in range(12))
        assert len(mc_plus.wildcard_refs(text)) == mc_plus.MAX_WILDCARDS == 8

    def test_it_is_no_macro(self):
        macro("krea.cat")
        assert mc_plus.mentions("@wildcard.kangles @krea.cat") == ["krea.cat"]
        assert "wildcard" in mc_plus.RESERVED and "wildcard" in macros.RESERVED
        with pytest.raises(Exception):
            macro("wildcard.cat")


class TestADraw:
    def test_drawn_as_its_name_in_a_prompt_draws(self):
        refs = mc_plus.wildcard_refs("@wildcard.kangles @wildcard.light.before")
        drawn = mc_plus.draw_wildcards(refs, 1234)
        library = mc_wildcards.Library()
        rng = random.Random(1234)
        assert drawn == [entry("kangles", library.draw("kangles", rng)),
                         entry("light", library.draw("light", rng), "before")]
        # The same as the two names typed in one prompt, drawn from that seed.
        assert [one["line"] for one in drawn] == \
            mc_wildcards.expand("__kangles__|__light__", 1234).split("|")

    def test_a_lines_own_wildcards_are_drawn_too(self):
        seen = {mc_plus.draw_wildcards([{"name": "cam/lens", "place": ""}], seed)[0]["line"]
                for seed in range(40)}
        assert seen == {"35mm", "golden hour lens flare", "blue hour lens flare"}

    def test_a_name_with_no_lines_draws_nothing(self):
        assert mc_plus.draw_wildcards([{"name": "empty", "place": ""},
                                       {"name": "nowhere", "place": "after"}], 5) == \
            [entry("empty", ""), entry("nowhere", "", "after")]

    def test_a_message_with_none_keeps_none(self):
        assert mc_plus.drawn_for("a cat on a mat") == []
        assert [one["name"] for one in mc_plus.drawn_for("@wildcard.kangles")] == ["kangles"]

    def test_a_roll_draws_again(self):
        entries = [entry("kangles", "low angle"), entry("light", "golden hour", "after")]
        assert mc_plus.redrawn(entries, 99) == mc_plus.draw_wildcards(
            [{"name": "kangles", "place": ""}, {"name": "light", "place": "after"}], 99)


class TestWhatTheModelReads:
    def test_each_name_as_the_line_it_drew(self, plus):
        history = [message("user", "a knight, @wildcard.kangles, at dusk", [entry("kangles", "side view")])]
        (shown,) = mc_plus.drawn_history(plus, history)
        assert shown.text == "a knight, [wildcard kangles: side view], at dusk"
        # A copy: the thread's own message is as it was typed.
        assert history[0].text == "a knight, @wildcard.kangles, at dusk"

    def test_a_line_put_round_the_prompt_says_so(self, plus):
        history = [message("user", "@wildcard.kangles.before a knight", [entry("kangles", "low angle", "before")])]
        (shown,) = mc_plus.drawn_history(plus, history)
        assert shown.text == ("[wildcard kangles: a line of it is put in front of your prompt for you, a new "
                              "one for each picture, such as: low angle] a knight")
        mc_plus.set_state(plus, bbox=True)
        (shown,) = mc_plus.drawn_history(plus, history)
        assert shown.text == "[wildcard kangles, put in front of your caption for you: low angle] a knight"

    def test_a_name_with_no_lines_says_so(self, plus):
        history = [message("user", "@wildcard.empty", [entry("empty", "")])]
        assert mc_plus.drawn_history(plus, history)[0].text == "[wildcard empty: it has no lines]"

    def test_only_in_a_conversation_plus_thread(self, key):
        history = [message("user", "@wildcard.kangles", [entry("kangles", "low angle")])]
        shown = mc_plus.drawn_history(key, history)
        assert shown[0] is history[0] and shown[0].text == "@wildcard.kangles"

    def test_a_rerolled_prompt_reads_its_own_lines_for_the_last_message_alone(self, plus):
        history = [message("user", "@wildcard.kangles one", [entry("kangles", "low angle")]),
                   message("assistant", "done"),
                   message("user", "@wildcard.kangles two", [entry("kangles", "high angle")]),
                   message("assistant", "done")]
        shown = mc_plus.drawn_history(plus, history, last=[entry("kangles", "side view")])
        assert [one.text for one in shown] == ["[wildcard kangles: low angle] one", "done",
                                               "[wildcard kangles: side view] two", "done"]

    def test_a_reply_is_never_read_for_names(self, plus):
        history = [message("assistant", "try @wildcard.kangles next time")]
        assert mc_plus.drawn_history(plus, history)[0].text == "try @wildcard.kangles next time"

    def test_a_message_kept_without_its_lines_draws_from_its_words(self, plus):
        text = "@wildcard.kangles a knight"
        expected = mc_plus.draw_wildcards(mc_plus.wildcard_refs(text), zlib.crc32(text.encode("utf-8")))
        (shown,) = mc_plus.drawn_history(plus, [message("user", text)])
        assert shown.text == f"[wildcard kangles: {expected[0]['line']}] a knight"
        # The same at every reading, the picture's number in front or not.
        labelled = message("user", "[@image.3] " + text)
        assert mc_plus.message_wildcards(labelled) == mc_plus.message_wildcards(message("user", text))

    def test_lines_kept_for_other_names_are_not_used(self, plus):
        stale = message("user", "@wildcard.light", [entry("kangles", "low angle")])
        found = mc_plus.message_wildcards(stale)
        assert [one["name"] for one in found] == ["light"]
        assert found[0]["line"] in ("golden hour", "blue hour")


class TestAMacrosDraft:
    def test_your_words_hold_the_line_and_not_the_name(self):
        entries = [entry("kangles", "low angle"), entry("light", "golden hour", "after")]
        assert mc_plus.spoken("a knight @wildcard.kangles at @wildcard.light.after dusk", entries) == \
            "a knight low angle at  dusk"
        assert mc_plus.your_words(mc_plus.spoken("@wildcard.kangles.before a knight",
                                                 [entry("kangles", "x", "before")])) == "a knight"

    def test_a_rerolled_draft_takes_the_new_line_where_it_stands(self):
        old = [entry("kangles", "low angle"), entry("light", "golden hour", "after")]
        new = [entry("kangles", "high angle"), entry("light", "blue hour", "after")]
        assert mc_plus.redraft("a knight, low angle, golden hour", old, new) == \
            "a knight, high angle, golden hour"
        assert mc_plus.redraft("a knight from above", old, new) == "a knight from above"


class TestASendIsRefused:
    def test_a_name_with_no_lines_in_a_conversation_plus_thread(self, plus):
        said = mc_plus.wildcard_refusal(plus, "@wildcard.kangles and @wildcard.nowhere")
        assert said == 'The Wildcards folder has no lines for "@wildcard.nowhere".'
        both = mc_plus.wildcard_refusal(plus, "@wildcard.nowhere @wildcard.empty")
        assert both == 'The Wildcards folder has no lines for "@wildcard.nowhere", "@wildcard.empty".'

    def test_names_with_lines_go(self, plus):
        assert mc_plus.wildcard_refusal(plus, "@wildcard.kangles @wildcard.cam/lens.after") == ""
        assert mc_plus.wildcard_refusal(plus, "no names at all") == ""

    def test_elsewhere_a_message_goes_as_typed(self, key):
        assert mc_plus.wildcard_refusal(key, "@wildcard.nowhere") == ""

    def test_a_message_that_makes_its_thread_conversation_plus(self, key):
        assert mc_plus.wildcard_refusal(key, "@wildcard.nowhere", asked=True) != ""
        macro("krea.cat")
        # Since 2026-12-15 a macro's name turns no thread on: elsewhere it is a word.
        assert mc_plus.wildcard_refusal(key, "@krea.cat @wildcard.nowhere") == ""
        mc_plus.set_state(key, on=True)
        mc_plus.set_state(key, on=False)
        # Turned off by hand: a message from the room does not turn it on again.
        assert mc_plus.state(key)["kept_off"] is True
        assert mc_plus.wildcard_refusal(key, "@wildcard.nowhere", asked=True) == ""


class TestWhatAReplyIsPlannedWith:
    def test_the_lines_and_the_switch_go_to_its_jobs(self, plus):
        mc_plus.set_state(plus, bbox=True)
        drawn = [entry("kangles", "low angle"), entry("light", "golden hour", "after")]
        found = mc_plus.decide(plus, [message("user", "@wildcard.kangles a knight @wildcard.light.after",
                                              drawn)], "send")
        assert found["wildcards"] == drawn and found["bbox"] is True
        assert found["words"] == "low angle a knight"

    def test_a_plain_thread_plans_none(self, key):
        found = mc_plus.decide(key, [message("user", "@wildcard.kangles", [entry("kangles", "x")])], "send")
        assert found["wildcards"] == [] and found["bbox"] is False


class TestTheSwitch:
    def test_bbox_is_the_threads_own_and_starts_off(self, key):
        assert mc_plus.state(key)["bbox"] is False
        mc_plus.set_state(key, on=True, bbox=True)
        assert mc_plus.state(key)["bbox"] is True
        assert mc_plus.state(Key(character="Ada", thread_id="t2"))["bbox"] is False
        mc_plus.set_state(key, bbox=False)
        assert mc_plus.state(key)["bbox"] is False


class TestTheRulesWithTheMessage:
    """2026-12-22: the rules of a wildcard and of BBox go with the message being answered,
    never in the system prompt ("can we make the model aware before a reply but not at the
    top of the cache?")."""

    def test_a_message_that_draws_a_wildcard_is_told_what_its_line_is(self, plus):
        macro("krea.cat")
        assert mc_plus.WILDCARD_RULE not in mc_plus.plus_note(plus)
        drawn = [entry("kangles", "low angle")]
        found = mc_plus.decide(plus, [message("user", "@wildcard.kangles a knight", drawn)], "send")
        assert mc_plus.WILDCARD_RULE in found["guides"]
        assert "[wildcard NAME: ...]" in mc_plus.WILDCARD_RULE
        assert "do not write it again" in mc_plus.WILDCARD_RULE
        plain = mc_plus.decide(plus, [message("user", "a knight")], "send")
        assert mc_plus.WILDCARD_RULE not in plain["guides"]

    def test_with_bbox_on_the_message_has_the_layout_and_the_macros_that_take_one(self, plus):
        macro("krea.cat")
        macro("moss.edit", target="img2img", family="moss", kind="edit")
        macro("krea.fixed", prompt={"mode": "fixed", "text": "a cat"})
        mc_plus.set_state(plus, bbox=True)
        note = mc_plus.plus_note(plus)
        assert "[Layouts]" not in note and "layout" not in note.split("The user's macros")[1]
        found = mc_plus.decide(plus, [message("user", "a knight with a box for his sword")], "send")
        assert found["guides"].startswith(mc_plus_layout.NOTE)
        # A fixed prompt takes no prompt, so no layout.
        assert "\nThe macros that take a layout: @krea.cat." in found["guides"]

    def test_with_bbox_off_a_thread_that_wrote_layouts_is_told_to_write_words(self, plus):
        macro("krea.cat")
        mc_plus.set_state(plus, bbox=False)
        plain = mc_plus.decide(plus, [message("user", "a knight")], "send")
        assert "[Layouts]" not in plain["guides"]
        history = [message("user", "a knight"),
                   message("assistant", '<macro name="krea.cat">{"caption": "a knight"}</macro>'),
                   message("user", "now a dragon")]
        found = mc_plus.decide(plus, history, "send")
        assert found["guides"].startswith(mc_plus_layout.OFF_NOTE)

    def test_turning_bbox_on_or_off_changes_no_system_prompt(self, plus):
        macro("krea.cat")
        before = mc_plus.plus_note(plus)
        mc_plus.set_state(plus, bbox=True)
        assert mc_plus.plus_note(plus) == before

    def test_the_refine_pass_asks_for_a_layout_when_the_job_takes_one(self):
        record = macro("krea.cat", guide="Describe the cat.")
        asked = mc_plus.refine_instruction(record, "a cat", layout=True)
        assert asked.endswith(mc_plus_layout.REFINE)
        assert "Reply with the prompt alone" not in asked
        assert mc_plus.refine_instruction(record, "a cat").endswith("nothing before or after it.")


class TestTheMessageKeepsItsLines:
    def test_kept_with_the_message_and_read_back(self):
        conversation = Conversation(identifier="t1", character="Ada")
        conversation.append("user", "@wildcard.kangles", drawn=[entry("kangles", "low angle"),
                                                               {"name": "", "line": "x"},
                                                               {"name": "bad", "place": "middle", "line": "x"}])
        written = conversation.messages[0].to_dict()
        assert written["drawn"] == [entry("kangles", "low angle")]
        assert Message.from_dict(written).drawn == [entry("kangles", "low angle")]

    def test_a_message_with_none_writes_nothing_new(self):
        conversation = Conversation(identifier="t1", character="Ada")
        conversation.append("user", "hello")
        assert "drawn" not in conversation.messages[0].to_dict()

    def test_a_branch_keeps_them(self):
        conversation = Conversation(identifier="t1", character="Ada")
        conversation.append("user", "@wildcard.kangles", drawn=[entry("kangles", "side view")])
        branch = conversation.branch(0, "t2")
        assert branch.messages[0].drawn == [entry("kangles", "side view")]


class TestOverHTTP:
    @pytest.fixture
    def published(self, monkeypatch):
        import mc_llm_conversation_service as service

        found = []
        monkeypatch.setattr(service, "publish", lambda kind, key, **fields: found.append((kind, key)))
        return found

    def test_the_switch_is_set_and_answered(self, published):
        import mc_plus_api as api

        status, found = api.thread_set({"character": "Ada", "thread": "t1", "on": True, "bbox": 1})
        assert status == 200 and found["bbox"] is True
        assert api.thread_state({"character": "Ada", "thread": "t1"})[1]["bbox"] is True
        # Its system prompt ends otherwise now: the page reads the thread again.
        assert published
        status, found = api.thread_set({"character": "Ada", "thread": "t1", "ask_first": True})
        assert found["bbox"] is True

    def test_the_names_a_message_can_name(self):
        import mc_plus_api as api

        assert api.wildcards({}) == (200, {"ok": True, "names": ["cam/lens", "empty", "kangles", "light"]})
        assert api.WILDCARDS_ROUTE in api.ROUTES
