"""``@inspect``: a picture's notes shown in the reply (2026-12-29, docs/28 §126).

"a note inspector ... that will show me the full notes of that image. @inspect or
@inspect.image2 for example"; "I would like to see things like the actual depth map and the
actual pose frames and the actual B boxes, not just code".

The real conversation service, store and notes; the model and the worker's readings are
stand-ins.
"""

from __future__ import annotations

import importlib.util
import json

import pytest

import mc_llm_attachments
import mc_llm_conversation_service as service
import mc_llm_media as media
import mc_llm_picture_notes as notes
import mc_plus
import mc_plus_api as api
import mc_plus_history
import mc_plus_inspect as inspect
import mc_spatial_runtime
import mc_spatial_store
from mc_llm_deep_vision import LAYOUT_LEAD
from test_plus_boxes_page import LAYOUT
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, png, send,  # noqa: F401
                                    store, thread)
from test_several_pictures import refused, staged
from test_spatial_tools import Runtime, choice


def key(conversation):
    return service.Key("Ada", conversation.identifier)


def shown(conversation):
    return service.snapshot("Ada", conversation.identifier)["messages"]


def asked(conversation, *of):
    status, found = api.inspect_notes({"character": "Ada", "thread": conversation.identifier,
                                       "of": [list(one) for one in of]})
    assert status == 200, found
    return found["items"]


@pytest.fixture
def pictured(plus, monkeypatch):
    """@image.1, red, noted; @image.2, blue."""
    model = Model(monkeypatch)
    send(plus, "this", "op-a", attachment_token=staged((200, 30, 30)))
    send(plus, "and this", "op-b", attachment_token=staged((30, 30, 200)))
    record = media.records_of(key(plus), "image", 1)[0]
    notes.save_note(record, "Ada", "A red square, " + "very red, " * 60 + "to the last word.")
    plus.model, plus.record = model, record
    return plus


class TestWhatItReads:
    @pytest.mark.parametrize("text, found", [
        ("@inspect.image.2", [("image", 2)]), ("@inspect.image2", [("image", 2)]),
        ("@inspect.2", [("image", 2)]), ("@Inspect.Video.1", [("video", 1)]),
        ("@inspect.image.2, @inspect.3 and @inspect.image.2", [("image", 2), ("image", 3)]),
        ("@inspect", []), ("look, @inspect.", [])])
    def test_a_picture_is_named_any_of_these_ways(self, text, found):
        assert inspect.names_in(text) and inspect.written(text) == found

    @pytest.mark.parametrize("text", ["inspect it", "me@inspect.com", "@inspector", "@inspect.cat",
                                      "@image.2", "/@inspect"])
    def test_anything_else_is_words(self, text):
        assert not inspect.names_in(text)

    def test_the_word_is_no_macros_name(self, plus):
        import mc_plus_macros

        assert "inspect" in mc_plus.RESERVED and "inspect" in mc_plus_macros.RESERVED

    def test_the_list_keeps_the_tool_and_not_its_picture(self, plus):
        assert mc_plus_history.used("@inspect.image.2")[0] == ["inspect"]


class TestTheReply:
    def test_nothing_but_the_name_asks_no_model(self, pictured):
        before = len(pictured.model.requests)
        send(pictured, "@inspect.image.1", "op-c")
        reply = current(pictured).messages[-1].text
        assert reply == "Here is everything I noted of @image.1."
        assert len(pictured.model.requests) == before
        row = shown(pictured)[-2]
        assert row["inspect"]["of"] == [["image", 1]] and row["inspect"]["id"]
        # No other message of the thread opens anything.
        assert [view for view in shown(pictured)[:-2] if view.get("inspect")] == []

    def test_with_words_the_character_answers_with_the_notes_before_it(self, pictured):
        send(pictured, "@inspect.image.1 is it red?", "op-c")
        prompt = json.dumps(pictured.model.requests[-1].messages)
        assert "to the last word." in prompt and "never call a macro in this reply" in prompt
        assert current(pictured).messages[-1].text == "A reply."

    def test_the_picture_itself_is_not_sent_again(self, pictured):
        send(pictured, "@inspect.image.1 is it red?", "op-c")
        last = [one for one in pictured.model.requests[-1].messages if one["role"] == "user"][-1]
        assert not isinstance(last["content"], list) \
            or not [part for part in last["content"] if part.get("type") == "image_url"]

    def test_no_macro_runs_in_it(self, pictured, monkeypatch):
        import mc_plus_jobs

        macro("krea.cat")
        pictured.model.reply = 'Yes. <macro name="krea.cat">A cat</macro>'
        send(pictured, "@inspect.image.1 with @krea.cat too", "op-c")
        assert mc_plus_jobs.for_thread(key(pictured)) == []
        assert "<macro" not in current(pictured).messages[-1].text

    @pytest.mark.parametrize("text, of", [("@inspect", ["image", 2]), ("@inspect @image.1", ["image", 1])])
    def test_alone_it_is_what_the_message_names_or_the_newest(self, pictured, text, of):
        send(pictured, text, "op-c")
        assert shown(pictured)[-2]["inspect"]["of"] == [of]

    def test_a_picture_with_no_notes_is_said_to_have_none(self, pictured):
        notes.delete(notes.entry_id(media.records_of(key(pictured), "image", 2)[0], "Ada"))
        send(pictured, "@inspect.2", "op-c")
        assert "no notes of @image.2 yet" in current(pictured).messages[-1].text

    @pytest.mark.parametrize("text, said", [
        ("@inspect.image.9", "There is no @image.9 in this conversation."),
        ("@inspect.1 @inspect.2 @inspect.3 @inspect.4 @inspect.5", "up to 4 pictures at a time"),
    ])
    def test_what_cannot_be_opened_is_refused_and_the_message_kept(self, pictured, text, said):
        assert said in refused(pictured, {"text": text})["message"]

    def test_a_conversation_with_no_picture_says_so(self, plus):
        assert refused(plus, {"text": "@inspect"})["message"] == inspect.NOTHING_HERE

    def test_in_a_plain_conversation_it_is_words(self, thread, monkeypatch):
        mc_plus.set_state(key_of(thread), on=False)
        Model(monkeypatch)
        send(thread, "@inspect.image.9", "op-c")
        assert all("inspect" not in row for row in shown(thread))

    def test_a_branch_shows_the_same_one_and_another_picture_another(self, pictured):
        send(pictured, "@inspect.1", "op-c")
        send(pictured, "@inspect.2", "op-d")
        rows = [row["inspect"]["id"] for row in shown(pictured) if row.get("inspect")]
        assert len(set(rows)) == 2
        assert rows == [row["inspect"]["id"] for row in shown(pictured) if row.get("inspect")]


class TestWhatIsShown:
    def test_the_note_is_whole(self, pictured):
        item = asked(pictured, ("image", 1))[0]
        assert item["notes"][0]["text"].endswith("to the last word.")
        assert item["url"] == mc_llm_attachments.serving_url(pictured.record)
        assert item["made"] is None

    def test_a_layout_is_boxes_to_draw(self, pictured):
        notes.add_finding(pictured.record, "Ada", LAYOUT_LEAD + json.dumps(LAYOUT), tool="layout", reply="r")
        notes.add_finding(pictured.record, "Ada", "The left hand is raised.", tool="zoom", reply="r")
        found = asked(pictured, ("image", 1))[0]["notes"][0]["findings"]
        layout = found[0]["layout"]
        assert [item["box"] for item in layout["items"]] == [item["box"] for item in LAYOUT["items"]]
        assert layout["items"][1]["part"] == "head" and layout["items"][3]["text"] == "OPEN"
        assert found[1] == {"at": found[1]["at"], "tool": "zoom", "text": "The left hand is raised."}

    def test_the_boxes_a_macro_made_it_from_are_shown_too(self, pictured, monkeypatch):
        import mc_plus_boxes

        monkeypatch.setattr(media, "made_by", lambda *a: {"macro": "krea.photo", "prompt": json.dumps(LAYOUT)})
        monkeypatch.setattr(mc_plus_boxes, "_job_of", lambda record: {"prompt": json.dumps(LAYOUT)})
        made = asked(pictured, ("image", 1))[0]["made"]
        assert made["macro"] == "krea.photo" and len(made["layout"]["items"]) == 4

    def test_pose_depth_and_skeleton_are_to_draw(self, pictured, tmp_path, monkeypatch):
        import mc_spatial_tools

        stood_in = Runtime()
        for name in ("pose", "depth"):
            monkeypatch.setattr(mc_spatial_runtime, name, getattr(stood_in, name))
        mc_spatial_store.reset()
        session = mc_spatial_tools.Session([choice(tmp_path, record=pictured.record)], "Ada",
                                           runtime=stood_in, replies=())
        session.prepare()
        spatial = asked(pictured, ("image", 1))[0]["notes"][0]["spatial"]
        assert spatial["pose"]["people"] and spatial["bones"] and spatial["points"]
        entry = notes.entry_id(pictured.record, "Ada")
        assert spatial["depth"]["url"].endswith(f"/picture-notes/{entry}/spatial/depth/{spatial['depth']['id']}")
        if importlib.util.find_spec("cv2") is not None:      # the map's outlines are OpenCV's
            assert spatial["map"]["url"].endswith(f"/spatial/svg/{spatial['map']['id']}")
        mc_spatial_store.reset()

    def test_one_that_is_gone_says_so_beside_the_others(self, pictured):
        found = asked(pictured, ("image", 1), ("image", 9))
        assert found[0]["notes"] and found[1]["error"] == "There is no @image.9 in this conversation."

    @pytest.mark.parametrize("of", [[["sound", 1]], [["image"]], ["image"]])
    def test_nonsense_is_refused(self, pictured, of):
        status, _found = api.inspect_notes({"character": "Ada", "thread": pictured.identifier, "of": of})
        assert status == 400

    def test_nothing_of_it_is_logged(self, pictured, caplog):
        with caplog.at_level("DEBUG"):
            send(pictured, "@inspect.image.1", "op-c")
            asked(pictured, ("image", 1))
        assert "red" not in caplog.text and "@inspect" not in caplog.text
