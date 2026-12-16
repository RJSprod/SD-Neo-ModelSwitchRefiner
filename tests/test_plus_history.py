"""The @ list's history (mc_plus_history): what your last 50 Conversation+ messages used.

2026-12-15: "everything from the @ symbol, I would like there to be some sort of history
where it pulls up the most likely result. I should be able to erase that history in the
settings menu ... The images should be per thread, whereas the tools should be across
all conversations"; "a rolling window of the last 50 tools used"; "at the server level".
"""

from __future__ import annotations

import pytest

import mc_llm_media_api
import mc_plus
import mc_plus_api
import mc_plus_history as history
from test_plus_conversation import (  # noqa: F401  (fixtures: store is autouse)
    Model, chats, current, key_of, macro, send, store, thread)


def other_thread(chats):
    from prompt_master.chat.history import ASSISTANT, USER

    found = chats.new("Ada")
    found.append(USER, "hi")
    found.append(ASSISTANT, "hi")
    chats.save(found)
    return found


class TestWhatAMessageUses:
    MACROS = {"krea.cat", "moss.photo"}

    def test_tools_and_pictures_as_the_list_names_them(self):
        tools, media = history.used(
            "@deepvision.layout of @image.3 with @video.2.again, @krea.cat and "
            '@wildcard.kangles.before, @forge.lora."my style"@0.8 and @object.cat.png; '
            "@image.12.info too", self.MACROS)
        assert tools == ["deepvision.layout", "krea.cat", "wildcard.kangles.before",
                         'forge.lora."my style"', "object.cat.png"]
        assert media == ["image.3", "video.2", "image.12"]

    def test_a_name_that_is_no_tool_is_not_kept(self):
        tools, media = history.used("write to me@example.com, ask @someone, see @media, "
                                    "@wildcard. @forge.style @image.x", self.MACROS)
        assert tools == [] and media == []

    def test_a_macro_s_update_and_new_count_and_case_is_lowered(self):
        tools, _media = history.used("@Krea.Cat.update then @moss.photo.new and @moss.other",
                                     self.MACROS)
        assert tools == ["krea.cat.update", "moss.photo.new"]

    def test_the_macros_are_read_when_not_given(self):
        macro("krea.cat")
        assert history.used("@krea.cat a cat")[0] == ["krea.cat"]


class TestTheRanks:
    def test_most_used_first_the_latest_breaking_a_tie(self, thread):
        key = key_of(thread)
        for text in ("@deepvision.zoom", "@deepvision.layout", "@deepvision.zoom",
                     "@deepvision.layout", "@deepvision.scan"):
            history.record(key, text, ())
        ranks = history.ranks(key)["tools"]
        order = sorted(ranks, key=lambda name: -ranks[name])
        assert order == ["deepvision.layout", "deepvision.zoom", "deepvision.scan"]

    def test_a_rolling_window_of_the_last_fifty(self, thread):
        key = key_of(thread)
        for _ in range(10):
            history.record(key, "@deepvision.zoom", ())
        for _ in range(history.WINDOW):
            history.record(key, "@deepvision.scan", ())
        ranks = history.ranks(key)["tools"]
        assert "deepvision.zoom" not in ranks and history.WINDOW == 50
        import json

        assert len(json.loads(history.path().read_text())["tools"]) == 50, "kept, not only read"
        history.record(key, "@deepvision.zoom", ())
        assert "deepvision.zoom" in history.ranks(key)["tools"]

    def test_tools_across_conversations_pictures_per_thread(self, thread, chats):
        one, two = key_of(thread), key_of(other_thread(chats))
        history.record(one, "@deepvision.layout @image.4", ())
        assert history.ranks(two)["tools"] == history.ranks(one)["tools"] != {}
        assert history.ranks(one)["media"] and history.ranks(two)["media"] == {}
        assert history.ranks(None)["media"] == {}

    def test_cleared_forgotten_and_carried(self, thread, chats):
        one, two = key_of(thread), key_of(other_thread(chats))
        history.record(one, "@deepvision @image.1", ())
        history.carry(one, two)
        assert history.ranks(two)["media"] == {"image.1": history.ranks(one)["media"]["image.1"]}
        history.forget(one)
        assert history.ranks(one)["media"] == {} and history.ranks(two)["media"]
        history.clear()
        assert history.ranks(two) == {"tools": {}, "media": {}}

    def test_a_thread_deleted_or_branched_takes_its_list_with_it(self, thread, chats):
        one, two = key_of(thread), key_of(other_thread(chats))
        history.record(one, "@image.2", ())
        mc_plus.carry(one, two)
        assert history.ranks(two)["media"]
        mc_plus.forget(one)
        assert history.ranks(one)["media"] == {}

    def test_nothing_in_the_log_names_what_was_used(self, thread, caplog):
        import logging

        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            history.record(key_of(thread), "@deepvision.layout @image.9", ())
            history.clear()
        assert "layout" not in caplog.text and "image.9" not in caplog.text


class TestKeptAsYouSend:
    def test_a_conversation_plus_message_is_kept(self, thread, monkeypatch):
        Model(monkeypatch)
        macro("krea.cat")
        mc_plus.set_state(key_of(thread), on=True)
        send(thread, "a cat with @krea.cat and @deepvision.zoom")
        assert set(history.ranks(key_of(thread))["tools"]) == {"krea.cat", "deepvision.zoom"}

    def test_a_plain_thread_keeps_nothing(self, thread, monkeypatch):
        Model(monkeypatch)
        send(thread, "@deepvision.zoom what is this?")
        assert history.ranks(key_of(thread)) == {"tools": {}, "media": {}}


class TestTheRoutes:
    def test_the_ranks_for_a_thread(self, thread):
        history.record(key_of(thread), "@deepvision.zoom @image.1", ())
        status, found = mc_plus_api.history({"character": "Ada", "thread": thread.identifier})
        assert status == 200 and found["window"] == 50
        assert set(found["tools"]) == {"deepvision.zoom"} and set(found["media"]) == {"image.1"}
        status, found = mc_plus_api.history({})
        assert status == 200 and found["media"] == {} and found["tools"]

    def test_cleared_only_when_asked_to(self, thread):
        history.record(key_of(thread), "@deepvision.zoom", ())
        status, _found = mc_plus_api.history_clear({})
        assert status == 400 and history.ranks()["tools"]
        status, found = mc_plus_api.history_clear({"clear": True})
        assert status == 200 and found["said"] == mc_plus_api.CLEARED
        assert history.ranks()["tools"] == {}

    def test_the_route_is_registered(self):
        assert mc_plus_api.HISTORY_ROUTE in mc_plus_api.ROUTES
        assert mc_plus_api.HISTORY_ROUTE.endswith("/plus/history")

    def test_a_picture_listing_says_each_one_s_rank(self, thread):
        items = [{"name": "image.1"}, {"name": "image.2"}]
        history.record(key_of(thread), "@image.2 @image.2", ())
        mc_llm_media_api._ranked(key_of(thread), items)
        assert items[0]["rank"] == 0 and items[1]["rank"] > 0
