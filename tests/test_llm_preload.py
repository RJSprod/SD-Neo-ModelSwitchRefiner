"""``@deepvision`` with Enhanced deep vision on loads the language model while pose and
depth are read, not after (mc_llm_sessions.preload, 2026-12-18).

From the user's log: the first deep look waited 48 s for depth, 11 s for pose, then
13 s for the model to load -- one after the other.
"""

from __future__ import annotations

import threading

import pytest

import mc_llm_deep_vision as deep
import mc_llm_sessions as sessions
import mc_spatial_tools as tools
from test_llm_deep_vision import plus
from test_llm_picture_notes import Model
from test_llm_thread_pictures import chats, png, send, store  # noqa: F401  (fixtures)
from test_spatial_service import worker  # noqa: F401  (fixture)

pytestmark = [pytest.mark.llm_preload, pytest.mark.pictures_as_shipped]


class Runtime:
    def __init__(self, up=None):
        self.up = up
        self.asked = []

    def warm_client(self, needs_vision=False, needs_video=False):
        self.asked.append((needs_vision, needs_video))
        return self.up


@pytest.fixture
def card(monkeypatch):
    """The card's turn and the client, stood in for: what was taken and started."""
    seen = {"acquired": 0, "released": 0, "clients": []}

    def acquire(self):
        seen["acquired"] += 1
        return True
        yield  # pragma: no cover

    def release(self):
        seen["released"] += 1

    monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
    monkeypatch.setattr(sessions._Gpu, "release", release)
    monkeypatch.setattr(sessions, "_client",
                        lambda *args, **kwargs: seen["clients"].append((args, kwargs)))
    return seen


def resolve(monkeypatch, runtime):
    monkeypatch.setattr(sessions, "_runtime_for",
                        lambda role="": sessions._Resolved(runtime, None, None))


class TestThePreload:
    def test_a_server_already_up_is_left_alone(self, monkeypatch, card):
        runtime = Runtime(up=object())
        resolve(monkeypatch, runtime)

        assert sessions.preload(True) is True

        assert runtime.asked == [(True, False)]
        assert card["acquired"] == 0 and card["clients"] == []

    def test_a_server_not_up_is_started_in_the_cards_turn_and_the_turn_given_back(
            self, monkeypatch, card):
        resolve(monkeypatch, Runtime())

        assert sessions.preload(True) is True

        assert card["acquired"] == 1 and card["released"] >= 1
        assert card["clients"] == [((True,), {"cancel": card["clients"][0][1]["cancel"]})]

    def test_a_video_asks_for_a_server_that_reads_one(self, monkeypatch, card):
        runtime = Runtime()
        resolve(monkeypatch, runtime)

        sessions.preload(True, True)

        assert runtime.asked == [(True, True)]
        assert card["clients"][0][1].get("needs_video") is True

    def test_a_start_that_fails_is_left_to_the_first_question(self, monkeypatch, card):
        resolve(monkeypatch, Runtime())

        def refused(*args, **kwargs):
            raise RuntimeError("no model is configured")

        monkeypatch.setattr(sessions, "_client", refused)

        assert sessions.preload(True) is False
        assert card["released"] >= 1


class TestTheDeepLookAsksForIt:
    def test_with_the_switch_on_the_model_is_loaded_while_pose_and_depth_are_read(
            self, chats, monkeypatch, worker):  # noqa: F811
        monkeypatch.setattr(deep, "budget", lambda place=None: 1)
        tools.set_enabled(True)
        asked, gate = [], threading.Event()

        def preload(needs_vision=False, needs_video=False):
            asked.append((needs_vision, needs_video, list(worker.calls)))
            gate.set()
            return True

        monkeypatch.setattr(sessions, "preload", preload)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        Model(monkeypatch)
        send(conversation, "@deepvision what is she doing?", "p-1", attachment=png())

        assert gate.wait(5)
        assert asked[0][:2] == (True, False)

    def test_with_the_switch_off_nothing_is_loaded_ahead(self, chats, monkeypatch,
                                                         worker):  # noqa: F811
        monkeypatch.setattr(deep, "budget", lambda place=None: 1)
        tools.set_enabled(False)
        asked = []
        monkeypatch.setattr(sessions, "preload", lambda *args: asked.append(args))
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        Model(monkeypatch)
        send(conversation, "@deepvision what is she doing?", "p-2", attachment=png())

        assert asked == []
