"""Enhanced deep vision over HTTP: the switch in Conversation+'s Settings and a picture
note's Spatial view in the library (docs/30-spatial.md §9.1, §11).

"Only in LLM studio picture notes library" (2026-12-18, of the inspector). Retries,
Compare and Make active act only while the switch is on; off, the view is read-only and
says so.
"""

from __future__ import annotations

import io

import pytest

import mc_llm_attachments
import mc_llm_paths
import mc_llm_picture_notes as notes
import mc_spatial_api as api
import mc_spatial_runtime
import mc_spatial_store as store
import mc_spatial_tools as tools
from test_spatial_tools import RECORD, Runtime, session

pytestmark = pytest.mark.pictures_as_shipped


@pytest.fixture
def kept(tmp_path, monkeypatch):
    """A note of a picture that @deepvision has posed and mapped."""
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    store.reset()
    notes.reset()
    stood_in = Runtime()
    monkeypatch.setattr(mc_spatial_runtime, "pose", stood_in.pose)
    monkeypatch.setattr(mc_spatial_runtime, "depth", stood_in.depth)
    monkeypatch.setattr(mc_spatial_runtime, "stop", lambda why="": None)
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"stood in")
    monkeypatch.setattr(mc_llm_attachments, "shown_file", lambda record: picture)
    entry = notes.save_note(RECORD, "Ada", "a woman waving")
    session(tmp_path).prepare()
    yield entry["id"], stood_in
    store.reset()
    notes.reset()


class TestTheSwitch:
    def test_the_state_the_room_draws(self, kept):
        status, found = api.state()

        assert status == 200 and found["on"] is False and found["quality"] == "compact"
        assert [q["value"] for q in found["qualities"]] == ["compact", "standard", "detailed"]
        assert "supported" in found["runtime"]

    def test_on_and_the_detail_are_kept(self, kept, monkeypatch):
        monkeypatch.setattr(mc_spatial_runtime, "ready", lambda: True)
        _status, found = api.state_set({"on": True, "quality": "standard"})

        assert found["on"] is True and found["quality"] == "standard"
        assert tools.enabled() and tools.default_quality() == "standard"

    def test_an_unknown_detail_is_refused(self, kept):
        status, found = api.state_set({"quality": "enormous"})
        assert status == 400 and "compact, standard or detailed" in found["error"]["message"]

    def test_install_starts_in_the_background(self, kept, monkeypatch):
        started = []
        monkeypatch.setattr(mc_spatial_runtime, "install_in_background",
                            lambda after=None: started.append(after) or {})
        api.state_set({"install": True})
        assert started == [None] and not tools.enabled()


class TestOneClickSetUp:
    """"if we need a setup lets make that, id like a one click setup for these new tools
    in settings" (2026-12-18): Set up -- or the switch turned on while nothing is
    installed -- installs the runtime and its models, then turns the tools on."""

    @pytest.fixture
    def installing(self, kept, monkeypatch):
        state = {"ready": False, "running": False, "after": None}
        monkeypatch.setattr(mc_spatial_runtime, "ready", lambda: state["ready"])
        monkeypatch.setattr(mc_spatial_runtime, "status", lambda: {
            "supported": True, "ready": state["ready"], "message": "Not installed",
            "progress": {"running": state["running"], "text": "Downloading 1 of 3…",
                         "fraction": 0.2, "error": ""}})

        def start(after=None):
            state.update(running=True, after=after)
            return {}

        def finish(ok=True):
            state.update(running=False, ready=ok)
            if ok and state["after"]:
                state["after"]()

        monkeypatch.setattr(mc_spatial_runtime, "install_in_background", start)
        state["finish"] = finish
        return state

    @pytest.mark.parametrize("body", [{"setup": True}, {"on": True}])
    def test_one_press_installs_then_turns_the_tools_on(self, installing, body):
        _status, found = api.state_set(body)

        assert found["on"] is False and found["setting_up"] is True
        assert found["on_when_ready"] is True and found["ready"] is False
        installing["finish"]()
        _status, found = api.state()
        assert found["on"] is True and found["ready"] is True and not found["setting_up"]

    def test_off_while_it_installs_leaves_them_off(self, installing):
        api.state_set({"setup": True})
        _status, found = api.state_set({"on": False})
        assert found["on_when_ready"] is False
        installing["finish"]()
        assert tools.enabled() is False

    def test_a_failed_install_leaves_them_off(self, installing):
        api.state_set({"setup": True})
        installing["finish"](ok=False)
        assert tools.enabled() is False

    def test_installed_already_it_only_turns_them_on(self, installing):
        installing["ready"] = True
        _status, found = api.state_set({"setup": True})
        assert found["on"] is True and installing["after"] is None

    def test_a_machine_with_no_runtime_is_told_so(self, kept, monkeypatch):
        monkeypatch.setattr(mc_spatial_runtime, "ready", lambda: False)
        monkeypatch.setattr(mc_spatial_runtime, "status", lambda: {
            "supported": False, "ready": False, "progress": {},
            "message": "Enhanced deep vision has no runtime for Python 3.10 on Linux x86_64."})
        status, found = api.state_set({"setup": True})
        assert status == 409 and "no runtime for Python 3.10" in found["error"]["message"]
        assert tools.enabled() is False

    def test_remove_turns_them_off(self, installing, monkeypatch):
        removed = []
        monkeypatch.setattr(mc_spatial_runtime, "uninstall", lambda: removed.append(1))
        installing["ready"] = True
        api.state_set({"setup": True})
        _status, found = api.state_set({"uninstall": True})
        assert removed == [1] and found["on"] is False


class TestTheSpatialView:
    def test_it_shows_what_is_kept_read_only_while_off(self, kept):
        entry, _runtime = kept
        status, found = api.inspected(entry)

        assert status == 200 and found["kept"] is True and found["on"] is False
        assert "Enhanced deep vision is off" in found["said"]
        shown = found["spatial"]
        assert shown["active"]["pose"] == "p1" and shown["poses"][0]["active"] is True
        assert shown["poses"][0]["people"][0]["box"]
        assert "Source: d1 → m1 (quality: compact)" in shown["maps"][0]["text"]
        assert RECORD not in str(found), "the record never leaves the server"

    def test_nothing_changes_while_off(self, kept):
        entry, runtime = kept
        status, found = api.act(entry, {"action": "retry", "kind": "pose", "attempt": 0})

        assert status == 409 and found["error"]["code"] == "off"
        assert runtime.calls == [], "the worker is not asked"

    def test_a_retry_changes_a_real_setting_and_is_never_made_active(self, kept,
                                                                     monkeypatch):
        entry, _runtime = kept
        tools.set_enabled(True)
        seen = []
        real = mc_spatial_runtime.pose
        monkeypatch.setattr(mc_spatial_runtime, "pose",
                            lambda source, settings=None: seen.append(settings)
                            or real(source, settings))
        for attempt in range(3):
            status, found = api.act(entry, {"action": "retry", "kind": "pose",
                                            "attempt": attempt})
            assert status == 200, found
        assert [found["made"]["id"] for found in [found]] == ["p4"]
        assert seen == list(tools.POSE_RETRIES[:3])
        assert len({str(settings) for settings in seen}) == 3
        assert store.active(RECORD, "pose") == "p1"
        assert found["spatial"]["poses"][-1]["provenance"]["retry"] == 3

    def test_a_retry_without_a_number_takes_the_next_setting(self, kept, monkeypatch):
        """×1 pressed again and again goes through the settings in turn, and says when
        every one has been tried."""
        entry, _runtime = kept
        tools.set_enabled(True)
        seen = []
        real = mc_spatial_runtime.depth
        monkeypatch.setattr(mc_spatial_runtime, "depth",
                            lambda source, settings=None: seen.append(settings)
                            or real(source, settings))
        status, found = api.inspected(entry)
        assert found["spatial"]["next"] == {"pose": 0, "depth": 0}
        for _press in range(2):
            status, found = api.act(entry, {"action": "retry", "kind": "depth"})
            assert status == 200, found
        assert seen == list(tools.DEPTH_RETRIES)
        assert found["spatial"]["next"]["depth"] is None
        status, found = api.act(entry, {"action": "retry", "kind": "depth"})
        assert status == 400 and "Every one of the 2" in found["error"]["message"]
        assert found and api.inspected(entry)[1]["spatial"]["points"][0] == "nose"

    def test_past_the_last_setting_is_said(self, kept):
        entry, _runtime = kept
        tools.set_enabled(True)
        status, found = api.act(entry, {"action": "retry", "kind": "depth", "attempt": 2})
        assert status == 400 and "There are 2 different tries of a depth" in \
            found["error"]["message"]

    def test_make_active_adds_a_pending_finding_and_keeps_its_settings(self, kept):
        entry, _runtime = kept
        tools.set_enabled(True)
        api.act(entry, {"action": "lift"})
        api.act(entry, {"action": "retry", "kind": "pose", "attempt": 0})
        status, found = api.act(entry, {"action": "choose", "id": "p2"})

        assert status == 200 and found["chosen"]["noted"] is True
        assert found["chosen"]["outdated"] == ["s1"]
        assert store.flag(RECORD, "settings") == {"pose": {"flip": True}}
        finding = notes.find(RECORD, "Ada")["findings"][-1]
        assert finding["pending"] is True and finding["reply"] == ""
        assert finding["text"].startswith("Pose p2 (current) of the picture")

    def test_a_depth_made_active_is_noted_by_a_map_made_from_it(self, kept):
        entry, _runtime = kept
        tools.set_enabled(True)
        api.act(entry, {"action": "retry", "kind": "depth", "attempt": 0})
        status, found = api.act(entry, {"action": "choose", "id": "d2"})

        assert status == 200
        assert store.active(RECORD, "map") == "m2"
        assert store.item(RECORD, "m2")["made_from"] == {"depth": "d2"}
        finding = notes.find(RECORD, "Ada")["findings"][-1]
        assert finding["tool"] == "depth" and finding["spatial"]["id"] == "m2"

    def test_the_depth_is_a_grey_picture_and_the_map_its_svg(self, kept):
        from PIL import Image

        entry, _runtime = kept
        made = api.depth_picture(entry, "d1")
        shown = Image.open(io.BytesIO(made))
        assert shown.mode == "L" and shown.size == (700, 518)
        assert api.depth_picture(entry, "../d1") is None
        assert api.map_svg(entry, "m1").lstrip().startswith("<svg")
        assert api.map_svg(entry, "m9") is None

    def test_a_note_not_kept_is_not_found(self, kept):
        assert api.inspected("0" * 24)[0] == 404
