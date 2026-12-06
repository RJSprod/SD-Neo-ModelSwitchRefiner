"""Each model's control vector, kept by the model's identity in the model library.

Until 2026-12-06 a choice was kept under the model file's name, and every
catalogue model's file is ``model.gguf``: all of them shared one choice, so a
vector chosen for one was given to whichever was started next. Now a catalogue
model's choice is kept by its catalogue id, wherever its folder is, and a file
of one's own by where it is, carried along when the library moves it. A record
kept the old way is carried over once, to the models it was made for.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import pytest

import mc_llm_control_vector as cv
import mc_llm_library as library
import mc_llm_paths
import mc_llm_runtime
from test_llm_control_vector import Config, model_file, vector
from test_llm_library import (PROJECTOR, forget, install_bundle, log_as_written,  # noqa: F401
                              managed_root, write_state)

OWN = "own model.gguf"


@pytest.fixture(autouse=True)
def install(tmp_path, monkeypatch, host):
    root = tmp_path / "install"
    (root / "data").mkdir(parents=True)
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: root)
    monkeypatch.setattr(mc_llm_runtime, "runtime_supports",
                        lambda flag, configuration=None: flag == cv.FLAG)
    monkeypatch.setattr(mc_llm_runtime, "config", lambda role="": Config(None))
    monkeypatch.setattr(cv, "_servers_of", lambda model: [])
    monkeypatch.setattr(library, "DELETE_RETRY_DELAYS", (0.0, 0.0))
    forget()
    cv._given.clear()
    cv._set_aside.clear()
    cv._waiting.clear()
    yield root
    forget()
    cv._given.clear()
    cv._set_aside.clear()
    cv._waiting.clear()


@pytest.fixture
def use(monkeypatch):
    """Set LLM Studio up with a model, as ``mc_llm_runtime.config`` answers."""

    def configured(path):
        monkeypatch.setattr(mc_llm_runtime, "config", lambda role="": Config(path))
        return path

    return configured


def header(tmp_path: Path, width: int) -> bytes:
    """A model file's bytes: its header, as wide as ``width``, twelve layers."""
    scratch = tmp_path / "headers"
    scratch.mkdir(exist_ok=True)
    return model_file(scratch, width=width, name=f"w{width}.gguf").read_bytes()


def bundle(install: Path, tmp_path: Path, identifier: str, width: int = 8) -> Path:
    """A catalogue bundle whose model file is ``model.gguf``, as every one's is."""
    files = {"model.gguf": header(tmp_path, width)}
    if identifier == "tiny-c":
        files["mmproj.gguf"] = PROJECTOR
    return install_bundle(managed_root(install), identifier, files=files) / "model.gguf"


def record(install: Path) -> dict:
    return json.loads((install / cv.FILE_NAME).read_text(encoding="utf-8"))


def keep_the_old_way(install: Path, models: dict) -> None:
    """A record as it was kept before 2026-12-06: version 1, by file name."""
    (install / cv.FILE_NAME).write_text(json.dumps({"version": 1, "models": models}),
                                        encoding="utf-8")


HAPPY = {"vector": "happy.gguf", "strength": 0.5, "first_layer": 0, "last_layer": 0}


class TestAChoiceIsTheModels:
    def test_two_catalogue_models_whose_files_share_a_name_keep_one_each(
            self, install, tmp_path, use):
        first, second = bundle(install, tmp_path, "tiny-c"), bundle(install, tmp_path, "solo")
        vector()

        use(first)
        cv.choose("happy.gguf", strength=0.5)
        use(second)
        cv.choose("happy.gguf", strength=1.5)
        cv.choose("")

        assert cv.chosen(first) == cv.Choice(vector="happy.gguf", strength=0.5)
        assert cv.chosen(second).vector == ""
        assert set(record(install)["models"]) == {"managed:tiny-c", "managed:solo"}
        assert record(install)["version"] == cv.VERSION

    def test_a_catalogue_models_choice_goes_where_its_folder_goes(self, install, tmp_path,
                                                                 use):
        model = use(bundle(install, tmp_path, "tiny-c"))
        vector()
        cv.choose("happy.gguf", strength=0.5)

        moved = tmp_path / "E" / "tiny-c"
        moved.parent.mkdir()
        model.parent.rename(moved)

        assert cv.chosen(moved / "model.gguf") == cv.Choice(vector="happy.gguf", strength=0.5)

    def test_a_file_of_ones_own_moved_by_the_library_keeps_its_choice(self, install,
                                                                     tmp_path, use):
        source = library.add_folder(tmp_path / "C").path
        target = library.add_folder(tmp_path / "D").path
        mine = use(model_file(source, name=OWN))
        write_state(install, model=str(mine))
        vector()
        cv.choose("happy.gguf", strength=0.5)

        found = next(model for model in library.models(refresh=True) if model.path == mine)
        moved = library.move(found, target)

        assert cv.chosen(moved.path) == cv.Choice(vector="happy.gguf", strength=0.5)
        assert cv.chosen(mine) == cv.Choice()

    def test_a_vector_given_to_a_running_model_is_still_on_once_it_moves(self, tmp_path, use,
                                                                         monkeypatch):
        """What a start was given is kept by the model's identity too, so the menu
        still says it is on after a file of one's own moved under a running
        server and was started again from the copy."""
        (tmp_path / "C").mkdir()
        mine = use(model_file(tmp_path / "C", name=OWN))
        vector()
        cv.choose("happy.gguf", strength=0.5)
        cv.launch_flags(Config(mine))
        monkeypatch.setattr(cv, "_servers_of", lambda model: ["running"])
        assert cv.view()["state"] == "on"

        moved = tmp_path / "D" / OWN
        moved.parent.mkdir()
        shutil.copyfile(mine, moved)

        assert cv.rekey({mine: moved}) == 1
        use(moved)
        assert cv.chosen(moved) == cv.Choice(vector="happy.gguf", strength=0.5)
        assert cv.view()["state"] == "on"

    def test_a_catalogue_model_moved_carries_nothing_its_identity_is_unchanged(
            self, install, tmp_path, use):
        model = use(bundle(install, tmp_path, "tiny-c"))
        vector()
        cv.choose("happy.gguf")
        copy = shutil.copytree(model.parent, tmp_path / "E" / "tiny-c")

        assert cv.rekey({model: copy / "model.gguf"}) == 0
        assert set(record(install)["models"]) == {"managed:tiny-c"}


class TestAChoiceKeptTheOldWay:
    def test_goes_to_the_models_of_that_name_the_vector_fits(self, install, tmp_path):
        narrow, wide = bundle(install, tmp_path, "tiny-c"), bundle(install, tmp_path, "solo", 16)
        vector()
        keep_the_old_way(install, {"model.gguf": HAPPY})

        assert cv.chosen(narrow) == cv.Choice(vector="happy.gguf", strength=0.5)
        assert cv.chosen(wide) == cv.Choice()
        assert record(install) == {"version": cv.VERSION,
                                   "models": {"managed:tiny-c": HAPPY}}

    def test_one_whose_vector_is_gone_goes_to_every_model_of_that_name(self, install,
                                                                       tmp_path):
        """Where it was, as far as anyone can tell: the menu then says the vector
        cannot be used, on each of them, until another is chosen."""
        first, second = bundle(install, tmp_path, "tiny-c"), bundle(install, tmp_path, "solo")
        keep_the_old_way(install, {"model.gguf": {**HAPPY, "vector": "gone.gguf"}})

        assert cv.chosen(first).vector == "gone.gguf"
        assert cv.chosen(second).vector == "gone.gguf"

    def test_the_model_set_up_and_the_roles_models_are_found_too(self, install, tmp_path,
                                                                use):
        (tmp_path / "Elsewhere").mkdir()
        configured = use(model_file(tmp_path / "Elsewhere", name=OWN))
        writer = model_file(tmp_path / "Elsewhere", name="writer.gguf")
        write_state(install, roles={"writer": {"model": str(writer)}})
        vector()
        keep_the_old_way(install, {OWN: HAPPY, "writer.gguf": {**HAPPY, "strength": 2.0}})

        assert cv.chosen(configured) == cv.Choice(vector="happy.gguf", strength=0.5)
        assert cv.chosen(writer) == cv.Choice(vector="happy.gguf", strength=2.0)
        assert set(record(install)["models"]) == {library.key_of(configured),
                                                  library.key_of(writer)}

    def test_a_name_no_model_here_has_is_dropped_and_the_log_names_nothing(
            self, install, tmp_path, caplog, log_as_written):
        model = bundle(install, tmp_path, "tiny-c")
        vector()
        keep_the_old_way(install, {"model.gguf": HAPPY, "my secret model.gguf": HAPPY})

        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            assert cv.chosen(model).vector == "happy.gguf"

        assert set(record(install)["models"]) == {"managed:tiny-c"}
        assert "1 choice(s) carried over, 1 matching no model here dropped" in caplog.text
        for private in ("secret", "happy", str(tmp_path)):
            assert private not in caplog.text

    def test_it_is_carried_over_once(self, install, tmp_path):
        """A record of this version is read as it is: a name in it is no model's."""
        model = bundle(install, tmp_path, "tiny-c")
        vector()
        (install / cv.FILE_NAME).write_text(
            json.dumps({"version": cv.VERSION, "models": {"model.gguf": HAPPY}}),
            encoding="utf-8")
        written = (install / cv.FILE_NAME).read_bytes()

        assert cv.chosen(model) == cv.Choice()
        assert (install / cv.FILE_NAME).read_bytes() == written

    def test_when_the_models_cannot_be_listed_it_waits_for_the_next_read(
            self, install, tmp_path, monkeypatch):
        model = bundle(install, tmp_path, "tiny-c")
        vector()
        keep_the_old_way(install, {"model.gguf": HAPPY})
        written = (install / cv.FILE_NAME).read_bytes()
        drive = {"away": True}
        real = library.models

        def listed(refresh=False):
            if drive["away"]:
                raise OSError("the drive went away")
            return real(refresh=refresh)

        monkeypatch.setattr(library, "models", listed)
        assert cv.chosen(model) == cv.Choice()
        assert (install / cv.FILE_NAME).read_bytes() == written

        drive["away"] = False

        assert cv.chosen(model) == cv.Choice(vector="happy.gguf", strength=0.5)
        assert record(install)["version"] == cv.VERSION
