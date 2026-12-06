"""Moving a model to another model folder, and what a restart finds after one
(``mc_llm_library.move``, ``repoint`` and ``recover``).

Copy, check, point LLM Studio at the copy -- starting a running model again
from it through the caller's ``restart`` -- and only then delete the original.
Anything that goes wrong before that leaves the model where it was and takes
the copy away; a file a program still holds at the end is left, said, and
deleted at the next start. A restart of the computer part-way is put right by
``recover()``, which reads how far the move had got from its journal.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import mc_llm_library as library
import mc_llm_managed_models as managed
import mc_llm_paths
from test_llm_library import (PROJECTOR, TABLE, WEIGHTS, Recorder, catalogue, gguf,  # noqa: F401
                              install, install_bundle, log_as_written, managed_root, put, sha,
                              state_of, today, write_state)

label = managed._decimal_label
MOVING = mc_llm_paths.MOVING_DIRNAME
SHARED = mc_llm_paths.SHARED_DIRNAME
CACHES = mc_llm_paths.PROMPT_CACHES_DIRNAME


def record(path) -> str:
    """``path`` as the setup state writes one."""
    return mc_llm_paths.app_paths().record(path)


def the(key: str) -> library.LibraryModel:
    return next(model for model in library.models(refresh=True) if model.key == key)


def size_of(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.iterdir() if path.is_file())


def journals(folder: Path) -> list[dict]:
    where = folder / MOVING
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(where.glob("*.json"))]


class Runtime:
    """A server of ours, as ``mc_llm_runtime.registry.all()`` lists one."""

    def __init__(self, model, mmproj=None):
        self.model, self.mmproj = model, mmproj

    def running(self) -> bool:
        return True

    def configuration(self):
        return SimpleNamespace(model=self.model, mmproj=self.mmproj)


@pytest.fixture
def target(tmp_path):
    return library.add_folder(tmp_path / "D").path


@pytest.fixture
def tiny_c(install, catalogue):
    """Tiny C in today's folder, the model LLM Studio and its vision role are set to."""
    root = install_bundle(managed_root(install), "tiny-c")
    model, projector = record(root / "model.gguf"), record(root / "mmproj.gguf")
    write_state(install, model=model, mmproj=projector,
                roles={"vision": {"model": model, "mmproj": projector}})
    return root


# --------------------------------------------------------------------------- #
# A catalogue model
# --------------------------------------------------------------------------- #


class TestAMoveOfACatalogueModel:
    def test_it_is_copied_checked_pointed_at_and_only_then_deleted(self, install, tiny_c,
                                                                   target, monkeypatch):
        copying = label(size_of(tiny_c))
        seen = []
        real_repoint, real_delete = library.repoint, library._delete

        def repoint(mapping):
            seen.append(("point", (tiny_c / "model.gguf").is_file()))
            return real_repoint(mapping)

        def delete(paths):
            seen.append(("delete", state_of(install)["model"]))
            return real_delete(paths)

        monkeypatch.setattr(library, "repoint", repoint)
        monkeypatch.setattr(library, "_delete", delete)
        steps = Recorder()

        moved = library.move(the("managed:tiny-c"), target, on_step=steps)

        copy = (target / "tiny-c").resolve()
        assert moved.key == "managed:tiny-c" and moved.folder == target
        assert moved.path == copy / "model.gguf" and moved.projector == copy / "mmproj.gguf"
        assert moved.path.read_bytes() == WEIGHTS["C"]
        assert moved.projector.read_bytes() == PROJECTOR
        assert not tiny_c.exists()
        assert seen == [("point", True), ("delete", str(copy / "model.gguf"))]
        pointed = {"model": str(copy / "model.gguf"), "mmproj": str(copy / "mmproj.gguf")}
        state = state_of(install)
        assert {key: state[key] for key in pointed} == pointed
        assert state["roles"] == {"vision": pointed}
        assert steps.labels() == [f"Copy {copying}", "Check SHA-256",
                                  "Point LLM Studio at the copy", "Delete the original"]
        assert set(steps.states()) == {library.DONE}
        assert not (target / MOVING).exists()
        assert [model.path for model in library.models(refresh=True)] == [moved.path]

    def test_a_split_tier_takes_its_table_along_and_the_next_links_it_there(
            self, install, catalogue, target):
        home = managed_root(install)
        first = install_bundle(home, "tiny-a")
        managed._share_tables(first, home)
        install_bundle(home, "tiny-b", link_table_from=first)
        kept_here = home / SHARED / f"{sha(TABLE)}.gguf"
        assert kept_here.stat().st_nlink == 3

        library.move(the("managed:tiny-a"), target)

        table_a = target / "tiny-a" / "model-00002-of-00002.gguf"
        assert table_a.read_bytes() == TABLE
        kept_there = target / SHARED / f"{sha(TABLE)}.gguf"
        assert kept_there.stat().st_ino == table_a.stat().st_ino
        assert kept_here.is_file(), "Tiny B still holds the table here"

        copying = label(len(WEIGHTS["B"]) + (home / "tiny-b" / managed.INSTALLED_FILENAME)
                        .stat().st_size)
        steps = Recorder()
        library.move(the("managed:tiny-b"), target, on_step=steps)

        table_b = target / "tiny-b" / "model-00002-of-00002.gguf"
        assert table_b.stat().st_ino == table_a.stat().st_ino
        assert ((target / "tiny-b" / "mmproj.gguf").stat().st_ino
                == (target / "tiny-a" / "mmproj.gguf").stat().st_ino)
        assert steps.labels()[0] == f"Copy {copying}"
        assert not (home / SHARED).exists(), "nothing left here holds the table"
        assert not (home / "tiny-a").exists() and not (home / "tiny-b").exists()

    @pytest.mark.parametrize("serving", ["model", "projector"])
    def test_a_running_model_is_not_moved_without_a_way_to_start_it_again(
            self, install, tiny_c, target, monkeypatch, serving):
        server = (Runtime(tiny_c / "model.gguf") if serving == "model"
                  else Runtime(target / "another.gguf", tiny_c / "mmproj.gguf"))
        monkeypatch.setattr(library, "_runtimes", lambda: (server,))

        with pytest.raises(library.LibraryError, match="Tiny C is running"):
            library.move(the("managed:tiny-c"), target)

        assert (tiny_c / "model.gguf").is_file() and not (target / "tiny-c").exists()
        assert not (target / MOVING).exists()

    def test_a_running_model_is_started_again_from_the_copy_before_the_original_goes(
            self, install, tiny_c, target, monkeypatch):
        server = Runtime(tiny_c / "model.gguf", tiny_c / "mmproj.gguf")
        monkeypatch.setattr(library, "_runtimes", lambda: (server,))
        calls = []

        def restart(old, new):
            calls.append((Path(old).resolve(), Path(new), state_of(install)["model"],
                          Path(old).is_file()))
            server.model, server.mmproj = new, Path(new).with_name("mmproj.gguf")

        steps = Recorder()

        library.move(the("managed:tiny-c"), target, restart=restart, on_step=steps)

        copy = (target / "tiny-c" / "model.gguf").resolve()
        assert calls == [((tiny_c / "model.gguf").resolve(), copy, str(copy), True)]
        assert steps.labels()[2] == "Restart from the copy"
        assert set(steps.states()) == {library.DONE}
        assert not tiny_c.exists()

    def test_a_start_from_the_copy_that_fails_leaves_the_model_where_it_was(
            self, install, tiny_c, target, monkeypatch):
        monkeypatch.setattr(library, "_runtimes", lambda: (Runtime(tiny_c / "model.gguf"),))
        before = state_of(install)

        def restart(old, new):
            raise RuntimeError("the card is busy")

        steps = Recorder()

        with pytest.raises(library.LibraryError) as raised:
            library.move(the("managed:tiny-c"), target, restart=restart, on_step=steps)

        assert str(raised.value) == ("Tiny C could not be started again from the copy (the card "
                                     "is busy). It is still where it was, and the copy was "
                                     "taken away.")
        assert state_of(install) == before
        assert (tiny_c / "model.gguf").read_bytes() == WEIGHTS["C"]
        assert not (target / "tiny-c").exists() and not (target / MOVING).exists()
        assert steps.states()[2] == library.FAILED

    def test_a_file_a_program_still_holds_is_left_and_deleted_at_the_next_start(
            self, install, tiny_c, target, monkeypatch):
        held = {library._key(tiny_c / "model.gguf")}
        real = library._unlink_once
        monkeypatch.setattr(library, "_unlink_once",
                            lambda path: False if library._key(path) in held else real(path))
        steps = Recorder()

        moved = library.move(the("managed:tiny-c"), target, on_step=steps)

        assert steps.states() == [library.DONE] * 3 + [library.LEFT]
        assert steps.last[3].note.startswith("A program still has 1 of the original's files "
                                             "open")
        assert (tiny_c / "model.gguf").is_file()
        assert not (tiny_c / managed.INSTALLED_FILENAME).exists(), "no longer a bundle"
        assert managed.installed("tiny-c").root == moved.path.parent
        assert [entry["stage"] for entry in journals(target)] == ["pointed"]

        held.clear()

        assert library.recover() == 1
        assert not tiny_c.exists() and not (target / MOVING).exists()
        assert moved.path.read_bytes() == WEIGHTS["C"]
        assert state_of(install)["model"] == str(moved.path)

    def test_stop_while_it_is_copied_changes_nothing(self, install, tiny_c, target):
        cancel = threading.Event()
        steps = Recorder()
        before = state_of(install)

        def listen(rows):
            steps(rows)
            if rows[0].state == library.RUNNING:
                cancel.set()

        with pytest.raises(library.Cancelled):
            library.move(the("managed:tiny-c"), target, on_step=listen, cancel=cancel)

        assert steps.states()[0] == library.CANCELLED
        assert (tiny_c / "model.gguf").read_bytes() == WEIGHTS["C"]
        assert not (target / "tiny-c").exists() and not (target / MOVING).exists()
        assert state_of(install) == before

    def test_a_copy_that_does_not_read_back_the_same_is_taken_away(self, install, tiny_c,
                                                                   target, monkeypatch):
        real = managed._copy_file

        def damaging(source, destination, on_bytes=None, check=None):
            digest = real(source, destination, on_bytes, check)
            data = bytearray(Path(destination).read_bytes())
            data[-1] ^= 1
            Path(destination).write_bytes(bytes(data))
            return digest

        monkeypatch.setattr(managed, "_copy_file", damaging)
        before = state_of(install)

        with pytest.raises(library.LibraryError, match="did not read back the same"):
            library.move(the("managed:tiny-c"), target)

        assert (tiny_c / "model.gguf").read_bytes() == WEIGHTS["C"]
        assert not (target / "tiny-c").exists() and not (target / MOVING).exists()
        assert state_of(install) == before

    def test_a_bundle_no_longer_what_it_was_downloaded_as_is_not_moved(self, install, tiny_c,
                                                                       target):
        damaged = bytearray(PROJECTOR)
        damaged[-1] ^= 1
        (tiny_c / "mmproj.gguf").write_bytes(bytes(damaged))

        with pytest.raises(library.LibraryError, match="no longer match the hashes"):
            library.move(the("managed:tiny-c"), target)

        assert (tiny_c / "model.gguf").is_file()
        assert not (target / "tiny-c").exists() and not (target / MOVING).exists()


class TestWhatIsRefused:
    def test_a_folder_not_on_the_list(self, tiny_c, tmp_path):
        with pytest.raises(library.LibraryError, match="not one of the model folders"):
            library.move(the("managed:tiny-c"), tmp_path / "Nowhere")

        assert not (tmp_path / "Nowhere").exists()

    def test_the_folder_it_is_already_in(self, install, tiny_c):
        with pytest.raises(library.LibraryError, match="already in Today's folder"):
            library.move(the("managed:tiny-c"), today(install))

    def test_a_folder_that_already_has_one_of_its_name(self, tiny_c, target, tmp_path,
                                                      monkeypatch):
        """Refused before a byte is copied, not after the copy has taken an hour."""
        put(target / "tiny-c" / "notes.txt", b"mine")
        source = library.add_folder(tmp_path / "C").path
        put(source / "mine.gguf", gguf("mine"))
        put(target / "mine.gguf", gguf("someone else's"))

        def never(*_args, **_kwargs):
            raise AssertionError("copied before it was refused")

        monkeypatch.setattr(managed, "_copy_file", never)

        with pytest.raises(library.LibraryError, match="already has a folder for Tiny C"):
            library.move(the("managed:tiny-c"), target)
        with pytest.raises(library.LibraryError, match="already has a file called mine.gguf"):
            library.move(the(library.key_of(source / "mine.gguf")), target)

        assert (target / "tiny-c" / "notes.txt").read_bytes() == b"mine"
        assert (target / "mine.gguf").read_bytes() == gguf("someone else's")

    def test_a_drive_without_room_for_it_says_so_first(self, tiny_c, target, monkeypatch):
        monkeypatch.setattr(managed, "free_bytes", lambda _path: 1000)
        need = size_of(tiny_c)

        with pytest.raises(library.LibraryError) as raised:
            library.move(the("managed:tiny-c"), target)

        assert str(raised.value) == (f"Moving Tiny C needs {label(need)}, plus "
                                     f"{label(managed.margin_for(need))} to spare: {target} "
                                     f"has 1 KB free. Nothing was moved.")
        assert not (target / MOVING).exists()

    def test_a_model_being_downloaded_or_a_second_move(self, tiny_c, target):
        with managed._operation("managed:tiny-c", "downloaded"):
            with pytest.raises(library.LibraryError, match="already being downloaded"):
                library.move(the("managed:tiny-c"), target)

        assert library._move_lock.acquire(blocking=False)
        try:
            with pytest.raises(library.LibraryError, match="Another model is being moved"):
                library.move(the("managed:tiny-c"), target)
        finally:
            library._move_lock.release()

        assert (tiny_c / "model.gguf").is_file() and not (target / "tiny-c").exists()


# --------------------------------------------------------------------------- #
# A file of somebody's own
# --------------------------------------------------------------------------- #


class TestAMoveOfAFileOfOnesOwn:
    def test_it_goes_with_the_projector_recorded_beside_it_and_llm_studio_follows(
            self, install, target, tmp_path):
        source = library.add_folder(tmp_path / "C").path
        model = put(source / "sub" / "mine.gguf", gguf("mine"))
        projector = put(source / "sub" / "mmproj-mine.gguf", gguf("projector"))
        write_state(install, model=str(model), mmproj=str(projector))
        steps = Recorder()

        moved = library.move(the(library.key_of(model)), target, on_step=steps)

        assert moved.path == target / "sub" / "mine.gguf"
        assert moved.projector == target / "sub" / "mmproj-mine.gguf"
        assert moved.key == library.key_of(moved.path) and moved.folder == target
        assert moved.path.read_bytes() == gguf("mine")
        assert moved.projector.read_bytes() == gguf("projector")
        assert not model.exists() and not projector.exists()
        assert state_of(install) == {"model": str(moved.path), "mmproj": str(moved.projector)}
        assert steps.labels() == [f"Copy {label(len(gguf('mine')) + len(gguf('projector')))}",
                                  "Check SHA-256", "Point LLM Studio at the copy",
                                  "Delete the original"]
        assert set(steps.states()) == {library.DONE}
        assert not (target / MOVING).exists()

    def test_a_split_model_goes_whole(self, install, target, tmp_path):
        source = library.add_folder(tmp_path / "C").path
        first = put(source / "big-00001-of-00002.gguf", gguf("big 1"))
        second = put(source / "big-00002-of-00002.gguf", gguf("big 2"))
        write_state(install, model=str(first))

        moved = library.move(the(library.key_of(first)), target)

        assert moved.files == (target / first.name, target / second.name)
        assert (target / second.name).read_bytes() == gguf("big 2")
        assert not first.exists() and not second.exists()
        assert state_of(install)["model"] == str(target / first.name)

    def test_one_that_does_not_read_back_the_same_is_taken_away(self, install, target,
                                                                tmp_path, monkeypatch):
        """A file of one's own has no recorded hash: the copy is checked against
        the original's, read while it was copied."""
        source = library.add_folder(tmp_path / "C").path
        model = put(source / "mine.gguf", gguf("mine"))
        real = managed._copy_file

        def damaging(origin, destination, on_bytes=None, check=None):
            digest = real(origin, destination, on_bytes, check)
            Path(destination).write_bytes(Path(destination).read_bytes()[:-1] + b"x")
            return digest

        monkeypatch.setattr(managed, "_copy_file", damaging)

        with pytest.raises(library.LibraryError, match="did not read back the same"):
            library.move(the(library.key_of(model)), target)

        assert model.read_bytes() == gguf("mine")
        assert not (target / "mine.gguf").exists() and not (target / MOVING).exists()

    def test_moving_every_model_of_a_folder_leaves_its_saved_prompt_caches(
            self, install, catalogue, target, tmp_path):
        source = library.add_folder(tmp_path / "C", make_default=True).path
        install_bundle(source, "tiny-c")
        put(source / "mine.gguf", gguf("mine"))
        here = put(source / CACHES / "slot-0.gguf", gguf("cache"))
        there = put(target / CACHES / "slot-1.gguf", gguf("another cache"))

        for model in [model for model in library.models(refresh=True)
                      if model.folder == source]:
            library.move(model, target)
        library.recover()

        assert sorted(path.name for path in source.iterdir()) == [CACHES]
        assert here.read_bytes() == gguf("cache")
        assert [path.name for path in (target / CACHES).iterdir()] == ["slot-1.gguf"]
        assert there.read_bytes() == gguf("another cache")
        assert {model.folder for model in library.models(refresh=True)} == {target}

    def test_the_log_names_no_folder_and_no_file(self, install, target, tmp_path, caplog,
                                                 log_as_written):
        source = library.add_folder(tmp_path / "C").path
        model = put(source / "mine.gguf", gguf("mine"))
        write_state(install, model=str(model))

        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            library.move(the(library.key_of(model)), target)

        assert caplog.text
        assert str(tmp_path) not in caplog.text and "mine" not in caplog.text


# --------------------------------------------------------------------------- #
# Pointing LLM Studio at a file's new place
# --------------------------------------------------------------------------- #


class TestRepoint:
    def test_every_path_the_setup_state_records_for_the_file_is_rewritten(self, install,
                                                                         tmp_path):
        old = put(today(install) / "mine.gguf", gguf("mine"))
        outside = tmp_path / "E" / "mine.gguf"
        inside = install / "models" / "elsewhere" / "mine.gguf"
        write_state(install, model=record(old), runtime="runtime/llama-server",
                    roles={"vision": {"model": str(old)}, "writer": {"model": "other.gguf"}},
                    recent=[record(old), "notes.txt"])

        assert library.repoint({old: outside}) == 3

        state, moved = state_of(install), str(outside.resolve())
        assert state["model"] == moved and state["roles"]["vision"]["model"] == moved
        assert state["recent"] == [moved, "notes.txt"]
        assert state["roles"]["writer"] == {"model": "other.gguf"}
        assert state["runtime"] == "runtime/llama-server"

        assert library.repoint({outside: inside}) == 3
        assert state_of(install)["model"] == "models/elsewhere/mine.gguf"

    def test_a_mapping_that_names_nothing_recorded_writes_nothing(self, install, tmp_path):
        write_state(install, model="models/mine.gguf")
        written = (install / "data" / "setup-state.json").stat().st_mtime_ns

        assert library.repoint({tmp_path / "x.gguf": tmp_path / "y.gguf"}) == 0
        assert library.repoint({}) == 0
        assert (install / "data" / "setup-state.json").stat().st_mtime_ns == written


class TestTheFileEachDeviceRuns:
    """In a build with a table of the file each device runs
    (``mc_llm_device_files``), a move points it at the copy as well."""

    @pytest.fixture
    def table(self, monkeypatch):
        stand_in = types.ModuleType("mc_llm_device_files")
        stand_in.calls = []
        stand_in.repoint = lambda mapping: stand_in.calls.append(
            {Path(old).resolve(): Path(new).resolve() for old, new in mapping.items()})
        monkeypatch.setitem(sys.modules, "mc_llm_device_files", stand_in)
        return stand_in

    def test_a_move_points_it_at_the_copy_and_an_undo_back(self, install, target, tmp_path,
                                                          table, monkeypatch):
        source = library.add_folder(tmp_path / "C").path
        model = put(source / "mine.gguf", gguf("mine")).resolve()

        moved = library.move(the(library.key_of(model)), target)

        assert table.calls == [{model: moved.path.resolve()}]

        table.calls.clear()
        monkeypatch.setattr(library, "_servers_using", lambda mapping: ["running"])

        def fail(_old, _new):
            raise RuntimeError("the card is busy")

        with pytest.raises(library.LibraryError):
            library.move(the(library.key_of(moved.path)), source, restart=fail)

        back = (source / "mine.gguf").resolve()
        assert table.calls == [{moved.path.resolve(): back}, {back: moved.path.resolve()}]

    def test_one_that_cannot_be_rewritten_does_not_undo_the_move(self, install, target,
                                                                tmp_path, table, caplog,
                                                                log_as_written):
        """A device still naming the old place is a file Setup shows as missing;
        an undo that failed half-way would leave both copies."""

        def refuse(_mapping):
            raise PermissionError(13, "Access is denied")

        table.repoint = refuse
        source = library.add_folder(tmp_path / "C").path
        model = put(source / "mine.gguf", gguf("mine"))

        with caplog.at_level(logging.WARNING, logger="model_chain"):
            moved = library.move(the(library.key_of(model)), target)

        assert moved.folder == target and not model.exists()
        assert "choose it again in Setup" in caplog.text and str(tmp_path) not in caplog.text


# --------------------------------------------------------------------------- #
# After a restart
# --------------------------------------------------------------------------- #


def cut_short(model: library.LibraryModel, folder: Path, stage: str):
    """What a move leaves behind when the computer restarts at ``stage``.

    Made by the move's own steps, so the journal and the files are exactly what
    a move writes up to that point: ``copying`` (part of a copy, not in place),
    ``placed`` (the copy in place, LLM Studio still naming the original),
    ``repointed`` (LLM Studio naming the copy, the journal not yet saying so) and
    ``pointed``.
    """
    plan = library._plan(model, library._listed(folder))
    steps = managed._Steps()
    library._journal(plan, "copying")
    library._copy(plan, steps, steps.add("Copy"), lambda _fraction: None, lambda: None)
    if stage == "copying":
        return plan
    library._journal(plan, "placed")
    library._place(plan)
    if plan.bundle is not None:
        managed._share_tables(plan.placed[0], plan.new_home)
    if stage == "placed":
        return plan
    library.repoint(plan.mapping)
    if stage == "pointed":
        library._journal(plan, "pointed")
    return plan


class TestAMoveARestartCutShort:
    def test_one_cut_short_while_copying_leaves_only_the_original(self, install, tiny_c,
                                                                  target):
        before = state_of(install)
        cut_short(the("managed:tiny-c"), target, "copying")
        assert [entry["stage"] for entry in journals(target)] == ["copying"]

        assert library.recover() == 1

        assert not (target / MOVING).exists() and not (target / "tiny-c").exists()
        assert (tiny_c / "model.gguf").read_bytes() == WEIGHTS["C"]
        assert state_of(install) == before

    def test_a_copy_in_place_llm_studio_was_never_pointed_at_is_taken_away(
            self, install, catalogue, target):
        home = managed_root(install)
        first = install_bundle(home, "tiny-a")
        managed._share_tables(first, home)
        write_state(install, model=record(first / "model-00001-of-00002.gguf"))
        before = state_of(install)
        cut_short(the("managed:tiny-a"), target, "placed")
        assert (target / "tiny-a").is_dir() and (target / SHARED).is_dir()

        assert library.recover() == 1

        assert not (target / "tiny-a").exists() and not (target / SHARED).exists()
        assert not (target / MOVING).exists()
        assert the("managed:tiny-a").folder == today(install)
        assert (home / SHARED / f"{sha(TABLE)}.gguf").is_file()
        assert state_of(install) == before

    @pytest.mark.parametrize("stage", ["repointed", "pointed"])
    def test_a_copy_llm_studio_already_names_is_kept_and_the_original_goes(
            self, install, tiny_c, target, stage):
        cut_short(the("managed:tiny-c"), target, stage)

        assert library.recover() == 1

        copy = (target / "tiny-c" / "model.gguf").resolve()
        assert not tiny_c.exists() and not (target / MOVING).exists()
        assert copy.read_bytes() == WEIGHTS["C"]
        assert state_of(install)["model"] == str(copy)
        assert the("managed:tiny-c").folder == target

    @pytest.mark.parametrize("stage, moved", [("placed", False), ("pointed", True)])
    def test_a_model_llm_studio_does_not_name_goes_the_way_the_journal_says(
            self, install, catalogue, target, stage, moved):
        """Nothing names the copy or the original, so only the journal can say
        whether the move had been decided: ``pointed`` is written once it has."""
        root = install_bundle(managed_root(install), "tiny-c")
        cut_short(the("managed:tiny-c"), target, stage)

        assert library.recover() == 1

        assert not (target / MOVING).exists()
        assert root.exists() is not moved
        assert (target / "tiny-c").exists() is moved
        assert the("managed:tiny-c").folder == (target if moved else today(install))
        assert state_of(install) == {}

    def test_a_copy_in_place_is_kept_when_the_original_is_no_longer_whole(self, install,
                                                                          tiny_c, target):
        cut_short(the("managed:tiny-c"), target, "placed")
        (tiny_c / "mmproj.gguf").unlink()

        assert library.recover() == 1

        copy = (target / "tiny-c").resolve()
        assert not tiny_c.exists()
        assert state_of(install)["mmproj"] == str(copy / "mmproj.gguf")
        assert (copy / "mmproj.gguf").read_bytes() == PROJECTOR

    def test_what_an_undo_left_of_a_copy_is_taken_away(self, install, tiny_c, target):
        """A failed start from the copy points LLM Studio back; a file of the
        copy a program held then is left for the next start."""
        before = state_of(install)
        plan = cut_short(the("managed:tiny-c"), target, "repointed")
        library.repoint({new: old for old, new in plan.mapping.items()})
        (target / "tiny-c" / "mmproj.gguf").unlink()
        library._journal(plan, "undo")

        assert library.recover() == 1

        assert not (target / "tiny-c").exists() and not (target / MOVING).exists()
        assert (tiny_c / "mmproj.gguf").read_bytes() == PROJECTOR
        assert state_of(install) == before

    def test_when_neither_copy_is_whole_nothing_is_deleted(self, install, tiny_c, target,
                                                           caplog, log_as_written):
        cut_short(the("managed:tiny-c"), target, "placed")
        (tiny_c / "mmproj.gguf").unlink()
        (target / "tiny-c" / "mmproj.gguf").unlink()

        with caplog.at_level(logging.WARNING, logger="model_chain"):
            assert library.recover() == 1

        assert (tiny_c / "model.gguf").is_file() and (target / "tiny-c" / "model.gguf").is_file()
        assert "nothing was deleted" in caplog.text and str(target) not in caplog.text
        assert not (target / MOVING).exists()

    def test_a_setup_that_cannot_be_saved_is_tried_again_at_the_next_start(
            self, install, tiny_c, target, tmp_path, monkeypatch, caplog, log_as_written):
        """A start-up is not taken down by it, and the journal stays."""
        cut_short(the("managed:tiny-c"), target, "placed")
        (tiny_c / "mmproj.gguf").unlink()
        real = managed._write_state

        def refuse(_state):
            raise PermissionError(13, "Access is denied")

        monkeypatch.setattr(managed, "_write_state", refuse)
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            assert library.recover() == 0

        assert [entry["stage"] for entry in journals(target)] == ["placed"]
        assert "next start tries again" in caplog.text and str(tmp_path) not in caplog.text
        assert (tiny_c / "model.gguf").is_file()

        monkeypatch.setattr(managed, "_write_state", real)

        assert library.recover() == 1
        copy = (target / "tiny-c").resolve()
        assert state_of(install)["mmproj"] == str(copy / "mmproj.gguf")
        assert not tiny_c.exists() and not (target / MOVING).exists()

    def test_a_move_this_process_is_making_is_left_alone(self, tiny_c, target):
        plan = cut_short(the("managed:tiny-c"), target, "copying")
        library._moving.add(library._key(plan.staging))

        assert library.recover() == 0

        assert plan.staging.is_dir() and plan.journal.is_file()

    def test_a_directory_with_no_journal_is_taken_away_and_saved_caches_are_not(
            self, install, target):
        stray = put(target / MOVING / "0123456789abcdef" / "model.gguf", b"half")
        today(install).mkdir(parents=True)
        caches = [put(folder / CACHES / "model" / "slot.json", b"{}")
                  for folder in (today(install), managed_root(install), target)]
        caches += [put(folder / CACHES / "slot-0.bin", b"cache")
                   for folder in (today(install), target)]

        assert library.recover() == 1

        assert not stray.exists() and not (target / MOVING).exists()
        assert all(path.is_file() for path in caches)


class TestADownloadARestartCutShort:
    @pytest.fixture
    def staging(self, install, catalogue):
        return managed_root(install) / mc_llm_paths.STAGING_DIRNAME

    def test_a_finished_downloads_leftovers_go_and_a_paused_one_stays(self, install, staging,
                                                                     target):
        install_bundle(target, "tiny-c")
        finished = put(staging / "tiny-c" / "model.gguf", WEIGHTS["C"])
        paused = put(staging / "tiny-a" / "model-00001-of-00002.gguf", WEIGHTS["A"][:100])
        draft = put(staging / "tiny-b~draft" / "x.gguf", b"x")
        unknown = put(staging / "not-in-the-catalogue" / "x.gguf", b"x")

        assert library.recover() == 3

        assert not finished.exists() and not draft.exists() and not unknown.exists()
        assert paused.read_bytes() == WEIGHTS["A"][:100]

    def test_a_download_under_way_is_left_alone(self, install, staging, target):
        install_bundle(target, "tiny-c")
        leftover = put(staging / "tiny-c" / "model.gguf", WEIGHTS["C"])

        with managed._operation("managed:tiny-c", "downloaded"):
            assert library.recover() == 0

        assert leftover.is_file()

    def test_a_projector_repair_goes_once_there_is_nothing_left_to_repair(self, install,
                                                                          staging):
        home = managed_root(install)
        install_bundle(home, "tiny-c")
        install_bundle(home, "tiny-a", files={"model-00001-of-00002.gguf": WEIGHTS["A"],
                                              "model-00002-of-00002.gguf": TABLE})
        repairs = staging / managed.REPAIR_DIRNAME
        repaired = put(repairs / "tiny-c" / "mmproj.gguf", PROJECTOR[:10])
        waiting = put(repairs / "tiny-a" / "mmproj.gguf", PROJECTOR[:10])
        gone = put(repairs / "tiny-b" / "mmproj.gguf", PROJECTOR[:10])

        assert library.recover() == 2

        assert not repaired.exists() and not gone.exists()
        assert waiting.read_bytes() == PROJECTOR[:10]

    def test_a_bundle_set_aside_is_put_back_or_removed(self, install, catalogue, tmp_path):
        """Set aside while a newer copy replaced it: put back when nothing took its
        place, removed when the newer copy is whole."""
        home = managed_root(install)
        aside = install_bundle(home, "tiny-c").rename(home / ("tiny-c" + managed.BUNDLE_SUFFIX))
        replaced = install_bundle(tmp_path / "old", "solo").rename(
            home / ("solo" + managed.BUNDLE_SUFFIX))
        install_bundle(home, "solo")

        assert library.recover() == 2

        assert not aside.exists() and (home / "tiny-c" / "model.gguf").is_file()
        assert not replaced.exists() and (home / "solo" / "model.gguf").is_file()


class TestTheStartPutsItRight:
    """The extension asks ``recover`` before the page is built, where the Setup
    lists the model folders (``model_chain._recover_llm_models``)."""

    def test_it_is_asked_before_the_page_is_built(self, host):
        import model_chain

        assert model_chain._recover_llm_models in host.script_callbacks.registered["before_ui"]

    def test_a_move_a_restart_cut_short_is_put_right_by_the_start(self, host, install, tiny_c,
                                                                 target):
        import model_chain

        cut_short(the("managed:tiny-c"), target, "copying")

        model_chain._recover_llm_models()

        assert not (target / MOVING).exists() and not (target / "tiny-c").exists()
        assert (tiny_c / "model.gguf").read_bytes() == WEIGHTS["C"]

    def test_a_folder_it_cannot_put_right_is_said_and_the_page_is_built_anyway(
            self, host, monkeypatch, caplog):
        import model_chain

        def refused():
            raise PermissionError("that folder could not be read")

        monkeypatch.setattr(library, "recover", refused)
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            model_chain._recover_llm_models()

        assert "could not be put right" in caplog.text
