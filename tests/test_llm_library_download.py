"""Downloading a catalogue model into a model folder (``mc_llm_library.download``).

One call, as every download here is: the folder it goes into, ``on_status`` and
``on_progress``, a cancel event, and -- for the panel that wants to draw them --
the steps. Staged on the drive it goes to, every file checked against its
SHA-256, a file the machine already holds linked (or copied) rather than
downloaded again, renamed into place. A split tier's table is kept once per
folder and the next tier links it.

The network is the fake Hugging Face of ``test_llm_managed_download``.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import pytest

import mc_llm_library as library
import mc_llm_managed_models as managed
import mc_llm_paths
from test_llm_library import (PROJECTOR, TABLE, WEIGHTS, Recorder, catalogue, hub,  # noqa: F401
                              install, log_as_written, managed_root, sha, today)

label = managed._decimal_label


def basenames(hub) -> list[str]:
    return [url.rsplit("/", 1)[-1] for url, _headers in hub.requests]


@pytest.fixture
def folder(tmp_path):
    return library.add_folder(tmp_path / "D" / "Models").path


class TestADownloadIntoAFolder:
    def test_it_is_staged_on_that_drive_and_lands_in_the_folder(self, catalogue, hub, folder,
                                                               monkeypatch):
        promoted = []
        real = managed._promote
        monkeypatch.setattr(managed, "_promote",
                            lambda staging, target: (promoted.append((staging, target)),
                                                     real(staging, target)))
        steps = Recorder()

        found = library.download("tiny-c", folder, on_step=steps)

        assert promoted == [(folder / mc_llm_paths.STAGING_DIRNAME / "tiny-c",
                             (folder / "tiny-c").resolve())]
        assert found.key == "managed:tiny-c" and found.folder == folder
        assert found.path == (folder / "tiny-c" / "model.gguf").resolve()
        assert found.path.read_bytes() == WEIGHTS["C"]
        assert found.projector.read_bytes() == PROJECTOR
        assert found.size_bytes == len(WEIGHTS["C"]) + len(PROJECTOR)
        assert steps.labels() == [f"Download the {label(len(WEIGHTS['C']))} file",
                                  "Download the vision projector", "Check SHA-256",
                                  "Move into place"]
        assert set(steps.states()) == {library.DONE}

    def test_a_split_tier_lands_whole_and_keeps_its_table_once_in_the_folder(
            self, catalogue, hub, folder):
        steps = Recorder()

        found = library.download("tiny-a", folder, on_step=steps)

        root = folder / "tiny-a"
        assert [path.name for path in found.files] == [
            "model-00001-of-00002.gguf", "model-00002-of-00002.gguf", "mmproj.gguf"]
        assert (root / "model-00002-of-00002.gguf").read_bytes() == TABLE
        kept = folder / mc_llm_paths.SHARED_DIRNAME / f"{sha(TABLE)}.gguf"
        assert kept.stat().st_ino == (root / "model-00002-of-00002.gguf").stat().st_ino
        assert steps.labels()[:3] == [f"Download the {label(len(WEIGHTS['A']))} file",
                                      f"Download the {label(len(TABLE))} n-gram table",
                                      "Download the vision projector"]

    def test_the_next_tier_links_the_table_and_projector_already_in_the_folder(
            self, catalogue, hub, folder):
        library.download("tiny-a", folder)
        hub.requests.clear()
        steps = Recorder()

        library.download("tiny-b", folder, on_step=steps)

        assert basenames(hub) == ["Tiny-B-00001-of-00002.gguf"]
        first = (folder / "tiny-a" / "model-00002-of-00002.gguf").stat()
        second = (folder / "tiny-b" / "model-00002-of-00002.gguf").stat()
        assert first.st_ino == second.st_ino
        rows = {step.label: step for step in steps.last}
        reused = f"Reuse the {label(len(TABLE))} n-gram table already in {folder}"
        assert rows[reused].state == library.LINKED
        assert rows[f"Reuse the vision projector already in {folder}"].state == library.LINKED

    def test_a_drive_that_cannot_link_copies_the_table_and_says_why(self, catalogue, hub,
                                                                    folder, monkeypatch):
        library.download("tiny-a", folder)

        def refuse(*_args, **_kwargs):
            raise OSError(1, "Operation not permitted")

        monkeypatch.setattr(managed.os, "link", refuse)
        steps = Recorder()

        library.download("tiny-b", folder, on_step=steps)

        table = folder / "tiny-b" / "model-00002-of-00002.gguf"
        assert table.read_bytes() == TABLE
        assert table.stat().st_ino != (folder / "tiny-a" / "model-00002-of-00002.gguf").stat(
        ).st_ino
        copied = [step for step in steps.last if "n-gram table" in step.label][0]
        assert copied.state == library.COPIED and copied.note == managed.CANNOT_LINK

    def test_a_table_on_another_drive_is_copied_and_a_full_drive_says_so_first(
            self, catalogue, hub, folder, tmp_path, monkeypatch):
        other = library.add_folder(tmp_path / "E").path

        def device(path):
            return 2 if str(Path(path)).startswith(str(other)) else 1

        monkeypatch.setattr(managed, "_device_of", device)
        library.download("tiny-a", folder)

        found = {target.folder.path: target for target in library.targets("tiny-b")}

        here, there = found[folder], found[other]
        assert here.reuses_shared and here.cost_bytes == len(WEIGHTS["B"]) and here.fits
        assert not there.reuses_shared and there.fits
        assert there.cost_bytes == len(WEIGHTS["B"]) + len(TABLE) + len(PROJECTOR)

        real = library._usage
        monkeypatch.setattr(library, "_usage", lambda path: (1000, 10**12)
                            if str(Path(path)).startswith(str(other)) else real(path))
        full = {target.folder.path: target for target in library.targets("tiny-b")}[other]

        margin = managed.margin_for(full.cost_bytes)
        assert not full.fits
        assert full.reason == (f"Needs {label(full.cost_bytes)} with its own copy of the "
                               f"n-gram table, plus {label(margin)} to spare: {other} has "
                               f"1 KB free. Not enough room.")

        monkeypatch.setattr(library, "_usage", lambda path: (full.cost_bytes + 1, 10**12)
                            if str(Path(path)).startswith(str(other)) else real(path))
        short_of_the_margin = {target.folder.path: target
                               for target in library.targets("tiny-b")}[other]

        assert not short_of_the_margin.fits and "to spare" in short_of_the_margin.reason
        with pytest.raises(library.LibraryError, match="Not enough room"):
            library.download("tiny-b", other)
        assert not (other / mc_llm_paths.STAGING_DIRNAME).exists()
        assert not (other / "tiny-b").exists()

    def test_a_folder_not_on_the_list_is_refused(self, catalogue, hub, tmp_path):
        with pytest.raises(library.LibraryError, match="not one of the model folders"):
            library.download("tiny-c", tmp_path / "Nowhere")

        assert hub.requests == [] and not (tmp_path / "Nowhere").exists()

    def test_make_default_makes_it_where_downloads_go_from_now_on(self, catalogue, hub,
                                                                  folder):
        library.download("tiny-c", folder, make_default=True)

        assert library.default_folder().path == folder

    def test_a_model_already_downloaded_anywhere_is_returned_where_it_is(
            self, catalogue, hub, folder, tmp_path):
        library.download("tiny-c", folder)
        other = library.add_folder(tmp_path / "E").path
        hub.requests.clear()

        found = library.download("tiny-c", other)

        assert found.folder == folder and hub.requests == []
        assert not (other / "tiny-c").exists()

    def test_stop_keeps_what_arrived_and_the_next_press_carries_on(self, catalogue, hub,
                                                                   folder):
        cancel = threading.Event()

        def listen(steps):
            if steps[0].state == library.DONE:
                cancel.set()

        with pytest.raises(library.Cancelled):
            library.download("tiny-c", folder, on_step=listen, cancel=cancel)

        staging = folder / mc_llm_paths.STAGING_DIRNAME / "tiny-c"
        assert (staging / "model.gguf").read_bytes() == WEIGHTS["C"]
        assert not (folder / "tiny-c").exists()
        hub.requests.clear()

        library.download("tiny-c", folder)

        assert basenames(hub) == ["mmproj-tiny.gguf"]
        assert (folder / "tiny-c" / "model.gguf").read_bytes() == WEIGHTS["C"]

    def test_a_file_that_is_not_what_the_catalogue_says_installs_nothing(
            self, catalogue, hub, folder):
        hub.files["mmproj-tiny.gguf"] = PROJECTOR[:-1] + b"x"
        steps = Recorder()

        with pytest.raises(library.LibraryError, match="not what this extension"):
            library.download("tiny-c", folder, on_step=steps)

        assert not (folder / "tiny-c").exists()
        assert library.FAILED in steps.states()

    def test_the_log_names_no_folder(self, catalogue, hub, tmp_path, caplog, log_as_written):
        folder = library.add_folder(tmp_path / "Drive" / "My own models").path

        with caplog.at_level(logging.DEBUG, logger="model_chain"):
            library.download("tiny-a", folder)
            library.download("tiny-b", folder)

        assert caplog.text
        assert str(tmp_path) not in caplog.text and "My own models" not in caplog.text


class TestTheOldCallWithoutAFolder:
    def test_it_goes_to_the_default_folder_once_one_is_chosen(self, catalogue, hub, folder):
        library.set_default(folder)

        bundle = managed.download("tiny-c")

        assert bundle.root == (folder / "tiny-c").resolve()

    def test_until_then_it_goes_where_downloads_always_went(self, install, catalogue, hub):
        bundle = managed.download("tiny-c")

        assert bundle.root == (managed_root(install) / "tiny-c").resolve()
        assert library.models(refresh=True)[0].folder == today(install)

    def test_a_newer_copy_goes_beside_the_one_on_disk(self, catalogue, hub, folder,
                                                      tmp_path):
        """Where it always has: a bundle being replaced is replaced where it is."""
        library.download("tiny-c", folder)
        library.set_default(library.add_folder(tmp_path / "E").path)
        document = (folder / "tiny-c" / managed.INSTALLED_FILENAME)
        text = document.read_text(encoding="utf-8").replace(sha(PROJECTOR), "0" * 64)
        document.write_text(text, encoding="utf-8")

        bundle = managed.download("tiny-c")

        assert bundle.root == (folder / "tiny-c").resolve()
        assert not (tmp_path / "E" / "tiny-c").exists()
        assert not os.path.exists(folder / ("tiny-c" + managed.BUNDLE_SUFFIX))
