"""The model library (``mc_llm_library``): its folders, what is in them, and the
catalogue as models with tiers.

Asked for on 2026-12-06: any number of model folders, one the default for
downloads, LLM Studio looking in all of them, and a recommendation of which tier
of a model to download for the device it will run on. The folder LLM Studio has
always scanned is *today's folder*: listed while it exists, and every model
somebody has in it keeps working where it is.

The helpers here -- small real GGUF files, a catalogue of three tiers of one
model whose two split tiers share a table, a hand-made bundle -- are shared with
``test_llm_library_download``, ``test_llm_library_move`` and
``test_llm_control_vector_key``.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import logging
import os
import struct
from pathlib import Path

import pytest

import mc_gguf
import mc_llm_files
import mc_llm_library as library
import mc_llm_managed_models as managed
import mc_llm_paths

# --------------------------------------------------------------------------- #
# Small GGUF files, each one's bytes its own
# --------------------------------------------------------------------------- #


def _text(key: str, value: str) -> bytes:
    encoded_key, encoded = key.encode(), value.encode()
    return (struct.pack("<Q", len(encoded_key)) + encoded_key + struct.pack("<I", mc_gguf.STRING)
            + struct.pack("<Q", len(encoded)) + encoded)


def gguf(name: str, padding: int = 2048) -> bytes:
    """A GGUF header a reader takes, told apart from every other by ``name``."""
    metadata = _text("general.architecture", "llama") + _text("general.name", name)
    return (mc_gguf.MAGIC + struct.pack("<I", 3) + struct.pack("<QQ", 0, 2) + metadata
            + b"\0" * padding)


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
# A catalogue: three tiers of one model, two of them split and sharing a table
# --------------------------------------------------------------------------- #


TABLE = gguf("n-gram table", 6000)
PROJECTOR = gguf("projector", 3000)
WEIGHTS = {"A": gguf("tier a", 1000), "B": gguf("tier b", 2000), "C": gguf("tier c", 4000),
           "solo": gguf("solo", 1500)}

SERVED = {
    "Tiny-A-00001-of-00002.gguf": WEIGHTS["A"],
    "Tiny-A-00002-of-00002.gguf": TABLE,
    "Tiny-B-00001-of-00002.gguf": WEIGHTS["B"],
    "Tiny-B-00002-of-00002.gguf": TABLE,
    "tiny-c.gguf": WEIGHTS["C"],
    "mmproj-tiny.gguf": PROJECTOR,
    "solo.gguf": WEIGHTS["solo"],
}
"""What the fake Hugging Face serves, by the last part of the address."""

SPLIT = {"tiny-a": ("A", "Tiny-A"), "tiny-b": ("B", "Tiny-B")}


def _artifact(name: str, data: bytes, **extra) -> dict:
    return {"filename": name, "sha256": sha(data), "bytes": len(data), **extra}


def _tier(identifier: str, tier: str, files: list[tuple[str, bytes]]) -> dict:
    (model_name, model_data), *shards = files
    row = {"id": identifier, "label": f"Tiny {tier}", "role": "", "group": "Tiny",
           "family": "Tiny", "model_group": "tiny", "model_label": "Tiny Model", "tier": tier,
           "profile": "gemma4-12b-qat-balanced", "multimodal": True,
           "source_url": "https://huggingface.co/example/tiny", "repo_id": "example/tiny",
           "revision": "main", "model": _artifact(model_name, model_data),
           "projector": _artifact("mmproj-tiny.gguf", PROJECTOR)}
    if shards:
        row["shards"] = [_artifact(name, data, label="n-gram table", shared=True)
                         for name, data in shards]
    return row


def catalogue_document() -> dict:
    return {
        "version": 1, "registry_version": "test-1",
        "groups": {"tiny": {"recommendations": [{"min_vram_gb": 30, "tier": "C"},
                                                {"min_vram_gb": 22, "tier": "B"},
                                                {"system": True, "tier": "A"}]}},
        "models": [
            _tier("tiny-a", "A", [("A/Tiny-A-00001-of-00002.gguf", WEIGHTS["A"]),
                                  ("A/Tiny-A-00002-of-00002.gguf", TABLE)]),
            _tier("tiny-b", "B", [("B/Tiny-B-00001-of-00002.gguf", WEIGHTS["B"]),
                                  ("B/Tiny-B-00002-of-00002.gguf", TABLE)]),
            _tier("tiny-c", "C", [("tiny-c.gguf", WEIGHTS["C"])]),
            {"id": "solo", "label": "Solo", "role": "", "group": "Solo", "family": "Solo",
             "profile": "gemma4-12b-qat-balanced", "multimodal": False,
             "source_url": "https://huggingface.co/example/solo", "repo_id": "example/solo",
             "revision": "main", "model": _artifact("solo.gguf", WEIGHTS["solo"])},
        ],
    }


def bundle_files(identifier: str) -> dict[str, bytes]:
    """What a bundle of ``identifier`` holds on disk, by stored name."""
    if identifier in SPLIT:
        tier = SPLIT[identifier][0]
        return {"model-00001-of-00002.gguf": WEIGHTS[tier], "model-00002-of-00002.gguf": TABLE,
                "mmproj.gguf": PROJECTOR}
    if identifier == "tiny-c":
        return {"model.gguf": WEIGHTS["C"], "mmproj.gguf": PROJECTOR}
    return {"model.gguf": WEIGHTS["solo"]}


def install_bundle(home: Path, identifier: str, *, files: dict[str, bytes] | None = None,
                   link_table_from: Path | None = None) -> Path:
    """A bundle as a download leaves one, written by hand: its files and its manifest.

    ``link_table_from`` hard-links the table from another bundle's folder instead
    of writing it again, the way a second tier shares one.
    """
    root = Path(home) / identifier
    files = dict(bundle_files(identifier) if files is None else files)
    for name, data in files.items():
        if link_table_from is not None and name == "model-00002-of-00002.gguf":
            root.mkdir(parents=True, exist_ok=True)
            os.link(link_table_from / name, root / name)
        else:
            put(root / name, data)

    def role(name: str) -> str:
        if name == "mmproj.gguf":
            return "projector"
        if name in ("model.gguf", "model-00001-of-00002.gguf"):
            return "model"
        return "shard"

    document = {
        "schema": 2, "model_id": identifier, "label": identifier, "registry_version": "test-1",
        "revision": "main", "profile": "gemma4-12b-qat-balanced", "installed_at": 1.0,
        "files": [{"filename": name, "stored_as": name, "sha256": sha(data),
                   "bytes": len(data), "role": role(name),
                   "shared": name == "model-00002-of-00002.gguf"}
                  for name, data in files.items()],
    }
    (root / managed.INSTALLED_FILENAME).write_text(json.dumps(document), encoding="utf-8")
    return root


class Recorder:
    """Every list of steps a download or a move hands its listener, the last one kept."""

    def __init__(self):
        self.lists: list[list] = []

    def __call__(self, steps):
        self.lists.append(list(steps))

    @property
    def last(self):
        return self.lists[-1]

    def labels(self):
        return [step.label for step in self.last]

    def states(self):
        return [step.state for step in self.last]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def forget() -> None:
    """Everything the modules remember between calls, forgotten."""
    managed._registry_cache = None
    library._document_cache = None
    library._changed()
    library._moving.clear()
    with managed._seen_lock:
        managed._seen.clear()


@pytest.fixture(autouse=True)
def install(tmp_path, monkeypatch, host):
    root = tmp_path / "install"
    (root / "data").mkdir(parents=True)
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: root)
    monkeypatch.setattr("prompt_master.provisioning.downloader.time.sleep", lambda _s: None)
    monkeypatch.setattr(library, "DELETE_RETRY_DELAYS", (0.0, 0.0))
    forget()
    yield root
    forget()


@pytest.fixture
def log_as_written(monkeypatch):
    """The ``model_chain`` logger without its path filter, so a test of what a
    line says reads the line as it was written: the filter is the second layer
    (``test_log_privacy`` holds it), never a reason for a line to name a path."""
    import mc_log_privacy

    logger = logging.getLogger("model_chain")
    monkeypatch.setattr(logger, "filters", [kept for kept in logger.filters
                                            if not isinstance(kept, mc_log_privacy.NoPaths)])


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(catalogue_document()), encoding="utf-8")
    monkeypatch.setattr(managed, "REGISTRY_PATH", path)
    managed._registry_cache = None
    return path


@pytest.fixture
def hub(monkeypatch):
    from test_llm_managed_download import FakeHub

    served = FakeHub(dict(SERVED))
    monkeypatch.setattr("prompt_master.provisioning.downloader._client", lambda: served)
    return served


def today(root: Path) -> Path:
    return root / "models"


def managed_root(root: Path) -> Path:
    return root / "models" / "managed"


def state_of(root: Path) -> dict:
    path = root / "data" / "setup-state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_state(root: Path, **values) -> None:
    path = root / "data" / "setup-state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values), encoding="utf-8")


# --------------------------------------------------------------------------- #
# The folders
# --------------------------------------------------------------------------- #


class TestTheFolders:
    def test_todays_folder_is_listed_once_it_exists_and_nothing_is_the_default_yet(
            self, install):
        assert library.folders() == []
        assert library.default_folder() is None and not library.designated()

        today(install).mkdir()
        found = library.folders()

        assert [folder.path for folder in found] == [today(install).resolve()]
        assert found[0].is_today and found[0].label == library.TODAY_LABEL
        assert not found[0].is_default and found[0].exists and found[0].writable

    def test_a_folder_added_is_made_and_listed_after_todays(self, install, tmp_path):
        today(install).mkdir()
        wanted = tmp_path / "D" / "Models"

        added = library.add_folder(wanted)

        assert wanted.is_dir() and added.path == wanted.resolve()
        assert [folder.path for folder in library.folders()] == [today(install).resolve(),
                                                                 wanted.resolve()]
        assert added.label == str(wanted.resolve()) and not added.is_today

    def test_the_default_comes_first_and_is_where_downloads_go(self, install, tmp_path):
        today(install).mkdir()
        first = library.add_folder(tmp_path / "D")
        second = library.add_folder(tmp_path / "E", make_default=True)

        listed = library.folders()

        assert [folder.path for folder in listed] == [second.path, today(install).resolve(),
                                                      first.path]
        assert listed[0].is_default and library.designated()
        assert library.default_folder().path == second.path
        assert library.default_home() == second.path

        library.set_default(today(install))

        assert library.folders()[0].is_today and library.folders()[0].is_default
        assert library.default_home() == managed_root(install).resolve()

    def test_until_a_default_is_chosen_downloads_go_where_they_always_have(self, install):
        assert library.default_home() == managed_root(install)

    def test_a_file_is_refused(self, tmp_path):
        target = put(tmp_path / "not-a-folder.gguf", b"x")

        with pytest.raises(library.LibraryError, match="is a file"):
            library.add_folder(target)

        assert library.folders() == []

    def test_a_folder_inside_another_or_holding_one_is_refused(self, install, tmp_path):
        library.add_folder(tmp_path / "D" / "Models")

        with pytest.raises(library.LibraryError, match="inside"):
            library.add_folder(tmp_path / "D" / "Models" / "More")
        with pytest.raises(library.LibraryError, match="holds"):
            library.add_folder(tmp_path / "D")
        with pytest.raises(library.LibraryError, match="inside"):
            library.add_folder(today(install) / "mine")

        assert not (tmp_path / "D" / "Models" / "More").exists()

    def test_a_folder_of_this_extensions_own_is_refused(self, install, tmp_path):
        with pytest.raises(library.LibraryError, match="keeps files of its own"):
            library.add_folder(tmp_path / "E" / mc_llm_paths.STAGING_DIRNAME)

    def test_a_relative_path_is_refused(self):
        with pytest.raises(library.LibraryError, match="not a whole path"):
            library.add_folder("Models")

    def test_a_folder_nothing_can_be_written_to_is_refused_and_not_left_behind(
            self, tmp_path, monkeypatch):
        """A permission bit does not say what a share or a virus scanner allows,
        so a file is written there and taken away again."""
        real_open = builtins.open

        def refusing(path, *args, **kwargs):
            if Path(path).name.startswith(".model-chain-probe"):
                raise PermissionError(13, "Access is denied")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(library, "open", refusing, raising=False)
        wanted = tmp_path / "ReadOnly"

        with pytest.raises(library.LibraryError, match="Nothing can be written"):
            library.add_folder(wanted)

        assert not wanted.exists() and library.folders() == []

    def test_reading_the_folders_writes_nothing(self, install, tmp_path, monkeypatch):
        """The status line asks for the default folder on every draw."""
        added = library.add_folder(tmp_path / "D", make_default=True)

        def no(*_args, **_kwargs):
            raise AssertionError("nothing may be written to read the folders")

        monkeypatch.setattr(library, "_make", no)
        monkeypatch.setattr(library, "_write", no)
        monkeypatch.setattr(library, "open", no, raising=False)

        assert library.default_folder().path == added.path
        assert [folder.path for folder in library.folders()] == [added.path]
        assert list(added.path.iterdir()) == []

    def test_taking_a_folder_off_the_list_deletes_nothing_in_it(self, tmp_path):
        added = library.add_folder(tmp_path / "D", make_default=True)
        kept = put(added.path / "mine.gguf", gguf("mine"))

        library.remove_folder(added.path)

        assert library.folders() == [] and not library.designated()
        assert kept.read_bytes() == gguf("mine")

        library.add_folder(added.path)

        assert not library.designated()

    def test_todays_folder_and_the_folder_in_use_stay_on_the_list(self, install, tmp_path):
        today(install).mkdir()
        added = library.add_folder(tmp_path / "D")
        model = put(added.path / "mine.gguf", gguf("mine"))
        write_state(install, model=str(model))

        with pytest.raises(library.LibraryError, match="always looked"):
            library.remove_folder(today(install))
        with pytest.raises(library.LibraryError, match="set to use"):
            library.remove_folder(added.path)

        assert len(library.folders()) == 2

    def test_the_list_is_kept_and_a_damaged_one_is_said_without_a_path(
            self, install, tmp_path, caplog, log_as_written):
        added = library.add_folder(tmp_path / "D", make_default=True)
        document = json.loads(mc_llm_paths.library_file().read_text(encoding="utf-8"))

        assert document["version"] == library.VERSION
        assert document["folders"] == [str(added.path)]
        assert document["default"] == {"kind": "folder", "path": str(added.path)}

        library._document_cache = None
        assert library.default_folder().path == added.path

        mc_llm_paths.library_file().write_text("{not json", encoding="utf-8")
        library._document_cache = None
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            assert library.folders() == []
        assert "could not be read" in caplog.text
        assert str(tmp_path) not in caplog.text


# --------------------------------------------------------------------------- #
# Drives
# --------------------------------------------------------------------------- #


class TestDrives:
    def test_on_windows_every_drive_letter_there_is(self, monkeypatch):
        monkeypatch.setattr(library, "_windows", lambda: True)
        monkeypatch.setattr(library, "_letter_exists", lambda letter: letter in "CD")
        monkeypatch.setattr(library, "_usage", lambda path: (5 * 10**9, 10**12))

        found = library.drives()

        assert [(drive.name, str(drive.path)) for drive in found] == [("C:", "C:\\"),
                                                                       ("D:", "D:\\")]
        assert found[1].free_bytes == 5 * 10**9 and found[1].total_bytes == 10**12

    def test_the_suggested_folder_on_a_windows_drive_is_models_at_its_root(self, monkeypatch):
        monkeypatch.setattr(library, "_windows", lambda: True)
        drive = library.Drive("D:", Path("D:\\"), 0, 0)

        assert str(library.suggested_folder(drive)) == "D:\\Models"
        assert str(library.suggested_folder("e:\\")) == "E:\\Models"

    def test_elsewhere_the_home_drive_suggests_a_folder_in_home(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        monkeypatch.setattr(library, "_mount_of", lambda path: Path("/"))

        assert library.suggested_folder(Path("/")) == home / "Models"
        assert library.suggested_folder(Path("/mnt/data")) == Path("/mnt/data/Models")

    def test_elsewhere_the_root_is_always_offered(self):
        assert Path("/") in [drive.path for drive in library.drives()]


# --------------------------------------------------------------------------- #
# Where bundles live
# --------------------------------------------------------------------------- #


class TestHomes:
    def test_todays_bundles_stay_where_they_have_always_been(self, install, tmp_path):
        added = library.add_folder(tmp_path / "D")

        assert library.home_of(today(install)) == managed_root(install)
        assert library.home_of(added.path) == added.path

    def test_a_models_folder_of_ones_own_still_finds_the_managed_folder(
            self, install, tmp_path):
        """Somebody who pointed LLM Studio at a folder of their own has always had
        their downloads in the data folder's managed folder."""
        import modules

        custom = tmp_path / "MyModels"
        custom.mkdir()
        modules.shared.opts.__dict__[mc_llm_paths.OPT_MODELS] = str(custom)
        managed_root(install).mkdir(parents=True)

        assert library.home_of(custom) == custom.resolve()
        assert managed_root(install) in library.walk_roots()
        assert managed_root(install) in managed._homes()


# --------------------------------------------------------------------------- #
# What is in them
# --------------------------------------------------------------------------- #


class TestTheModels:
    def test_bundles_and_files_of_ones_own_in_every_folder(self, install, catalogue, tmp_path):
        install_bundle(managed_root(install), "tiny-c")
        added = library.add_folder(tmp_path / "D")
        mine = put(added.path / "sub" / "mine.gguf", gguf("mine"))
        first = put(added.path / "big-00001-of-00002.gguf", gguf("big 1"))
        second = put(added.path / "big-00002-of-00002.gguf", gguf("big 2"))

        found = {model.key: model for model in library.models(refresh=True)}

        assert set(found) == {"managed:tiny-c", library.key_of(mine), library.key_of(first)}
        bundle = found["managed:tiny-c"]
        assert bundle.managed_id == "tiny-c" and bundle.group == "tiny" and bundle.tier == "C"
        assert bundle.label == "Tiny C" and bundle.folder == today(install)
        assert bundle.projector == managed_root(install) / "tiny-c" / "mmproj.gguf"
        assert bundle.size_bytes == len(WEIGHTS["C"]) + len(PROJECTOR)
        split = found[library.key_of(first)]
        assert split.files == (first, second) and split.folder == added.path
        assert split.size_bytes == len(gguf("big 1")) + len(gguf("big 2"))
        assert found[library.key_of(mine)].folder == added.path

    def test_the_chooser_lists_every_folder_but_never_a_projector_or_a_later_part(
            self, install, tmp_path):
        today(install).mkdir()
        put(today(install) / "here.gguf", gguf("here"))
        added = library.add_folder(tmp_path / "D")
        put(added.path / "there.gguf", gguf("there"))
        put(added.path / "mmproj-there.gguf", gguf("projector"))
        put(added.path / "big-00001-of-00002.gguf", gguf("big 1"))
        put(added.path / "big-00002-of-00002.gguf", gguf("big 2"))

        names = sorted(path.name for path in library.gguf_choices())

        assert names == ["big-00001-of-00002.gguf", "here.gguf", "there.gguf"]

    def test_llm_studios_own_lists_look_in_every_folder(self, install, tmp_path):
        today(install).mkdir()
        added = library.add_folder(tmp_path / "D")
        there = put(added.path / "there.gguf", gguf("there"))

        assert added.path in mc_llm_files.places()
        assert there in mc_llm_files.library(today(install)).models
        assert mc_llm_files.library(added.path).models == (there,)

    def test_a_folder_that_is_not_one_of_them_is_listed_alone(self, install, tmp_path):
        today(install).mkdir()
        put(today(install) / "here.gguf", gguf("here"))
        elsewhere = tmp_path / "Elsewhere"
        alone = put(elsewhere / "alone.gguf", gguf("alone"))

        assert mc_llm_files.library(elsewhere).models == (alone,)

    def test_saved_prompt_caches_are_no_model_and_take_no_room(self, install, catalogue,
                                                              tmp_path):
        """The language model's saved prompt caches live in a folder of the
        default model folder's own; nothing lists, counts or moves them."""
        install_bundle(managed_root(install), "tiny-c")
        added = library.add_folder(tmp_path / "D", make_default=True)
        put(added.path / mc_llm_paths.PROMPT_CACHES_DIRNAME / "slot-0.gguf", gguf("cache"))
        put(today(install) / mc_llm_paths.PROMPT_CACHES_DIRNAME / "slot-1.gguf", gguf("cache"))

        found = library.models(refresh=True)

        assert [model.key for model in found] == ["managed:tiny-c"]
        assert found[0].size_bytes == len(WEIGHTS["C"]) + len(PROJECTOR)
        assert library.gguf_choices() == [managed_root(install) / "tiny-c" / "model.gguf"]

    def test_the_folder_left_alone_is_the_one_the_caches_are_saved_in(self, install,
                                                                     catalogue, tmp_path):
        """Two modules name it: builds before 2026-12-17 saved caches there
        (mc_llm_slot_cache, which only sweeps it now) and the library leaves it
        alone. A cache left there -- tens of gigabytes at a long context -- is no
        model, until a start removes it."""
        import mc_llm_slot_cache

        added = library.add_folder(tmp_path / "D", make_default=True)
        saved = added.path / mc_llm_slot_cache.MODELS_DIRNAME
        put(saved / "qwen4" / "slot-0.gguf", gguf("cache"))

        assert library.models(refresh=True) == []
        assert library.gguf_choices() == []

    def test_a_table_two_tiers_share_is_counted_once(self, install, catalogue):
        first = install_bundle(managed_root(install), "tiny-a")
        install_bundle(managed_root(install), "tiny-b", link_table_from=first)

        found = {model.managed_id: model for model in library.models(refresh=True)}

        both = found["tiny-a"].size_bytes + found["tiny-b"].size_bytes
        assert both == (len(WEIGHTS["A"]) + len(WEIGHTS["B"]) + len(TABLE)
                        + 2 * len(PROJECTOR))

    def test_a_bundle_set_aside_while_a_newer_one_replaces_it_is_no_model(
            self, install, catalogue, tmp_path):
        """For as long as a replacement takes, the old bundle waits beside the new
        one under another name: nothing in it is a model to choose."""
        live = install_bundle(managed_root(install), "tiny-c")
        install_bundle(tmp_path / "old", "tiny-c").rename(
            managed_root(install) / ("tiny-c" + managed.BUNDLE_SUFFIX))

        assert [model.key for model in library.models(refresh=True)] == ["managed:tiny-c"]
        assert library.gguf_choices() == [live / "model.gguf"]

    def test_a_bundle_missing_part_of_its_model_is_not_listed(self, install, catalogue):
        root = install_bundle(managed_root(install), "tiny-a")
        (root / "model-00002-of-00002.gguf").unlink()

        assert library.models(refresh=True) == []

    def test_a_projector_of_ones_own_belongs_to_a_model_only_when_recorded_beside_it(
            self, install, tmp_path):
        added = library.add_folder(tmp_path / "D")
        model = put(added.path / "mine.gguf", gguf("mine"))
        projector = put(added.path / "mmproj-mine.gguf", gguf("projector"))

        assert library.models(refresh=True)[0].projector is None

        write_state(install, model=str(model), mmproj=str(projector))
        found = library.models(refresh=True)[0]

        assert found.projector == projector and found.files == (model, projector)


class TestIdentity:
    def test_a_bundle_is_its_catalogue_id_wherever_it_is(self, install, tmp_path):
        root = install_bundle(tmp_path / "D", "tiny-c")

        assert library.key_of(root / "model.gguf") == "managed:tiny-c"
        assert library.key_of(root / "mmproj.gguf") == "managed:tiny-c"

        moved = tmp_path / "E" / "tiny-c"
        moved.parent.mkdir()
        root.rename(moved)

        assert library.key_of(moved / "model.gguf") == "managed:tiny-c"

    def test_a_file_of_ones_own_is_its_place_and_a_split_one_its_first_part(self, tmp_path):
        mine = put(tmp_path / "D" / "mine.gguf", gguf("mine"))
        first = put(tmp_path / "D" / "big-00001-of-00002.gguf", gguf("big 1"))
        second = put(tmp_path / "D" / "big-00002-of-00002.gguf", gguf("big 2"))

        assert library.key_of(mine) == "file:" + os.path.normcase(str(mine.resolve()))
        assert library.key_of(second) == library.key_of(first) != library.key_of(mine)
        assert library.key_of(tmp_path / "E" / "mine.gguf") != library.key_of(mine)

    def test_a_folder_named_like_a_bundle_is_not_one(self, tmp_path):
        """By content: a directory being downloaded, moved or set aside holds a
        manifest before it is anything."""
        staged = install_bundle(tmp_path / "D" / mc_llm_paths.MOVING_DIRNAME / "abc",
                                "tiny-c")

        assert library.key_of(staged / "model.gguf").startswith("file:")


# --------------------------------------------------------------------------- #
# The catalogue as models and tiers
# --------------------------------------------------------------------------- #


GIB = 1024**3


class TestTheCatalogueAsModels:
    def test_qwen4s_eight_tiers_are_one_model_smallest_first(self):
        found = {group.group: group for group in library.groups()}
        qwen = found["qwen4-35b-a3b-abliterated"]

        assert qwen.vision and qwen.label.startswith("Qwen4 35B-A3B")
        assert [tier.tier for tier in qwen.tiers] == [
            "UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_M", "UD-Q4_K_XL",
            "UD-Q5_K_XL", "UD-Q8_K_XL"]
        assert [tier.device_bytes for tier in qwen.tiers] == sorted(
            tier.device_bytes for tier in qwen.tiers)
        shared = {tier.tier: tier.shared_bytes for tier in qwen.tiers}
        assert shared["UD-IQ2_XS"] == shared["UD-Q4_K_XL"] == 11520258240
        assert shared["UD-Q5_K_XL"] == shared["UD-Q8_K_XL"] == 0
        assert all(tier.installed is None for tier in qwen.tiers)

    def test_a_model_of_one_tier_is_a_model_still(self):
        found = {group.group: group for group in library.groups()}

        assert [tier.managed_id for tier in found["gemma4-12b-qat-balanced"].tiers] == [
            "gemma4-12b-qat-balanced"]

    @pytest.mark.parametrize("vram, system, wanted", [
        (32 * GIB, False, "qwen4-35b-a3b-ud-q5-k-xl"),
        (30 * GIB, False, "qwen4-35b-a3b-ud-q5-k-xl"),
        (29.9 * GIB, False, "qwen4-35b-a3b-ud-iq4-xs"),
        (22 * GIB, False, "qwen4-35b-a3b-ud-iq4-xs"),
        (20 * GIB, False, "qwen4-35b-a3b-ud-q2-k-xl"),
        (18 * GIB, False, "qwen4-35b-a3b-ud-q2-k-xl"),
        (8 * GIB, False, "qwen4-35b-a3b-ud-iq2-xs"),
        (None, True, "qwen4-35b-a3b-ud-q3-k-xl"),
        (96 * GIB, True, "qwen4-35b-a3b-ud-q3-k-xl"),
    ])
    def test_the_tier_offered_first_on_each_device(self, vram, system, wanted):
        """A card the catalogue recommends for gets that tier; a smaller one the
        largest tier that fits in nine tenths of it, else the smallest -- on a
        20 GiB card UD-Q3_K_XL would fit, but not with room beside it; the
        Intel GPU and the processor, which use the machine's own memory, the
        tier recommended for them."""
        found = library.recommended_tier("qwen4-35b-a3b-abliterated",
                                         vram_bytes=None if vram is None else int(vram),
                                         system=system)

        assert found == wanted

    @pytest.mark.parametrize("group, vram, system, wanted", [
        ("gemma4-26b-a4b", 32 * GIB, False, "gemma4-26b-a4b-balanced-q3kp"),
        ("gemma4-26b-a4b", 24 * GIB, False, "gemma4-26b-a4b-balanced-q3kp"),
        ("gemma4-26b-a4b", 16 * GIB, False, "gemma4-26b-a4b-balanced-q2kp"),
        ("gemma4-26b-a4b", None, True, "gemma4-26b-a4b-balanced-q3kp"),
        ("qwen38-27b-abliterated", 32 * GIB, False, "qwen38-27b-abliterated-q5km"),
        ("qwen38-27b-abliterated", 24 * GIB, False, "qwen38-27b-abliterated-q5km"),
        ("qwen38-27b-abliterated", 22 * GIB, False, "qwen38-27b-abliterated-q4km"),
        ("qwen38-27b-abliterated", None, True, "qwen38-27b-abliterated-q5km"),
    ])
    def test_the_tier_the_catalogue_calls_recommended_is_offered_where_it_fits(
            self, group, vram, system, wanted):
        """Gemma 4 26B's and Qwen 3.8 27B's rows call one tier Recommended, and
        before there were tiers the panel offered each row as the catalogue
        described it: that tier, then, on a card it fits in nine tenths of and
        on the machine's own memory; on a smaller card the largest that does --
        never the first row, which is each one's Quality tier."""
        found = library.recommended_tier(group,
                                         vram_bytes=None if vram is None else int(vram),
                                         system=system)

        assert found == wanted

    @pytest.mark.parametrize("group", ["gemma4-26b-a4b", "qwen38-27b-abliterated",
                                       "qwen4-35b-a3b-abliterated"])
    def test_what_is_offered_on_a_large_card_is_a_tier_its_row_calls_recommended(self, group):
        for found in (library.recommended_tier(group, vram_bytes=32 * GIB),
                      library.recommended_tier(group, system=True)):
            assert "Recommended" in managed.entry(found).role

    def test_a_model_the_catalogue_recommends_nothing_for_offers_its_first_entry(
            self, catalogue):
        """Its first row, which is neither its smallest nor its largest here."""
        document = catalogue_document()
        del document["groups"]
        rows = {row["id"]: row for row in document["models"]}
        document["models"] = [rows["tiny-b"], rows["tiny-a"], rows["tiny-c"], rows["solo"]]
        catalogue.write_text(json.dumps(document), encoding="utf-8")
        managed._registry_cache = None

        assert library.recommended_tier("tiny", vram_bytes=8 * GIB) == "tiny-b"
        assert library.recommended_tier("tiny", vram_bytes=64 * GIB) == "tiny-b"
        assert library.recommended_tier("tiny", system=True) == "tiny-b"

    def test_a_model_the_catalogue_does_not_have_is_refused(self):
        with pytest.raises(library.LibraryError, match="no model called"):
            library.recommended_tier("nothing-of-the-sort", vram_bytes=8 * GIB)

    def test_a_tier_on_disk_is_said_with_where_it_is(self, install, catalogue, tmp_path):
        added = library.add_folder(tmp_path / "D")
        install_bundle(added.path, "tiny-b")

        tiers = {tier.managed_id: tier
                 for tier in next(group for group in library.groups()
                                  if group.group == "tiny").tiers}

        assert tiers["tiny-a"].installed is None
        assert tiers["tiny-b"].installed.folder == added.path
        assert [tier.tier for tier in tiers.values()] == ["A", "B", "C"]
        assert tiers["tiny-a"].shared_bytes == len(TABLE)
        assert tiers["tiny-a"].device_bytes == len(WEIGHTS["A"]) + len(PROJECTOR)
        assert tiers["tiny-a"].download_bytes == (len(WEIGHTS["A"]) + len(TABLE)
                                                  + len(PROJECTOR))
