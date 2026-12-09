"""ffmpeg for llama-server: found, offered, installed from the Setup, named at a start.

llama.cpp b13007 reads a video with ffprobe and ffmpeg run beside itself, and
the release archives this extension installs carry neither (2026-12-09: the
user's "Download ffmpeg from Setup"). On Windows the Setup fetches one pinned
build through the verified downloader and keeps the two programs; elsewhere
the PATH's are used. These tests hold where each is looked for, what the
Setup says, what an install keeps and what it leaves when it fails.
"""

from __future__ import annotations

import io
import zipfile

import pytest

import mc_llm_ffmpeg as ffmpeg


@pytest.fixture
def root(tmp_path, monkeypatch):
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm")
    return tmp_path / "llm"


@pytest.fixture
def nothing_on_path(monkeypatch):
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: None)


def put(folder, names, release="8.1.2"):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"MZ a program")
    if release is not None:
        (folder / ffmpeg.RELEASE_MARKER).write_text(release, encoding="utf-8")
    return folder


def archive_bytes(members: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


TOP = "ffmpeg-8.1.2-essentials_build/"
WHOLE = {TOP + "bin/ffmpeg.exe": b"ffmpeg program", TOP + "bin/ffprobe.exe": b"ffprobe program",
         TOP + "bin/ffplay.exe": b"ffplay program", TOP + "LICENSE": b"GPL v3",
         TOP + "README.txt": b"readme", TOP + "doc/ffmpeg.html": b"<html></html>"}


@pytest.fixture
def downloads(monkeypatch, root):
    """The verified downloader, standing in: it writes the archive it is handed
    where it was asked to, and records what it was asked for."""
    import prompt_master.provisioning.downloader as downloader

    asked = []
    served = {"bytes": archive_bytes(WHOLE), "fail": None}

    def download(component, destination, progress=None, notice=None):
        asked.append((component, destination))
        if served["fail"] is not None:
            raise served["fail"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(served["bytes"])
        if progress:
            progress(len(served["bytes"]), len(served["bytes"]))
        return destination

    monkeypatch.setattr(downloader, "download", download)
    monkeypatch.setattr(ffmpeg, "downloadable", lambda: True)
    return {"asked": asked, "served": served}


class TestWhereItIs:
    def test_with_nothing_anywhere_windows_is_offered_the_download_and_elsewhere_the_package_manager(
            self, root, nothing_on_path, monkeypatch):
        monkeypatch.setattr(ffmpeg, "downloadable", lambda: True)
        found = ffmpeg.find()
        assert found.state == ffmpeg.MISSING and not found.ready
        said = ffmpeg.status()
        assert said["offer_install"] is True and "one download of 110 MB" in said["message"]
        assert "Setup" in ffmpeg.missing_sentence()
        monkeypatch.setattr(ffmpeg, "downloadable", lambda: False)
        assert ffmpeg.find().state == ffmpeg.UNAVAILABLE
        said = ffmpeg.status()
        assert said["offer_install"] is False and "package manager" in said["message"]
        assert "package manager" in ffmpeg.missing_sentence()

    def test_both_programs_from_one_folder_on_the_path_are_used_from_there(self, root, tmp_path,
                                                                          monkeypatch):
        folder = put(tmp_path / "usr" / "bin", ["ffmpeg", "ffprobe"], release=None)
        monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: str(folder / name.removesuffix(".exe")))
        found = ffmpeg.find()
        assert (found.state, found.directory) == (ffmpeg.ON_PATH, folder.resolve()) and found.ready
        assert "on the PATH" in ffmpeg.status()["message"]

    def test_two_programs_from_two_folders_are_no_pair(self, root, tmp_path, monkeypatch):
        one = put(tmp_path / "one", ["ffmpeg"], release=None)
        two = put(tmp_path / "two", ["ffprobe"], release=None)
        places = {"ffmpeg": one / "ffmpeg", "ffprobe": two / "ffprobe"}
        monkeypatch.setattr(ffmpeg.shutil, "which",
                            lambda name: str(places[name.removesuffix(".exe")]))
        monkeypatch.setattr(ffmpeg, "downloadable", lambda: True)
        assert ffmpeg.on_path() is None and ffmpeg.find().state == ffmpeg.MISSING

    def test_half_a_pair_on_the_path_is_none(self, root, tmp_path, monkeypatch):
        folder = put(tmp_path / "bin", ["ffmpeg"], release=None)
        monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: str(folder / "ffmpeg")
                            if name.removesuffix(".exe") == "ffmpeg" else None)
        monkeypatch.setattr(ffmpeg, "downloadable", lambda: False)
        assert ffmpeg.on_path() is None and ffmpeg.find().state == ffmpeg.UNAVAILABLE

    def test_the_setups_folder_counts_with_its_marker_and_both_programs(self, root, nothing_on_path):
        folder = ffmpeg.directory()
        assert folder == root / ffmpeg.DIRNAME
        put(folder, ["ffmpeg.exe"])
        assert ffmpeg.installed() is None
        put(folder, ["ffprobe.exe"])
        assert ffmpeg.installed() == folder
        (folder / "ffprobe.exe").write_bytes(b"")
        assert ffmpeg.installed() is None, "an empty program is no program"
        (folder / "ffprobe.exe").write_bytes(b"MZ")
        (folder / ffmpeg.RELEASE_MARKER).write_text("  ", encoding="utf-8")
        assert ffmpeg.installed() is None
        (folder / ffmpeg.RELEASE_MARKER).unlink()
        assert ffmpeg.installed() is None, "a folder without the marker is not this module's"

    def test_a_folder_with_the_bare_names_is_whole_too(self, root, nothing_on_path):
        folder = put(ffmpeg.directory(), ["ffmpeg", "ffprobe"])
        assert ffmpeg.installed() == folder

    def test_the_setups_install_comes_before_the_path(self, root, tmp_path, monkeypatch):
        put(ffmpeg.directory(), ["ffmpeg.exe", "ffprobe.exe"], release="8.1.2")
        other = put(tmp_path / "usr" / "bin", ["ffmpeg", "ffprobe"], release=None)
        monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: str(other / name.removesuffix(".exe")))
        found = ffmpeg.find()
        assert (found.state, found.directory, found.release) == (
            ffmpeg.INSTALLED, ffmpeg.directory(), "8.1.2")
        assert ffmpeg.status()["message"] == "ffmpeg 8.1.2 is installed for llama.cpp."


class TestTheStartFlag:
    HELP = "--video-ffmpeg-dir DIR   folder with ffmpeg and ffprobe"

    def test_a_build_that_lists_the_flag_is_given_the_setups_folder(self, root, nothing_on_path):
        folder = put(ffmpeg.directory(), ["ffmpeg.exe", "ffprobe.exe"])
        assert ffmpeg.launch_flags(self.HELP) == ["--video-ffmpeg-dir", str(folder)]

    def test_a_build_without_the_flag_is_given_nothing(self, root, nothing_on_path):
        put(ffmpeg.directory(), ["ffmpeg.exe", "ffprobe.exe"])
        assert ffmpeg.launch_flags("--mmproj FILE") == []
        assert ffmpeg.launch_flags("") == []

    def test_ffmpeg_on_the_path_is_found_without_being_named(self, root, tmp_path, monkeypatch):
        other = put(tmp_path / "usr" / "bin", ["ffmpeg", "ffprobe"], release=None)
        monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: str(other / name.removesuffix(".exe")))
        assert ffmpeg.find().ready and ffmpeg.launch_flags(self.HELP) == []


class TestInstalling:
    def test_the_pin_is_one_archive_by_its_size_and_digest(self):
        pinned = ffmpeg.component()
        assert pinned.url == ffmpeg.URL and pinned.url.endswith("/" + ffmpeg.ARCHIVE)
        assert pinned.url.startswith("https://github.com/GyanD/codexffmpeg/releases/download/8.1.2/")
        assert (pinned.size, pinned.sha256) == (ffmpeg.ARCHIVE_BYTES, ffmpeg.ARCHIVE_SHA256)
        assert len(pinned.sha256) == 64 and int(pinned.sha256, 16) > 0
        assert pinned.destination == f"cache/downloads/{ffmpeg.ARCHIVE}"

    def test_the_pinned_build_is_fetched_verified_and_only_its_programs_and_texts_kept(
            self, root, downloads, nothing_on_path):
        said, ticks = [], []
        folder = ffmpeg.install(on_status=said.append, on_progress=ticks.append)
        assert folder == ffmpeg.directory()
        assert sorted(path.name for path in folder.iterdir()) == [
            ffmpeg.RELEASE_MARKER, "LICENSE", "README.txt", "ffmpeg.exe", "ffprobe.exe"]
        assert (folder / "ffmpeg.exe").read_bytes() == b"ffmpeg program"
        assert (folder / "LICENSE").read_bytes() == b"GPL v3"
        (component, destination), = downloads["asked"]
        assert component == ffmpeg.component()
        assert destination == (root / "cache" / "downloads" / ffmpeg.ARCHIVE).resolve()
        assert not destination.exists(), "the archive is removed once the folder is in place"
        assert not (root / f".{ffmpeg.DIRNAME}.incoming").exists()
        assert ticks[-1] == 1.0 and ticks == sorted(ticks)
        assert said == ["Downloading ffmpeg 8.1.2…", "Unpacking ffmpeg…"]
        assert ffmpeg.find().state == ffmpeg.INSTALLED and not ffmpeg.installing()

    def test_an_archive_without_ffprobe_installs_nothing_and_leaves_what_was_there(
            self, root, downloads, nothing_on_path):
        before = put(ffmpeg.directory(), ["ffmpeg.exe", "ffprobe.exe"], release="8.0")
        downloads["served"]["bytes"] = archive_bytes(
            {name: data for name, data in WHOLE.items() if "ffprobe" not in name})
        with pytest.raises(ffmpeg.FfmpegError, match="no ffprobe.exe"):
            ffmpeg.install()
        assert ffmpeg.installed() == before
        assert (before / ffmpeg.RELEASE_MARKER).read_text(encoding="utf-8") == "8.0"
        assert not (root / f".{ffmpeg.DIRNAME}.incoming").exists()
        assert not ffmpeg.installing()

    def test_a_failed_download_installs_nothing_and_another_may_be_tried(self, root, downloads,
                                                                        nothing_on_path):
        downloads["served"]["fail"] = OSError("the connection dropped")
        with pytest.raises(OSError):
            ffmpeg.install()
        assert ffmpeg.installed() is None and not ffmpeg.installing()
        downloads["served"]["fail"] = None
        assert ffmpeg.install() == ffmpeg.directory()

    def test_one_install_at_a_time(self, root, downloads, monkeypatch):
        monkeypatch.setattr(ffmpeg, "_installing", True)
        with pytest.raises(ffmpeg.FfmpegError, match="already being installed"):
            ffmpeg.install()
        assert downloads["asked"] == []

    def test_off_windows_nothing_is_downloaded(self, root, monkeypatch):
        import prompt_master.provisioning.downloader as downloader

        monkeypatch.setattr(ffmpeg, "downloadable", lambda: False)
        monkeypatch.setattr(downloader, "download", lambda *a, **k: pytest.fail("downloaded"))
        with pytest.raises(ffmpeg.FfmpegError, match="Windows x64"):
            ffmpeg.install()

    def test_a_program_anywhere_but_bin_is_not_taken_even_after_bins(self, root, downloads,
                                                                     nothing_on_path):
        downloads["served"]["bytes"] = archive_bytes({
            TOP + "bin/ffmpeg.exe": b"from bin", TOP + "bin/ffprobe.exe": b"probe from bin",
            TOP + "doc/ffmpeg.exe": b"a doc's", TOP + "ffprobe.exe": b"loose"})
        folder = ffmpeg.install()
        assert (folder / "ffmpeg.exe").read_bytes() == b"from bin"
        assert (folder / "ffprobe.exe").read_bytes() == b"probe from bin"

    def test_only_the_bin_folders_programs_and_the_top_folders_texts_are_taken(
            self, root, downloads, nothing_on_path, tmp_path):
        downloads["served"]["bytes"] = archive_bytes({
            "ffmpeg.exe": b"loose", TOP + "bin/ffmpeg.exe": b"from bin",
            TOP + "bin/ffprobe.exe": b"probe", TOP + "doc/LICENSE": b"not this one",
            TOP + "LICENSE": b"this one", "../../outside/LICENSE": b"escaped",
            TOP + "bin/README.txt": b"not this either"})
        folder = ffmpeg.install()
        assert (folder / "ffmpeg.exe").read_bytes() == b"from bin"
        assert (folder / "LICENSE").read_bytes() == b"this one"
        assert not (folder / "README.txt").exists()
        assert not (tmp_path / "outside").exists()
