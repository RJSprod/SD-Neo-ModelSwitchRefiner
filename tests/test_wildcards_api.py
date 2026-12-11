"""The wildcards folder's manager: names, the operations, and the routes.

Every test works in a folder of its own (``root``: ``mc_wildcards.FOLDER`` pointed at
``tmp_path``); the checkout's ``wildcards/`` is the user's, and the host's data guard
in ``conftest.py`` fails a test that writes there. The routes are checked twice: by
how FastAPI reads a handler (its annotations resolved against the module, as
FastAPI resolves them; a stand-in FastAPI where this container has none) and, where
FastAPI is installed, on a real app through its own request parsing.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import random
import sys
import types
import typing
from pathlib import Path

import pytest

import mc_wildcards
import mc_wildcards_api as api

ORIGIN = {"host": "testserver", "origin": "http://testserver"}


@pytest.fixture
def root(tmp_path, monkeypatch):
    folder = tmp_path / "wildcards"
    folder.mkdir()
    monkeypatch.setattr(mc_wildcards, "FOLDER", folder)
    mc_wildcards.refresh()
    yield folder
    mc_wildcards.refresh()


def put(root: Path, name: str, data) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def refused(call, *args, **kwargs) -> api.Refused:
    with pytest.raises(api.Refused) as caught:
        call(*args, **kwargs)
    return caught.value


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #


class TestNames:
    @pytest.mark.parametrize("typed, name", [
        ("colors", "colors"),
        ("colors.txt", "colors"),
        ("Colors.TXT", "Colors"),
        ("people/names", "people/names"),
        ("people\\names", "people/names"),
        ("hair (long)", "hair (long)"),
        ("été", "été"),
        ("東京", "東京"),
        ("a-b_c.d", "a-b_c.d"),
        ("_lead", "_lead"),
        ("two words/and more", "two words/and more"),
    ])
    def test_a_name_the_page_may_make(self, typed, name):
        assert api.check_name(typed) == name

    @pytest.mark.parametrize("typed", [
        "", "   ", ".txt", " lead", "trail ", "/root", "end/", "a//b", "a/../b", "..",
        "a..b", "x__y", "end_", ".hidden/x", "x/.y", "dot.", "con", "x/COM1.txt", "lpt9",
        "a*b", "a?b", "a|b", "a{b}", "a$b", "a#b", "a:b", 'a"b', "a,b", "a<b",
        "x" * 201, "y" * 101, "/".join(["d"] * 9), "folder /x",
    ])
    def test_a_name_the_page_may_not_make(self, typed):
        refusal = refused(api.check_name, typed)
        assert refusal.status == 400 and refusal.code == "name"
        assert refusal.message.endswith(".")

    def test_a_name_holding_a_bracket_is_reached_only_by_a_pattern(self, root):
        """The engine's name stops at ``(``, as Dynamic Prompts' does
        (``__name(var=value)__``): such a file is listed as not callable by name."""
        put(root, "hair (long).txt", "braids\n")
        (entry,) = api.listing()["files"]
        assert entry["callable"] is False
        assert mc_wildcards.expand("__hair (long)__", 1) == "__hair (long)__"
        assert mc_wildcards.expand("__hair*__", 1) == "braids"


# --------------------------------------------------------------------------- #
# Listing and reading
# --------------------------------------------------------------------------- #


class TestTheList:
    def test_every_wildcard_file_as_the_engine_reads_the_folder(self, root):
        put(root, "Zeta.txt", "z\n")
        put(root, "alpha.txt", "a\nb\nb\n# note\n\n")
        put(root, "people/names.txt", "Ada\nGrace\n")
        put(root, ".hidden/secret.txt", "nope\n")
        put(root, "README.md", "not a wildcard\n")
        put(root, "shout.TXT", "no\n")
        answer = api.listing()
        assert answer["ok"] is True and answer["found"] is True
        assert [entry["name"] for entry in answer["files"]] == ["alpha", "people/names", "Zeta"]
        alpha = answer["files"][0]
        assert (alpha["lines"], alpha["distinct"]) == (3, 2)
        assert alpha["size"] == len("a\nb\nb\n# note\n\n")
        assert alpha["callable"] is True and alpha["version"].isdigit()
        assert answer["count"] == 3

    def test_an_answer_never_carries_a_path(self, root):
        put(root, "colors.txt", "red\n")
        assert str(root) not in repr(api.listing())
        assert str(root) not in repr(api.read("colors"))
        assert "folder" in api.listing() and "/" not in api.listing()["folder"]

    def test_no_folder_is_an_empty_list(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mc_wildcards, "FOLDER", tmp_path / "none")
        answer = api.listing()
        assert answer["found"] is False and answer["files"] == []


class TestReadingAFile:
    def test_its_text_and_its_counts_are_the_engines(self, root):
        path = put(root, "colors.txt", "red\r\nblue\r\n  green  \nblue\n# skip\n\nteal")
        file = api.read("colors")["file"]
        assert file["text"] == "red\r\nblue\r\n  green  \nblue\n# skip\n\nteal"
        assert file["lines"] == len(mc_wildcards._lines(path)) == 5
        assert file["distinct"] == len(set(mc_wildcards._lines(path))) == 4
        assert file["repeated"] == [{"text": "blue", "count": 2}]
        assert file["repeated_total"] == 1
        assert file["undecodable"] is False and file["too_large"] is False
        assert file["inside"] is True

    def test_dynamic_prompts_syntax_is_named_with_its_line_numbers(self, root):
        put(root, "other.txt", "x\n")
        put(root, "mixed.txt", "plain\n{a|b} cat\n${var=x}\n%{wrap $$ it}\n{alone}\n"
                               "__nope__ cat\n__other__ fine\n# {not a line}\n")
        warnings = {entry["kind"]: entry for entry in api.read("mixed")["file"]["warnings"]}
        assert warnings["choice"]["lines"] == [2]
        assert warnings["variable"]["lines"] == [3]
        assert warnings["wrap"]["lines"] == [4]
        assert warnings["braces"]["lines"] == [5]
        assert warnings["nothing"]["lines"] == [6]
        assert set(warnings) == {"choice", "variable", "wrap", "braces", "nothing"}
        assert all(entry["message"].endswith(".") for entry in warnings.values())

    def test_bytes_that_are_not_utf8_are_left_out_and_said(self, root):
        put(root, "bad.txt", b"ok\n\xff\xfebroken\nfine\n")
        file = api.read("bad")["file"]
        assert file["undecodable"] is True and file["text"] == "ok\nbroken\nfine\n"
        assert file["lines"] == 3

    def test_a_byte_order_mark_is_part_of_the_first_line_as_the_engine_reads_it(self, root):
        path = put(root, "bom.txt", "\ufeffzeta\nalpha\n".encode("utf-8"))
        file = api.read("bom")["file"]
        assert file["text"].startswith("\ufeffzeta")
        assert mc_wildcards._lines(path)[0] == "\ufeffzeta"

    def test_a_file_too_large_to_show_is_described_and_not_sent(self, root):
        put(root, "huge.txt", b"line\n" * (api.MAX_FILE_BYTES // 5 + 10))
        file = api.read("huge")["file"]
        assert file["too_large"] is True and file["text"] is None
        assert file["lines"] == api.MAX_FILE_BYTES // 5 + 10

    def test_a_name_the_folder_does_not_hold(self, root):
        refusal = refused(api.read, "nothing")
        assert (refusal.status, refusal.code) == (404, "missing")
        refusal = refused(api.read, "../" + root.name + "/x")
        assert refusal.status == 404

    def test_a_file_through_a_link_is_read_and_said_to_be_outside(self, root, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        put(elsewhere, "far.txt", "away\n")
        os.symlink(elsewhere, root / "linked", target_is_directory=True)
        file = api.read("linked/far")["file"]
        assert file["text"] == "away\n" and file["inside"] is False


# --------------------------------------------------------------------------- #
# Writing, deleting, renaming
# --------------------------------------------------------------------------- #


class TestWriting:
    def test_a_new_file_is_made_with_every_line_break_a_newline(self, root):
        answer = api.write({"name": "people/jobs", "text": "painter\r\nbaker\rpilot\n",
                            "create": True})
        assert answer["created"] is True and answer["file"]["name"] == "people/jobs"
        assert (root / "people" / "jobs.txt").read_bytes() == b"painter\nbaker\npilot\n"
        assert answer["file"]["lines"] == 3
        assert mc_wildcards.values("people/jobs") == ["baker", "painter", "pilot"]

    def test_utf8_is_what_is_written(self, root):
        api.write({"name": "cities", "text": "Zürich\n東京\n", "create": True})
        assert (root / "cities.txt").read_bytes() == "Zürich\n東京\n".encode("utf-8")

    def test_a_new_file_never_goes_over_one_that_is_there(self, root):
        put(root, "colors.txt", "red\n")
        refusal = refused(api.write, {"name": "colors", "text": "", "create": True})
        assert (refusal.status, refusal.code) == (409, "exists")
        assert (root / "colors.txt").read_text() == "red\n"

    def test_a_save_replaces_the_text_and_the_engine_draws_from_it_at_once(self, root):
        put(root, "colors.txt", "red\n")
        assert mc_wildcards.expand("__colors__", 1) == "red"
        version = api.read("colors")["file"]["version"]
        answer = api.write({"name": "colors", "text": "blue\n", "version": version})
        assert answer["created"] is False and answer["file"]["text"] == "blue\n"
        assert mc_wildcards.expand("__colors__", 1) == "blue"
        assert not [entry for entry in root.iterdir() if entry.suffix == ".tmp"]

    def test_a_save_over_a_file_changed_on_disk_since_it_was_opened(self, root):
        path = put(root, "colors.txt", "red\n")
        version = api.read("colors")["file"]["version"]
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000_000))
        refusal = refused(api.write, {"name": "colors", "text": "blue\n", "version": version})
        assert (refusal.status, refusal.code) == (409, "changed")
        assert path.read_text() == "red\n"
        api.write({"name": "colors", "text": "blue\n"})  # Save anyway: no version
        assert path.read_text() == "blue\n"

    def test_a_save_of_a_file_that_is_not_there(self, root):
        refusal = refused(api.write, {"name": "gone", "text": "x"})
        assert (refusal.status, refusal.code) == (404, "missing")
        assert not (root / "gone.txt").exists()

    def test_more_than_two_megabytes_is_refused(self, root):
        refusal = refused(api.write, {"name": "big", "text": "x" * (api.MAX_FILE_BYTES + 1),
                                      "create": True})
        assert (refusal.status, refusal.code) == (413, "large")
        assert not (root / "big.txt").exists()

    @pytest.mark.parametrize("name", ["../escape", "a/../../escape", "/etc/x", "..\\escape"])
    def test_a_name_never_leads_out_of_the_folder(self, root, tmp_path, name):
        refusal = refused(api.write, {"name": name, "text": "x", "create": True})
        assert refusal.status == 400
        assert not (tmp_path / "escape.txt").exists()

    def test_nor_does_a_link_inside_it(self, root, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        os.symlink(elsewhere, root / "linked", target_is_directory=True)
        refusal = refused(api.write, {"name": "linked/new", "text": "x", "create": True})
        assert (refusal.status, refusal.code) == (403, "outside")
        assert list(elsewhere.iterdir()) == []
        put(elsewhere, "far.txt", "away\n")
        refusal = refused(api.write, {"name": "linked/far", "text": "changed"})
        assert refusal.code == "outside" and (elsewhere / "far.txt").read_text() == "away\n"

    def test_what_is_not_a_save(self, root):
        assert refused(api.write, ["not", "a", "mapping"]).status == 400
        assert refused(api.write, {"name": "x", "text": 12, "create": True}).status == 400


class TestDeleting:
    def test_a_file_goes_and_so_do_the_folders_it_leaves_empty(self, root):
        put(root, "deep/er/kangles.txt", "x\n")
        put(root, "deep/other.txt", "y\n")
        api.delete({"name": "deep/er/kangles"})
        assert not (root / "deep" / "er").exists() and (root / "deep" / "other.txt").exists()
        api.delete({"name": "deep/other"})
        assert not (root / "deep").exists() and root.is_dir()

    def test_a_folder_holding_anything_else_stays(self, root):
        put(root, "notes/a.txt", "x\n")
        put(root, "notes/readme.md", "mine\n")
        api.delete({"name": "notes/a"})
        assert (root / "notes" / "readme.md").exists()

    def test_what_the_folder_does_not_hold(self, root):
        assert refused(api.delete, {"name": "nothing"}).code == "missing"

    def test_never_through_a_link(self, root, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        put(elsewhere, "far.txt", "away\n")
        os.symlink(elsewhere, root / "linked", target_is_directory=True)
        assert refused(api.delete, {"name": "linked/far"}).code == "outside"
        assert (elsewhere / "far.txt").exists()


class TestRenaming:
    def test_to_another_name_and_into_a_folder(self, root):
        put(root, "colors.txt", "red\n")
        answer = api.rename({"name": "colors", "to": "palette/warm"})
        assert answer["name"] == "palette/warm"
        assert (root / "palette" / "warm.txt").read_text() == "red\n"
        assert not (root / "colors.txt").exists()
        assert mc_wildcards.values("palette/warm") == ["red"]

    def test_out_of_a_folder_it_leaves_empty(self, root):
        put(root, "palette/warm.txt", "red\n")
        api.rename({"name": "palette/warm", "to": "warm"})
        assert (root / "warm.txt").exists() and not (root / "palette").exists()

    def test_never_over_another_file(self, root):
        put(root, "a.txt", "a\n")
        put(root, "b.txt", "b\n")
        assert refused(api.rename, {"name": "a", "to": "b"}).code == "exists"
        assert (root / "a.txt").read_text() == "a\n" and (root / "b.txt").read_text() == "b\n"

    def test_the_same_name_changes_nothing(self, root):
        put(root, "a.txt", "a\n")
        assert api.rename({"name": "a", "to": "a"})["name"] == "a"
        assert (root / "a.txt").exists()

    def test_a_new_name_is_checked_as_a_new_files_is(self, root):
        put(root, "a.txt", "a\n")
        assert refused(api.rename, {"name": "a", "to": "../out"}).code == "name"
        assert refused(api.rename, {"name": "missing", "to": "b"}).code == "missing"


# --------------------------------------------------------------------------- #
# Upload, refresh, import, try
# --------------------------------------------------------------------------- #


class TestUploading:
    def test_new_files_are_added_byte_for_byte(self, root):
        crlf = b"light\r\ndark\r\n"
        bom = "\ufeffzeta\nalpha\n".encode("utf-8")
        answer = api.upload([("shade.txt", crlf), ("bom.txt", bom)])
        assert (answer["added"], answer["refused"]) == (2, 0)
        assert (root / "shade.txt").read_bytes() == crlf
        assert (root / "bom.txt").read_bytes() == bom
        assert mc_wildcards.values("shade") == ["dark", "light"]

    def test_a_name_that_is_there_is_left_unless_replace_is_asked(self, root):
        put(root, "colors.txt", "red\n")
        answer = api.upload([("colors.txt", b"blue\n"), ("new.txt", b"x\n")])
        results = {entry["name"]: entry["result"] for entry in answer["files"]}
        assert results == {"colors": "exists", "new": "added"}
        assert (root / "colors.txt").read_text() == "red\n"
        answer = api.upload([("colors.txt", b"blue\n")], replace=True)
        assert answer["files"][0]["result"] == "replaced" and answer["replaced"] == 1
        assert (root / "colors.txt").read_text() == "blue\n"

    def test_each_file_that_cannot_go_says_why(self, root):
        answer = api.upload([
            ("notes.md", b"x\n"),
            ("a__b.txt", b"x\n"),
            ("big.txt", b"x" * (api.MAX_FILE_BYTES + 1)),
            ("twice.txt", b"1\n"),
            ("TWICE.txt", b"2\n"),
            ("C:\\Users\\someone\\fine.txt", b"ok\n"),
        ])
        by_file = {entry["file"]: entry for entry in answer["files"]}
        assert by_file["notes.md"]["result"] == "refused"
        assert by_file["a__b.txt"]["result"] == "refused"
        assert by_file["big.txt"]["result"] == "refused"
        assert by_file["twice.txt"]["result"] == "added"
        assert by_file["TWICE.txt"]["result"] == "refused"
        assert by_file["fine.txt"]["result"] == "added"
        assert all(entry["reason"] for entry in answer["files"] if entry["result"] == "refused")
        assert sorted(path.name for path in root.iterdir()) == ["fine.txt", "twice.txt"]

    def test_an_upload_too_large_or_empty_is_refused_whole(self, root):
        assert refused(api.upload, []).status == 400
        many = [(f"f{n}.txt", b"x") for n in range(api.MAX_UPLOAD_FILES + 1)]
        assert refused(api.upload, many).status == 413
        heavy = [(f"h{n}.txt", b"x" * api.MAX_FILE_BYTES) for n in range(9)]
        assert refused(api.upload, heavy).status == 413
        assert list(root.iterdir()) == []


class TestRefreshing:
    def test_the_engine_forgets_what_it_read_and_the_list_comes_back(self, root, monkeypatch):
        put(root, "a.txt", "x\n")
        forgot = []
        monkeypatch.setattr(mc_wildcards, "refresh", lambda: forgot.append(True))
        answer = api.refresh()
        assert forgot == [True] and [entry["name"] for entry in answer["files"]] == ["a"]


class TestImportingFromDynamicPrompts:
    @pytest.fixture
    def theirs(self, tmp_path):
        folder = tmp_path / "sd-dynamic-prompts" / "wildcards"
        put(folder, "colors.txt", "red\nblue\n")
        put(folder, "people/names.txt", "Ada\n")
        put(folder, "odd__name, with comma.txt", "kept as it was\n")
        put(folder, "same.txt", "same\n")
        put(folder, "clash.txt", "theirs\n")
        put(folder, ".git/hidden.txt", "no\n")
        put(folder, "collections.yaml", "a: [1]\n")
        put(folder, "more/structured.json", "{}\n")
        return folder

    def test_every_txt_file_with_its_folders_and_its_name(self, root, theirs):
        put(root, "same.txt", "same\n")
        put(root, "clash.txt", "mine\n")
        answer = api.import_dynamic_prompts(source=theirs)
        assert answer["found"] is True and answer["same_folder"] is False
        assert (answer["copied"], answer["same"], answer["different"]) == (3, 1, 1)
        assert answer["others"] == 2 and answer["failed"] == 0
        assert (root / "people" / "names.txt").read_text() == "Ada\n"
        assert (root / "odd__name, with comma.txt").read_text() == "kept as it was\n"
        assert (root / "clash.txt").read_text() == "mine\n"
        assert not (root / ".git").exists()
        # The prompts that called them there call them here.
        assert mc_wildcards.values("people/names") == ["Ada"]

    def test_a_second_import_copies_nothing(self, root, theirs):
        api.import_dynamic_prompts(source=theirs)
        again = api.import_dynamic_prompts(source=theirs)
        assert again["copied"] == 0 and again["same"] == 5

    def test_no_folder_found(self, root, tmp_path):
        answer = api.import_dynamic_prompts(source=tmp_path / "missing")
        assert answer["found"] is False and answer["copied"] == 0

    def test_its_folder_is_this_one(self, root):
        answer = api.import_dynamic_prompts(source=root)
        assert answer["same_folder"] is True and answer["copied"] == 0

    def test_where_dynamic_prompts_kept_its_wildcards(self, tmp_path, monkeypatch):
        import modules

        extension = tmp_path / "exts" / "sd-dynamic-prompts-main"
        (extension / "wildcards").mkdir(parents=True)
        found = types.SimpleNamespace(
            extensions=[types.SimpleNamespace(name="sd-dynamic-prompts-main", path=str(extension))],
            active=lambda: [])
        monkeypatch.setitem(sys.modules, "modules.extensions", found)
        monkeypatch.setattr(modules, "extensions", found, raising=False)
        # A disabled extension's folder is still where its files are.
        assert api.dynamic_prompts_folder(types.SimpleNamespace()) == extension / "wildcards"
        # Its own setting, where one is stored, first; relative to the data folder.
        named = tmp_path / "data" / "my wildcards"
        named.mkdir(parents=True)
        monkeypatch.setattr(api.mc_gallery_quadrant, "data_directory", lambda: tmp_path / "data")
        opts = types.SimpleNamespace(wildcard_dir="my wildcards")
        assert api.dynamic_prompts_folder(opts) == named
        # Nothing there at all.
        found.extensions = []
        assert api.dynamic_prompts_folder(types.SimpleNamespace(wildcard_dir=str(tmp_path / "no"))) is None


class TestTrying:
    def test_picture_i_draws_from_seed_plus_i(self, root):
        put(root, "colors.txt", "red\nblue\ngreen\nteal\n")
        put(root, "animal.txt", "cat\ndog\nowl\n")
        answer = api.try_out({"template": "a __colors__ __animal__", "seed": 70, "count": 5})
        expected = mc_wildcards.Library().fill(["a __colors__ __animal__"] * 5, range(70, 75))
        assert [picture["seed"] for picture in answer["pictures"]] == [70, 71, 72, 73, 74]
        assert [picture["text"] for picture in answer["pictures"]] == expected
        assert answer["names"] == ["colors", "animal"] and answer["missing"] == []

    def test_a_name_alone_tries_that_wildcard(self, root):
        put(root, "colors.txt", "red\nblue\n")
        answer = api.try_out({"name": "colors", "seed": 3})
        assert answer["template"] == "__colors__" and len(answer["pictures"]) == 1
        assert answer["pictures"][0]["text"] in ("red", "blue")

    def test_how_many_is_one_to_ten(self, root):
        put(root, "colors.txt", "red\n")
        assert len(api.try_out({"name": "colors", "seed": 1, "count": 99})["pictures"]) == 10
        assert len(api.try_out({"name": "colors", "seed": 1, "count": 0})["pictures"]) == 1

    def test_no_seed_is_a_random_one_that_the_answer_says(self, root, monkeypatch):
        put(root, "colors.txt", "red\nblue\n")
        monkeypatch.setattr(random, "randrange", lambda stop: 4242)
        for seed in (None, "", -1, "-1"):
            answer = api.try_out({"name": "colors", "seed": seed})
            assert answer["seed"] == 4242 and answer["pictures"][0]["seed"] == 4242

    def test_a_wildcard_with_no_lines_is_named(self, root):
        answer = api.try_out({"template": "__nope__ and __nope__", "seed": 1})
        assert answer["missing"] == ["nope"] and answer["pictures"][0]["text"] == "__nope__ and __nope__"

    def test_what_cannot_be_tried(self, root):
        assert refused(api.try_out, {"template": "  "}).status == 400
        assert refused(api.try_out, {"name": "x", "seed": "abc"}).status == 400
        assert refused(api.try_out, {"template": "x" * (api.MAX_TEMPLATE + 1)}).status == 413


# --------------------------------------------------------------------------- #
# The routes
# --------------------------------------------------------------------------- #


class TestHandling:
    def test_a_post_from_anywhere_but_this_page_is_refused(self, root, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            status, body = api.handle(api.write, {"host": "testserver"},
                                      payload={"name": "x", "text": "", "create": True})
            assert (status, body["code"]) == (403, "origin")
            status, _ = api.handle(api.write, {"host": "testserver", "origin": "http://evil.example"},
                                   payload={"name": "x", "text": "", "create": True})
            assert status == 403
        assert not (root / "x.txt").exists()
        assert any("did not come from this WebUI" in record.getMessage() for record in caplog.records)
        status, body = api.handle(api.write, ORIGIN, payload={"name": "x", "text": "", "create": True})
        assert status == 200 and body["ok"] is True and (root / "x.txt").exists()

    def test_a_refusal_is_its_status_and_a_sentence_in_the_log_with_no_name(self, root, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            status, body = api.handle(api.read, check_origin=False, name="secret-name")
        assert (status, body["code"]) == (404, "missing") and body["ok"] is False
        lines = [record.getMessage() for record in caplog.records]
        assert any("wildcards manager showed" in line for line in lines)
        assert not any("secret-name" in line for line in lines)

    def test_a_failure_is_its_kind_in_the_log_and_never_its_words(self, root, caplog):
        def broken(**_kwargs):
            raise PermissionError(13, "Permission denied", str(root / "private-name.txt"))

        with caplog.at_level(logging.INFO, logger="model_chain"):
            status, body = api.handle(broken, ORIGIN)
        assert status == 500 and body["code"] == "failed"
        lines = [record.getMessage() for record in caplog.records]
        assert any("PermissionError: Permission denied" in line for line in lines)
        assert not any("private-name" in line or str(root) in line for line in lines)

    def test_success_logs_counts_and_never_a_name(self, root, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            api.write({"name": "secret-name", "text": "line one\nline two\n", "create": True})
            api.rename({"name": "secret-name", "to": "other-secret"})
            api.upload([("upload-secret.txt", b"x\n")])
            api.delete({"name": "other-secret"})
        lines = " | ".join(record.getMessage() for record in caplog.records)
        assert "made (2 lines)" in lines and "renamed" in lines and "deleted" in lines
        assert "1 added" in lines
        assert "secret" not in lines and "line one" not in lines


class _App:
    def __init__(self):
        self.routes, self.handlers = [], {}

    def add_api_route(self, path, handler, methods):
        self.handlers[path] = (handler, tuple(methods))
        self.routes.append(types.SimpleNamespace(path=path))


class TestTheRoutesAsFastAPIReadsThem:
    def test_without_fastapi_or_an_app_nothing_is_registered(self, monkeypatch):
        assert api.install(None, None) is False
        monkeypatch.setattr(api, "Request", None)
        assert api.install(None, _App()) is False

    def test_every_handler_is_a_plain_function_whose_annotations_resolve_where_fastapi_looks(self):
        """FastAPI evaluates a postponed annotation against the handler's module
        globals (the Gallery Quadrant's 422). A plain ``def`` runs in Starlette's
        threadpool, so reading or writing a large file holds no other request.
        Where this container has no FastAPI a stand-in carries the names."""
        stubbed = []
        try:
            import fastapi  # noqa: F401
        except Exception:
            fastapi = types.ModuleType("fastapi")
            fastapi.Request = type("Request", (), {})
            fastapi.UploadFile = type("UploadFile", (), {})
            fastapi.File = lambda default=None: ("File", default)
            fastapi.Form = lambda default=None: ("Form", default)
            responses = types.ModuleType("fastapi.responses")
            responses.JSONResponse = type("JSONResponse", (), {})
            fastapi.responses = responses
            for name, module in (("fastapi", fastapi), ("fastapi.responses", responses)):
                stubbed.append(name)
                sys.modules[name] = module
            importlib.reload(api)
        try:
            app = _App()
            assert api.install(None, app) is True
            assert set(app.handlers) == set(api.ROUTES.values())
            assert app.handlers[api.ROUTES["list"]][1] == ("GET",)
            assert app.handlers[api.ROUTES["file"]][1] == ("GET",)
            for path, (handler, methods) in app.handlers.items():
                if path not in (api.ROUTES["list"], api.ROUTES["file"]):
                    assert methods == ("POST",), path
                assert not inspect.iscoroutinefunction(handler), path
                hints = typing.get_type_hints(handler)
                assert hints["request"] is sys.modules["fastapi"].Request, path
            upload = typing.get_type_hints(app.handlers[api.ROUTES["upload"]][0])
            assert sys.modules["fastapi"].UploadFile in typing.get_args(typing.get_args(upload["files"])[0])
            write = typing.get_type_hints(app.handlers[api.ROUTES["write"]][0])
            assert dict in typing.get_args(write["payload"])
            # Again on a reload of the UI: nothing twice.
            assert api.install(None, app) is True and len(app.routes) == len(api.ROUTES)
        finally:
            if stubbed:
                for name in stubbed:
                    sys.modules.pop(name, None)
                importlib.reload(api)
                assert api.Request is None

    def test_a_host_without_the_uploads_parser_still_gets_every_other_route(self, monkeypatch):
        monkeypatch.setattr(api, "Request", type("Request", (), {}))
        monkeypatch.setattr(api, "JSONResponse", type("JSONResponse", (), {}))
        monkeypatch.setattr(api, "File", None)
        app = _App()
        assert api.install(None, app) is True
        assert set(app.handlers) == set(api.ROUTES.values()) - {api.ROUTES["upload"]}


class TestOnARealApp:
    """The routes through FastAPI's own request parsing, where it is installed."""

    @pytest.fixture
    def client(self, root):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        pytest.importorskip("multipart")
        app = fastapi.FastAPI()
        assert api.install(None, app) is True
        return testclient.TestClient(app)

    def test_the_folder_from_the_page(self, client, root):
        page = {"Origin": "http://testserver"}
        made = client.post(api.ROUTES["write"], json={"name": "colors", "text": "red\nblue\n",
                                                      "create": True}, headers=page)
        assert made.status_code == 200, made.text
        listed = client.get(api.ROUTES["list"])
        assert [entry["name"] for entry in listed.json()["files"]] == ["colors"]
        assert listed.headers["cache-control"] == "no-store"
        read = client.get(api.ROUTES["file"], params={"name": "colors"}).json()["file"]
        saved = client.post(api.ROUTES["write"], json={"name": "colors", "text": "teal\n",
                                                       "version": read["version"]}, headers=page)
        assert saved.status_code == 200 and (root / "colors.txt").read_text() == "teal\n"
        tried = client.post(api.ROUTES["try"], json={"name": "colors", "seed": 5, "count": 2},
                            headers=page).json()
        assert [picture["text"] for picture in tried["pictures"]] == ["teal", "teal"]
        moved = client.post(api.ROUTES["rename"], json={"name": "colors", "to": "palette/cool"},
                            headers=page)
        assert moved.json()["name"] == "palette/cool"
        assert client.post(api.ROUTES["refresh"], headers=page).json()["count"] == 1
        gone = client.post(api.ROUTES["delete"], json={"name": "palette/cool"}, headers=page)
        assert gone.status_code == 200 and not (root / "palette").exists()

    def test_uploads_are_multipart_and_kept_byte_for_byte(self, client, root):
        page = {"Origin": "http://testserver"}
        sent = client.post(api.ROUTES["upload"], headers=page, files=[
            ("files", ("shade.txt", b"light\r\ndark\r\n", "text/plain")),
            ("files", ("notes.md", b"x", "text/markdown"))])
        assert sent.status_code == 200, sent.text
        assert [entry["result"] for entry in sent.json()["files"]] == ["added", "refused"]
        assert (root / "shade.txt").read_bytes() == b"light\r\ndark\r\n"
        again = client.post(api.ROUTES["upload"], headers=page, data={"replace": "1"},
                            files=[("files", ("shade.txt", b"pale\n", "text/plain"))])
        assert again.json()["files"][0]["result"] == "replaced"
        assert client.post(api.ROUTES["upload"], headers=page).status_code == 400

    def test_a_post_without_the_pages_origin_changes_nothing(self, client, root):
        for headers in ({}, {"Origin": "http://evil.example"}, {"Referer": "http://evil.example/x"}):
            answer = client.post(api.ROUTES["write"], headers=headers,
                                 json={"name": "x", "text": "", "create": True})
            assert answer.status_code == 403
        assert client.post(api.ROUTES["import"]).status_code == 403
        assert not (root / "x.txt").exists()

    def test_the_import_from_the_page(self, client, root, tmp_path, monkeypatch):
        theirs = tmp_path / "dp"
        put(theirs, "a.txt", "x\n")
        monkeypatch.setattr(api, "dynamic_prompts_folder", lambda opts=None: theirs)
        answer = client.post(api.ROUTES["import"], headers={"Origin": "http://testserver"})
        assert answer.json()["copied"] == 1 and (root / "a.txt").exists()
