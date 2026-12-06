"""llama.cpp b13007: every family pinned together, and an older build of ours replaced.

The user's choice on 2026-12-06: Qwen4 needs a llama.cpp from b12971 on, every
family moves to b13007 together, and each device gets the new build the first
time it starts. These tests hold the four things that choice rests on: the
pins themselves, which directory is "an older build of ours" (and which never
is), the replacement at the first start, and the requests a newer server
reads differently -- thinking off in the model's own words, and the echo of a
continued reply's opening.
"""

from __future__ import annotations

import logging
import struct
import types
from pathlib import Path

import pytest

import mc_gguf
import mc_llm_paths
import mc_llm_runtime as runtime
import mc_llm_runtime_components as pinned
import mc_llm_setup as setup
import mc_llm_thinking as thinking


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch, host):
    install = tmp_path / "install"
    install.mkdir()
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: install)
    setup.forget_devices()
    mc_gguf.forget()
    yield install
    setup.forget_devices()
    mc_gguf.forget()


def make_build(directory, family="", release=None, name="llama-server"):
    """A runtime directory as :func:`setup.download` leaves one, markers and all."""
    directory.mkdir(parents=True, exist_ok=True)
    server = directory / name
    server.write_bytes(b"#!/bin/sh\nexit 0\n")
    server.chmod(0o755)
    for extra in ("libllama.so", "libggml.so"):
        (directory / extra).write_bytes(b"x")
    if family:
        (directory / setup.RUNTIME_MARKER).write_text(family, encoding="utf-8")
    if release:
        (directory / setup.RELEASE_MARKER).write_text(release, encoding="utf-8")
    return server


# --------------------------------------------------------------------------- #
# The pins
# --------------------------------------------------------------------------- #


class TestThePins:
    def test_every_family_is_on_one_release(self):
        assert pinned.LLAMA_RELEASE == "b13007"
        found = pinned.components()
        for key in ("llama-runtime-cuda12", "llama-runtime-cuda12-cudart",
                    "llama-runtime-cuda13", "llama-runtime-cuda13-cudart",
                    "llama-runtime-cpu", pinned.SYCL_RUNTIME):
            assert found[key].version.startswith("b13007-"), key
            assert "b13007" in found[key].url or "cudart" in key, key

    def test_the_archives_are_the_ones_read_on_the_day(self):
        """Sizes and digests streamed from the release on 2026-12-06."""
        found = pinned.components()
        assert found["llama-runtime-cpu"].size == 25611507
        assert found["llama-runtime-cpu"].sha256 == (
            "ccabb7900ef842f72679b64845596c9fe67f17e6a3881c820bee56c58991ad26")
        assert found[pinned.SYCL_RUNTIME].sha256 == (
            "7843ed9eb6cb3886ec17bef5ab3b57f21fada99c1402009d1dccde01197407af")
        assert found["llama-runtime-cuda12"].url.endswith(
            "llama-b13007-bin-win-cuda-12.4-x64.zip")
        assert found["llama-runtime-cuda13"].url.endswith(
            "llama-b13007-bin-win-cuda-13.5-x64.zip")
        assert found["llama-runtime-cuda13-cudart"].sha256 == (
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba")

    def test_the_extensions_pins_win_over_the_vendored_manifest(self, monkeypatch):
        """The vendored manifest still names b10621 and is not edited; a pin of
        the same id from this extension is what a download fetches."""
        stale = types.SimpleNamespace(component_id="llama-runtime-cpu", size=1,
                                      sha256="0" * 64, url="https://example.invalid/old.zip",
                                      version="b10621-cpu")
        monkeypatch.setattr("prompt_master.provisioning.installer.load_components",
                            lambda: {"llama-runtime-cpu": stale, "model-x": stale})

        found = pinned.components()

        assert found["llama-runtime-cpu"].size == 25611507
        assert found["model-x"] is stale

    def test_a_family_is_fetched_from_its_own_archives(self):
        assert setup._family_archives("llama-runtime-cpu") == ("llama-runtime-cpu",)
        assert setup._family_archives(pinned.SYCL_RUNTIME) == (pinned.SYCL_RUNTIME,)
        assert setup._family_archives("llama-runtime-cuda13") == (
            "llama-runtime-cuda13", "llama-runtime-cuda13-cudart")


# --------------------------------------------------------------------------- #
# Which directory is an older build of ours
# --------------------------------------------------------------------------- #


class TestOutdated:
    def test_a_download_from_before_the_release_marker_is_b10621(self, root):
        server = make_build(root / "runtime", family="llama-runtime-cuda13")

        assert setup.outdated(server) == "b10621"

    def test_a_named_older_release_is_that_release(self, root):
        server = make_build(root / "runtime", family="llama-runtime-cpu", release="b12000")

        assert setup.outdated(server) == "b12000"

    def test_the_pinned_release_is_not_outdated(self, root):
        server = make_build(root / "runtime", family="llama-runtime-cpu", release="b13007")

        assert setup.outdated(server) == ""

    def test_a_build_without_a_family_marker_is_never_ours(self, root, tmp_path):
        assert setup.outdated(make_build(root / "runtime")) == ""
        assert setup.outdated(make_build(tmp_path / "somewhere")) == ""
        assert setup.outdated(None) == ""

    def test_an_adopted_build_is_never_ours_even_beside_a_downloads_markers(
            self, root, tmp_path, monkeypatch):
        """A single executable is adopted into the runtime directory, where an
        old download's markers still are. Its build is the user's."""
        make_build(root / "runtime", family="llama-runtime-cuda13")
        theirs = tmp_path / "theirs" / "llama-server"
        theirs.parent.mkdir()
        theirs.write_bytes(b"#!/bin/sh\nexit 0\n")

        placed, _sentence = setup.adopt(theirs)

        assert (placed.parent / setup.ADOPTED_MARKER).is_file()
        assert setup.outdated(placed) == ""

    def test_an_adopted_directory_is_marked_too(self, root, tmp_path):
        source = tmp_path / "theirs"
        server = make_build(source, family="llama-runtime-cpu")

        placed, _sentence = setup.adopt(server)

        assert setup.outdated(placed) == ""


class TestTheUpdate:
    def test_it_replaces_exactly_the_directory_that_is_out_of_date(self, root, monkeypatch):
        """Not wherever a fresh install would go today: the path every state
        file records is the path that is replaced."""
        make_build(root / "runtime", family="llama-runtime-cpu", release="b13007")
        server = make_build(root / "runtime-llama-runtime-cuda13", family="llama-runtime-cuda13")
        asked = {}

        def fake_download(device=None, on_status=None, on_progress=None, family="", into=None):
            asked.update(device=device, family=family, into=into)
            return Path(into) / "llama-server"

        monkeypatch.setattr(setup, "download", fake_download)

        found = setup.update(server, None)

        assert asked == {"device": None, "family": "llama-runtime-cuda13",
                         "into": server.parent}
        assert found == server

    def test_a_current_build_is_left_alone(self, root, monkeypatch):
        server = make_build(root / "runtime", family="llama-runtime-cpu", release="b13007")
        monkeypatch.setattr(setup, "download", lambda *a, **k: pytest.fail("downloaded"))

        assert setup.update(server, None) == server

    def test_the_download_stamps_both_markers_and_swaps_in_place(self, root, monkeypatch):
        server = make_build(root / "runtime-llama-runtime-cuda13", family="llama-runtime-cuda13")
        (server.parent / "old-only.dll").write_bytes(b"x")
        monkeypatch.setattr(setup, "downloadable", lambda: True)
        fetched = []

        def fake_fetch(component, destination, progress=None, notice=None):
            fetched.append(component.component_id)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"")
            return destination

        monkeypatch.setattr("prompt_master.provisioning.downloader.download", fake_fetch)
        monkeypatch.setattr("prompt_master.provisioning.extractor.extract_zips_atomic",
                            lambda archives, destination: make_build(destination))

        found = setup.update(server, None)

        assert found == server
        assert fetched == ["llama-runtime-cuda13", "llama-runtime-cuda13-cudart"]
        assert setup.family_in(server.parent) == "llama-runtime-cuda13"
        assert setup.release_in(server.parent) == "b13007"
        assert not (server.parent / "old-only.dll").exists()
        assert setup.outdated(server) == ""

    def test_the_caption_says_what_is_happening_and_only_then(self, root):
        old = make_build(root / "runtime", family="llama-runtime-cpu")
        assert "b10621 to b13007" in setup.update_caption(old)
        current = make_build(root / "runtime-x", family="llama-runtime-x", release="b13007")
        assert setup.update_caption(current) == ""


# --------------------------------------------------------------------------- #
# At the first start
# --------------------------------------------------------------------------- #


def a_configuration(server):
    return types.SimpleNamespace(runtime=server, model=None)


class TestAtTheFirstStart:
    def test_an_older_build_of_ours_is_replaced_before_the_start(self, root, monkeypatch):
        server = make_build(root / "runtime", family="llama-runtime-cpu")
        calls = []
        monkeypatch.setattr(setup, "update", lambda executable, device: calls.append(executable))
        monkeypatch.setattr(runtime.registry, "all", lambda: ())

        runtime._bring_up_to_date(a_configuration(server))

        assert calls == [server]

    def test_a_current_or_adopted_build_is_never_touched(self, root, monkeypatch):
        monkeypatch.setattr(setup, "update", lambda *a: pytest.fail("updated"))
        runtime._bring_up_to_date(a_configuration(
            make_build(root / "runtime", family="llama-runtime-cpu", release="b13007")))
        runtime._bring_up_to_date(a_configuration(make_build(root / "mine")))
        runtime._bring_up_to_date(a_configuration(None))

    def test_not_while_another_server_of_ours_runs_from_it(self, root, monkeypatch, caplog):
        server = make_build(root / "runtime", family="llama-runtime-cpu")
        other = types.SimpleNamespace(running=lambda: True,
                                      configuration=lambda: a_configuration(server))
        monkeypatch.setattr(runtime.registry, "all", lambda: (other,))
        monkeypatch.setattr(setup, "update", lambda *a: pytest.fail("updated under a server"))

        with caplog.at_level(logging.INFO, logger="model_chain"):
            runtime._bring_up_to_date(a_configuration(server))

        assert "updated to b13007 at the next start" in caplog.text

    def test_a_server_from_another_directory_does_not_hold_it(self, root, monkeypatch):
        server = make_build(root / "runtime", family="llama-runtime-cpu")
        elsewhere = make_build(root / "runtime-other", family="llama-runtime-cuda13")
        other = types.SimpleNamespace(running=lambda: True,
                                      configuration=lambda: a_configuration(elsewhere))
        monkeypatch.setattr(runtime.registry, "all", lambda: (other,))
        calls = []
        monkeypatch.setattr(setup, "update", lambda executable, device: calls.append(executable))

        runtime._bring_up_to_date(a_configuration(server))

        assert calls == [server]

    def test_a_failed_update_leaves_the_start_on_the_older_build(self, root, monkeypatch,
                                                                  caplog):
        server = make_build(root / "runtime", family="llama-runtime-cpu")
        monkeypatch.setattr(runtime.registry, "all", lambda: ())

        def offline(*args):
            raise setup.SetupError("no network")

        monkeypatch.setattr(setup, "update", offline)

        with caplog.at_level(logging.WARNING, logger="model_chain"):
            runtime._bring_up_to_date(a_configuration(server))

        assert "uses the build already installed" in caplog.text
        assert server.is_file()

    def test_a_model_newer_than_the_build_is_refused_with_the_fix(self):
        failure = runtime.read_failure(
            "llama_model_load: error loading model: error loading model architecture: "
            "unknown model architecture: 'qwen4exp'\n")

        assert "cannot load qwen4exp models" in failure.text
        assert "b13007" in failure.text
        assert not failure.out_of_memory


# --------------------------------------------------------------------------- #
# What a request says to the newer server
# --------------------------------------------------------------------------- #


def _string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def a_model(path: Path, architecture: str) -> Path:
    """A GGUF header holding its architecture and nothing it would be loaded by."""
    key = "general.architecture"
    pair = _string(key) + struct.pack("<I", mc_gguf.STRING) + _string(architecture)
    header = mc_gguf.MAGIC + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1)
    path.write_bytes(header + pair + b"\0" * 64)
    return path


class TestThinkingOffInTheModelsOwnWords:
    def test_qwen4_is_asked_for_its_templates_off(self, tmp_path):
        model = a_model(tmp_path / "qwen4.gguf", "qwen4exp")

        assert thinking.off_effort(model) == "off"
        assert thinking.template_fields(model) == {
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}

    def test_every_other_model_keeps_the_pair_it_always_sent(self, tmp_path):
        model = a_model(tmp_path / "gemma.gguf", "gemma4")

        assert thinking.off_effort(model) == "none"
        assert thinking.off_effort(None) == "none"
        assert thinking.off_effort(tmp_path / "missing.gguf") == "none"

    def test_a_reply_asks_for_the_echo_and_a_rendering_does_not(self, tmp_path):
        model = a_model(tmp_path / "gemma.gguf", "gemma4")

        assert thinking.request_fields(model)["echo"] is True
        assert "echo" not in thinking.template_fields(model)

    def test_a_rendering_beside_a_client_carries_its_fields_without_the_echo(self, tmp_path):
        model = a_model(tmp_path / "qwen4.gguf", "qwen4exp")
        client = types.SimpleNamespace(request_fields=thinking.request_fields(model))

        assert thinking.fields_of(client) == thinking.template_fields(model)
        assert thinking.fields_of(object()) == {
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}


class TestTheClientsLayThemOver:
    def body_of(self, monkeypatch, client):
        from prompt_master.inference import llama_client

        sent = {}

        class Response:
            def raise_for_status(self):
                pass

            def iter_lines(self):
                return iter(())

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class Http:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def stream(self, method, url, json=None):
                sent.update(json)
                return Response()

        monkeypatch.setattr(llama_client.httpx, "Client", Http)
        client.stream_chat([{"role": "user", "content": "hi"}], 8, 1, lambda text: None)
        return sent

    def test_an_empty_set_is_upstreams_body(self, monkeypatch):
        from prompt_master.inference.llama_client import LlamaClient

        sent = self.body_of(monkeypatch, LlamaClient("http://127.0.0.1:1", "k"))

        assert sent["reasoning_effort"] == "none"
        assert sent["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}
        assert "echo" not in sent

    def test_the_models_fields_replace_the_fixed_pair(self, monkeypatch, tmp_path):
        from prompt_master.inference.llama_client import LlamaClient

        fields = thinking.request_fields(a_model(tmp_path / "q.gguf", "qwen4exp"))
        sent = self.body_of(monkeypatch, LlamaClient("http://127.0.0.1:1", "k", None, fields))

        assert sent["reasoning_effort"] == "off" and sent["echo"] is True

    def test_the_saving_client_lays_them_the_same_way(self, tmp_path):
        import mc_llm_slot_cache

        made = mc_llm_slot_cache._define_client()
        fields = thinking.request_fields(a_model(tmp_path / "q.gguf", "qwen4exp"))
        client = made("http://127.0.0.1:1", "k", None, None, fields)

        body = client.request_body([{"role": "user", "content": "hi"}], 8, 1, 0.8, 0.9)

        assert body["reasoning_effort"] == "off" and body["echo"] is True

    def test_the_runtime_hands_every_client_its_models_fields(self, tmp_path):
        found = runtime.Runtime()
        found._process = types.SimpleNamespace(port=58915, api_key="k")
        model = a_model(tmp_path / "q.gguf", "qwen4exp")

        made = found._client(types.SimpleNamespace(profile=None, model=model))

        assert made.request_fields == thinking.request_fields(model)


class TestTheRenderingsSayWhatTheReplySays:
    """The token counter and the cache update render a request with
    ``/apply-template`` and compare it with the real one: Qwen4's template
    writes the effort into the prompt's first line, so a rendering that asked
    for another word would never match the reply it stands for."""

    def client_for(self, tmp_path, architecture="qwen4exp"):
        model = a_model(tmp_path / "m.gguf", architecture)
        return types.SimpleNamespace(request_fields=thinking.request_fields(model),
                                     base_url="http://127.0.0.1:1", api_key="k")

    def test_the_counter_renders_in_the_replys_words(self, monkeypatch, tmp_path):
        import mc_llm_tokens

        counter = mc_llm_tokens.Counter(self.client_for(tmp_path))
        posted = []
        monkeypatch.setattr(counter, "_post",
                            lambda route, body: posted.append((route, body)) or {"prompt": "p"})
        monkeypatch.setattr(counter, "_tokenized", lambda prompt, special=False: 7)

        counted, exact = counter.prompt([{"role": "user", "content": "hi"}])

        assert (counted, exact) == (7, True)
        route, body = posted[0]
        assert route == "/apply-template"
        assert body["reasoning_effort"] == "off" and "echo" not in body

    def test_the_cache_update_renders_in_the_replys_words(self, monkeypatch, tmp_path):
        import httpx

        import mc_llm_cache_update

        sent = {}

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"prompt": "rendered"}

        class Http:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def post(self, url, json=None):
                sent.update(json)
                return Response()

        monkeypatch.setattr(httpx, "Client", Http)

        found = mc_llm_cache_update._render(self.client_for(tmp_path),
                                            [{"role": "user", "content": "hi"}])

        assert found == "rendered"
        assert sent["reasoning_effort"] == "off" and "echo" not in sent
