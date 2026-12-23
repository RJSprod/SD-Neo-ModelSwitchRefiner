"""Muse Glimmer 1.5, and the draft model it is downloaded with.

"build with both sizes, plus the draft model." (2026-12-23). The draft is a file
of its own (DFlash), so everything a multi-token head gets for nothing has to be
got right here: it is fetched with the weights and carried with them, it is
priced on the card as a second model with a cache as long as the conversation's,
it is the first thing left off when the card is short, and a start it breaks is
made again without it.

Read against llama.cpp b13608: the flags, the log line of its accepted tokens,
the reasoning levels its template takes and the embedding it keeps in system RAM.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

import mc_broker
import mc_gguf
import mc_llm_accel as accel
import mc_llm_context as ctx
import mc_llm_files
import mc_llm_generation
import mc_llm_managed_models as managed
import mc_llm_paths
import mc_llm_runtime as runtime
import mc_llm_thinking
from prompt_master.models import managed_profiles
from test_gguf import _text, _u32, _u32s, write_gguf
from test_llm_accel import set_free, with_flags
from test_llm_managed_download import FakeHub

_GB = 1024**3
_MB = 1024**2

IDENTIFIER = "glimmer-test"
FLAGS = frozenset({"--spec-type", "--spec-draft-n-max", "--model-draft", "--n-gpu-layers-draft",
                   "--flash-attn", "--parallel"})
SHAS = {"model.gguf": "a" * 64, "mmproj.gguf": "b" * 64, "draft.gguf": "c" * 64}


def tensor(name: str, extents, kind: int) -> bytes:
    encoded = name.encode()
    return (struct.pack("<Q", len(encoded)) + encoded + struct.pack("<I", len(extents))
            + b"".join(struct.pack("<Q", extent) for extent in extents)
            + struct.pack("<IQ", kind, 0))


def glimmer(path: Path, *, tensors=(), size_mb=2048, blocks=8) -> Path:
    metadata = [_text("general.architecture", "muse-glimmer"),
                _u32("muse-glimmer.block_count", blocks),
                _u32("muse-glimmer.context_length", 1048576),
                _u32("muse-glimmer.embedding_length", 6656),
                _u32("muse-glimmer.attention.head_count", 52),
                _u32("muse-glimmer.attention.head_count_kv", 2),
                _u32("muse-glimmer.attention.key_length", 128),
                _u32("muse-glimmer.attention.value_length", 128)]
    return write_gguf(path, b"".join(metadata) + b"".join(tensors), len(metadata),
                      tensors=len(tensors), padding=size_mb * _MB)


def dflash(path: Path, *, size_mb=512) -> Path:
    metadata = [_text("general.architecture", "dflash"), _u32("dflash.block_count", 5),
                _u32("dflash.context_length", 1048576), _u32("dflash.embedding_length", 6656),
                _u32("dflash.attention.head_count", 52),
                _u32("dflash.attention.head_count_kv", 8),
                _u32("dflash.attention.key_length", 128),
                _u32("dflash.attention.value_length", 128)]
    return write_gguf(path, b"".join(metadata), len(metadata), tensors=0,
                      padding=size_mb * _MB)


def document(**changes) -> dict:
    entry = {
        "id": IDENTIFIER, "label": "Glimmer Test", "role": "Test", "group": "Glimmer",
        "family": "Muse Glimmer", "profile": "muse-glimmer-15-30b", "multimodal": True,
        "source_url": "https://huggingface.co/example/one",
        "repo_id": "example/one", "revision": "e" * 40,
        "model": {"filename": "g-Q4_K_M.gguf", "sha256": SHAS["model.gguf"], "bytes": 10},
        "projector": {"filename": "mmproj-g.gguf", "sha256": SHAS["mmproj.gguf"], "bytes": 10},
        "draft": {"filename": "dflash-g.gguf", "sha256": SHAS["draft.gguf"], "bytes": 10,
                  "repo_id": "example/two", "revision": "f" * 40},
        "accelerators": {"dflash": {"draft_tokens": 15}},
    }
    entry.update(changes)
    return {"version": 1, "registry_version": "test-1",
            "models": [{key: value for key, value in entry.items() if value is not None}]}


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    def written(**changes):
        path = tmp_path / "registry.json"
        path.write_text(json.dumps(document(**changes)), encoding="utf-8")
        monkeypatch.setattr(managed, "REGISTRY_PATH", path)
        managed._registry_cache = None
        return managed.catalogue()[0]

    return written


@pytest.fixture(autouse=True)
def install(tmp_path, monkeypatch, host):
    root = tmp_path / "install"
    (root / "data").mkdir(parents=True)
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: root)
    monkeypatch.setattr(ctx, "_store_path", lambda: tmp_path / "calibration.json")
    monkeypatch.setattr(mc_broker, "safety_margin_bytes", lambda: 0)

    def clean():
        managed._registry_cache = None
        mc_gguf.forget()
        ctx.forget()
        mc_broker.clear()
        runtime._drafts_refused.clear()
        runtime._rejected.clear()

    clean()
    yield root
    clean()


def install_bundle(root: Path, *, draft=True) -> Path:
    bundle = root / "models" / "managed" / IDENTIFIER
    bundle.mkdir(parents=True, exist_ok=True)
    glimmer(bundle / "model.gguf")
    (bundle / "mmproj.gguf").write_bytes(b"\x00" * 64)
    dflash(bundle / "draft.gguf")
    roles = {"model.gguf": "model", "mmproj.gguf": "projector", "draft.gguf": "draft"}
    (bundle / "installed.json").write_text(json.dumps({
        "schema": 1, "model_id": IDENTIFIER, "registry_version": "test-1",
        "revision": "e" * 40, "profile": "muse-glimmer-15-30b",
        "profile_version": managed_profiles.VERSION, "installed_at": 0,
        "files": [{"filename": name, "stored_as": name, "role": role, "sha256": SHAS[name],
                   "bytes": (bundle / name).stat().st_size} for name, role in roles.items()],
        "artifacts": {role: {"filename": name, "stored_as": name, "sha256": SHAS[name]}
                      for name, role in roles.items() if role != "draft"},
    }), encoding="utf-8")
    if not draft:
        (bundle / "draft.gguf").unlink()
    return bundle


@pytest.fixture
def configure(install, tmp_path, monkeypatch, catalogue):
    def made(*, draft=True, flags=FLAGS, types=("none", "draft-mtp", "draft-dflash"),
             context=32768, context_mode="fixed", accelerator=accel.ACCEL_AUTO, gpu=True):
        catalogue()
        bundle = install_bundle(install, draft=draft)
        server = tmp_path / "llama-server"
        server.write_bytes(b"")
        configuration = runtime.Config(
            runtime=server, model=bundle / "model.gguf", mmproj=None,
            gpu_index=0 if gpu else None, device="CUDA0" if gpu else "cpu",
            gpu_layers="all" if gpu else "0", context_size=context, context_mode=context_mode,
            context_buffer_gb=0.0, kv_type_k="q8_0", kv_type_v="q8_0",
            mode="gpu" if gpu else "cpu", source=managed.SOURCE_MANAGED, managed_id=IDENTIFIER,
            accelerator=accelerator, memory_priority=accel.PRIORITY_COOPERATIVE,
            profile=managed_profiles.profile("muse-glimmer-15-30b"))
        monkeypatch.setattr(runtime, "config", lambda role="": configuration)
        with_flags(monkeypatch, flags, types)
        return configuration

    return made


# --------------------------------------------------------------------------- #
# The catalogue
# --------------------------------------------------------------------------- #


class TestTheTwoSizes:
    def entries(self):
        return {model.tier: model for model in managed.catalogue()
                if model.model_group == "muse-glimmer-15-30b-abliterated"}

    def test_both_are_there_with_the_same_projector_and_draft_model(self):
        found = self.entries()

        assert set(found) == {"Q4_K_M", "IQ3_S"}
        for model in found.values():
            assert [item.local_name for item in model.artifacts] == [
                "model.gguf", "mmproj.gguf", "draft.gguf"]
            assert model.accelerators.dflash.draft_tokens == 15
            assert model.accelerators.mtp is None
        assert found["Q4_K_M"].draft.sha256 == found["IQ3_S"].draft.sha256
        assert found["Q4_K_M"].projector.sha256 == found["IQ3_S"].projector.sha256

    def test_the_smaller_fetches_both_from_the_repository_that_has_them(self):
        model = self.entries()["IQ3_S"]
        addresses = {item.local_name: item.url(model.repo_id, model.revision)
                     for item in model.artifacts}

        assert "/Abiray/" in addresses["model.gguf"]
        for name in ("mmproj.gguf", "draft.gguf"):
            assert addresses[name].startswith(
                "https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF/"
                "resolve/765cb7ae2727d12af19b7b1ab97ff3bab1cf8e64/")

    def test_the_smaller_is_suggested_for_24_gb_and_the_larger_for_32(self):
        raw = json.loads(managed.REGISTRY_PATH.read_text(encoding="utf-8"))
        rows = raw["groups"]["muse-glimmer-15-30b-abliterated"]["recommendations"]

        assert [(row.get("min_vram_gb"), row["tier"]) for row in rows] == [
            (30, "Q4_K_M"), (22, "IQ3_S"), (None, "Q4_K_M")]


class TestTheEntry:
    def test_the_draft_is_downloaded_from_its_own_repository(self, catalogue):
        model = catalogue()

        assert model.total_bytes == 30
        assert model.draft.url(model.repo_id, model.revision) == (
            f"https://huggingface.co/example/two/resolve/{'f' * 40}/dflash-g.gguf")
        assert model.model.url(model.repo_id, model.revision).startswith(
            f"https://huggingface.co/example/one/resolve/{'e' * 40}/")

    @pytest.mark.parametrize("changes", [{"draft": None}, {"accelerators": None}])
    def test_a_draft_and_its_accelerator_are_named_together(self, changes):
        with pytest.raises(managed.ManagedError, match="go together"):
            managed._read_entry(document(**changes)["models"][0], "test-1")

    def test_a_file_of_another_repository_names_a_commit(self):
        moving = {**document()["models"][0]["draft"], "revision": "main"}
        with pytest.raises(managed.ManagedError, match="names no commit"):
            managed._read_entry(document(draft=moving)["models"][0], "test-1")

    def test_a_download_paused_before_a_file_could_name_its_repository_carries_on(
            self, catalogue, tmp_path):
        """The sidecar of an entry whose files are all its own is unchanged."""
        model = catalogue(draft=None, accelerators=None)
        staging = tmp_path / "staging"
        managed._prepare_staging(model, staging)
        expected = json.loads((staging / managed.SIDECAR_FILENAME).read_text())["expected"]

        assert all(set(item) == {"filename", "sha256", "bytes"}
                   for item in expected["artifacts"].values())
        managed._prepare_staging(catalogue(), tmp_path / "other")
        other = json.loads((tmp_path / "other" / managed.SIDECAR_FILENAME).read_text())
        assert other["expected"]["artifacts"]["draft.gguf"]["repo_id"] == "example/two"


class TestTheDownload:
    """Both sizes through the real download, against a hub that is not one."""

    @pytest.fixture
    def hub(self, tmp_path, monkeypatch):
        files = {"g-Q4_K_M.gguf": glimmer(tmp_path / "1", size_mb=1).read_bytes(),
                 "g-IQ3_S.gguf": glimmer(tmp_path / "2", size_mb=1, blocks=9).read_bytes(),
                 "mmproj-g.gguf": glimmer(tmp_path / "3", size_mb=1, blocks=2).read_bytes(),
                 "dflash-g.gguf": dflash(tmp_path / "4", size_mb=1).read_bytes()}

        def file(name, **source):
            return {"filename": name, "sha256": hashlib.sha256(files[name]).hexdigest(),
                    "bytes": len(files[name]), **source}

        far = {"repo_id": "example/one", "revision": "e" * 40}
        entries = [document(id="glimmer-large", model=file("g-Q4_K_M.gguf"),
                            projector=file("mmproj-g.gguf"),
                            draft=file("dflash-g.gguf"))["models"][0],
                   document(id="glimmer-small", repo_id="example/two", revision="f" * 40,
                            model=file("g-IQ3_S.gguf"), projector=file("mmproj-g.gguf", **far),
                            draft=file("dflash-g.gguf", **far))["models"][0]]
        path = tmp_path / "registry.json"
        path.write_text(json.dumps({"version": 1, "registry_version": "t", "models": entries}))
        monkeypatch.setattr(managed, "REGISTRY_PATH", path)
        managed._registry_cache = None
        served = FakeHub(files)
        monkeypatch.setattr("prompt_master.provisioning.downloader._client", lambda: served)
        return served

    def asked(self, hub):
        found = [url.split("huggingface.co/")[1] for url, _headers in hub.requests]
        hub.requests.clear()
        return found

    def test_the_smaller_alone_fetches_from_both_repositories(self, hub):
        bundle = managed.download("glimmer-small")

        assert self.asked(hub) == [f"example/two/resolve/{'f' * 40}/g-IQ3_S.gguf",
                                   f"example/one/resolve/{'e' * 40}/mmproj-g.gguf",
                                   f"example/one/resolve/{'e' * 40}/dflash-g.gguf"]
        assert bundle.draft.is_file()
        written = json.loads((bundle.root / "installed.json").read_text())
        draft = next(item for item in written["files"] if item["stored_as"] == "draft.gguf")
        assert draft["role"] == "draft" and draft["repo_id"] == "example/one"

    def test_the_second_size_fetches_only_its_own_weights(self, hub):
        first = managed.download("glimmer-large")
        self.asked(hub)
        second = managed.download("glimmer-small")

        assert self.asked(hub) == [f"example/two/resolve/{'f' * 40}/g-IQ3_S.gguf"]
        assert second.draft.read_bytes() == first.draft.read_bytes()

    def test_a_missing_draft_model_is_the_only_file_fetched_again(self, hub):
        managed.download("glimmer-large").draft.unlink()
        self.asked(hub)
        bundle = managed.download("glimmer-large")

        assert self.asked(hub) == [f"example/one/resolve/{'e' * 40}/dflash-g.gguf"]
        assert bundle.draft.is_file() and bundle.model.is_file()


class TestTheBundle:
    def test_the_draft_is_one_of_its_files(self, install, catalogue):
        """:attr:`Installed.files` is what a move carries and a delete counts."""
        model = catalogue()
        install_bundle(install)
        found = managed.installed(IDENTIFIER)

        assert found.draft.name == "draft.gguf"
        assert [path.name for path in found.files] == ["model.gguf", "mmproj.gguf",
                                                       "draft.gguf"]
        assert found.complete and found.matches(model)

    def test_without_it_the_model_still_works_and_can_be_downloaded_again(self, install,
                                                                          catalogue):
        model = catalogue()
        install_bundle(install, draft=False)
        found = managed.installed(IDENTIFIER)

        assert found.complete and found.draft is None
        assert not found.matches(model)
        status = managed.status(model)
        assert status.state == managed.SUPERSEDED
        assert "draft model is missing" in status.detail

    def test_it_is_not_listed_as_a_model_to_talk_to(self, tmp_path):
        folder = tmp_path / "library"
        folder.mkdir()
        for name in ("draft.gguf", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                     "My-Drafting-Model-Q4_K_M.gguf"):
            (folder / name).write_bytes(b"GGUF")

        found, _truncated = mc_llm_files.walk([folder])
        assert [path.name for path in found] == ["My-Drafting-Model-Q4_K_M.gguf"]


# --------------------------------------------------------------------------- #
# The choice and the flags
# --------------------------------------------------------------------------- #


class TestTheChoice:
    @pytest.mark.parametrize("asked", [accel.ACCEL_AUTO, accel.ACCEL_MTP])
    def test_automatic_and_fast_both_use_it(self, configure, asked):
        configuration = configure(accelerator=asked)
        plan = runtime.accelerator_plan(configuration)

        draft = configuration.model.parent / "draft.gguf"
        assert plan.accelerator == accel.ACCEL_DFLASH and plan.honoured
        assert plan.flags == ("--spec-type", "draft-dflash", "--model-draft", str(draft),
                              "--n-gpu-layers-draft", "all", "--spec-draft-n-max", "15")

    def test_off_is_off(self, configure):
        plan = runtime.accelerator_plan(configure(accelerator=accel.ACCEL_NONE))

        assert plan.accelerator == accel.ACCEL_NONE and plan.flags == () and not plan.notes

    @pytest.mark.parametrize("made, said", [
        ({"draft": False}, "is not in its folder"),
        ({"gpu": False}, "NVIDIA card only"),
        ({"types": ("none", "draft-mtp")}, "cannot run"),
        ({"flags": FLAGS - {"--model-draft"}}, "cannot run"),
    ])
    def test_without_what_it_needs_it_is_left_off_with_a_sentence(self, configure, made, said):
        configuration = configure(**made)
        plan = runtime.accelerator_plan(configuration)

        assert plan.accelerator == accel.ACCEL_NONE and plan.flags == ()
        assert plan.draft_model is None
        assert any(said in note for note in plan.notes)
        # And a preview must agree, or a running server is for ever short of it.
        assert not runtime._requested_placement(
            configuration, mc_gguf.describe(configuration.model)).draft

    def test_the_accepted_tokens_are_read_from_the_line_the_server_writes(self):
        found = runtime.read_speculation(
            "slot print_timing: id 0 | draft acceptance = 0.71000 (  213 accepted /   300 "
            "generated), mean len =  4.10\n")

        assert (found.accepted, found.drafted) == (213, 300)


# --------------------------------------------------------------------------- #
# What it costs, and what gives way
# --------------------------------------------------------------------------- #


def needs(configuration, **changes) -> int:
    described = mc_gguf.describe(configuration.model)
    placement = runtime._requested_placement(configuration, described, draft=False)
    if changes.get("draft"):
        placement = placement.with_draft(True, configuration.model.parent / "draft.gguf")
    if "context" in changes:
        placement = placement.with_context(changes["context"])
    return ctx.estimate(configuration.model, placement, described).total_bytes


class TestThePrice:
    def test_it_is_the_file_and_a_cache_as_long_as_the_conversation(self, configure):
        configuration = configure()
        draft = configuration.model.parent / "draft.gguf"
        extra = [needs(configuration, context=tokens, draft=True)
                 - needs(configuration, context=tokens) for tokens in (32768, 65536)]

        assert extra[0] >= draft.stat().st_size + 32768 * 20480
        # 5 blocks x 8 heads x (128 + 128) x 2 bytes, and the mask's row.
        assert extra[1] - extra[0] == 32768 * (20480 + 2 * ctx.UBATCH)

    def test_the_embedding_is_not_charged_to_the_card(self, tmp_path):
        """llama.cpp keeps it in system RAM: 2.5 GB of the smaller file."""
        rows, width = 65536, 1024
        table = (tensor("token_embd.weight", (width, rows), 1),
                 tensor("blk.0.attn_q.weight", (width, rows), 1))
        whole = 2 * rows * width * 2
        own = glimmer(tmp_path / "own.gguf", size_mb=whole // _MB + 2,
                      tensors=(*table, tensor("output.weight", (width, 512), 1)))
        tied = glimmer(tmp_path / "tied.gguf", size_mb=whole // _MB + 1, tensors=table)
        on_card = ctx.Placement(gpu_layers=ctx.ALL_LAYERS, context=8192)

        described = mc_gguf.describe(own)
        assert described.embedding_bytes == rows * width * 2
        assert ctx.weights_bytes(described, on_card) == (
            described.file_bytes - described.embedding_bytes)
        # An output that is the embedding is on the card too.
        described = mc_gguf.describe(tied)
        assert described.embedding_bytes == 0
        assert ctx.weights_bytes(described, on_card) == described.file_bytes

    def test_other_models_are_priced_as_they_were_measured(self):
        other = mc_gguf.Gguf(path=Path("x"), architecture="qwen4exp", metadata={},
                             file_bytes=100, tensor_count=1, embedding_bytes=40)

        assert ctx.host_embedding_bytes(other) == 0

    def test_the_two_bit_blocks_of_the_smaller_file_are_known(self):
        """Without type 42 the whole measurement of the IQ3_S file is unknown."""
        assert mc_gguf.GGML_TYPE_SIZES[42] == (18, 64)

    def test_its_measurements_are_kept_apart_from_mtps(self):
        plain = ctx.Placement(context=8192)

        assert len({plain.key, plain.with_draft().key,
                    plain.with_draft(True, "draft.gguf").key}) == 3
        assert plain.with_draft(False, "draft.gguf").key == plain.key


class TestAShortCard:
    def test_with_room_it_is_kept(self, configure, monkeypatch):
        configuration = configure()
        set_free(monkeypatch, needs(configuration, draft=True) / _GB + 0.2)
        found = runtime.negotiate(configuration)

        assert found.fits and found.placement.draft
        assert found.placement.context == 32768 and not found.draft_given_up

    def test_it_goes_before_the_context_or_a_block(self, configure, monkeypatch):
        configuration = configure()
        set_free(monkeypatch, (needs(configuration, draft=True) + needs(configuration))
                 / 2 / _GB)
        found = runtime.negotiate(configuration)

        assert found.fits and found.draft_given_up and not found.placement.draft
        assert found.placement.context == 32768
        assert found.placement.gpu_layers == ctx.ALL_LAYERS
        assert found.notes[0].startswith("The draft model was left off for this start")
        assert "the draft model off" in runtime.speed_given_up(found)

    def test_the_start_without_it_names_no_draft_file(self, configure, monkeypatch):
        configuration = configure()
        plan = runtime.accelerator_plan(configuration)
        set_free(monkeypatch, (needs(configuration, draft=True) + needs(configuration))
                 / 2 / _GB)
        launched = runtime._plan_for(plan, runtime.negotiate(configuration))

        assert launched.flags == () and launched.draft_model is None
        # The warm server is still the one the next request expects.
        assert plan.identity == runtime.accelerator_choice(configuration).identity

    def test_an_automatic_context_makes_room_for_it(self, configure, monkeypatch):
        """Automatic spends what is free on the context, and left to itself would
        never leave a draft model any."""
        configuration = configure(context_mode="auto", context=8192)
        set_free(monkeypatch, 8)
        found = runtime.negotiate(configuration)
        alone = runtime.negotiate(configuration, draft=False)

        assert found.fits and found.placement.draft
        assert runtime.DRAFT_CONTEXT_FLOOR <= found.placement.context < alone.placement.context
        assert needs(configuration, context=found.placement.context + 1024,
                     draft=True) > 8 * _GB

    def test_but_not_below_the_floor(self, configure, monkeypatch):
        configuration = configure(context_mode="auto", context=8192)
        set_free(monkeypatch, needs(configuration, context=4096, draft=True) / _GB)
        found = runtime.negotiate(configuration)

        assert found.draft_given_up and not found.placement.draft
        assert found.placement.context > runtime.DRAFT_CONTEXT_FLOOR

    def test_room_that_comes_back_is_worth_a_restart_for_it(self):
        without = ctx.Placement(gpu_layers=ctx.ALL_LAYERS, context=32768)
        with_it = without.with_draft(True, "draft.gguf")

        assert runtime._worth_restarting(without, with_it, 52)
        assert not runtime._worth_restarting(with_it, without, 52)
        assert not runtime._worth_restarting(without, with_it.with_context(16384), 52)
        assert not runtime._worth_restarting(without, without.with_draft(), 52)


# --------------------------------------------------------------------------- #
# A start it breaks
# --------------------------------------------------------------------------- #


class TestAStartItBreaks:
    @pytest.fixture
    def server(self, monkeypatch):
        monkeypatch.setattr(runtime, "_prime_prompt_cache", lambda client: None)
        monkeypatch.setattr(runtime, "RESIDENCY_SETTLE_SECONDS", 0.0)
        for family in (mc_broker.FAMILY_IMAGE, mc_broker.FAMILY_LLM):
            mc_broker.unregister_reclaimer(family)
        return runtime.Runtime()

    def started(self, monkeypatch, server, failures):
        attempts = []

        class Reached(RuntimeError):
            pass

        def launch(configuration, placement, projector=None, plan=None):
            attempts.append((plan, placement))
            if len(attempts) <= len(failures):
                raise failures[len(attempts) - 1]
            raise Reached()

        monkeypatch.setattr(server, "_launch", launch)
        try:
            server.client()
        except Reached:
            return attempts, None
        except RuntimeError as exc:
            return attempts, str(exc)

    @pytest.mark.parametrize("failure", [
        runtime._StartFailed("failed to load draft model"),
        runtime._StartFailed("would not take --model-draft", bad_argument="--model-draft"),
    ])
    def test_it_is_made_again_without_the_draft(self, configure, monkeypatch, server, failure):
        configuration = configure()
        set_free(monkeypatch, 24)
        attempts, _error = self.started(monkeypatch, server, [failure])

        assert [plan.accelerator for plan, _placement in attempts] == [
            accel.ACCEL_DFLASH, accel.ACCEL_NONE]
        assert attempts[1][0].flags == () and not attempts[1][1].draft
        # And not tried again at the next request, which would restart the server.
        following = runtime.accelerator_choice(configuration)
        assert following.accelerator == accel.ACCEL_NONE
        assert following.identity == attempts[1][0].identity

    def test_a_start_that_fails_without_it_too_does_not_blame_it(self, configure, monkeypatch,
                                                                 server):
        configuration = configure()
        set_free(monkeypatch, 24)
        broken = runtime._StartFailed("the model file is damaged")
        attempts, error = self.started(monkeypatch, server, [broken, broken, broken])

        assert len(attempts) == 2 and "damaged" in error
        assert runtime.accelerator_choice(configuration).accelerator == accel.ACCEL_DFLASH


# --------------------------------------------------------------------------- #
# How it is asked
# --------------------------------------------------------------------------- #


class TestHowItIsAsked:
    def test_without_thinking_its_template_is_asked_for_its_least(self, tmp_path):
        """``none`` never reaches the template, which then writes its default: 512,
        the most there is, in the prompt of a request that wants no thinking."""
        model = glimmer(tmp_path / "g.gguf", size_mb=1)

        assert mc_llm_thinking.off_effort(model) == "low"

    def test_its_profile_and_its_cards_settings(self, tmp_path):
        profile = managed_profiles.profile("muse-glimmer-15-30b")
        model = mc_llm_generation.model_of(glimmer(tmp_path / "g.gguf", size_mb=1))
        values = mc_llm_generation.recommended(
            model, runtime.Config(None, None, None, 0, "", "all", 8192, "fixed", 0.0, "q8_0",
                                  "q8_0", "gpu"))["sets"][mc_llm_generation.OFF_SET]

        assert (profile.context, dict(profile.sampling)) == (32768, {"top_k": 64})
        assert (values["temperature"], values["top_p"], values["top_k"]) == (1.0, 0.95, 64)
