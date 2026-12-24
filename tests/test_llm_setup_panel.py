"""LLM Studio's Setup and its Quick switch (``mc_llm_setup_panel``).

The design the user approved on 2026-12-06 ("setup mockup approved, build it"):
Run on prices the device pressed before anything running is stopped ("The new
device is checked before the running server stops"); a refusal records nothing
and offers what it allows; one model with a file per device; every download
asks which folder, the first one asks where models go at all, and a download is
"simple like the others that our extension downloads" -- one chooser, one
status line, one Download and use with Gradio's progress and a Cancel; a move
copies, checks, points at the copy and only then deletes; and every LLM setting
that sat on the WebUI's Settings page is a control here writing the same value.

The model library (``mc_llm_library``) and the file each device runs
(``mc_llm_device_files``) are stood in for by modules written to their
contracts and put in ``sys.modules``; the runtime is faked at the seams the
panel calls through (``mc_llm_runtime.config``, its ``runtime`` and
``registry``, the negotiation), so what is under test is what the Setup decides
and draws, never llama.cpp.
"""
from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
import threading
import types
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import mc_llm_paths
import mc_llm_runtime
import mc_llm_setup_panel as panel

GB = 1024 ** 3
SCRIPT = Path(__file__).resolve().parent.parent / "javascript" / "llm_studio_setup.js"


# --------------------------------------------------------------------------- #
# The library, as its contract has it (CONTRACT_LIBRARY.md sections 3 to 6)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Folder:
    path: Path
    label: str
    is_default: bool
    is_today: bool
    exists: bool
    writable: bool
    free_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class Drive:
    name: str
    path: Path
    free_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class LibraryModel:
    key: str
    label: str
    managed_id: str
    group: str
    tier: str
    folder: Path
    """A path, as the library hands it -- not a :class:`Folder`."""
    path: Path
    files: tuple
    projector: Path | None
    size_bytes: int


@dataclass(frozen=True)
class Tier:
    managed_id: str
    tier: str
    device_bytes: int
    download_bytes: int
    shared_bytes: int
    installed: LibraryModel | None


@dataclass(frozen=True)
class ModelGroup:
    group: str
    label: str
    vision: bool
    tiers: tuple


@dataclass(frozen=True)
class Target:
    folder: Folder
    cost_bytes: int
    reuses_shared: bool
    fits: bool
    reason: str


@dataclass
class Step:
    label: str
    state: str = "Waiting"
    fraction: float | None = None
    note: str = ""


class LibraryError(RuntimeError):
    pass


class Cancelled(LibraryError):
    pass


GROUP = "qwen4"
CATALOGUE = (("qwen4-q3", "UD-Q3_K_XL", 14 * GB, 25 * GB),
             ("qwen4-iq4", "UD-IQ4_XS", 17 * GB, 28 * GB),
             ("qwen4-q5", "UD-Q5_K_XL", 21 * GB, 32 * GB))
TIER_OF = {identifier: tier for identifier, tier, _device, _download in CATALOGUE}


class Shelf:
    """What the stand-in library holds, and every call made of it."""

    def __init__(self, root: Path):
        self.root = root
        self.today = root / "models"
        self.listed = [self.today]
        self.default: Path | None = None
        self.installed: dict = {}
        self.calls: list = []
        self.fits: dict = {}
        self.free: dict = {}
        self.download_waits = False
        self.download_error: BaseException | None = None
        self.started = threading.Event()
        self.restarts = True
        self.move_error: BaseException | None = None
        self.move_waits = False

    def module(self) -> types.ModuleType:
        module = types.ModuleType("mc_llm_library")
        for kind in (Folder, Drive, LibraryModel, Tier, ModelGroup, Target, Step, LibraryError,
                     Cancelled):
            setattr(module, kind.__name__, kind)
        for name in ("folders", "designated", "default_folder", "add_folder", "remove_folder",
                     "set_default", "drives", "suggested_folder", "models", "gguf_choices",
                     "groups", "recommended_tier", "targets", "download", "move", "repoint",
                     "recover", "folder_of"):
            setattr(module, name, getattr(self, name))
        return module

    # -- folders --------------------------------------------------------- #

    def _folder(self, path: Path) -> Folder:
        today = path == self.today
        return Folder(path=path, label="Today's folder" if today else str(path),
                      is_default=path == self.default, is_today=today, exists=True,
                      writable=True, free_bytes=self.free.get(path, 500 * GB),
                      total_bytes=1000 * GB)

    def folders(self) -> list:
        found = [self._folder(path) for path in self.listed]
        return sorted(found, key=lambda folder: (not folder.is_default, not folder.is_today))

    def designated(self) -> bool:
        return self.default is not None

    def default_folder(self):
        return self._folder(self.default) if self.default is not None else None

    def add_folder(self, path, make_default: bool = False) -> Folder:
        path = Path(path)
        self.calls.append(("add_folder", path, make_default))
        if path not in self.listed:
            self.listed.append(path)
        if make_default:
            self.default = path
        return self._folder(path)

    def remove_folder(self, path) -> None:
        self.calls.append(("remove_folder", Path(path)))
        self.listed.remove(Path(path))

    def set_default(self, path) -> Folder:
        self.calls.append(("set_default", Path(path)))
        self.default = Path(path)
        return self._folder(Path(path))

    def drives(self) -> list:
        return [Drive("C:", self.root / "c", 40 * GB, 500 * GB),
                Drive("D:", self.root / "d", 900 * GB, 2000 * GB)]

    def suggested_folder(self, drive) -> Path:
        return Path(drive) / "Models"

    def folder_of(self, path) -> Path:
        for folder in self.listed:
            if str(path).startswith(str(folder)):
                return folder
        return Path(path).parent

    # -- models ---------------------------------------------------------- #

    def install(self, managed_id: str, folder: Path) -> LibraryModel:
        path = Path(folder) / managed_id / "model.gguf"
        model = LibraryModel(f"managed:{managed_id}", "Qwen4 35B-A3B", managed_id, GROUP,
                             TIER_OF[managed_id], Path(folder), path, (path,), None, 21 * GB)
        self.installed[managed_id] = model
        return model

    def models(self, refresh: bool = False) -> list:
        if refresh:
            self.calls.append(("models", "refresh"))
        return list(self.installed.values())

    def gguf_choices(self) -> list:
        return [model.path for model in self.models()]

    def groups(self) -> list:
        tiers = tuple(Tier(identifier, tier, device, download, 11 * GB,
                           self.installed.get(identifier))
                      for identifier, tier, device, download in CATALOGUE)
        return [ModelGroup(GROUP, "Qwen4 35B-A3B", True, tiers)]

    def recommended_tier(self, group, *, vram_bytes=None, system=False) -> str:
        self.calls.append(("recommended_tier", group, vram_bytes, system))
        if group != GROUP:
            raise LibraryError(f"The catalogue has no model called {group!r}.")
        if system or vram_bytes is None:
            return "qwen4-q3"
        return "qwen4-q5" if vram_bytes >= 30 * GB else "qwen4-iq4"

    def targets(self, managed_id) -> list:
        found = []
        for folder in self.folders():
            fits, reason = self.fits.get(folder.path, (True, ""))
            found.append(Target(folder, 21 * GB, False, fits, reason))
        return found

    # -- the work -------------------------------------------------------- #

    def download(self, managed_id, folder, *, make_default=False, on_status=None,
                 on_progress=None, on_step=None, cancel=None):
        self.calls.append(("download", managed_id, Path(folder), make_default))
        on_step([Step("Download the 19.4 GB file", "Running", 0.42),
                 Step("Reuse the 11.5 GB n-gram table already in D:\\Models",
                      "Linked, no download", note="The same table, linked rather than copied")])
        on_status("Downloading UD-IQ4_XS")
        on_progress(0.42)
        if self.download_waits:
            self.started.set()
            if not cancel.wait(10):
                raise AssertionError("the download was never cancelled")
            raise Cancelled("Download cancelled. What has arrived is kept.")
        if self.download_error is not None:
            raise self.download_error
        if make_default:
            self.default = Path(folder)
        return self.install(managed_id, Path(folder))

    def move(self, model, folder, *, restart=None, on_step=None, cancel=None, on_status=None,
             on_progress=None):
        self.calls.append(("move", model.key, Path(folder)))
        new = Path(folder) / model.managed_id / model.path.name
        on_step([Step("Copy 16.9 GB", "Done"), Step("Check SHA-256", "Done"),
                 Step("Restart from the copy", "Running"),
                 Step("Delete the original", "Waiting")])
        if self.move_waits:
            self.started.set()
            if not cancel.wait(10):
                raise AssertionError("the move was never cancelled")
            raise Cancelled("Stopped. The original is where it was.")
        if self.move_error is not None:
            raise self.move_error
        if restart is not None and self.restarts:
            self.calls.append(("restart", model.path, new))
            restart(model.path, new)
        on_step([Step("Copy 16.9 GB", "Done"), Step("Check SHA-256", "Done"),
                 Step("Restart from the copy", "Done"),
                 Step("Delete the original", "Left in place",
                      note="A program still holds it; it is deleted at the next start.")])
        moved = replace(model, folder=Path(folder), path=new, files=(new,))
        self.installed[model.managed_id] = moved
        return moved

    def repoint(self, mapping) -> int:
        self.calls.append(("repoint", dict(mapping)))
        return 0

    def recover(self) -> None:
        self.calls.append(("recover",))


# --------------------------------------------------------------------------- #
# The file each device runs, as mc_llm_device_files keeps it
# --------------------------------------------------------------------------- #


def _place(token) -> str:
    text = str(token or "").strip().casefold()
    kind, _, index = text.partition(":")
    if not index:
        kind, index = "", kind
    if kind == "sycl":
        return f"sycl:{int(index)}"
    if kind == "cpu" or index == "cpu" or index.startswith("-"):
        return "cpu"
    return f"card:{int(index)}"


class Table:
    def __init__(self):
        self.files: dict = {}
        self.calls: list = []

    def module(self) -> types.ModuleType:
        module = types.ModuleType("mc_llm_device_files")
        module.place_of = _place
        module.is_path = lambda value: (str(value or "").casefold().endswith(".gguf")
                                        or "/" in str(value or "") or "\\" in str(value or ""))
        module.file_for = lambda group, token: self.files.get((group, _place(token)), "")
        module.set_file = self.set_file
        module.repoint = lambda mapping: 0
        module.forget = self.files.clear
        return module

    def set_file(self, group, token, value) -> None:
        self.calls.append((group, token, value))
        self.files[(group, _place(token))] = str(value)


# --------------------------------------------------------------------------- #
# The machine: three devices, one server, and a negotiation that is a table
# --------------------------------------------------------------------------- #


CARD = panel.Place("card:0", "RTX 3090", "24 GB VRAM", "card", 0, 24 * GB, "gpu:0")
ARC = panel.Place("sycl:0", "Arc B580", "Uses system RAM", "sycl", 0, 0, "sycl:0")
CPU = panel.Place("cpu", "Processor", "System RAM", "cpu", -1, 0, "cpu:-1")
PLACES = (CARD, ARC, CPU)


def configuration(place: str, model=None, mmproj=None) -> mc_llm_runtime.Config:
    fields = dict(runtime=Path("llama-server") if place else None,
                  model=Path(model) if model else None, mmproj=Path(mmproj) if mmproj else None,
                  gpu_index=0, device="CUDA0", gpu_layers="all", context_size=8192,
                  context_mode="auto", context_buffer_gb=0.0, kv_type_k="q8_0",
                  kv_type_v="q8_0", compute_backend="cuda")
    if place == "cpu":
        fields.update(device="none", gpu_layers="0", mode="cpu", compute_backend="cpu")
    elif place.startswith("sycl"):
        fields.update(device="SYCL0", compute_backend="sycl")
    return mc_llm_runtime.Config(**fields)


class Server:
    """One llama-server of ours, and what was asked of it."""

    def __init__(self, machine, *, config=None, up=False, name="studio"):
        self.machine = machine
        self.fixed = config
        self.up = up
        self.name = name
        self.fails: BaseException | None = None
        self.waiting = ""
        self.report = SimpleNamespace(placement=SimpleNamespace(context=262_144))

    def configuration(self):
        return self.fixed if self.fixed is not None else self.machine.config()

    def running(self) -> bool:
        return self.up

    def stop(self) -> None:
        self.machine.events.append(("stop", self.name))
        self.up = False

    def client(self, cancel=None, **kwargs):
        self.machine.events.append(("client", self.name))
        if self.fails is not None:
            self.up = True
            raise self.fails
        self.up = True
        return self

    def resident_bytes(self, *, card=None) -> int:
        return 18 * GB if self.up else 0

    def counted_bytes(self, *, card=None) -> int:
        # A card whose free reading saw the server take all of it, as the real
        # runtime's does wherever the reading moved at its start.
        return self.resident_bytes(card=card)

    def host_ram_bytes(self) -> int:
        return 0


class Machine:
    """What the panel asks of the runtime, answered from a state file and a table."""

    def __init__(self, root: Path):
        self.state = root / "data" / "setup-state.json"
        self.events: list = []
        self.asked: list = []
        self.prices: dict = {}
        self.start_fails: BaseException | None = None
        self.started: list = []
        self.once: list = []
        self.server = Server(self)
        self.servers = [self.server]

    def record(self, place: str, model=None) -> None:
        self.state.parent.mkdir(parents=True, exist_ok=True)
        saved = self.read()
        saved["place"] = place
        if model is not None:
            saved["model"] = str(model)
        self.state.write_text(json.dumps(saved), encoding="utf-8")

    def read(self) -> dict:
        try:
            return json.loads(self.state.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def config(self, role: str = "") -> mc_llm_runtime.Config:
        saved = self.read()
        return configuration(saved.get("place", ""), saved.get("model"))

    def price(self, place: str, *, context=262_144, card=20 * GB, ram=0, refusal=None,
              ram_refusal=None, notes=(), placement=None) -> None:
        self.prices[place] = dict(context=context, card=card, ram=ram, refusal=refusal,
                                  ram_refusal=ram_refusal, notes=tuple(notes),
                                  placement=placement)

    def negotiate(self, configuration_, **kwargs):
        where = panel.current_place(configuration_)
        self.asked.append((where, kwargs))
        found = self.prices.get(where) or dict(context=131_072, card=10 * GB, ram=0,
                                               refusal=None, ram_refusal=None, notes=())
        estimate = SimpleNamespace(total_bytes=found["card"], kv_bytes=4 * GB, state_bytes=0,
                                   weights_bytes=found["card"] - 6 * GB, compute_bytes=2 * GB)
        placement = found.get("placement") or SimpleNamespace(context=found["context"],
                                                              uma=False)
        return SimpleNamespace(placement=placement, estimate=estimate, notes=found["notes"],
                               refusal=found["refusal"], degraded=bool(found["notes"]))

    def ram_refusal(self, configuration_, negotiated, **kwargs):
        return (self.prices.get(panel.current_place(configuration_)) or {}).get("ram_refusal")

    def experts(self, configuration_, placement, gguf=None) -> int:
        return (self.prices.get(panel.current_place(configuration_)) or {}).get("ram", 0)

    def start(self, progress=None, cancel=None) -> None:
        self.started.append(self.read())
        if self.start_fails is not None:
            raise self.start_fails
        self.server.up = True


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    import mc_llm_studio

    monkeypatch.setattr(mc_llm_studio, "_residency_html", lambda: "")
    yield tmp_path


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    found = Shelf(tmp_path)
    monkeypatch.setitem(sys.modules, "mc_llm_library", found.module())
    return found


@pytest.fixture
def table(monkeypatch):
    found = Table()
    monkeypatch.setitem(sys.modules, "mc_llm_device_files", found.module())
    return found


@pytest.fixture
def machine(tmp_path, monkeypatch, shelf, table):
    import mc_llm_model_settings
    import mc_llm_setup

    found = Machine(tmp_path)
    monkeypatch.setattr(panel, "places", lambda refresh=False: list(PLACES))
    monkeypatch.setattr(panel, "device_token", lambda place: place.device)
    monkeypatch.setattr(panel, "variant", lambda place, chosen_weights=None: place)
    monkeypatch.setattr(panel, "candidate",
                        lambda place, choice, chosen_weights=None: configuration(
                            place.token, choice.path if choice is not None else None))
    monkeypatch.setattr(panel, "_negotiate", found.negotiate)
    monkeypatch.setattr(panel, "_ram_refusal", found.ram_refusal)
    monkeypatch.setattr(mc_llm_runtime, "experts_in_ram_bytes", found.experts)
    monkeypatch.setattr(mc_llm_runtime, "config", found.config)
    monkeypatch.setattr(mc_llm_runtime, "runtime", found.server)
    monkeypatch.setattr(mc_llm_runtime, "registry", SimpleNamespace(
        all=lambda: tuple(found.servers), host_ram_bytes=lambda: 0))
    monkeypatch.setattr(panel, "_build_for", lambda device, say=None: Path("llama-server"))
    monkeypatch.setattr(mc_llm_setup, "record",
                        lambda runtime, device, role="": found.record(device.token))
    monkeypatch.setattr(panel, "_record_model",
                        lambda choice: found.record(found.read().get("place", ""), choice.path))
    monkeypatch.setattr(panel, "_start", found.start)
    monkeypatch.setattr(mc_llm_model_settings, "start_once",
                        lambda model, tokens: found.once.append(("start_once", Path(model),
                                                                 tokens)))
    monkeypatch.setattr(mc_llm_model_settings, "clear_once",
                        lambda model: found.once.append(("clear_once", Path(model))))
    return found


def on(answer, parts=panel.FULL_PARTS) -> dict:
    assert len(answer) == len(parts)
    return dict(zip(parts, answer))


def last(generator):
    answers = list(generator)
    assert answers, "the press answered nothing"
    return answers[-1]


def refusal(kind: str, *, fits_at: int = 0, required: int = 1_048_576):
    return mc_llm_runtime.ContextRefused(
        f"1,048,576 tokens do not fit on the {kind}.", kind=kind, required=required,
        fits_at=fits_at)


# --------------------------------------------------------------------------- #
# Run on: a tile per device
# --------------------------------------------------------------------------- #


class TestRunOn:
    def test_a_card_is_one_tile_however_many_ways_it_can_hold_its_weights(self, monkeypatch):
        """The device list offers a card four times -- all its weights, two
        mixed modes and Mixed Minimum -- because that is how Weights on the card
        used to be chosen. Run on is the device: one tile, named by the driver
        without its maker's words, with its memory."""
        import mc_llm_setup
        from prompt_master.core.models import GpuInfo

        card = GpuInfo(0, "GPU-0000", "NVIDIA GeForce RTX 3090", 24576, 23304, "560.94", 8.6)
        monkeypatch.setattr("prompt_master.inference.device_detection.detect_gpus",
                            lambda *args, **kwargs: [card])
        mc_llm_setup.forget_devices()
        try:
            found = panel.places()
        finally:
            mc_llm_setup.forget_devices()

        assert [(place.token, place.name, place.memory) for place in found] == [
            ("card:0", "RTX 3090", "24 GB VRAM"), ("cpu", "Processor", "System RAM")]

    def test_a_tile_says_the_device_its_memory_and_the_file_it_runs(self, machine, table,
                                                                    shelf):
        shelf.install("qwen4-iq4", shelf.today)
        table.set_file(GROUP, "gpu:0", "qwen4-iq4")

        choices = dict((value, label) for label, value in panel.tile_choices(GROUP))

        assert choices["card:0"] == "RTX 3090\n24 GB VRAM\nUD-IQ4_XS"
        # Nothing chosen for the processor: the library's recommendation, and
        # said not to be on disk.
        assert choices["cpu"] == "Processor\nSystem RAM\nUD-Q3_K_XL · not downloaded"
        quick = dict((value, label) for label, value in panel.tile_choices(GROUP, quick=True))
        assert quick["card:0"] == "RTX 3090\nUD-IQ4_XS"

    def test_a_device_nobody_chose_a_file_for_runs_the_recommendation_for_its_memory(
            self, machine, shelf):
        found = panel.group_named(GROUP)

        assert panel.file_for(found, CARD).value == "qwen4-iq4"
        assert panel.file_for(found, CPU).value == "qwen4-q3"
        assert ("recommended_tier", GROUP, 24 * GB, False) in shelf.calls
        assert ("recommended_tier", GROUP, None, True) in shelf.calls


# --------------------------------------------------------------------------- #
# The plan: priced before anything running stops
# --------------------------------------------------------------------------- #


class TestThePlan:
    def test_a_device_is_priced_without_stopping_what_runs(self, machine, shelf):
        """The mockup's promise: "The new device is checked before the running
        server stops". Pressing a tile asks the negotiation not to reclaim and
        stops nothing."""
        model = shelf.install("qwen4-iq4", shelf.today)
        shelf.install("qwen4-q3", shelf.today)
        machine.record("card:0", model.path)
        machine.server.up = True
        machine.price("cpu", context=262_144, card=22 * GB)

        found = panel.plan("cpu", GROUP)

        assert found.switchable and found.refusal is None
        assert found.title == "262,144 tokens fit in system RAM"
        assert machine.asked and all(kwargs["reclaim"] is False
                                     for _where, kwargs in machine.asked)
        assert machine.events == []
        assert machine.server.up

    def test_the_running_server_is_added_back_as_its_card_s_reading_counts_it(
            self, machine, shelf, monkeypatch):
        """The user's 3090: its free reading never saw the server's 18 GB, so the
        price of that card adds none of it back -- the reading already counts it
        as free, and adding it as well priced a card of 41 GB."""
        model = shelf.install("qwen4-iq4", shelf.today)
        # Running elsewhere, so the card is a plan the panel prices rather than
        # the device it says is running now; the stand-in holds its 18 GB on
        # whatever card it is asked about.
        machine.record("cpu", model.path)
        machine.server.up = True
        monkeypatch.setattr(machine.server, "counted_bytes", lambda *, card=None: 0)

        panel.plan("card:0", GROUP)

        assert machine.asked
        assert all(kwargs["already_ours"] == 0 for _where, kwargs in machine.asked)

    def test_a_card_that_fits_says_what_goes_where(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("cpu", model.path)
        machine.price("card:0", context=1_048_576, card=19 * GB, ram=6 * GB)

        found = panel.plan("card:0", GROUP)
        drawn = panel.plan_html(found)

        assert found.title == "1,048,576 tokens fit on the RTX 3090"
        # The n-gram table the file shares is read from disk as it is used:
        # nothing is set aside for it, and the plan says so on its own row.
        assert [row[:2] for row in found.rows] == [("On the card", "19.0 GB"),
                                                   ("In system RAM", "6.0 GB"),
                                                   ("Read from disk as it is used", "11.0 GB")]
        assert 'data-kind="fits"' in drawn
        assert "cache 4.0 · weights 13.0 · working 2.0" in drawn

    def test_the_processor_is_priced_at_what_it_holds_in_system_ram(self, machine, shelf,
                                                                     monkeypatch):
        """The runtime's estimate counts device memory, and a processor placement
        has none: every figure in it is zero. The plan prices the same
        placement with every block on a device instead -- the same bytes, in
        system RAM -- as the mockup's "weights · cache · working" says."""
        import mc_llm_context

        model = shelf.install("qwen4-iq4", shelf.today)
        shelf.install("qwen4-q3", shelf.today)
        machine.record("card:0", model.path)
        asked = []

        def estimate(path, placement, gguf=None):
            asked.append((Path(path), placement))
            return SimpleNamespace(total_bytes=39 * GB, kv_bytes=15 * GB, state_bytes=0,
                                   weights_bytes=20 * GB, compute_bytes=4 * GB)

        monkeypatch.setattr(mc_llm_context, "estimate", estimate)
        # Whatever a placement on no device says about experts, every one of
        # them is in system RAM with the rest of the model.
        machine.price("cpu", context=262_144, card=0, placement=mc_llm_context.Placement(
            gpu_layers=mc_llm_context.NO_LAYERS, context=262_144, on_gpu=False,
            cpu_expert_layers=mc_llm_context.ALL_EXPERTS))

        found = panel.plan("cpu", GROUP)

        assert [placement for _path, placement in asked] == [mc_llm_context.Placement(
            gpu_layers=mc_llm_context.ALL_LAYERS, context=262_144, on_gpu=True,
            cpu_expert_layers=mc_llm_context.NO_EXPERTS, uma=False)]
        assert asked[0][0] == shelf.installed["qwen4-q3"].path
        assert found.rows[0] == ("In system RAM", "39.0 GB",
                                 "weights 20.0 · cache 15.0 · working 4.0")
        assert found.rows[1][:2] == ("Free RAM needed", "39.0 GB")

    def test_a_card_counts_the_whole_blocks_it_leaves_in_system_ram(self, machine, shelf,
                                                                   monkeypatch):
        """In system RAM: the experts moved off the card and any whole blocks a
        partial offload left there, by the estimate's own arithmetic."""
        import mc_gguf
        import mc_llm_context

        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("cpu", model.path)
        monkeypatch.setattr(mc_gguf, "describe", lambda path: SimpleNamespace(
            file_bytes=40 * GB, block_count=40, expert_share=0.5, usable=True))
        machine.price("card:0", card=19 * GB, ram=20 * GB,
                      placement=mc_llm_context.Placement(
                          gpu_layers=30, context=131_072,
                          cpu_expert_layers=mc_llm_context.ALL_EXPERTS))

        found = panel.plan("card:0", GROUP)

        # Every block's weights on the card would be 20 GB (the experts are
        # half the file and all moved); 30 of 40 blocks put 15 GB there.
        assert found.rows[1] == ("In system RAM", "25.0 GB", "every expert · whole blocks 5.0")
        assert "19.0 GB on the card, 25.0 GB in system RAM" in panel.plan_html(found, True)

        machine.price("card:0", card=19 * GB, ram=5 * GB,
                      placement=mc_llm_context.Placement(context=131_072,
                                                         cpu_expert_layers=10))
        experts = panel.plan("card:0", GROUP)
        assert experts.rows[1] == ("In system RAM", "5.0 GB", "25% of the experts")
        # The Quick switch's line, in the mockup's words while experts are all.
        assert ("19.0 GB on the card, 5.0 GB of experts in system RAM"
                in panel.plan_html(experts, True))

    def test_a_file_not_downloaded_offers_its_download_and_no_switch(self, machine, shelf):
        shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", shelf.installed["qwen4-iq4"].path)
        shelf.default = shelf.today

        view = panel.run_on_view("cpu", GROUP)
        found = panel.plan("cpu", GROUP)

        assert found.downloadable and not found.switchable
        assert found.title == "UD-Q3_K_XL is not downloaded yet"
        assert view["go"]["visible"] is False
        assert view["download"]["visible"] is True
        assert view["target_row"]["visible"] is True and view["first"]["visible"] is False
        assert machine.asked == [], "a file that is not there is not priced"

    def test_a_refusal_offers_exactly_what_it_allows(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("cpu", model.path)

        machine.price("card:0", refusal=refusal("wangp"))
        wangp = panel.run_on_view("card:0", GROUP)
        assert wangp["wangp"]["visible"] is True
        assert wangp["once"]["visible"] is False
        assert wangp["go"]["visible"] is False and wangp["again"]["visible"] is True

        machine.price("card:0", refusal=refusal("card", fits_at=98_304))
        card = panel.run_on_view("card:0", GROUP)
        assert card["once"] == {"value": "Start once at 98,304 tokens", "visible": True}
        assert card["wangp"]["visible"] is False and card["go"]["visible"] is False
        assert "Nothing was stopped." in card["plan"]

        machine.price("card:0", refusal=refusal("card"))
        assert panel.run_on_view("card:0", GROUP)["once"]["visible"] is False

    def test_a_refusal_while_a_server_runs_says_it_keeps_running(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("cpu", model.path)
        machine.server.up = True
        machine.price("card:0", ram_refusal=refusal("ram", fits_at=131_072))

        found = panel.plan("card:0", GROUP)

        assert found.title == "Not switched: not enough free system RAM"
        assert "The Processor server keeps running." in found.notes
        assert found.once_offered

    def test_the_device_running_now_says_so_and_offers_nothing(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)
        machine.server.up = True

        view = panel.run_on_view("card:0", GROUP)

        assert "Running on the RTX 3090 now" in view["plan"]
        assert view["go"]["visible"] is False

    def test_a_device_recorded_but_stopped_is_started_not_switched(self, machine, shelf,
                                                                  table):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)

        assert panel.run_on_view("card:0", GROUP)["go"] == {"value": "Start on RTX 3090",
                                                            "visible": True}
        shelf.install("qwen4-q3", shelf.today)
        assert panel.run_on_view("cpu", GROUP)["go"]["value"] == "Switch to Processor"
        # Another file on the same card is a switch of file.
        shelf.install("qwen4-q5", shelf.today)
        table.set_file(GROUP, "gpu:0", "qwen4-q5")
        assert panel.run_on_view("card:0", GROUP)["go"]["value"] == "Switch to UD-Q5_K_XL"


# --------------------------------------------------------------------------- #
# Switch: price, record, start; the records put back on a refusal
# --------------------------------------------------------------------------- #


class TestSwitch:
    @pytest.fixture
    def running_on_the_card(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        shelf.install("qwen4-q3", shelf.today)
        machine.record("card:0", model.path)
        machine.server.up = True
        return model

    def test_a_refused_switch_records_nothing_and_stops_nothing(self, machine, shelf, table,
                                                                running_on_the_card):
        before = machine.state.read_bytes()
        machine.price("cpu", ram_refusal=refusal("ram", fits_at=65_536))

        outcome = panel.switch("cpu", group_name=GROUP)

        assert not outcome.ok and outcome.refusal is not None
        assert "keeps running" in outcome.message
        assert machine.state.read_bytes() == before
        assert machine.events == [] and machine.started == []
        assert table.calls == []

    @pytest.mark.parametrize("record_only", [False, True])
    def test_a_switch_waits_for_a_reply_being_written(self, machine, shelf, table,
                                                      running_on_the_card, monkeypatch,
                                                      record_only):
        """A reply holds the broker as an LLM workload, and a switch records what
        the next start replaces the server with: refused meanwhile, as the
        backbone switch always was, so nothing is taken out from under it."""
        import mc_broker

        before = machine.state.read_bytes()
        reply = types.SimpleNamespace(family=mc_broker.FAMILY_LLM, label="Conversation reply")
        monkeypatch.setattr(mc_broker, "active", lambda: reply)

        outcome = panel.switch("cpu", group_name=GROUP, record_only=record_only)

        assert not outcome.ok
        assert "The LLM is busy (Conversation reply)" in outcome.message
        assert machine.state.read_bytes() == before
        assert machine.events == [] and machine.started == []
        assert table.calls == []

    def test_an_image_on_the_card_is_no_reason_to_refuse_a_switch(self, machine, shelf, table,
                                                                  running_on_the_card,
                                                                  monkeypatch):
        import mc_broker

        image = types.SimpleNamespace(family=mc_broker.FAMILY_IMAGE, label="txt2img")
        monkeypatch.setattr(mc_broker, "active", lambda: image)

        assert panel.switch("cpu", group_name=GROUP).ok

    def test_a_switch_records_the_device_and_its_file_then_starts(self, machine, shelf, table,
                                                                  running_on_the_card):
        outcome = panel.switch("cpu", group_name=GROUP)

        assert outcome.ok
        recorded = machine.read()
        assert recorded["place"] == "cpu"
        assert recorded["model"] == str(shelf.installed["qwen4-q3"].path)
        assert machine.started and machine.started[0]["place"] == "cpu"
        assert table.calls == [(GROUP, "cpu:-1", "qwen4-q3")]

    def test_a_start_that_refuses_after_all_puts_every_record_back(self, machine, shelf,
                                                                   table,
                                                                   running_on_the_card):
        """The room can go between the price and the start. Then the state file
        is as it was before the press, byte for byte, and the device keeps the
        file it had."""
        before = machine.state.read_bytes()
        machine.start_fails = refusal("ram", fits_at=65_536)

        outcome = panel.switch("cpu", group_name=GROUP)

        assert not outcome.ok
        assert "Not switched: not enough free system RAM" in outcome.message
        assert machine.started, "it was started"
        assert machine.state.read_bytes() == before
        assert table.calls == []

    def test_a_start_that_fails_says_the_previous_setup_is_back(self, machine, shelf,
                                                                running_on_the_card):
        before = machine.state.read_bytes()
        machine.start_fails = RuntimeError("llama-server exited with code 3")

        outcome = panel.switch("cpu", group_name=GROUP)

        assert not outcome.ok
        assert "The previous setup is recorded again." in outcome.message
        assert machine.state.read_bytes() == before

    def test_switch_when_wangp_is_idle_records_and_starts_nothing(self, machine, shelf, table,
                                                                 running_on_the_card):
        machine.price("cpu", refusal=refusal("wangp"))

        outcome = panel.switch("cpu", record_only=True, group_name=GROUP)

        assert outcome.ok and "waits until WanGP is idle" in outcome.message
        assert machine.read()["place"] == "cpu"
        assert machine.started == [] and machine.events == []
        assert table.calls == [(GROUP, "cpu:-1", "qwen4-q3")]

    def test_start_once_asks_for_the_shorter_context_and_takes_it_back_on_failure(
            self, machine, shelf, running_on_the_card):
        target = shelf.installed["qwen4-q3"].path

        assert panel.switch("cpu", once=98_304, group_name=GROUP).ok
        assert machine.once == [("start_once", target, 98_304)]

        machine.once.clear()
        machine.start_fails = refusal("ram")
        machine.record("card:0", running_on_the_card.path)
        assert not panel.switch("cpu", once=65_536, group_name=GROUP).ok
        assert machine.once == [("start_once", target, 65_536), ("clear_once", target)]

    def test_a_file_not_downloaded_is_refused_before_anything_is_recorded(self, machine,
                                                                         shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)
        before = machine.state.read_bytes()

        outcome = panel.switch("cpu", group_name=GROUP)

        assert not outcome.ok and "not downloaded yet" in outcome.message
        assert machine.state.read_bytes() == before

    def test_the_go_press_says_it_is_starting_then_draws_the_outcome(self, machine, shelf,
                                                                    running_on_the_card):
        import gradio as gr

        progress = gr.Progress()
        answers = list(panel.on_go("cpu", GROUP, progress))

        assert len(answers) == 2
        assert "Starting on the Processor" in on(answers[0])["notice"]
        assert machine.read()["place"] == "cpu"


# --------------------------------------------------------------------------- #
# Download: one chooser, one status line, one button
# --------------------------------------------------------------------------- #


class TestDownload:
    @pytest.fixture
    def wanting_the_processor_file(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)
        shelf.default = shelf.today
        return model

    def test_the_folder_is_the_default_where_it_fits_else_the_first_that_does(self, machine,
                                                                            shelf):
        other = shelf.root / "d" / "Models"
        shelf.listed.append(other)
        shelf.default = shelf.today

        choices, chosen = panel.download_targets("qwen4-q3")
        assert chosen == str(shelf.today)
        assert choices[0][0].startswith("Today's folder · default · today's folder · ")

        shelf.fits[shelf.today] = (False, "Needs 30.9 GB: not enough room")
        choices, chosen = panel.download_targets("qwen4-q3")
        assert chosen == str(other)
        assert "Needs 30.9 GB: not enough room" in dict((v, l) for l, v in choices)[
            str(shelf.today)]

    def test_download_and_use_downloads_where_it_was_told_then_switches(
            self, machine, shelf, table, wanting_the_processor_file):
        import gradio as gr

        folder = str(shelf.today)
        answers = list(panel.on_download("cpu", GROUP, folder, True, gr.Progress()))

        assert ("download", "qwen4-q3", shelf.today, True) in shelf.calls
        statuses = [on(answer)["status"] for answer in answers[:-1]]
        assert any("Downloading UD-Q3_K_XL." in status and "42%" in status
                   for status in statuses)
        assert any("The same table, linked rather than copied" in status for status in statuses)
        # And use: the file kept for the device, and the switch to it, after
        # the download -- the start read the file the download put there.
        assert table.calls and set(table.calls) == {(GROUP, "cpu:-1", "qwen4-q3")}
        assert machine.started and machine.started[-1]["place"] == "cpu"
        assert machine.started[-1]["model"] == str(shelf.installed["qwen4-q3"].path)

    def test_without_a_folder_nothing_is_downloaded(self, machine, shelf,
                                                    wanting_the_processor_file):
        import gradio as gr

        answers = list(panel.on_download("cpu", GROUP, None, False, gr.Progress()))

        # Said at once, as a warning, before anything starts: no status line.
        assert len(answers) == 1
        answer = on(answers[0])
        assert "Choose where it goes first." in answer["notice"]
        assert "mc-llm-notice-warn" in answer["notice"]
        assert not [call for call in shelf.calls if call[0] == "download"]

    def test_the_download_itself_will_not_go_nowhere(self, shelf):
        """The library is never asked to download into no folder, whoever asks."""
        watch = SimpleNamespace(on_status=print, on_progress=print, on_step=print)

        with pytest.raises(RuntimeError, match="Choose where it goes first."):
            panel.download("qwen4-q3", "", False, watch, threading.Event())

        assert shelf.calls == []

    def test_a_download_that_fails_uses_nothing_and_starts_nothing(self, machine, shelf, table,
                                                                  wanting_the_processor_file):
        import gradio as gr

        before = machine.state.read_bytes()
        shelf.download_error = LibraryError("The drive is full.")

        answer = on(last(panel.on_download("cpu", GROUP, str(shelf.today), False,
                                           gr.Progress())))

        assert "The drive is full." in answer["notice"]
        assert table.calls == [] and machine.started == []
        assert machine.state.read_bytes() == before

    def test_cancel_stops_the_download_and_changes_nothing(self, machine, shelf, table,
                                                           wanting_the_processor_file):
        import gradio as gr

        before = machine.state.read_bytes()
        shelf.download_waits = True
        pressed = threading.Thread(target=lambda: (shelf.started.wait(10),
                                                   panel.on_cancel_download()))
        pressed.start()
        answer = on(last(panel.on_download("cpu", GROUP, str(shelf.today), False,
                                           gr.Progress())))
        pressed.join(10)

        # The library keeps what arrived, and the sentence says so: one that
        # said it was gone sent people to download it all again.
        assert "Download cancelled. What arrived is kept" in answer["notice"]
        assert "gone" not in answer["notice"]
        assert table.calls == [] and machine.started == []
        assert machine.state.read_bytes() == before
        assert "Nothing is running to cancel." in panel.on_cancel_download()

    def test_the_first_download_asks_where_models_go(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)

        view = panel.run_on_view("cpu", GROUP)

        assert view["first"]["visible"] is True and view["target_row"]["visible"] is False
        assert "You haven't picked a models folder yet" in html.unescape(view["first_intro"])
        assert view["drive"]["value"] == str(shelf.root / "d"), "the roomiest drive"
        assert view["first_folder"]["value"] == str(shelf.root / "d" / "Models")

    def test_use_this_folder_makes_it_the_default_and_looks_there(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)
        chosen = shelf.root / "d" / "Models"

        answer = on(panel.on_first_folder("cpu", GROUP, str(chosen)))

        assert ("add_folder", chosen, True) in shelf.calls
        assert ("models", "refresh") in shelf.calls
        assert answer["first"]["visible"] is False and answer["target_row"]["visible"] is True
        assert answer["target"]["value"] == str(chosen)

    def test_a_drive_suggests_its_own_folder(self, shelf):
        assert panel.on_drive(str(shelf.root / "c"))["value"] == str(shelf.root / "c" /
                                                                    "Models")


# --------------------------------------------------------------------------- #
# Move: copy, check, point at the copy, then delete
# --------------------------------------------------------------------------- #


class TestMove:
    @pytest.fixture
    def two_folders(self, machine, shelf):
        other = shelf.root / "d" / "Models"
        shelf.listed.append(other)
        shelf.default = other
        model = shelf.install("qwen4-iq4", shelf.today)
        return model, other

    def test_restart_stops_and_starts_again_only_what_ran_from_the_moved_model(
            self, machine, two_folders):
        model, other = two_folders
        new = other / "qwen4-iq4" / "model.gguf"
        machine.record("card:0", model.path)
        machine.server.up = True
        writer = Server(machine, config=configuration("cpu", "elsewhere.gguf"), up=True,
                        name="writer")
        idle = Server(machine, config=configuration("cpu", model.path), up=False, name="idle")
        machine.servers += [writer, idle]

        panel.restart(model.path, new)

        assert machine.events == [("stop", "studio"), ("client", "studio")]
        assert writer.up and not idle.up

    def test_a_restart_that_fails_leaves_no_server_on_the_copy(self, machine, two_folders):
        model, other = two_folders
        new = other / "qwen4-iq4" / "model.gguf"
        machine.record("card:0", new)
        machine.server.up = True
        machine.server.fails = RuntimeError("did not start")

        with pytest.raises(RuntimeError):
            panel.restart(model.path, new)

        assert machine.events == [("stop", "studio"), ("client", "studio"),
                                  ("stop", "studio")]
        assert not machine.server.up

    def test_a_move_hands_the_library_the_restart_and_says_what_happened(self, machine, shelf,
                                                                        two_folders):
        import gradio as gr

        model, other = two_folders
        machine.record("card:0", model.path)
        machine.server.up = True

        answers = list(panel.on_move(model.key, str(other), "card:0", GROUP, gr.Progress()))
        status = answers[-1][0]

        assert ("move", model.key, other) in shelf.calls
        assert ("restart", model.path, other / "qwen4-iq4" / "model.gguf") in shelf.calls
        assert machine.events == [("stop", "studio"), ("client", "studio")]
        assert "Moved. LLM Studio uses the copy now." in status
        assert "A program still holds it; it is deleted at the next start." in status
        assert 'data-state="left"' in status
        assert len(answers[-1]) == 1 + len(panel.FULL_PARTS)

    def test_a_cancelled_move_says_the_original_is_where_it_was(self, machine, shelf,
                                                                two_folders):
        import gradio as gr

        model, other = two_folders
        shelf.move_waits = True
        pressed = threading.Thread(target=lambda: (shelf.started.wait(10),
                                                   panel.on_move_cancel()))
        pressed.start()
        answers = list(panel.on_move(model.key, str(other), "card:0", GROUP, gr.Progress()))
        pressed.join(10)

        assert "Move cancelled. The original is where it was" in answers[-1][0]

    def test_a_move_that_fails_says_why_and_never_that_it_moved(self, machine, shelf,
                                                                two_folders):
        import gradio as gr

        model, other = two_folders
        shelf.move_error = LibraryError("The copy did not match the original. Nothing moved.")

        answers = list(panel.on_move(model.key, str(other), "card:0", GROUP, gr.Progress()))
        status = answers[-1][0]

        assert "The copy did not match the original. Nothing moved." in status
        assert "mc-llm-notice-error" in status
        assert "Moved." not in status.replace("Nothing moved.", "")

    def test_cancel_with_no_move_running_closes_the_panel(self):
        status, column = panel.on_move_cancel()

        assert status == "" and column == {"visible": False}

    def test_a_model_is_listed_under_its_own_folder_with_a_move(self, machine, shelf,
                                                                two_folders):
        model, other = two_folders

        drawn = html.unescape(panel.folders_html())
        blocks = {}
        for block in drawn.split('<div class="mc-llm-setup-folder" ')[1:]:
            path = block.split('<div class="mc-llm-setup-folder-path">', 1)[1].split("<", 1)[0]
            blocks[path] = block

        # Each folder by its path, as the mockup draws it, and the model under
        # the folder it is in -- with a Move… -- and not under the other.
        assert set(blocks) == {str(shelf.today), str(other)}
        assert f'data-key="{model.key}">Move…' in blocks[str(shelf.today)]
        assert "Today's folder · " in blocks[str(shelf.today)]
        assert "data-key" not in blocks[str(other)]
        assert 'data-default="true"' in blocks[str(other)]
        assert "Default for new downloads · " in blocks[str(other)]

    def test_a_model_is_offered_every_folder_but_its_own(self, machine, shelf, two_folders):
        model, other = two_folders

        choices, preferred = panel.move_targets(model)

        assert [value for _label, value in choices] == [str(other)]
        assert preferred == str(other)

    def test_the_move_panel_says_where_the_model_is_now(self, machine, shelf, two_folders):
        model, _other = two_folders

        drawn = panel.move_intro(model)

        assert "now in Today&#x27;s folder" in drawn or "now in Today's folder" in drawn


# --------------------------------------------------------------------------- #
# Steps, the running line, and Loaded now
# --------------------------------------------------------------------------- #


class TestWhatIsSaid:
    def test_each_step_on_its_line_with_its_note_and_a_fraction_only_while_it_runs(self):
        drawn = panel.steps_html([
            Step("Download the 19.4 GB file", "Running", 0.42),
            Step("Check SHA-256", "Waiting", 0.5),
            Step("Reuse the n-gram table", "Linked, no download",
                 note="Already in D:\\Models"),
            Step("Delete the original", "Left in place", note="Still held"),
        ])

        assert drawn.count('<li class="mc-llm-setup-step"') == 4
        assert "Running · 42%" in drawn
        assert "Waiting · 50%" not in drawn
        assert '<span class="mc-llm-setup-step-note">Already in D:\\Models</span>' in drawn
        assert 'data-state="done"' in drawn and 'data-state="left"' in drawn
        assert panel.steps_html([]) == ""

    def test_the_running_line_names_the_model_the_file_the_device_and_the_context(
            self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)
        machine.server.up = True

        drawn = panel.running_line()

        assert 'data-state="running"' in drawn
        assert "Running: Qwen4 35B-A3B · UD-IQ4_XS on RTX 3090 · 262,144 tokens" in drawn
        assert "Loaded: Qwen4" in panel.running_line("Loaded")

    def test_a_start_waiting_for_wangp_says_so(self, machine):
        machine.server.waiting = "Waiting for WanGP to give back the RTX 3090"

        assert panel.running_line() == ('<div class="mc-llm-setup-running" data-state="waiting">'
                                        'Waiting for WanGP to give back the RTX 3090</div>')

    def test_the_running_line_never_costs_the_tab_its_answer(self, machine, monkeypatch):
        def broken(role=""):
            raise OSError("unreadable")

        monkeypatch.setattr(mc_llm_runtime, "config", broken)

        assert "could not be read" in panel.running_line()

    def test_loaded_now_lists_each_device_and_wangp_on_its_card(self, machine, shelf,
                                                               monkeypatch):
        import mc_wangp

        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)
        machine.server.up = True
        monkeypatch.setattr(mc_wangp, "presence",
                            lambda: SimpleNamespace(running=True, card=0, generating=False))

        drawn = panel.loaded_html()

        assert "Qwen4 35B-A3B · UD-IQ4_XS · 18.0 GB, WanGP, idle" in drawn
        assert drawn.count("Nothing") == 2

    def test_loaded_now_says_what_llama_servers_copies_of_conversations_take(
            self, machine, shelf, monkeypatch):
        """Its copies of conversations set aside for another, in system RAM to come back
        to (mc_llm_prompt_ram), as its log last said."""
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)
        machine.server.up = True
        monkeypatch.setattr(mc_llm_runtime.runtime, "prompt_cache_bytes",
                            lambda: 1_300_000_000, raising=False)
        monkeypatch.setattr(mc_llm_runtime.runtime, "running", lambda: True, raising=False)

        drawn = panel.loaded_html()

        assert "conversations kept by llama-server · 1.2 GB" in drawn

        monkeypatch.setattr(mc_llm_runtime.runtime, "prompt_cache_bytes", lambda: None, raising=False)
        assert "conversations kept" not in panel.loaded_html()


# --------------------------------------------------------------------------- #
# The model: the file each device runs, Change… and a file of one's own
# --------------------------------------------------------------------------- #


class TestTheModel:
    def test_the_table_has_a_row_per_device_with_change(self, machine, shelf, table):
        shelf.install("qwen4-iq4", shelf.today)
        table.set_file(GROUP, "gpu:0", "qwen4-iq4")

        drawn = panel.table_html(GROUP)

        assert drawn.count('class="mc-llm-setup-change"') == 3
        assert 'data-place="card:0"' in drawn and 'data-place="cpu"' in drawn
        assert "Today&#x27;s folder" in drawn or "Today's folder" in drawn
        assert drawn.count("Not downloaded") == 2

    def test_change_opens_the_picker_on_the_file_in_use(self, machine, shelf, table):
        shelf.install("qwen4-iq4", shelf.today)
        table.set_file(GROUP, "gpu:0", "qwen4-iq4")
        payload = json.dumps({"action": "change", "place": "card:0"})

        column, title, files, token, *rest = panel.on_nominated(payload, GROUP)

        assert column == {"visible": True}
        assert "File for the RTX 3090" in title
        assert files["value"] == "qwen4-iq4"
        labels = dict((value, label) for label, value in files["choices"])
        assert labels["qwen4-iq4"].endswith(" · in use")
        assert labels["qwen4-q5"].endswith(" · not downloaded")
        assert token == "card:0" and rest == [{}] * 5

    def test_use_this_file_keeps_it_for_that_device(self, machine, shelf, table):
        answer = panel.on_use_tier("cpu", "qwen4-q5", "card:0", GROUP)

        assert answer[0] == {"visible": False}
        assert table.calls == [(GROUP, "cpu:-1", "qwen4-q5")]
        assert "The Processor runs that file from now on." in on(answer[1:])["notice"]

    def test_move_is_nominated_with_the_models_key(self, machine, shelf):
        other = shelf.root / "d" / "Models"
        shelf.listed.append(other)
        model = shelf.install("qwen4-iq4", shelf.today)
        payload = json.dumps({"action": "move", "key": model.key})

        answer = panel.on_nominated(payload, GROUP)

        assert answer[:4] == ({},) * 4
        assert answer[4] == {"visible": True}
        assert "Move Qwen4 35B-A3B" in answer[5]
        assert answer[6]["value"] == str(other)
        assert answer[7] == model.key

    def test_a_nomination_the_panel_cannot_read_changes_nothing(self, machine):
        for payload in ("", "not json", json.dumps(["change"]), json.dumps({"action": "x"})):
            assert panel.on_nominated(payload, GROUP) == ({},) * 9


# --------------------------------------------------------------------------- #
# The values: every choice writes its option, the value and never the label
# --------------------------------------------------------------------------- #


def _bindings(component) -> list:
    return [kwargs for _kind, kwargs in getattr(component, "_callbacks", [])]


def _saved(component):
    """The handler a control saves through, and the option it writes."""
    found = [kwargs["fn"] for kwargs in _bindings(component)]
    assert len(found) == 1, found
    return found[0]


@pytest.fixture
def built(machine, shelf, monkeypatch):
    import mc_llm_studio

    monkeypatch.setattr(mc_llm_studio, "_apply_model",
                        lambda model, mmproj, role="": ("noted", "", str(model), str(mmproj)))
    monkeypatch.setattr(mc_llm_studio, "_apply_runtime",
                        lambda path, device, role="": ("noted", "", "", ""))
    monkeypatch.setattr(mc_llm_studio, "_unload_model", lambda: ("", ""))
    monkeypatch.setattr(mc_llm_studio, "_suggest_projector", lambda path: ("", "noted"))
    return panel.build()


class TestTheValues:
    def test_every_choice_a_radio_offers_is_a_value_its_option_knows(self, built):
        """A label written where a value belongs is a setting the runtime reads
        as its default, which is a setting that silently does nothing."""
        import mc_broker
        import mc_card_queue
        import mc_llm_vision
        import mc_plan
        import mc_wangp

        for name, table in (("residency_mode", mc_broker.MODES),
                            ("image_card", mc_card_queue.MODES),
                            ("release", mc_llm_runtime.RELEASE_MODES),
                            ("wangp_mode", mc_wangp.MODES),
                            ("projector", mc_llm_vision.PROJECTOR_MODES),
                            ("window", mc_llm_runtime.FULL_WINDOW_MODES),
                            ("slots", mc_llm_runtime.SLOT_MODES),
                            ("processes", mc_llm_runtime.PROCESS_MODES),
                            ("sharing", mc_llm_runtime.SHARING_MODES),
                            ("cap", mc_plan.CAP_MODES)):
            offered = [value for _label, value in built[name].choices]
            assert set(offered) <= set(dict(table)), name

    def test_each_choice_writes_its_option(self, built, host):
        import mc_broker
        import mc_card_queue
        import mc_llm_slot_cache
        import mc_llm_template
        import mc_llm_vision
        import mc_wangp

        opts = host.shared.opts
        for name, option, value, written in (
                ("residency_mode", mc_broker.OPT_MODE, mc_broker.MODE_EXCLUSIVE,
                 mc_broker.MODE_EXCLUSIVE),
                ("image_card", mc_card_queue.OPT_MODE, mc_card_queue.SHARE,
                 mc_card_queue.SHARE),
                ("release", mc_llm_runtime.OPT_RELEASE, mc_llm_runtime.RELEASE_SYSTEM_RAM,
                 mc_llm_runtime.RELEASE_SYSTEM_RAM),
                ("wangp_mode", mc_wangp.OPT_MODE, mc_wangp.MODE_OFF, mc_wangp.MODE_OFF),
                ("projector", mc_llm_vision.OPT_PROJECTOR, mc_llm_vision.PROJECTOR_ON_DEMAND,
                 mc_llm_vision.PROJECTOR_ON_DEMAND),
                ("slots", mc_llm_runtime.OPT_LLM_SLOTS, "2", "2"),
                ("window", mc_llm_runtime.OPT_FULL_WINDOW, mc_llm_runtime.FULL_WINDOW_NEVER,
                 mc_llm_runtime.FULL_WINDOW_NEVER),
                ("every", mc_llm_vision.OPT_EVERY_PICTURE, "on", True),
                ("marker", mc_llm_template.OPT_KEEP_MARKER, "drop", False)):
            assert _saved(built[name])(value) == "", name
            assert getattr(opts, option) == written, name
        # Conversation caches answer with the line under them as well
        # (tests/test_llm_ram_disk_caches.py).
        for value, written in (("on", True), ("off", False)):
            said, line = _saved(built["saved"])(value)
            assert getattr(opts, mc_llm_slot_cache.OPT_SAVE) is written
            assert 'data-ram-disk="off"' in line
        assert said == ""

    def test_numbers_are_saved_as_numbers_and_never_below_nothing(self, built, host):
        import mc_llm_slot_cache
        import mc_memory
        import mc_wangp

        opts = host.shared.opts
        for name in ("budget", "kept_free", "wangp_threads"):
            kinds = [kind for kind, _kwargs in built[name]._callbacks]
            assert kinds == ["input"], name
        save = _bindings(built["budget"])[0]["fn"]
        assert save(12.5)[0] == ""
        assert getattr(opts, mc_llm_slot_cache.OPT_BUDGET_GB) == 12.5
        assert "less than nothing" in save(-1)[0]
        assert getattr(opts, mc_llm_slot_cache.OPT_BUDGET_GB) == 12.5
        assert _bindings(built["kept_free"])[0]["fn"](2) == ""
        assert getattr(opts, mc_memory.OPT_VRAM_RESERVE) == 2.0
        assert _bindings(built["wangp_threads"])[0]["fn"](6.0) == ""
        assert getattr(opts, mc_wangp.OPT_THREADS) == 6
        assert isinstance(getattr(opts, mc_wangp.OPT_THREADS), int)

    def test_custom_shows_its_amount_and_the_others_hide_it(self, built, host):
        import mc_plan

        saving = _saved(built["cap"])
        assert saving(mc_plan.CAP_CUSTOM) == ("", {"visible": True})
        assert getattr(host.shared.opts, mc_plan.OPT_CAP_MODE) == mc_plan.CAP_CUSTOM
        assert saving(mc_plan.CAP_OFF) == ("", {"visible": False})


# --------------------------------------------------------------------------- #
# The wiring: every press answers one value per output
# --------------------------------------------------------------------------- #


def _everything(built) -> list:
    found, seen = [], set()
    for value in built.values():
        for component in (value if isinstance(value, list) else [value]):
            if id(component) in seen or not hasattr(component, "_callbacks"):
                continue
            seen.add(id(component))
            found.append(component)
    return found


def _answers(fn, inputs) -> list:
    answer = fn(*[getattr(component, "value", None) for component in inputs])
    if isinstance(answer, types.GeneratorType):
        return list(answer)
    return [answer]


def _count(answer) -> int:
    return len(answer) if isinstance(answer, tuple) else 1


# What each kind of component can be bound to in Gradio 4.40.0, read from the
# wheel's own EVENTS. The stand-in host gives every component every listener --
# a Number there has a blur -- so a binding the real host does not offer is
# found here or nowhere: the Setup's numbers were first bound to a Number's
# blur, which 4.40 has not got, and on a real page they were saved on Enter
# alone.
GRADIO_440_EVENTS = {
    "Dropdown": {"blur", "change", "focus", "input", "key_up", "select"},
    "Radio": {"change", "input", "select"},
    "Textbox": {"blur", "change", "focus", "input", "select", "submit"},
    "Slider": {"change", "input", "release"},
    "Number": {"change", "focus", "input", "submit"},
    "Checkbox": {"change", "input", "select"},
    "Markdown": {"change"},
    "Button": {"click"},
    "HTML": {"change"},
    "State": {"change"},
    "File": {"change", "clear", "delete", "select", "upload"},
    "DownloadButton": {"click"},
    "UploadButton": {"click", "upload"},
    "Timer": {"tick"},
}

# The presses that start something: a second press of one while it runs is
# dropped (Gradio's "once"), never a second start.
ACTIONS = {"on_go", "on_once", "on_download", "on_move", "on_quick_go", "on_quick_once"}


@pytest.fixture
def made(machine, shelf, monkeypatch):
    """Every component the Setup and the Quick switch make, whether the build
    hands it back or not (the page's hidden nomination button it does not)."""
    import gradio

    base = gradio.Number.__mro__[1]
    found = []
    original = base.__init__

    def keep(self, *args, **kwargs):
        original(self, *args, **kwargs)
        found.append(self)

    monkeypatch.setattr(base, "__init__", keep)
    panel.build()
    panel.build_quick_switch()
    return found


def _bound(made) -> list:
    return [(type(component).__name__, event, kwargs)
            for component in made for event, kwargs in component._callbacks]


class TestTheTriggers:
    def test_every_event_bound_is_one_gradio_4_40_offers(self, made):
        bound = _bound(made)

        assert len(bound) > 40
        for kind, event, kwargs in bound:
            assert kind in GRADIO_440_EVENTS, kind
            assert event in GRADIO_440_EVENTS[kind], (kind, event, kwargs["fn"])

    def test_every_pick_and_every_number_sends_its_latest_value(self, made):
        """Gradio 4.40 drops an ``input`` made while the last one is still being
        answered ("once"), so a quick second tile, choice or digit never reached
        the server and the screen showed what was not saved. (The file browser
        a Browse button opens is the extension's own, and binds its own.)"""
        picks = [(kind, kwargs) for kind, event, kwargs in _bound(made)
                 if event == "input" and kwargs["fn"].__module__ == panel.__name__]

        assert {kind for kind, _kwargs in picks} == {"Radio", "Dropdown", "Number"}
        assert len(picks) > 20
        for kind, kwargs in picks:
            assert kwargs.get("trigger_mode") == "always_last", (kind, kwargs["fn"])

    def test_the_latest_change_or_move_pressed_is_the_one_opened(self, made):
        nominated = [kwargs for _kind, _event, kwargs in _bound(made)
                     if kwargs["fn"].__name__ == "on_nominated"]

        assert [kwargs.get("trigger_mode") for kwargs in nominated] == ["always_last"]

    def test_an_action_pressed_twice_starts_once(self, made):
        actions = [kwargs for _kind, event, kwargs in _bound(made)
                   if kwargs["fn"].__name__ in ACTIONS]

        assert {kwargs["fn"].__name__ for kwargs in actions} == ACTIONS
        for kwargs in actions:
            assert kwargs.get("trigger_mode", "once") == "once", kwargs["fn"]


class TestTheWiring:
    def test_every_binding_of_the_setup_answers_one_value_per_output(self, built):
        """Gradio refuses an answer of the wrong length when it is pressed, not
        when the tab is built; this presses every one."""
        pressed = 0
        for component in _everything(built):
            for kwargs in _bindings(component):
                outputs = kwargs.get("outputs") or []
                for answer in _answers(kwargs["fn"], kwargs.get("inputs") or []):
                    assert _count(answer) == len(outputs), kwargs["fn"]
                pressed += 1
        assert pressed > 30

    def test_every_handler_that_redraws_answers_in_the_full_order(self, built):
        full = built["full"]

        assert [built[name] for name in panel.FULL_PARTS] == full
        assert len(set(map(id, full))) == len(full)

    def test_the_long_presses_are_queued_and_the_rest_are_not(self, built):
        """Gradio draws its progress only for a queued press: the switch, the
        download, the move and ffmpeg's install (docs/07 §66.2) are queued, and
        Cancel is not, or it would wait behind the download it is meant to stop."""
        queued = {kwargs["fn"].__name__ for component in _everything(built)
                  for kwargs in _bindings(component) if kwargs.get("queue", True)}

        assert queued == {"on_go", "on_once", "on_download", "on_move", "on_install_ffmpeg"}

    def test_a_refresh_while_another_workspace_shows_changes_nothing(self, machine):
        assert set(map(repr, panel.on_refresh("chat"))) == {repr({})}

    def test_a_refresh_keeps_the_device_and_model_on_screen(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)

        answer = on(panel.on_refresh("setup", "cpu", GROUP))

        assert answer["run_on"]["value"] == "cpu"
        assert answer["group"]["value"] == GROUP
        assert "UD-Q3_K_XL is not downloaded yet" in answer["plan"]


# --------------------------------------------------------------------------- #
# Nothing the Settings page gave up is left without a control
# --------------------------------------------------------------------------- #


class TestEveryStoredSettingHasItsControl:
    """Settings -> Model Chain: LLM Studio keeps only the tab's switch; the rest
    is stored where it always was and drawn here (docs/07 §54.7). A stored
    setting no control of the Setup writes is one nobody can change any more,
    and a control that writes an option nobody registered is refused by the
    host's ``Options.set`` the moment it is used."""

    def _written(self, built, monkeypatch, tmp_path) -> set:
        written = set()
        real = panel.write_option

        def record(name, value):
            written.add(name)
            return real(name, value)

        monkeypatch.setattr(panel, "write_option", record)
        for component in _everything(built):
            for kwargs in _bindings(component):
                inputs = kwargs.get("inputs") or []
                if kwargs["fn"] is panel.use_data_folder:
                    kwargs["fn"](str(tmp_path))
                    continue
                _answers(kwargs["fn"], inputs)
        return written

    def test_every_stored_llm_setting_is_written_by_a_control_of_the_setup(
            self, built, host, monkeypatch, tmp_path):
        import mc_llm_paths
        import mc_llm_state
        import model_chain

        # A model's own context and cache type are kept per model now
        # (mc_llm_model_settings); these five are only the defaults a file of
        # the user's own is read at. The models folders are the library's.
        not_drawn = {mc_llm_state.OPT_CONTEXT_MODE, mc_llm_state.OPT_CONTEXT_BUFFER,
                     mc_llm_state.OPT_CONTEXT_SIZE, mc_llm_state.OPT_KV_TYPE_K,
                     mc_llm_state.OPT_KV_TYPE_V, mc_llm_paths.OPT_MODELS}
        written = self._written(built, monkeypatch, tmp_path)

        assert not_drawn <= set(model_chain.LLM_STORED)
        missing = set(model_chain.LLM_STORED) - not_drawn - written
        assert not missing, sorted(missing)
        assert not written & not_drawn

    def test_every_option_the_setup_writes_is_one_the_host_knows(
            self, built, host, monkeypatch, tmp_path):
        import model_chain  # noqa: F401  (registers the options)

        written = self._written(built, monkeypatch, tmp_path)

        assert written
        unknown = written - set(host.shared.options_templates)
        assert not unknown, sorted(unknown)


# --------------------------------------------------------------------------- #
# The Quick switch
# --------------------------------------------------------------------------- #


class TestTheQuickSwitch:
    @pytest.fixture
    def quick(self, machine):
        return panel.build_quick_switch()

    def test_every_binding_answers_one_value_per_output(self, quick, monkeypatch):
        import mc_llm_studio

        monkeypatch.setattr(mc_llm_studio, "_unload_model", lambda: ("", ""))
        for component in _everything(quick):
            for kwargs in _bindings(component):
                for answer in _answers(kwargs["fn"], kwargs.get("inputs") or []):
                    assert _count(answer) == len(kwargs["outputs"]), kwargs["fn"]

    def test_a_file_not_downloaded_offers_download_and_no_switch(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        machine.record("card:0", model.path)

        view = panel.quick_view("cpu", GROUP)

        assert view["quick_download"] == {"value": "Download UD-Q3_K_XL (25.0 GB)…",
                                          "visible": True}
        assert view["quick_go"] == {"visible": False}
        assert "Loaded: Qwen4 35B-A3B" not in view["quick_loaded"]

    def test_a_device_that_fits_offers_a_switch_in_a_line(self, machine, shelf):
        model = shelf.install("qwen4-iq4", shelf.today)
        shelf.install("qwen4-q3", shelf.today)
        machine.record("card:0", model.path)
        machine.server.up = True
        machine.price("cpu", card=22 * GB)

        view = panel.quick_view("cpu", GROUP)

        assert view["quick_go"] == {"value": "Switch to Processor", "visible": True}
        assert view["quick_download"]["visible"] is False
        assert "22.0 GB in system RAM" in view["quick_plan"]
        assert "Loaded: Qwen4 35B-A3B · UD-IQ4_XS on RTX 3090" in view["quick_loaded"]

    def test_it_is_drawn_when_it_opens_and_left_alone_when_it_closes(self, machine):
        assert panel.on_quick_open("", None, None) == ({},) * len(panel.QUICK_PARTS)
        assert len(panel.on_quick_open("model", None, None)) == len(panel.QUICK_PARTS)

    def test_download_opens_the_setup_on_the_same_device_and_model(self):
        import mc_llm_studio

        answer = mc_llm_studio._to_setup_download("cpu", GROUP)

        assert answer[:3] == ({"value": "setup"}, {"value": "cpu"}, {"value": GROUP})
        assert tuple(answer[3:]) == tuple(mc_llm_studio._sheet(""))


# --------------------------------------------------------------------------- #
# The script: Change… and Move… nominated through one box and one button
# --------------------------------------------------------------------------- #


PAGE = r"""
const timers = [];
globalThis.window = globalThis;
globalThis.setTimeout = (fn) => { timers.push(fn); return timers.length; };
globalThis.Event = class { constructor(type, init) { this.type = type; this.bubbles = !!(init && init.bubbles); } };
const listeners = [];
function parse(selector) {
    const id = selector.match(/^#([\w-]+)$/);
    if (id) return {id: id[1]};
    const found = selector.match(/^\.([\w-]+)(?:\[([\w-]+)\])?$/);
    if (found) return {cls: found[1], attr: found[2]};
    return {tag: selector.toUpperCase()};
}
function matches(node, selector) {
    return selector.split(",").map((part) => part.trim()).some((part) => {
        const wanted = parse(part);
        if (wanted.id) return node.id === wanted.id;
        if (wanted.cls) return node.classes.includes(wanted.cls)
            && (!wanted.attr || node.attrs[wanted.attr] !== undefined);
        return node.tagName === wanted.tag;
    });
}
function make(tag, options, parent) {
    const node = Object.assign({tagName: tag.toUpperCase(), id: "", classes: [], attrs: {},
        children: [], parent: null, value: "", disabled: false, events: [], clicks: 0}, options);
    node.getAttribute = (name) => (name in node.attrs ? node.attrs[name] : null);
    node.closest = (selector) => { let n = node; while (n) { if (matches(n, selector)) return n; n = n.parent; } return null; };
    node.querySelector = (selector) => { for (const child of node.children) {
        if (matches(child, selector)) return child; const deeper = child.querySelector(selector);
        if (deeper) return deeper; } return null; };
    node.dispatchEvent = (event) => { node.events.push([event.type, event.bubbles, node.value]); };
    node.click = () => { node.clicks += 1; journal.push(["press", box.value]); };
    if (parent) { node.parent = parent; parent.children.push(node); }
    return node;
}
const journal = [];
const root = make("div", {id: "root"});
const studio = make("div", {id: "mc-llm-studio"}, root);
const change = make("button", {classes: ["mc-llm-setup-change"], attrs: {"data-place": "card:0"}}, studio);
const label = make("span", {}, change);
const move = make("button", {classes: ["mc-llm-setup-move"], attrs: {"data-key": "managed:qwen4-iq4"}}, studio);
const other = make("button", {classes: ["mc-llm-other"]}, studio);
const outside = make("button", {classes: ["mc-llm-setup-change"], attrs: {"data-place": "cpu"}}, root);
const holder = make("div", {id: "mc-llm-setup-nominee"}, studio);
const box = make("textarea", {}, holder);
const buttonHolder = make("div", {id: "mc-llm-setup-nominate"}, studio);
const button = make("button", {}, buttonHolder);
globalThis.document = {
    addEventListener: (type, fn) => listeners.push([type, fn]),
    querySelector: (selector) => root.querySelector(selector),
};
globalThis.gradioApp = () => document;
SOURCE
SOURCE
function press(target) {
    let prevented = false;
    const event = {target, preventDefault() { prevented = true; }};
    listeners.filter(([type]) => type === "click").forEach(([, fn]) => fn(event));
    return prevented;
}
const results = {listeners: listeners.length};
results.change = press(label);
results.changeBox = box.value;
results.beforeTimers = button.clicks;
timers.splice(0).forEach((fn) => fn());
results.afterTimers = button.clicks;
results.move = press(move);
results.moveBox = box.value;
timers.splice(0).forEach((fn) => fn());
results.other = press(other);
results.outside = press(outside);
timers.splice(0).forEach((fn) => fn());
button.disabled = true;
press(change);
timers.splice(0).forEach((fn) => fn());
results.events = box.events;
results.journal = journal;
results.clicks = button.clicks;
console.log(JSON.stringify(results));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_script_nominates_change_and_move_and_nothing_else():
    """A press on Change… or Move… inside LLM Studio writes what it is about
    into the hidden box, says so with an input event, and then presses the
    hidden button -- so the box's value rides in the same request. Anything
    else, or the same button outside the studio, is left alone; and the script
    loaded twice listens once."""
    source = SCRIPT.read_text(encoding="utf-8")
    run = subprocess.run(["node", "-e", PAGE.replace("SOURCE", source)],
                         capture_output=True, text=True, timeout=60, check=True)
    found = json.loads(run.stdout.strip().splitlines()[-1])

    assert found["listeners"] == 1
    assert found["change"] is True
    assert json.loads(found["changeBox"]) == {"action": "change", "place": "card:0"}
    assert found["beforeTimers"] == 0 and found["afterTimers"] == 1
    assert found["move"] is True
    assert json.loads(found["moveBox"]) == {"action": "move", "key": "managed:qwen4-iq4"}
    assert found["other"] is False and found["outside"] is False
    # Each nomination's input event carried the value it nominated, and each
    # press came after it with that value already in the box.
    assert [event[:2] for event in found["events"]] == [["input", True]] * 3
    assert [json.loads(value)["action"] for _press, value in found["journal"]] == [
        "change", "move"]
    assert found["clicks"] == 2, "a disabled button is not pressed"
