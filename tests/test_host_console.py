"""No LoRA's name in the lines Forge writes on its own console (2026-12-30).

Asked whether Forge's own lines should be masked as well, the user: "Mask Forge console
too". The wordings are Forge Neo's (``extensions-builtin/sd_forge_lora``, at 137a0bb).
"""

from __future__ import annotations

import io
import logging
import sys
import types

import pytest

import mc_host_console
import mc_log_privacy

FOLDER = "C:\\Forge\\models\\Lora"
FILE = FOLDER + "\\people\\{}.safetensors"
NAMES = ("Jane_Doe-v2", "portrait", "made for Jane", "Jane (old), v3")


def tag(name):
    return mc_log_privacy.lora_tag(name)


@pytest.fixture(autouse=True)
def forge(monkeypatch):
    """Forge as it is for a LoRA it could not read: the folder known, the name not."""
    module = types.SimpleNamespace(available_networks={}, available_network_aliases={}, failed_networks={})
    monkeypatch.setitem(sys.modules, "networks", module)
    monkeypatch.setitem(sys.modules, "modules.shared_cmd_options", types.SimpleNamespace(
        cmd_opts=types.SimpleNamespace(lora_dir=FOLDER, lora_dirs=["/srv/more loras"])))
    monkeypatch.setattr(mc_log_privacy, "_known", (None, 0.0, ()))
    return module


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("line, expected", [
    ("[LORA] Loaded {name}.safetensors for KModel-UNet with 228 keys at weight 0.8 (skipped 0 keys) with "
     "on_the_fly = False",
     "[LORA] Loaded {tag} for KModel-UNet with 228 keys at weight 0.8 (skipped 0 keys) with on_the_fly = False"),
    ("[LORA] Loading {name}.safetensors for KModel with 3 unmatched keys",
     "[LORA] Loading {tag} for KModel with 3 unmatched keys"),
    ("[LORA] Mismatch {file} for KModel-CLIP with 9 keys mismatched in 1 keys",
     "[LORA] Mismatch {tag} for KModel-CLIP with 9 keys mismatched in 1 keys"),
    ("[LORA] LoRA mismatch for KModel: {file}", "[LORA] LoRA mismatch for KModel: {tag}"),
    ('Failed to load LoRA: "{name}"', 'Failed to load LoRA: "{tag}"'),
    ('Failed to read LoRA: "{file}"', 'Failed to read LoRA: "{tag}"'),
    ("Failed to load network {name} from {file}", "Failed to load network {tag} from {tag}"),
    ('reading metadata of "{file}": ValueError', 'reading metadata of "{tag}": ValueError'),
    ("Calculating sha256 for {file}: ", "Calculating sha256 for {tag}: "),
    ("No such file: '/srv/more loras/a b/{name}.pt'", "No such file: '{tag}'"),
])
def test_each_line_of_forges(name, line, expected):
    said = mc_host_console.clean(line.format(name=name, file=FILE.format(name)))
    assert said == expected.format(tag=tag(name))


def test_a_path_as_a_traceback_writes_it():
    path = FILE.format("Jane_Doe-v2")
    assert mc_host_console.clean(f"FileNotFoundError: [Errno 2] {path!r}") == \
        f"FileNotFoundError: [Errno 2] '{tag('Jane_Doe-v2')}'"


def test_skipped_loras_by_forges_own_record(forge):
    forge.failed_networks.update({"portrait": "LoRA does not exist",
                                  "Jane (old), v3": "cannot open " + FILE.format("Jane (old), v3")})
    said = mc_host_console.clean("Skipped LoRAs: " + ", ".join(
        f"{name} ({why})" for name, why in forge.failed_networks.items()))
    assert f"{tag('portrait')} (LoRA does not exist)" in said
    assert "Jane" not in said and "portrait" not in said and "people" not in said


def test_a_skipped_lora_forge_has_no_record_of_is_left_out():
    assert mc_host_console.clean("Skipped LoRAs: portrait (why)") == "Skipped LoRAs: …"


@pytest.mark.parametrize("line", [
    "loaded completely; 11.20 MB loaded, full load: True",
    "Calculating sha256 for C:\\Forge\\models\\Stable-diffusion\\Krea\\x.safetensors: ",
    "[Qwen] Composing 2 LoRA(s)...",
    "Patch LoRAs on-the-fly: False",
    "Re-Mapping Anima LoRA (28 to 40)",
])
def test_the_rest_of_forges_lines_are_forges(line):
    assert mc_host_console.clean(line) == line


@pytest.fixture
def unmasked():
    """Forge's loggers as they were before this extension, and put back after."""
    loggers = [logging.getLogger(name) for name in mc_host_console.LOGGERS]
    before = [(logger, list(logger.filters)) for logger in loggers]
    for logger in loggers:
        logger.filters[:] = []
    yield
    for logger, filters in before:
        logger.filters[:] = filters


def test_the_mask_is_put_on_forges_loggers_once(unmasked):
    mc_host_console.install()
    mc_host_console.install()
    logger = logging.getLogger("lora")
    assert len(logger.filters) == 1
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)
    file = FILE.format("portrait")
    try:
        logger.error('Failed to load LoRA: "%s"', "portrait")
        try:
            raise OSError(file)
        except OSError:
            logger.error("it failed", exc_info=True)
    finally:
        logger.removeHandler(handler)
    assert "OSError" in stream.getvalue() and tag("portrait") in stream.getvalue()
    assert "portrait" not in stream.getvalue()


def test_preload_masks_what_forge_prints_past_its_loggers(unmasked, monkeypatch, capsys):
    import importlib.util
    import pathlib

    errors = types.ModuleType("modules.errors")
    exec("import sys\ndef report(message):\n    print('***', message, file=sys.stderr)", errors.__dict__)
    monkeypatch.setitem(sys.modules, "modules.errors", errors)
    path = pathlib.Path(mc_host_console.__file__).with_name("preload.py")
    spec = importlib.util.spec_from_file_location("preload.py", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    before = list(sys.path)
    module.preload(None)
    assert sys.path == before
    errors.report(f"Failed to load network portrait from {FILE.format('portrait')}")
    said = capsys.readouterr().err
    assert said == f"*** Failed to load network {tag('portrait')} from {tag('portrait')}\n"
