"""A layout's run on Txt2Img (docs/28 §33): the Krea hook's three stages off -- each of
which would write over a prompt that is a layout already -- and the run's own size, as
Generate's inputs stand now."""

from __future__ import annotations

import mc_plus_forge as forge
from test_plus_forge import (TXT2IMG_NAMES, Control, Script, clean, host, place,  # noqa: F401
                             txt2img_inputs, wire_tab)


def frozen(monkeypatch):
    inputs, runner = txt2img_inputs(literals=False)
    start = len(runner.inputs)
    switches = [Control(elem, True, kind="Checkbox") for elem in forge.KREA_SWITCHES]
    runner.scripts.append(Script("Krea Creative Mode", start, start + len(switches)))
    runner.inputs.extend(switches)
    inputs.extend(switches)
    wire_tab(monkeypatch, "txt2img", inputs, runner)
    values = ["v-" + name for name in TXT2IMG_NAMES] + ["None", True, forge.SKIP, 1234, True, True, True]
    values[place(TXT2IMG_NAMES, "override_settings_texts")] = []
    values[place(TXT2IMG_NAMES, "width")] = 832
    values[place(TXT2IMG_NAMES, "height")] = 1216
    return {"values": values, "descriptors": forge.describe("txt2img")}


def switches(args):
    return [args[at] for at, descriptor in enumerate(forge.describe("txt2img"))
            if descriptor.get("elem_id") in forge.KREA_SWITCHES]


def test_the_krea_hooks_stages_are_off_for_a_layout_alone(host, monkeypatch):
    snapshot = frozen(monkeypatch)
    laid = forge.prepared("txt2img", snapshot, prompt='{"a": 1}', size=None, loras=[], layout=True)
    assert switches(laid) == [False, False, False]
    assert laid[place(TXT2IMG_NAMES, "prompt")] == '{"a": 1}'
    words = forge.prepared("txt2img", snapshot, prompt="a cat", size=None, loras=[])
    assert switches(words) == [True, True, True]


def test_a_runs_size_is_its_snapshots_own(host, monkeypatch):
    assert forge.run_size("txt2img", frozen(monkeypatch)) == {"width": 832, "height": 1216}
    assert forge.run_size("txt2img", {"values": [], "descriptors": []}) is None


def test_the_ids_are_the_krea_hooks_own():
    """Read from the hook's source: renaming a switch there leaves a layout's run with the
    stage on, writing over it."""
    from pathlib import Path

    source = (Path(forge.__file__).resolve().parent / "scripts" / "model_chain_krea_creative.py").read_text(
        encoding="utf-8")
    assert 'PREFIX = "mc-krea-creative"' in source
    for part in ('ident("toggle")', 'ident("spatial", "toggle")', 'ident("neutralize")'):
        assert part in source
    assert set(forge.KREA_SWITCHES) == {"mc-krea-creative-toggle", "mc-krea-creative-spatial-toggle",
                                        "mc-krea-creative-neutralize"}
