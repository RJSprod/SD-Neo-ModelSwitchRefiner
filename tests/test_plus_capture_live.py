"""Snapshot as macro's capture on a real Gradio 4.40 page: ``tests/live/plus_capture_live.py``.

Opt-in, like ``tests/test_llm_studio_live.py``: the suite's own interpreter has a
stand-in Gradio, so the live script runs in the interpreter ``MC_GRADIO_PYTHON`` names --
a venv with Gradio 4.40.0, the pins Mini Paint NEO's ``tests/requirements.txt`` lists,
and Playwright -- and this file skips without one; with ``MC_FORGE_ROOT`` it runs again
on Forge's patched page bundle. Run it whenever Conversation+'s capture changes (how
``mc_plus_forge`` finds Generate, what it binds, how the page presses it): the unit tests
stand in for Gradio's dependency graph, and only a real page says that a button of LLM
Studio's takes Txt2Img's components as its inputs and hands over what the page shows.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

from test_llm_studio_live import BUNDLES, _environment

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "tests" / "live" / "plus_capture_live.py"


def _interpreter() -> str:
    python = os.environ.get("MC_GRADIO_PYTHON", "").strip()
    if not python:
        pytest.skip("MC_GRADIO_PYTHON names no interpreter with Gradio 4.40 and Playwright")
    probe = subprocess.run(
        [python, "-c", "import gradio, playwright; print(gradio.__version__)"],
        capture_output=True, text=True, timeout=120)
    if probe.returncode != 0:
        pytest.skip(f"{python} has no Gradio and Playwright: {probe.stderr.strip()[-200:]}")
    if not probe.stdout.strip().startswith("4.40"):
        pytest.skip(f"{python} has Gradio {probe.stdout.strip()}, not 4.40")
    return python


@pytest.mark.parametrize("bundle", BUNDLES)
def test_snapshot_as_macro_captures_what_the_page_shows(bundle):
    python = _interpreter()
    environment = _environment(bundle)
    run = subprocess.run([python, str(LIVE)], capture_output=True, text=True, timeout=600,
                         cwd=str(ROOT), env=environment)
    lines = [line for line in run.stdout.splitlines() if line.strip()]
    report = None
    for start in range(len(lines)):
        if lines[start].startswith("{"):
            try:
                report = json.loads("\n".join(lines[start:]))
                break
            except json.JSONDecodeError:
                continue
    assert report is not None, run.stdout[-2000:] + run.stderr[-2000:]
    failed = [name for name, held in report["checks"].items() if not held]
    assert not failed, (failed, report.get("found"), report.get("errors"))
    assert run.returncode == 0, run.stderr[-2000:]
