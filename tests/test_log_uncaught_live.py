"""A failing page event on a real Gradio 4.40 server: ``tests/live/log_uncaught_live.py``.

Opt-in, like ``tests/test_llm_studio_live.py``: the suite's own interpreter has
a stand-in Gradio, so the live script runs in the interpreter
``MC_GRADIO_PYTHON`` names -- a venv with Gradio 4.40.0 and its pins -- and
this file skips without one. ``tests/test_log_shown.py`` holds the wrapper
against a stand-in of ``gradio.route_utils``; this is the check that Gradio's
own queue and its ``/run/predict`` route both reach it, which only a real
Gradio can say. Run it whenever ``mc_log_uncaught`` or Gradio's version changes.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "tests" / "live" / "log_uncaught_live.py"


def _interpreter() -> str:
    python = os.environ.get("MC_GRADIO_PYTHON", "").strip()
    if not python:
        pytest.skip("MC_GRADIO_PYTHON names no interpreter with Gradio 4.40")
    probe = subprocess.run([python, "-c", "import gradio, httpx; print(gradio.__version__)"],
                           capture_output=True, text=True, timeout=120)
    if probe.returncode != 0:
        pytest.skip(f"{python} has no Gradio: {probe.stderr.strip()[-200:]}")
    if not probe.stdout.strip().startswith("4.40"):
        pytest.skip(f"{python} has Gradio {probe.stdout.strip()}, not 4.40")
    return python


def test_a_failing_page_event_of_ours_is_one_error_line_and_the_page_is_still_told():
    result = subprocess.run([_interpreter(), str(LIVE)], capture_output=True, text=True,
                            timeout=300, cwd=str(ROOT))
    assert result.returncode == 0, result.stderr[-3000:]
    found = json.loads(result.stdout.strip().splitlines()[-1])

    assert found["wrapped"] is True and found["unwrapped"] is True
    assert found["queued_fail"]["success"] is False and found["queued_fail_again"]["success"] is False
    assert found["direct_fail"]["status"] == 500
    assert found["queued_answer"]["success"] is True
    assert found["queued_answer"]["output"]["data"] == ["X"]
    assert [(line["level"], line["message"], line["traced"]) for line in found["lines"]] == [
        ("ERROR", "Model Chain: a page event failed in __main__.fails_here: KeyError: "
                  "'the thread this press named'", True),
        ("ERROR", "Model Chain: a page event failed in __main__.fails_directly: ValueError: "
                  "the route without the queue", True),
    ], "the queue and the direct route each reach the wrapper; a second failure is no second line"
    assert found["after_fail"]["success"] is False and found["lines_after"] == [], \
        "taken off at unload, it writes nothing"
