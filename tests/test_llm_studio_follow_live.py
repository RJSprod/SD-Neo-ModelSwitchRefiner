"""LLM Studio follows the thread the Forge Assistant writes to, on a real Gradio 4.40 page: ``tests/live/llm_studio_follow_live.py``.

Opt-in, like ``tests/test_llm_studio_live.py``, whose interpreter check it
shares: the suite's own interpreter has a stand-in Gradio, so the live script
runs in the interpreter ``MC_GRADIO_PYTHON`` names -- a venv with Gradio
4.40.0, its pins, Playwright and pytest -- and this file skips without one. Run
it whenever LLM Studio's refresh bridge changes, what a press draws or leaves,
Cancel, or how the page presses it: whether a box written in the same breath as
the press is the value Gradio sends, whether a press made while the last is on
its way is dropped, and what a press does to an open edit are Gradio's to
decide, and the node harnesses have none of them.
"""
import json
import subprocess
from pathlib import Path

import pytest

from test_llm_studio_live import BUNDLES, _environment, _interpreter

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "tests" / "live" / "llm_studio_follow_live.py"


@pytest.mark.parametrize("bundle", BUNDLES)
def test_llm_studio_draws_what_the_forge_assistant_wrote_when_the_page_presses(bundle):
    python = _interpreter()
    environment = _environment(bundle)
    run = subprocess.run([python, str(LIVE)], capture_output=True, text=True, timeout=900,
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
    assert not failed, (failed, report.get("errors"))
    assert run.returncode == 0, run.stderr[-2000:]
