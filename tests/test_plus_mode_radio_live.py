"""The page's switch to Conversation+ on a real Gradio 4.40 page: ``tests/live/plus_mode_radio_live.py``.

Opt-in, like ``tests/test_llm_studio_live.py``, whose interpreter check it shares: the
suite's own interpreter has a stand-in Gradio, so the live script runs in the interpreter
``MC_GRADIO_PYTHON`` names -- a venv with Gradio 4.40.0, its pins and Playwright -- and
this file skips without one; with ``MC_FORGE_ROOT`` it runs again on Forge's patched page
bundle. Run it whenever how ``window.mcPlus.attach`` chooses Conversation+ changes, or how
LLM Studio builds its workspace list: the page checks of ``attach``
(``tests/test_plus_from_page_page.py``) stand a radio of their own in for Gradio's, and
only Gradio's says that a script's click on a choice in a hidden sheet runs the list's
change.
"""
import json
import subprocess
from pathlib import Path

import pytest

from test_llm_studio_live import BUNDLES, _environment, _interpreter

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "tests" / "live" / "plus_mode_radio_live.py"


@pytest.mark.parametrize("bundle", BUNDLES)
def test_the_page_switches_llm_studio_to_conversation_plus(bundle):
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
    assert not failed, (failed, report.get("errors"))
    assert run.returncode == 0, run.stderr[-2000:]
