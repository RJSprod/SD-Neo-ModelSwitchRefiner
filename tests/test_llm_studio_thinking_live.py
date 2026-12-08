"""A reply's thinking in LLM Studio's Conversation tab, on a real Gradio 4.40 page: ``tests/live/llm_studio_thinking_live.py``.

Opt-in, like ``tests/test_llm_studio_live.py``, whose interpreter check it
shares: the suite's own interpreter has a stand-in Gradio, so the live script
runs in the interpreter ``MC_GRADIO_PYTHON`` names -- a venv with Gradio
4.40.0, its pins and Playwright -- and this file skips without one. Run it
whenever the thinking's box, its header, what keeps it open or shut, or the
stylesheet's rules for it change: Gradio's Chatbot makes every node of a
message again whenever the transcript is drawn -- with every piece of a reply
being written -- and the node harnesses have no Gradio, no layout and no
frames to count.
"""
import json
import subprocess
from pathlib import Path

import pytest

from test_llm_studio_live import BUNDLES, _environment, _interpreter

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "tests" / "live" / "llm_studio_thinking_live.py"


@pytest.mark.parametrize("bundle", BUNDLES)
def test_a_replys_thinking_is_a_box_that_stays_as_the_reader_left_it(bundle):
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
