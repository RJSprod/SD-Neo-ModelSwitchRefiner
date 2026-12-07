"""Enter sends in LLM Studio's Conversation, and a message is edited in the send box's place, on a real Gradio 4.40 page: ``tests/live/llm_studio_enter_live.py``.

Opt-in, like ``tests/test_llm_studio_live.py``, whose interpreter check it
shares: the suite's own interpreter has a stand-in Gradio, so the live script
runs in the interpreter ``MC_GRADIO_PYTHON`` names -- a venv with Gradio
4.40.0, its pins and Playwright -- and this file skips without one. Run it
whenever the keys of the Conversation's boxes change, how an edit begins and
ends in the send box's place, or what the page puts between a key and Gradio:
Gradio's own key handler on the text area, a real key's way to it, the
browser's line break and the row Gradio shows and hides are what decide it, and
the node harnesses have none of the four.
"""
import json
import subprocess
from pathlib import Path

import pytest

from test_llm_studio_live import BUNDLES, _environment, _interpreter

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "tests" / "live" / "llm_studio_enter_live.py"


@pytest.mark.parametrize("bundle", BUNDLES)
def test_enter_sends_and_a_message_is_edited_in_the_send_box_s_place(bundle):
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
