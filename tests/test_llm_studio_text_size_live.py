"""LLM Studio's Conversation tab as a messaging app draws one, on a real Gradio 4.40 page: ``tests/live/llm_studio_text_size_live.py``.

Opt-in, like ``tests/test_llm_studio_live.py``, whose interpreter check it
shares: the suite's own interpreter has a stand-in Gradio, so the live script
runs in the interpreter ``MC_GRADIO_PYTHON`` names -- a venv with Gradio
4.40.0, its pins and Playwright -- and this file skips without one. Run it
whenever the tab's text sizes, the send box's growth, the composer's layout,
the faces, editing in the send box's place, the picture's chip, the line about
the earlier pictures and the pop-up it opens, a Send held while its picture
uploads, the clear a sent message makes, or the stylesheet's rules for any of
them change: every one of them rests on something only a real page decides --
the cascade Forge builds by linking ``style.css`` after everything Gradio draws,
the height Gradio's Textbox writes on every key, the address Gradio puts in
front of a face, the widths Gradio writes inline on its columns and buttons,
what a Gradio image chip holds while it uploads, what Gradio does to an update
it is handed, when Gradio draws the pop-up's cards -- and the node harnesses
have no layout, no cascade and no Gradio.
"""
import json
import subprocess
from pathlib import Path

import pytest

from test_llm_studio_live import BUNDLES, _environment, _interpreter

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "tests" / "live" / "llm_studio_text_size_live.py"


@pytest.mark.parametrize("bundle", BUNDLES)
def test_the_conversation_reads_and_types_as_a_messaging_app_does(bundle):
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
