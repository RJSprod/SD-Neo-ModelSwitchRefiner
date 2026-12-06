"""A page event of this extension's that raises, on a real Gradio 4.40 server.

Run by ``tests/test_log_uncaught_live.py`` in the interpreter ``MC_GRADIO_PYTHON``
names. ``mc_log_uncaught`` wraps ``gradio.route_utils.call_process_api`` at app
start, the way Forge's app-started callbacks run after ``launch``; this checks
that both of Gradio's callers reach the wrapper -- the queue and the
``/run/predict`` route an event with ``queue=False`` takes -- that a failing
handler of this extension's is one ERROR line with its traceback while the page
is still told it failed, that a handler that answers is answered, and that the
wrapper comes off again. Prints one JSON line.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import httpx  # noqa: E402
from gradio import route_utils  # noqa: E402

import mc_log_uncaught  # noqa: E402


def fails_here(text):
    raise KeyError("the thread this press named")


def fails_directly(text):
    raise ValueError("the route without the queue")


def answers_here(text):
    return str(text).upper()


kept = []


class Keep(logging.Handler):
    def emit(self, record):
        kept.append({"level": record.levelname, "message": record.getMessage(),
                     "traced": bool(record.exc_info and record.exc_info[0])})


logger = logging.getLogger("model_chain")
logger.setLevel(logging.INFO)
logger.addHandler(Keep())

with gr.Blocks() as demo:
    box = gr.Textbox()
    out = gr.Textbox()
    gr.Button("fail").click(fails_here, box, out, api_name="fail")
    gr.Button("fail now").click(fails_directly, box, out, api_name="fail_now", queue=False)
    gr.Button("answer").click(answers_here, box, out, api_name="answer")

_, url, _ = demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
own = route_utils.call_process_api
mc_log_uncaught.on_app_started(demo, None)
wrapped = route_utils.call_process_api is not own

config = httpx.get(url + "config", timeout=30).json()
index = {dependency.get("api_name"): number for number, dependency in enumerate(config["dependencies"])}


def queued(name):
    """The page's own way: join the queue, then read the event's stream."""
    session = "live" + name + str(time.monotonic_ns())
    joined = httpx.post(url + "queue/join", json={"data": ["x"], "fn_index": index[name], "session_hash": session,
                                                  "event_data": None, "trigger_id": None}, timeout=30)
    joined.raise_for_status()
    with httpx.stream("GET", url + "queue/data", params={"session_hash": session}, timeout=60) as stream:
        for line in stream.iter_lines():
            if line.startswith("data:"):
                message = json.loads(line[5:])
                if message.get("msg") == "process_completed":
                    return {"success": message.get("success"), "output": message.get("output")}
    return None


def direct(name):
    answer = httpx.post(url + "run/predict", json={"data": ["x"], "fn_index": index[name],
                                                   "session_hash": "live-direct", "event_data": None},
                        timeout=30)
    return {"status": answer.status_code}


found = {"wrapped": wrapped,
         "queued_fail": queued("fail"), "queued_fail_again": queued("fail"),
         "direct_fail": direct("fail_now"), "queued_answer": queued("answer")}
found["lines"] = list(kept)
mc_log_uncaught.uninstall()
mc_log_uncaught.uninstall_thread_hook()
found["unwrapped"] = route_utils.call_process_api is own
kept.clear()
found["after_fail"] = queued("fail")
found["lines_after"] = list(kept)
demo.close()
print(json.dumps(found))
