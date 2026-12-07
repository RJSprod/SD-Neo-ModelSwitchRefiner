"""No Gradio update that carries a value is made once and handed out again.

Gradio 4.40 takes ``value`` out of the very dict an update is handed in
(``gradio.blocks.postprocess_update_dict``: ``update_dict.pop("value", ...)``),
so an update made once -- at the top of a module, in a class body, as a
default argument -- carries its value the first time it is sent and never
again. LLM Studio's composer had one: ``SENT = gr.update(value=None,
visible=False)`` emptied the picture's chip for the first message after Forge
started and only hid it for every message after that, so the picture went
again with the next words and came back at the next paperclip (2026-12-07,
the owner's report; the CLAUDE.md trap). An update with no ``value`` in it
loses nothing and may be kept, as ``mc_llm_chat_panel._UNTOUCHED`` is.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import mc_llm_chat_panel

ROOT = pathlib.Path(mc_llm_chat_panel.__file__).parent
GRADIO_NAMES = {"gr", "gradio"}


def _is_update(call: ast.Call) -> bool:
    func = call.func
    return (isinstance(func, ast.Attribute) and func.attr == "update"
            and isinstance(func.value, ast.Name) and func.value.id in GRADIO_NAMES)


def _defaults(arguments: ast.arguments) -> list:
    return list(arguments.defaults) + [one for one in arguments.kw_defaults if one is not None]


def made_once(source: str) -> list:
    """The lines of every ``gr.update(value=...)`` that runs once, when the
    module is imported: anywhere but inside a function's or a lambda's body.
    A default argument and a decorator run once too."""
    found = []

    def visit(node, per_call: bool):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for once in _defaults(node.args) + list(node.decorator_list):
                visit(once, per_call)
            for statement in node.body:
                visit(statement, True)
            return
        if isinstance(node, ast.Lambda):
            for once in _defaults(node.args):
                visit(once, per_call)
            visit(node.body, True)
            return
        if (isinstance(node, ast.Call) and not per_call and _is_update(node)
                and any(keyword.arg == "value" for keyword in node.keywords)):
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, per_call)

    visit(ast.parse(source), False)
    return found


def modules() -> list:
    return sorted(ROOT.glob("mc_*.py")) + sorted((ROOT / "scripts").glob("*.py"))


class TestTheReading:
    """What ``made_once`` counts as made once, on sources of its own."""

    @pytest.mark.parametrize("source, lines", [
        ("SENT = gr.update(value=None, visible=False)", [1]),
        ("BOTH = (gr.update(value=''), gr.update(visible=True))", [1]),
        ("class Panel:\n    CLEARED = gradio.update(value=None)", [2]),
        ("def send(chip=gr.update(value=None)):\n    return chip", [1]),
        ("@wired(gr.update(value=1))\ndef send():\n    pass", [1]),
        ("clear = lambda chip=gr.update(value=None): chip", [1]),
    ])
    def test_an_update_made_once_is_found(self, source, lines):
        assert made_once(source) == lines

    @pytest.mark.parametrize("source", [
        "def sent():\n    return gr.update(value=None, visible=False)",
        "clear = lambda: gr.update(value=None)",
        "class Panel:\n    def sent(self):\n        return gr.update(value=None)",
        "UNTOUCHED = gr.update()",
        "HIDDEN = gr.update(visible=False, interactive=False)",
        "BOX = gr.Textbox(value='')",
    ])
    def test_an_update_made_per_call_or_without_a_value_is_not(self, source):
        assert made_once(source) == []


class TestTheExtension:
    def test_the_reading_covers_the_panel_that_had_one(self):
        assert ROOT / "mc_llm_chat_panel.py" in modules()

    def test_no_update_carrying_a_value_is_made_once(self):
        found = [f"{path.name}:{line}" for path in modules()
                 for line in made_once(path.read_text(encoding="utf-8"))]
        assert found == []
