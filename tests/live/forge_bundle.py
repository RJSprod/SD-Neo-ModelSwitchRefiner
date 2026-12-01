"""Forge Neo's own patch of Gradio's page bundle, on a live test page.

Since 2026-11-30 (Forge Neo's ``1952b273``, "gradio") Forge serves Gradio
4.40's ``Blocks`` bundle through ``GradioFastPropChangeMiddleware``
(``modules/initialize_util.py``): three replacements that write a value the
user changed straight into Gradio's component map, without the layout update
stock Gradio runs on every key, and keep one ``Gradio`` object per node. Its
replacements match stock 4.40.0's bundle exactly, so the user's page runs the
patched code, and a live check on stock Gradio checks a page the user never
sees.

When ``MC_FORGE_ROOT`` names a Forge Neo checkout, :func:`install` puts Forge's
own class on the test app, read from that checkout at run time -- nothing of
Forge's is copied here -- and installed the way Forge's ``setup_middleware``
installs it after ``launch``. :func:`served` asks the page for the bundle and
answers whether Forge's patch came back: a Forge whose replacements no longer
match this Gradio serves the stock bundle, which on the user's machine means
the patch is off, and the check says so rather than passing on stock code.
Without ``MC_FORGE_ROOT`` nothing is installed and the page is stock.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

ENV = "MC_FORGE_ROOT"
CLASS_NAME = "GradioFastPropChangeMiddleware"
SOURCE = Path("modules") / "initialize_util.py"
HEADER = "X-Forge-Gradio-Patch"


def wanted() -> bool:
    return bool(os.environ.get(ENV, "").strip())


def forge_class():
    """Forge's middleware class, built from its own source in the checkout, or None."""
    path = Path(os.environ.get(ENV, "").strip()) / SOURCE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    node = next((n for n in ast.parse(text).body
                 if isinstance(n, ast.ClassDef) and n.name == CLASS_NAME), None)
    if node is None:
        return None
    import hashlib
    import logging
    from functools import cached_property

    from starlette.datastructures import Headers
    from starlette.responses import Response

    namespace = {
        "__name__": "forge_initialize_util", "logging": logging, "cached_property": cached_property,
        "sha256": hashlib.sha256, "Path": Path, "Headers": Headers, "Response": Response,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace[CLASS_NAME]


def install(app) -> str:
    """``"forge"`` once Forge's class is on ``app``, ``"stock"`` when none was asked for.

    Raises when one was asked for and the checkout has no such class, so a
    wrong path is not a stock page passing for Forge's.
    """
    if not wanted():
        return "stock"
    cls = forge_class()
    if cls is None:
        raise RuntimeError(f"{ENV} names no Forge Neo checkout with {CLASS_NAME} in {SOURCE}")
    from starlette.middleware import Middleware

    # As Forge's setup_middleware does it after Gradio's launch.
    app.user_middleware.append(Middleware(cls))
    if app.middleware_stack is not None:
        app.middleware_stack = app.build_middleware_stack()
    return "forge"


def bundle_path() -> str:
    cls = forge_class()
    return getattr(cls, "_ASSET_PATH", "/assets/Blocks-B7cNA3Pj.js")


def served(page) -> bool:
    """Whether the page's bundle came back with Forge's patch applied to it."""
    answer = page.evaluate(
        """async (path) => {
            const reply = await fetch(path, {cache: "no-store"});
            const text = await reply.text();
            return {header: reply.headers.get(%r), silent: text.includes("_silent")};
        }""" % HEADER,
        bundle_path(),
    )
    return answer.get("header") == "fast-prop-change" and bool(answer.get("silent"))
