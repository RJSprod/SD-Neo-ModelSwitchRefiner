"""What escapes a page event or a thread of this extension, in the log.

Two ways a failure used to reach the console and never ``model_chain.log``:

* **A page event that raised.** Gradio 4.40 runs every event through
  ``gradio.route_utils.call_process_api``; when the handler raises, its
  callers -- the queue (``queueing.py``) and the ``/api`` route
  (``routes.py``) -- print the traceback with ``traceback.print_exc()``,
  which is the console's stderr and nothing else, and send the page an error
  that it draws as a red "Error" toast. :func:`install` wraps that function,
  as it is reached through the module every time, and writes one line at
  ERROR with the traceback for a handler whose code is in this extension's
  folder, or whose traceback passes through it, and then raises the very same
  exception for Gradio to do what it always did.
* **A thread that died.** Python's default ``threading.excepthook`` prints a
  thread's uncaught exception to stderr. :func:`install_thread_hook` chains a
  hook in front of it that writes the same at ERROR when the traceback
  passes through this extension's files, then hands the thread to whatever
  hook was there before.

Each is written once a window (``mc_log_shown.first``: a handler failing on
every press, or a loop failing every second, is one line until it has been
quiet for five minutes), through the ``model_chain`` logger, whose
``NoPaths`` filter takes every absolute path out of the traceback. A
cancelled event -- a page that went away, Gradio's own ``cancels=`` -- is
not a failure and is never written: ``asyncio.CancelledError`` and
``GeneratorExit`` are not ``Exception``\\ s, and the wrapper catches nothing
else.

Both are put on at app start (``on_app_started``) and taken off again by the
script's unload, so a reload wraps Gradio's function and not this one's
wrapper of it. Neither may raise: a log line that cannot be written is never
why a page event failed.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import threading
import traceback

import mc_log_shown

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory; the file, by mc_logfile."""

ROOT = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
"""This extension's folder: a file under it is this extension's code."""

SELF = os.path.normcase(os.path.abspath(__file__))
"""This module, which is under :data:`ROOT` and on every traceback the wrapper
catches: never what makes a failure this extension's."""

MARK = "_model_chain_logs_failures"
"""Set on the wrapper and on the hook, so that a second install is no second
wrapper and an uninstall knows what it put on."""

_previous_hook = None


def ours(filename) -> bool:
    """Whether a source file is in this extension's folder."""
    if not filename:
        return False
    try:
        path = os.path.normcase(os.path.abspath(str(filename)))
    except Exception:
        return False
    return path == ROOT or path.startswith(ROOT + os.sep)


def _code_of(function):
    """The code object a handler runs, partials unwrapped (never ``__wrapped__``:
    a wrapper of this extension's around another's function is this
    extension's code, and its frame is where it fails)."""
    for _ in range(16):
        if not isinstance(function, functools.partial):
            break
        function = function.func
    function = getattr(function, "__func__", function)
    code = getattr(function, "__code__", None)
    if code is None and function is not None and not inspect.isroutine(function):
        call = getattr(type(function), "__call__", None)
        code = getattr(getattr(call, "__func__", call), "__code__", None)
    return code


def _frames(error: BaseException):
    """The source files an error's traceback passed through, its causes' too."""
    seen, current, steps = set(), error, 0
    while current is not None and steps < 8 and id(current) not in seen:
        seen.add(id(current))
        for frame, line in traceback.walk_tb(current.__traceback__):
            yield frame.f_code.co_filename, frame.f_code.co_name, line
        current = current.__cause__ or current.__context__
        steps += 1


def passes_through_ours(error: BaseException | None) -> bool:
    """Whether a traceback (or one it was raised from) went through this
    extension's files."""
    if error is None:
        return False
    try:
        return any(ours(filename) and not _is_self(filename)
                   for filename, _, _ in _frames(error))
    except Exception:
        return False


def _is_self(filename) -> bool:
    try:
        return os.path.normcase(os.path.abspath(str(filename))) == SELF
    except Exception:
        return False


def _handler_name(function, code) -> str:
    """``module.qualname`` of a handler: code's names, never a path."""
    for _ in range(16):
        if not isinstance(function, functools.partial):
            break
        function = function.func
    module = getattr(function, "__module__", "") or ""
    name = getattr(function, "__qualname__", "") or getattr(code, "co_name", "") or "a handler"
    module = os.path.basename(str(module))
    return f"{module}.{name}" if module else str(name)


def report_event(block_function, error: BaseException) -> bool:
    """Write one line for a page event of this extension's that raised.

    ``block_function`` is Gradio's ``BlockFunction``; its ``fn`` is the
    handler. The wrapper hands over only an ``Exception``: a cancelled event
    never comes here. Returns whether a line was written; never raises.
    """
    try:
        function = getattr(block_function, "fn", None)
        code = _code_of(function) if function is not None else None
        if not ((code is not None and ours(code.co_filename)) or passes_through_ours(error)):
            return False
        kind = type(error).__name__
        words = mc_log_shown.plain(str(error)) or "(no message)"
        name = _handler_name(function, code)
        if not mc_log_shown.first(("event", name, kind, words)):
            return False
        logger.error("Model Chain: a page event failed in %s: %s: %s", name, kind, words,
                     exc_info=(type(error), error, error.__traceback__))
        return True
    except Exception:
        return False


def _wrap(original):
    @functools.wraps(original)
    async def call_process_api(*args, **kwargs):
        try:
            return await original(*args, **kwargs)
        except Exception as error:
            block_function = kwargs.get("fn")
            if block_function is None and len(args) > 3:
                block_function = args[3]
            report_event(block_function, error)
            raise

    setattr(call_process_api, MARK, True)
    return call_process_api


def _route_utils():
    try:
        from gradio import route_utils
    except Exception:
        return None
    return route_utils


def install(module=None) -> bool:
    """Wrap Gradio's ``call_process_api``. True when it is wrapped (already, or
    now); False when this Gradio has no such function to wrap."""
    module = module if module is not None else _route_utils()
    current = getattr(module, "call_process_api", None) if module is not None else None
    if current is None or not inspect.iscoroutinefunction(current):
        return False
    if getattr(current, MARK, False):
        return True
    module.call_process_api = _wrap(current)
    return True


def uninstall(module=None) -> bool:
    """Put Gradio's own ``call_process_api`` back. True when this extension's
    wrapper was on and is off now; a wrapper someone else put over it is left,
    and this one with it, rather than taking theirs off too."""
    module = module if module is not None else _route_utils()
    current = getattr(module, "call_process_api", None) if module is not None else None
    if current is None or not getattr(current, MARK, False):
        return False
    module.call_process_api = current.__wrapped__
    return True


def _first_of_ours(error: BaseException) -> str:
    for filename, function, line in _frames(error):
        if ours(filename) and not _is_self(filename):
            return f"{os.path.basename(filename)}:{line} {function}"
    return ""


def report_thread(arguments) -> bool:
    """Write one line for a thread that died on an error through this
    extension's code. ``arguments`` is ``threading.ExceptHookArgs``; a thread
    that ends by ``SystemExit`` (or anything else that is not an
    ``Exception``) died of nothing. Never raises."""
    try:
        error = getattr(arguments, "exc_value", None)
        if not isinstance(error, Exception):
            return False
        if not passes_through_ours(error):
            return False
        thread = getattr(arguments, "thread", None)
        name = getattr(thread, "name", "") or "a thread"
        kind = type(error).__name__
        words = mc_log_shown.plain(str(error)) or "(no message)"
        if not mc_log_shown.first(("thread", kind, words, _first_of_ours(error))):
            return False
        logger.error("Model Chain: a background thread (%s) stopped on an error: %s: %s",
                     name, kind, words, exc_info=(type(error), error, error.__traceback__))
        return True
    except Exception:
        return False


def _thread_hook(arguments):
    report_thread(arguments)
    previous = _previous_hook or threading.__excepthook__
    previous(arguments)


setattr(_thread_hook, MARK, True)


def install_thread_hook() -> bool:
    """Chain :func:`_thread_hook` in front of ``threading.excepthook``."""
    global _previous_hook
    current = threading.excepthook
    if getattr(current, MARK, False):
        return True
    _previous_hook = current
    threading.excepthook = _thread_hook
    return True


def uninstall_thread_hook() -> bool:
    """Put back the hook that was there before. True when this one was on."""
    global _previous_hook
    if threading.excepthook is not _thread_hook:
        return False
    threading.excepthook = _previous_hook or threading.__excepthook__
    _previous_hook = None
    return True


def on_app_started(_demo=None, _app=None) -> None:
    """Put both on. Never raises; signature is ``script_callbacks.on_app_started``'s."""
    try:
        if not install():
            logger.warning("Model Chain: this Gradio has no call_process_api to wrap, so a "
                           "page event that fails is on the console only")
    except Exception:
        logger.warning("Model Chain: could not wrap Gradio's call_process_api", exc_info=True)
    try:
        install_thread_hook()
    except Exception:
        logger.warning("Model Chain: could not hook threading's excepthook", exc_info=True)
