"""How Conversation+ reads Mini Paint NEO's half of its WanGP macros (docs/28 §8).

``mc_wangp.macros_module()`` reads ``minipaint_neo.wangp.macros`` by name, as it reads
the presence report, and takes it only at ``VERSION`` 1 with all five functions: a
Mini Paint that is not loaded, is older than its Conversation+ half, or answers in
another shape gives nothing, and every WanGP macro is then refused in a sentence
(``tests/test_plus_jobs.py``) rather than called with what it cannot answer.
"""

from __future__ import annotations

import sys
import types

import pytest

import mc_wangp

FUNCTIONS = ("snapshot", "submit", "status", "output_files", "cancel")


def mini_paint(version=1, without=(), **replaced):
    module = types.ModuleType(mc_wangp.MACROS_MODULE)
    module.VERSION = version
    for name in FUNCTIONS:
        if name not in without:
            setattr(module, name, lambda *args, **kwargs: {"ok": True})
    for name, value in replaced.items():
        setattr(module, name, value)
    return module


@pytest.fixture(autouse=True)
def no_seam():
    mc_wangp.use_macros(None)
    yield
    mc_wangp.use_macros(None)


def test_with_mini_paint_not_loaded_there_is_nothing(monkeypatch):
    monkeypatch.delitem(sys.modules, mc_wangp.PACKAGE, raising=False)
    monkeypatch.delitem(sys.modules, mc_wangp.MACROS_MODULE, raising=False)
    assert mc_wangp.macros_module() is None


def test_nothing_of_mini_paints_is_read_while_mini_paint_is_not_loaded(monkeypatch):
    # A module left in sys.modules is not Mini Paint loaded: only the package is.
    monkeypatch.delitem(sys.modules, mc_wangp.PACKAGE, raising=False)
    monkeypatch.setitem(sys.modules, mc_wangp.MACROS_MODULE, mini_paint())
    assert mc_wangp.macros_module() is None


def test_a_loaded_mini_paint_is_read_by_name(monkeypatch):
    found = mini_paint()
    monkeypatch.setitem(sys.modules, mc_wangp.PACKAGE, types.ModuleType(mc_wangp.PACKAGE))
    monkeypatch.setitem(sys.modules, mc_wangp.MACROS_MODULE, found)
    assert mc_wangp.macros_module() is found


def test_a_mini_paint_without_its_conversation_plus_half_gives_nothing(monkeypatch):
    # Loaded, but older: the module is not there to import.
    monkeypatch.setitem(sys.modules, mc_wangp.PACKAGE, types.ModuleType(mc_wangp.PACKAGE))
    monkeypatch.delitem(sys.modules, mc_wangp.MACROS_MODULE, raising=False)
    assert mc_wangp.macros_module() is None


def test_the_seam_answers_in_its_place_and_none_puts_mini_paint_back(monkeypatch):
    monkeypatch.delitem(sys.modules, mc_wangp.PACKAGE, raising=False)
    found = mini_paint()
    mc_wangp.use_macros(found)
    assert mc_wangp.macros_module() is found
    mc_wangp.use_macros(None)
    assert mc_wangp.macros_module() is None


@pytest.mark.parametrize("version", [0, 2, "1", None])
def test_another_version_is_not_read(version):
    mc_wangp.use_macros(mini_paint(version=version))
    assert mc_wangp.macros_module() is None


@pytest.mark.parametrize("missing", FUNCTIONS)
def test_a_module_without_one_of_the_five_is_not_read(missing):
    mc_wangp.use_macros(mini_paint(without=(missing,)))
    assert mc_wangp.macros_module() is None


def test_a_name_that_is_not_a_function_is_not_read():
    mc_wangp.use_macros(mini_paint(status="not a function"))
    assert mc_wangp.macros_module() is None
