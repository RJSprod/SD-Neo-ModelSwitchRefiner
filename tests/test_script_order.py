"""Style Variables runs before this extension draws a generation's wildcards.

2026-12-11, the user's word: "i have older picture that use this feature ... i expect
those old picture to be able to read to recreate exactly in forge." Their pictures were
made with Style Variables (``$name``) and Dynamic Prompts, whose folders' names put
Style Variables' ``process`` first; this extension's folder sorts before both, so its
draw would run first and a ``__wildcard__`` inside a ``$name`` would never be drawn
(:mod:`mc_script_order`).
"""

from __future__ import annotations

import logging
import os
import types

import pytest

import mc_script_order as order


class StyleVars:
    """Style Variables' script class, by its name."""


class Other:
    pass


def callback(script, instance, name=None):
    """A ``ScriptCallback`` as Forge makes them: ``script`` is the file, ``callback``
    the method's script object, ``name`` the callback's name."""
    return types.SimpleNamespace(script=script, callback=instance, name=name or script)


OURS = os.path.join(order.SCRIPTS, "model_chain_wildcards.py")
CHAIN = os.path.join(order.SCRIPTS, "model_chain.py")
THEIRS = os.path.join("elsewhere", "extension-style-vars", "scripts", "style_vars.py")


class TestOrdered:
    def test_style_variables_moves_to_just_before_our_first_drawing_script(self):
        first = callback("a/other.py", Other())
        chain = callback(CHAIN, Other())
        middle = callback("b/other.py", Other())
        wildcards = callback(OURS, Other())
        style = callback(THEIRS, StyleVars())
        after = callback("c/other.py", Other())
        found = order.ordered([first, chain, middle, wildcards, style, after])
        assert found == [first, style, chain, middle, wildcards, after]

    def test_nothing_moves_when_style_variables_already_runs_first(self):
        style = callback(THEIRS, StyleVars())
        wildcards = callback(OURS, Other())
        callbacks = [style, callback("x.py", Other()), wildcards]
        assert order.ordered(callbacks) == callbacks

    def test_nothing_moves_without_style_variables(self):
        callbacks = [callback(OURS, Other()), callback("x.py", Other())]
        assert order.ordered(callbacks) == callbacks

    def test_nothing_moves_without_our_scripts(self):
        callbacks = [callback("x.py", Other()), callback(THEIRS, StyleVars())]
        assert order.ordered(callbacks) == callbacks

    def test_it_is_found_by_its_file_and_class_never_its_folder(self):
        """A clone under another folder's name is still Style Variables; a file of that
        name holding another class is not."""
        renamed = callback(os.path.join("my-sv", "scripts", "style_vars.py"), StyleVars())
        wildcards = callback(OURS, Other())
        assert order.ordered([wildcards, renamed]) == [renamed, wildcards]
        impostor = callback(THEIRS, Other())
        assert order.ordered([wildcards, impostor]) == [wildcards, impostor]

    def test_a_file_of_ours_by_name_elsewhere_is_not_ours(self):
        foreign = callback(os.path.join("other-ext", "scripts", "model_chain_wildcards.py"), Other())
        style = callback(THEIRS, StyleVars())
        assert order.ordered([foreign, style]) == [foreign, style]


class Host:
    """``modules.script_callbacks`` as far as the wrapper reads it: Forge's
    ``sort_callbacks``, here keeping the order it is handed."""

    def __init__(self):
        self.calls = []

        def sort_callbacks(category, unordered_callbacks, *, enable_user_sort=True):
            self.calls.append(category)
            return list(unordered_callbacks)

        self.sort_callbacks = sort_callbacks
        self.original = sort_callbacks


@pytest.fixture
def host(monkeypatch):
    from modules import script_callbacks

    found = Host()
    monkeypatch.setattr(script_callbacks, "sort_callbacks", found.sort_callbacks, raising=False)
    yield found
    order.uninstall()


class TestTheWrapper:
    def test_the_process_callbacks_are_ordered_and_no_other_list(self, host, caplog):
        from modules import script_callbacks

        caplog.set_level(logging.INFO, logger="model_chain")
        assert order.install()
        wildcards = callback(OURS, Other())
        style = callback(THEIRS, StyleVars())
        assert script_callbacks.sort_callbacks("script_process", [wildcards, style]) == \
            [style, wildcards]
        assert script_callbacks.sort_callbacks("script_before_process", [wildcards, style]) == \
            [wildcards, style]
        assert host.calls == ["script_process", "script_before_process"]
        assert "Style Variables runs before this extension draws" in caplog.text

    def test_forges_keywords_reach_forge(self, host):
        from modules import script_callbacks

        seen = {}

        def sort_callbacks(category, unordered_callbacks, *, enable_user_sort=True):
            seen["sort"] = enable_user_sort
            return list(unordered_callbacks)

        script_callbacks.sort_callbacks = sort_callbacks
        order.install()
        script_callbacks.sort_callbacks("script_process", [], enable_user_sort=False)
        assert seen == {"sort": False}

    def test_an_order_that_needs_nothing_says_nothing(self, host, caplog):
        from modules import script_callbacks

        caplog.set_level(logging.INFO, logger="model_chain")
        order.install()
        style = callback(THEIRS, StyleVars())
        script_callbacks.sort_callbacks("script_process", [style, callback(OURS, Other())])
        assert "Style Variables runs before" not in caplog.text

    def test_it_wraps_once_and_unwraps_to_forges_own(self, host):
        from modules import script_callbacks

        assert order.install()
        wrapped = script_callbacks.sort_callbacks
        assert wrapped is not host.original
        assert order.install()
        assert script_callbacks.sort_callbacks is wrapped
        order.uninstall()
        assert script_callbacks.sort_callbacks is host.original
        order.uninstall()
        assert script_callbacks.sort_callbacks is host.original

    def test_a_forge_without_the_function_is_said_and_left_alone(self, monkeypatch, caplog):
        from modules import script_callbacks

        caplog.set_level(logging.INFO, logger="model_chain")
        monkeypatch.delattr(script_callbacks, "sort_callbacks", raising=False)
        assert order.install() is False
        assert "no sort_callbacks to wrap" in caplog.text

    def test_a_wrapper_that_fails_hands_back_forges_order(self, host, monkeypatch):
        from modules import script_callbacks

        order.install()
        monkeypatch.setattr(order, "ordered", lambda callbacks: 1 / 0)
        callbacks = [callback(OURS, Other()), callback(THEIRS, StyleVars())]
        assert script_callbacks.sort_callbacks("script_process", callbacks) == callbacks

    def test_the_wildcards_script_installs_it_and_puts_it_back_on_unload(self, host):
        import importlib

        from modules import script_callbacks

        import model_chain_wildcards

        importlib.reload(model_chain_wildcards)
        assert script_callbacks.sort_callbacks is not host.original
        assert script_callbacks.sort_callbacks.__wrapped__ is host.original
        assert order.uninstall in script_callbacks.registered["script_unloaded"]
        order.uninstall()
        assert script_callbacks.sort_callbacks is host.original


class TestForgesOwnOrder:
    """Read against Forge Neo's ``ScriptRunner``: the ``process`` list is sorted by
    ``script_callbacks.sort_callbacks``, looked up on the module when it is built, so a
    wrapper put on the module is the one called."""

    def test_forge_calls_sort_callbacks_through_the_module(self):
        root = os.environ.get("MC_FORGE_ROOT", "")
        source = os.path.join(root, "modules", "scripts.py") if root else ""
        if not source or not os.path.isfile(source):
            pytest.skip("MC_FORGE_ROOT names no Forge Neo checkout with modules/scripts.py")
        text = open(source, encoding="utf-8").read()
        assert 'category = f"script_{method_name}"' in text
        assert "return script_callbacks.sort_callbacks(category, callbacks" in text
        # Each callback is the script object itself, under its file's full path.
        assert "add_callback(callbacks, script, category=category" in text
        assert "filename=script.filename" in text
