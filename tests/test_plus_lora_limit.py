"""No limit on a macro's LoRAs (docs/28 §80).

2026-12-18, the user's words: "i noticed that there is 12 lora limit on macro? Please
remove the limit, macro should support whatever i set. No limit!" Until then a macro kept
12, a message added 12 and a turn kept 24 entries. Each path is held here with more than
any of those: the macro editor (Forge's and WanGP's), a WanGP snapshot's form, a message's
``@forge.lora`` and the turn that keeps them. A LoRA is still checked one by one.
"""

from __future__ import annotations

import pytest

import mc_plus_macros as macros
from prompt_master.chat.history import loras_of

from tests.test_plus_loras import (  # noqa: F401  the fixtures this file asks for
    Key, SETTINGS, WANGP_SETTINGS, data, folder, key, loras, macro, networks)

MANY = 30


def named(count, **extra):
    return [dict({"name": f"l{n}", "weight": 0.5}, **extra) for n in range(count)]


def test_the_editor_keeps_every_lora_of_a_forge_macro():
    record = macro("krea.photo")
    changed = macros.update(record["id"], {"loras": named(MANY)})
    assert [item["name"] for item in changed["loras"]] == [f"l{n}" for n in range(MANY)]
    assert len(macros.get("krea.photo")["loras"]) == MANY


def test_the_editor_keeps_every_lora_of_a_wangp_macro_with_its_schedule():
    record = macro("ltx.video", target="wangp", family="ltx23", kind="video")
    given = [{"name": f"w{n}", "multiplier": "1;0.5"} for n in range(MANY)]
    changed = macros.update(record["id"], {"loras": given})
    assert [item["multiplier"] for item in changed["loras"]] == ["1;0.5"] * MANY


def test_one_lora_that_cannot_be_read_is_still_refused():
    record = macro("krea.photo")
    with pytest.raises(macros.Refused) as caught:
        macros.update(record["id"], {"loras": named(MANY - 1) + [{"name": "bad", "weight": 11}]})
    assert str(caught.value) == "Each LoRA needs a name and a strength from -10 to 10."
    assert macros.get("krea.photo")["loras"] == []


def test_a_wangp_form_with_many_loras_is_read_whole():
    settings = {"activated_loras": [f"w{n}.safetensors" for n in range(MANY)],
                "loras_multipliers": " ".join(["1"] * MANY)}
    assert len(macros.wangp_loras(settings)) == MANY


def test_a_message_adds_every_lora_it_names(key, networks):
    record = macro("krea.photo")
    text = " ".join(["@forge.lora.realism"] * MANY)
    planned = loras.plan(key, text, named_records=[record], networks=networks)
    assert len(planned) == MANY


def test_a_turn_keeps_every_lora_entry_it_was_given():
    given = [{"name": f"l{n}", "weight": 0.5, "macro_id": "m1"} for n in range(MANY * 2)]
    assert len(loras_of(given)) == MANY * 2
