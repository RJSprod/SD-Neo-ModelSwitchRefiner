"""No LoRA's name in a log line (2026-12-30).

The user: "I noticed recently that lora names are appearing in my logs. This is violation
of PII that is foundational to the project." The rule since handoff 47 had let them
through on purpose. A line gives a count or a tag now, and the filter on the logger puts
the tag in place of any name that reaches a record anyway.
"""

from __future__ import annotations

import io
import logging
import sys
import types

import pytest

import mc_log_privacy
import mc_log_shown
import mc_lora_ram
import mc_memory  # noqa: F401 - installs the filter

NAMES = ("Jane_Doe-v2", "my secret style", "FilmGrain", "portrait")


@pytest.fixture
def forge(monkeypatch):
    """Forge's LoRA registry, with a LoRA whose file is called something else."""
    entries = {name: types.SimpleNamespace(filename=f"C:\\loras\\Krea\\{name}.safetensors")
               for name in NAMES}
    entries["shown_01"] = types.SimpleNamespace(filename="/srv/loras/hidden_file_7.safetensors")
    module = types.SimpleNamespace(available_networks=entries,
                                   available_network_aliases={**entries, "alias_of_9": entries["shown_01"]})
    monkeypatch.setitem(sys.modules, "networks", module)
    monkeypatch.setattr(mc_log_privacy, "_known", (None, 0.0, ()))
    return module


@pytest.fixture
def sink():
    logger = logging.getLogger("model_chain")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)
    mc_log_shown.forget()
    yield stream
    logger.removeHandler(handler)
    mc_log_shown.forget()


def tag(name):
    return mc_log_privacy.lora_tag(name)


class TestTheTag:
    def test_it_is_one_for_a_name_its_file_and_its_case_and_says_neither(self):
        assert tag("Jane_Doe-v2").startswith("lora-") and "jane" not in tag("Jane_Doe-v2")
        assert tag("Jane_Doe-v2") == tag("jane_doe-v2.safetensors") == tag(r"Krea\Jane_Doe-v2.safetensors")
        assert tag('"my secret style".safetensors') == tag("my secret style")
        assert tag("Jane_Doe-v2") != tag("Jane_Doe-v3")

    def test_a_tag_is_not_tagged_again(self):
        once = mc_log_privacy.unlora("<lora:Jane_Doe-v2:0.8>")
        assert mc_log_privacy.unlora(once) == once


class TestWithoutForgesRegistry:
    """What the shape alone says: a LoRA this Forge does not have is one of the user's too."""

    @pytest.mark.parametrize("text, expected", [
        ("the prompt asks for <lora:Gone One:0.8> now", "the prompt asks for <lora:{}:0.8> now"),
        ("<LyCO:Gone One:1:0.5>", "<LyCO:{}:1:0.5>"),
        ('no @forge.lora."Gone One".safetensors@0.5 here', "no @forge.lora.{}@0.5 here"),
    ])
    def test_a_name_with_a_space(self, text, expected):
        assert mc_log_privacy.unlora(text) == expected.format(tag("Gone One"))

    @pytest.mark.parametrize("text, expected", [
        ("@forge.lora.gone.", "@forge.lora.{}."),
        ("@forge.lora.moss.gone.safetensors @0.5", "@forge.lora.moss.{} @0.5"),
        ("then @.gone goes", "then @.{} goes"),
    ])
    def test_a_name_without(self, text, expected):
        assert mc_log_privacy.unlora(text) == expected.format(tag("gone"))

    @pytest.mark.parametrize("text", [
        "Add a Stage 2 LoRA with <lora:name:weight> in Append mode.",
        "Choose a LoRA after @forge.lora. -- type @forge.lora. to list Forge's LoRAs.",
        "@forge.lora.moss is for a MOSS-Image macro",
        "@image.3 goes with it, a@b.com",
        "Krea.safetensors is in VRAM — 18.4 GB resident",
    ])
    def test_what_names_none_is_left_alone(self, text):
        assert mc_log_privacy.clean(text) == text


class TestWhatForgeHas:
    @pytest.mark.parametrize("name", ["Jane_Doe-v2", "my secret style", "FilmGrain", "shown_01",
                                      "hidden_file_7", "alias_of_9"])
    def test_a_name_anywhere_in_a_line(self, forge, name):
        for text in ("{} is not a LoRA", "it holds {}'s layer", "read {}.safetensors, done",
                     r"C:\loras\Krea\{}.safetensors is gone", "Krea/{}.safetensors", "of {}."):
            assert name.lower() not in mc_log_privacy.clean(text.format(name)).lower(), text

    def test_an_ordinary_word_is_masked_where_it_names_a_file_and_kept_in_a_sentence(self, forge):
        clean = mc_log_privacy.clean
        assert clean("a portrait picture") == "a portrait picture"
        for text in ("portrait.safetensors", "KeyError: 'portrait'", "<lora:portrait:1>", "@forge.lora.portrait"):
            assert "portrait" not in clean(text)

    def test_a_checkpoint_that_only_begins_as_one_is_still_named(self, forge):
        text = "Jane_Doe-v2-turbo.safetensors and Jane_Doe-v2.5.safetensors"
        assert mc_log_privacy.clean(text) == text

    def test_a_lora_added_later_is_known(self, forge):
        assert "late_one_3" in mc_log_privacy.clean("late_one_3 read")
        forge.available_networks["late_one_3"] = types.SimpleNamespace(filename="late_one_3.safetensors")
        assert "late_one_3" not in mc_log_privacy.clean("late_one_3 read")

    def test_a_registry_of_another_shape_stops_no_line(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "networks", types.SimpleNamespace(available_networks=None))
        assert mc_log_privacy.clean("a line") == "a line"


class TestTheLines:
    def test_every_record_and_its_traceback(self, forge, sink):
        logger = logging.getLogger("model_chain")
        logger.info("Model Chain: read %s", "Jane_Doe-v2")
        try:
            raise ValueError("Jane_Doe-v2 with @krea.fokima")
        except ValueError:
            logger.warning("Model Chain: it failed", exc_info=True)
        written = sink.getvalue()
        assert "ValueError" in written and tag("Jane_Doe-v2") in written
        assert "Jane_Doe" not in written and "fokima" not in written

    def test_tags_left_out_of_stage_2_are_counted(self, monkeypatch):
        import importlib

        script = importlib.import_module("scripts.model_chain")
        said = []
        monkeypatch.setattr(script.logger, "info", lambda text, *args: said.append(text % args))
        holder = types.SimpleNamespace(_dropped_networks=None)
        owner = next(each for each in vars(script).values()
                     if isinstance(each, type) and hasattr(each, "_note_dropped_networks"))
        owner._note_dropped_networks(holder, ["<lora:Jane_Doe-v2:1>", "<lora:FilmGrain:1>"])
        assert said[0].startswith("Model Chain: 2 extra-network tags in the Stage 1 prompt were not carried")
        assert "Jane" not in said[0] and "FilmGrain" not in said[0]

    def test_a_cold_loras_reason_reaches_the_logger_without_it(self, monkeypatch):
        said = []
        model = types.SimpleNamespace()
        monkeypatch.setattr(mc_lora_ram, "logger", types.SimpleNamespace(
            **{level: lambda text, *args, **_: said.append(text % args)
               for level in ("info", "warning", "debug")}))
        monkeypatch.setattr(mc_lora_ram, "_loaded", lambda: model)
        monkeypatch.setattr(mc_lora_ram, "blob_of", lambda _model: types.SimpleNamespace(
            composite="<lora:jane_doe-v2:1>", hash="x"))
        monkeypatch.setattr(mc_lora_ram, "pass_sets", lambda _p: [["<lora:filmgrain:1>"]])
        monkeypatch.setattr(mc_lora_ram.mc_memory, "drop_image_model",
                            lambda reason="": said.append(reason) or "parked")
        monkeypatch.setattr(mc_lora_ram, "_drop_pending", "")
        reason = mc_lora_ram.before_pass(types.SimpleNamespace())
        assert "jane_doe-v2" in reason  # What the page is told still names it.
        assert len(said) == 2 and all("lora-" in each for each in said)
        assert not any("jane" in each or "filmgrain" in each for each in said)

    def test_conversation_plus_refusals_say_no_name(self, forge, sink):
        import mc_plus_loras
        import mc_plus_objects

        macro = {"name": "krea.fokima", "family": "krea2"}
        for text in (mc_plus_loras._refused_for("Gone One.safetensors", "it is for SDXL", macro),
                     mc_plus_objects._lora_refusal("my cat.png", ["Gone One", "portrait"]),
                     "@forge.lora.gonetoo could not go",
                     "Forge stopped: Jane_Doe-v2 is broken"):
            assert mc_log_shown.shown(text, "error", where="Conversation+")
        written = sink.getvalue().lower()
        for secret in ("gone one", "gonetoo", "portrait", "jane", "fokima", "my cat"):
            assert secret not in written
