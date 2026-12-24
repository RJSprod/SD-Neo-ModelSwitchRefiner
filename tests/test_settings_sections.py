"""The Settings page: one section per area, every description short.

The user's word on the old page -- "way too complicated ... less text that is
more clear, and better organization" -- without changing what any setting
does: the keys, defaults, components and choices are what they were, so every
saved value is read as before. What changed is where the page draws a setting
and what it says under it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import mc_assistant_settings
import mc_batch_once
import mc_broker
import mc_llm_paths
import mc_llm_studio
import mc_memory
import mc_plan
import mc_progress
import mc_prompt_padding
import mc_turns
import mc_wangp

LONGEST_DESCRIPTION = 400
"""Characters. The old page's longest ran past 900."""


@pytest.fixture
def registered(host):
    import model_chain

    return model_chain, host.shared.options_templates


def section_of(templates, key):
    return templates[key].section


class TestTheSections:
    def test_every_section_has_its_own_id_and_is_drawn(self, registered):
        model_chain, _templates = registered
        ids = [section[0] for section in model_chain.SECTIONS]
        assert len(set(ids)) == len(ids)
        assert all(section[0] for section in model_chain.SECTIONS)
        assert model_chain.VOICE_SECTION not in model_chain.SECTIONS

    def test_every_title_starts_with_the_extensions_name(self, registered):
        model_chain, _templates = registered
        for section in model_chain.SECTIONS:
            assert section[1].startswith("Model Chain"), section

    @pytest.mark.parametrize("key, section", [
        ("model_chain_save_stage1", "SETTINGS_SECTION"),
        ("model_chain_ram_budget_gb", "SETTINGS_SECTION"),
        (mc_memory.OPT_PRELOAD, "SETTINGS_SECTION"),
        (mc_memory.OPT_RESTORE_ENCODERS, "SETTINGS_SECTION"),
        (mc_batch_once.OPT_ENABLED, "SETTINGS_SECTION"),
        (mc_prompt_padding.OPT_ENABLED, "SETTINGS_SECTION"),
        (mc_memory.OPT_VRAM_RESERVE, "SETTINGS_SECTION"),
        (mc_progress.OPT_PROGRESS, "PROGRESS_SECTION"),
        (mc_llm_studio.OPT_ENABLE, "LLM_SECTION"),
        # Stored, and drawn in LLM Studio's Setup (TestLLMStudiosSettings).
        (mc_broker.OPT_MODE, "LLM_HIDDEN_SECTION"),
        (mc_plan.OPT_CAP_MODE, "LLM_HIDDEN_SECTION"),
        (mc_wangp.OPT_MODE, "LLM_HIDDEN_SECTION"),
        (mc_llm_paths.OPT_ROOT, "LLM_HIDDEN_SECTION"),
        (mc_turns.OPT_IMAGE_RETURN, "VOICE_BOX_SECTION"),
        (mc_turns.OPT_KEEP_WARM, "VOICE_BOX_SECTION"),
        (mc_assistant_settings.OPT_ENABLED, "ASSISTANT_SECTION"),
        (mc_assistant_settings.OPT_AVATARS, "ASSISTANT_SECTION"),
    ])
    def test_a_setting_is_drawn_in_its_areas_section(self, registered, key, section):
        model_chain, templates = registered
        assert section_of(templates, key) == getattr(model_chain, section)

    def test_the_page_and_progress_sections_hold_what_they_say(self, registered):
        model_chain, templates = registered
        assert section_of(templates, model_chain.OPT_HIDE_FOOTER) == model_chain.PAGE_SECTION
        assert section_of(templates, model_chain.OPT_QUIET_NIGHT) == model_chain.PAGE_SECTION
        assert section_of(templates, model_chain.OPT_SETTINGS_MANAGER) == model_chain.PAGE_SECTION
        assert section_of(templates, model_chain.OPT_SWAP_COLUMNS) == model_chain.PAGE_SECTION
        assert templates[model_chain.OPT_SWAP_COLUMNS].default is True
        # The page script reads the key the Settings page writes.
        script = (Path(__file__).resolve().parent.parent / "javascript" / "model_chain_columns.js").read_text(encoding="utf-8")
        assert f'const OPTION = "{model_chain.OPT_SWAP_COLUMNS}";' in script
        for key in (model_chain.OPT_SMOOTH, model_chain.OPT_STYLE_ENABLE,
                    model_chain.OPT_STYLE_THEME, model_chain.OPT_STYLE_COMPLETE):
            assert section_of(templates, key) == model_chain.PROGRESS_SECTION


class TestLLMStudiosSettings:
    """The user's approved mapping: the Settings page keeps only "Show the LLM
    Studio tab", with a line saying the rest is in LLM Studio's Setup; every
    other LLM Studio setting is stored as it was, key and default, and drawn
    there."""

    BEFORE = (
        "model_chain_llm_vision_projector", "model_chain_llm_every_picture",
        "model_chain_llm_full_window",
        "model_chain_llm_keep_thought_marker", "model_chain_llm_saved_caches_gb",
        "model_chain_memory_mode", "model_chain_llm_cap_mode", "model_chain_llm_cap_gb",
        "model_chain_plan_safety_gb", "model_chain_llm_release", "model_chain_wangp_mode",
        "model_chain_wangp_reserve_gb", "model_chain_wangp_threads",
        "model_chain_llm_prompt_caches", "model_chain_llm_role_processes",
        "model_chain_llm_role_sharing", "model_chain_llm_image_card",
        "model_chain_llm_root", "model_chain_llm_models_dir",
        "model_chain_llm_context_mode", "model_chain_llm_context_buffer_gb",
        "model_chain_llm_context_size", "model_chain_llm_kv_type_k",
        "model_chain_llm_kv_type_v",
        # Kept here since 2026-12-15 and drawn in the Setup with the rest.
        "model_chain_llm_picture_detail",
        # Since 2026-12-17 conversation caches are kept only on a RAM disk, so the
        # switch that saved them on the models drive gave way to these two.
        "model_chain_llm_ram_disk_caches", "model_chain_llm_ram_disk_folder")
    """What the section held besides the tab's switch, by key, before the Setup -- and
    what has been stored beside it since."""

    def test_only_the_tabs_switch_is_left_on_the_settings_page(self, registered):
        model_chain, templates = registered
        drawn = [key for key, info in templates.items()
                 if info.section == model_chain.LLM_SECTION]
        assert drawn == [mc_llm_studio.OPT_ENABLE]

    def test_its_line_says_where_the_rest_is(self, registered):
        _model_chain, templates = registered
        assert "LLM Studio → Setup" in templates[mc_llm_studio.OPT_ENABLE].comment_after

    def test_every_other_setting_is_still_stored_and_never_drawn_here(self, registered):
        model_chain, templates = registered
        assert model_chain.LLM_HIDDEN_SECTION[0] is None
        assert set(model_chain.LLM_STORED) == set(self.BEFORE)
        for key in self.BEFORE:
            assert templates[key].section == model_chain.LLM_HIDDEN_SECTION, key

    def test_a_stored_setting_keeps_its_default(self, registered):
        _model_chain, templates = registered
        assert templates[mc_broker.OPT_MODE].default == mc_broker.MODE_HYBRID
        assert templates[mc_llm_paths.OPT_ROOT].default == ""
        assert templates["model_chain_llm_context_size"].default == 8192
        assert templates["model_chain_llm_kv_type_k"].default == "f16"
        assert templates["model_chain_llm_ram_disk_caches"].default is False
        assert templates["model_chain_llm_ram_disk_folder"].default == ""
        assert "model_chain_llm_saved_caches" not in templates


class TestTheDescriptions:
    def ours(self, registered):
        model_chain, templates = registered
        sections = set(model_chain.SECTIONS)
        return {key: info for key, info in templates.items() if info.section in sections}

    def test_every_setting_has_one(self, registered):
        for key, info in self.ours(registered).items():
            assert (info.comment_after or "").strip(), f"{key} says nothing about itself"

    def test_none_runs_long(self, registered):
        long = {key: len(re.sub(r"<[^>]+>", "", info.comment_after or ""))
                for key, info in self.ours(registered).items()}
        over = {key: n for key, n in long.items() if n > LONGEST_DESCRIPTION}
        assert over == {}, over

    def test_a_description_is_a_sentence_or_two_not_a_paragraph(self, registered):
        for key, info in self.ours(registered).items():
            text = re.sub(r"<[^>]+>", "", info.comment_after or "")
            # Sentences end in ". " here; a trailing one carries no stop.
            assert text.count(". ") <= 3, f"{key}: {text}"

    def test_nothing_changed_hands(self, registered):
        """The regrouping moved controls between sections and nothing else."""
        _model_chain, templates = registered
        assert templates[mc_memory.OPT_PRELOAD].default is mc_memory.PRELOAD_DEFAULT
        assert templates[mc_memory.OPT_PIN_ENCODERS].default is True
        assert templates[mc_broker.OPT_MODE].default == mc_broker.MODE_HYBRID
        assert templates[mc_turns.OPT_KEEP_WARM].default == mc_turns.WARM_EVERY
        assert templates[mc_assistant_settings.OPT_ENABLED].default is True
        assert templates[mc_llm_paths.OPT_ROOT].default == ""
