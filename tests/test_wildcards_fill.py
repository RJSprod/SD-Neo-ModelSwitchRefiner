"""Wildcards drawn into a generation: the hook, as sd-dynamic-prompts 2.x drew them.

A stand-in generation (``Generation``) carries what Forge has built by the time an
always-on script's ``process`` runs: every picture's prompt with styles applied, its
negative prompt, its seed, and with Hires. fix its hires prompts. The draws are held
against the real Dynamic Prompts' own (``tests/fixtures/wildcards_dp031.json``) where
the question is which line a seed picks, and against the engine where it is which
seed a prompt is drawn from.
"""

from __future__ import annotations

import base64
import json
import logging
import random
import sys
import types
from pathlib import Path

import pytest

import mc_infotext
import mc_wildcards
import mc_wildcards_api
import mc_wildcards_fill

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wildcards_dp031.json"
RECORDED = json.loads(FIXTURE.read_text(encoding="utf-8"))

ON = types.SimpleNamespace(**{mc_wildcards_api.OPT_ENABLED: True,
                              mc_wildcards_api.OPT_TEMPLATE: False})
TEMPLATE_ON = types.SimpleNamespace(**{mc_wildcards_api.OPT_ENABLED: True,
                                       mc_wildcards_api.OPT_TEMPLATE: True})
OFF = types.SimpleNamespace(**{mc_wildcards_api.OPT_ENABLED: False,
                               mc_wildcards_api.OPT_TEMPLATE: True})


class Generation:
    """What Forge's ``process_images_inner`` has built when ``scripts.process`` runs."""

    def __init__(self, prompts, negatives=None, seed=1000, seeds="count", hires=None,
                 hires_negatives=None, enable_hr=False):
        self.prompt = prompts[0]
        self.all_prompts = list(prompts)
        self.all_negative_prompts = list(negatives) if negatives is not None else [""] * len(prompts)
        self.seed = seed
        if seeds == "count":
            self.all_seeds = [seed + index for index in range(len(prompts))]
        elif seeds is not None:
            self.all_seeds = list(seeds)
        self.enable_hr = enable_hr
        if hires is not None:
            self.all_hr_prompts = list(hires)
        if hires_negatives is not None:
            self.all_hr_negative_prompts = list(hires_negatives)
        self.extra_generation_params = {}
        self.comments = {}

    def comment(self, text):
        self.comments[text] = 1


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "wildcards"
    for entry in RECORDED["files"]:
        path = root / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(entry["text"].encode("utf-8") if "text" in entry
                         else base64.b64decode(entry["base64"]))
    monkeypatch.setattr(mc_wildcards, "FOLDER", root)
    mc_wildcards.refresh()
    yield root
    mc_wildcards.refresh()


def drawn(text, seed):
    return mc_wildcards.Library().expand(text, random.Random(seed))


class TestEachPicture:
    @pytest.mark.parametrize("index", range(0, 120, 9))
    def test_a_batch_draws_what_dynamic_prompts_drew_for_it(self, folder, index):
        """Picture i of a batch from seed + i: the library's own batches, through
        the hook as Forge hands it a generation."""
        case = [case for case in RECORDED["cases"] if not case["comments"]][index]
        p = Generation([case["template"]] * case["count"], seed=case["seed"])
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_prompts == case["prompts"]

    def test_each_pictures_own_prompt_is_filled(self, folder):
        """Dynamic Prompts filled the first picture's prompt for every picture; a
        generation whose pictures differ (a list of prompts) keeps each its own."""
        prompts = ["a __animal__", "b __color__ and __weather__", "c, nothing to draw"]
        p = Generation(prompts, seed=77)
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_prompts[0] == drawn("a __animal__", 77)
        assert p.all_prompts[1] == drawn("b __color__ and __weather__", 78)
        assert p.all_prompts[2] == "c, nothing to draw"
        assert "__" not in p.all_prompts[0] + p.all_prompts[1]

    def test_the_seed_is_the_one_forge_set_for_the_picture(self, folder):
        """A variation seed gives every picture the same seed: every picture then
        draws the same lines, as the library's frozen prompt did."""
        p = Generation(["__animal__ in __weather__"] * 4, seeds=[555, 555, 555, 555])
        mc_wildcards_fill.fill(p, opts=ON)
        assert len(set(p.all_prompts)) == 1
        assert p.all_prompts[0] == drawn("__animal__ in __weather__", 555)

    def test_without_seeds_a_picture_counts_from_the_generations_seed(self, folder):
        p = Generation(["__animal__"] * 3, seed=40, seeds=None)
        assert not hasattr(p, "all_seeds")
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_prompts == [drawn("__animal__", 40 + index) for index in range(3)]

    def test_seeds_are_never_changed(self, folder):
        p = Generation(["__animal__"] * 3, seed=9)
        seeds = p.all_seeds
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_seeds is seeds and seeds == [9, 10, 11]
        assert p.seed == 9

    def test_a_generation_with_no_wildcard_is_left_exactly_as_it_was(self, folder, caplog):
        p = Generation(["a castle", "a lake"], negatives=["blurry", "grain"], enable_hr=True,
                       hires=["a castle", "a lake"], hires_negatives=["blurry", "grain"])
        before = (p.all_prompts, p.all_negative_prompts, p.all_hr_prompts,
                  p.all_hr_negative_prompts)
        snapshot = [list(entry) for entry in before]
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert mc_wildcards_fill.fill(p, opts=TEMPLATE_ON) is None
        after = (p.all_prompts, p.all_negative_prompts, p.all_hr_prompts,
                 p.all_hr_negative_prompts)
        assert all(a is b for a, b in zip(after, before))
        assert [list(entry) for entry in after] == snapshot
        assert p.extra_generation_params == {} and p.comments == {}
        assert not [r for r in caplog.records if "wildcard" in r.getMessage()]


class TestTheNegativePrompt:
    def test_it_draws_from_a_generator_of_its_own_with_the_pictures_seed(self, folder):
        """The library's negative generator was given the same seeds: picture i's
        negative draws as if it were the only thing drawn from seed i."""
        p = Generation(["__animal__, __animal__, __weather__"] * 3,
                       negatives=["__weather__ haze"] * 3, seed=1234)
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_negative_prompts == [drawn("__weather__ haze", 1234 + index)
                                          for index in range(3)]

    def test_a_negative_without_a_wildcard_is_untouched(self, folder):
        p = Generation(["__animal__"] * 2, negatives=["lowres", "lowres"])
        negatives = p.all_negative_prompts
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_negative_prompts is negatives

    def test_a_wildcard_in_the_negative_alone_is_drawn(self, folder):
        p = Generation(["a castle"] * 2, negatives=["__weather__"] * 2, seed=3)
        prompts = p.all_prompts
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_prompts is prompts
        assert p.all_negative_prompts == [drawn("__weather__", 3), drawn("__weather__", 4)]


class TestHiresFix:
    def test_a_hires_prompt_typed_the_same_is_the_drawn_prompt(self, folder):
        p = Generation(["a __animal__"] * 3, enable_hr=True, hires=["a __animal__"] * 3,
                       negatives=["__weather__"] * 3, hires_negatives=["__weather__"] * 3)
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_hr_prompts == p.all_prompts
        assert p.all_hr_negative_prompts == p.all_negative_prompts
        assert "__" not in "".join(p.all_hr_prompts + p.all_hr_negative_prompts)

    def test_a_hires_prompt_of_its_own_is_left_as_it_is(self, folder):
        """Dynamic Prompts' _get_hr_fix_prompts: a hires prompt that differs keeps
        its own words, wildcards and all."""
        p = Generation(["a __animal__"] * 2, enable_hr=True, hires=["sharp, __color__"] * 2,
                       negatives=["__weather__"] * 2, hires_negatives=["noise"] * 2)
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_hr_prompts == ["sharp, __color__"] * 2
        assert p.all_hr_negative_prompts == ["noise"] * 2

    def test_without_hires_fix_its_prompts_are_not_touched(self, folder):
        p = Generation(["a __animal__"] * 2, enable_hr=False, hires=["a __animal__"] * 2)
        hires = p.all_hr_prompts
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_hr_prompts is hires and hires == ["a __animal__"] * 2

    def test_each_picture_is_compared_with_its_own(self, folder):
        p = Generation(["a __animal__", "b __animal__"], enable_hr=True,
                       hires=["a __animal__", "other"])
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_hr_prompts == [p.all_prompts[0], "other"]


class TestTheTemplate:
    def test_off_by_default_nothing_is_written(self, folder):
        p = Generation(["a __animal__"] * 2, negatives=["__weather__"] * 2)
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.extra_generation_params == {}

    def test_on_the_prompt_as_typed_goes_under_dynamic_prompts_keys(self, folder):
        p = Generation(["a __animal__"] * 2, negatives=["__weather__ haze"] * 2)
        mc_wildcards_fill.fill(p, opts=TEMPLATE_ON)
        assert p.extra_generation_params == {"Template": "a __animal__",
                                             "Negative Template": "__weather__ haze"}

    def test_only_for_the_pictures_whose_prompt_held_a_wildcard(self, folder):
        p = Generation(["a __animal__", "a castle", "b __color__"], negatives=["lowres"] * 3)
        mc_wildcards_fill.fill(p, opts=TEMPLATE_ON)
        assert p.extra_generation_params == {"Template": ["a __animal__", None, "b __color__"]}

    def test_a_negative_without_a_wildcard_writes_no_negative_template(self, folder):
        p = Generation(["a __animal__"], negatives=["lowres"])
        mc_wildcards_fill.fill(p, opts=TEMPLATE_ON)
        assert "Negative Template" not in p.extra_generation_params


class TestOncePerRun:
    def test_a_second_call_in_the_same_run_changes_nothing(self, folder):
        """Model Chain's process draws first on a chained generation; the
        wildcards script's own call then returns at once."""
        p = Generation(["__scene/full__"] * 3, seed=11)
        first = mc_wildcards_fill.fill(p, opts=TEMPLATE_ON)
        prompts = list(p.all_prompts)
        params = dict(p.extra_generation_params)
        assert first and first["drawn"] == 3
        assert mc_wildcards_fill.fill(p, opts=TEMPLATE_ON) is None
        assert p.all_prompts == prompts and p.extra_generation_params == params

    def test_a_second_call_does_not_say_again_what_the_first_left_as_written(self, folder, caplog):
        """A wildcard with no lines is still in the prompt after the first draw: the
        second call in the run neither draws it, comments on it nor logs again."""
        p = Generation(["__nope__ and __animal__"] * 2)
        assert mc_wildcards_fill.fill(p, opts=ON)["missing"] == ["nope"]
        prompts = list(p.all_prompts)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert mc_wildcards_fill.fill(p, opts=ON) is None
        assert p.all_prompts == prompts
        assert [record for record in caplog.records if "wildcard" in record.getMessage()] == []

    def test_a_new_run_on_the_same_generation_is_drawn_again(self, folder):
        """A loopback runs the same generation again, and Forge builds its prompts
        afresh: they are drawn again, from that run's seeds."""
        p = Generation(["__animal__"] * 2, seed=5)
        mc_wildcards_fill.fill(p, opts=ON)
        p.all_prompts = ["__animal__"] * 2
        p.all_seeds = [8, 9]
        mc_wildcards_fill.fill(p, opts=ON)
        assert p.all_prompts == [drawn("__animal__", 8), drawn("__animal__", 9)]

    def test_switched_off_nothing_is_drawn(self, folder):
        p = Generation(["a __animal__"] * 2, negatives=["__weather__"] * 2)
        prompts, negatives = p.all_prompts, p.all_negative_prompts
        assert mc_wildcards_fill.fill(p, opts=OFF) is None
        assert p.all_prompts is prompts and p.all_negative_prompts is negatives
        assert p.extra_generation_params == {}


class TestWhatIsSaid:
    def test_a_wildcard_with_no_lines_stays_and_the_result_says_which(self, folder, caplog):
        p = Generation(["a __nope__ and __animal__"] * 2)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            answer = mc_wildcards_fill.fill(p, opts=ON)
        assert answer["missing"] == ["nope"]
        assert all(text.startswith("a __nope__ and ") for text in p.all_prompts)
        assert any("__nope__" in comment for comment in p.comments)
        lines = [record.getMessage() for record in caplog.records]
        assert any("wildcards drawn for 2 of 2 pictures" in line and "1 named" in line
                   for line in lines), lines
        assert not any("nope" in line or "animal" in line for line in lines)

    def test_the_log_line_is_counts_and_never_words(self, folder, caplog):
        p = Generation(["portrait of __people/names__, __color__ eyes"] * 3,
                       negatives=["__weather__"] * 3)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            mc_wildcards_fill.fill(p, opts=TEMPLATE_ON)
        lines = [record.getMessage() for record in caplog.records]
        assert len(lines) == 1 and lines[0].endswith("wildcards drawn for 3 of 3 pictures")
        for prompt in p.all_prompts:
            for word in prompt.replace(",", " ").split():
                if len(word) > 3:
                    assert word not in lines[0]

    def test_nothing_raises_and_a_failure_leaves_the_prompts_as_forge_built_them(
            self, folder, monkeypatch, caplog):
        def broken(self, text, rng, depth=0):
            raise ValueError("the words of a secret prompt")

        p = Generation(["a __animal__"] * 2, negatives=["__weather__"] * 2)
        prompts, negatives = p.all_prompts, p.all_negative_prompts
        monkeypatch.setattr(mc_wildcards.Library, "expand", broken)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert mc_wildcards_fill.fill(p, opts=TEMPLATE_ON) is None
        assert p.all_prompts is prompts and prompts == ["a __animal__"] * 2
        assert p.all_negative_prompts is negatives and negatives == ["__weather__"] * 2
        assert p.extra_generation_params == {}
        lines = [record.getMessage() for record in caplog.records]
        assert any("ValueError" in line and "not drawn" in line for line in lines), lines
        assert not any("secret" in line for line in lines)


class TestTheScript:
    def test_it_is_on_both_tabs_and_draws_nothing(self, host):
        import model_chain_wildcards

        script = model_chain_wildcards.ScriptModelChainWildcards()
        assert script.show(False) is host.scripts.AlwaysVisible
        assert script.show(True) is host.scripts.AlwaysVisible
        assert script.ui(False) == [] and script.ui(True) == []

    def test_its_process_draws_with_the_settings_page_s_switch(self, host, folder):
        import model_chain  # noqa: F401 -- registers the settings
        import model_chain_wildcards

        script = model_chain_wildcards.ScriptModelChainWildcards()
        p = Generation(["a __animal__"] * 2, seed=21)
        script.process(p)
        assert p.all_prompts == [drawn("a __animal__", 21), drawn("a __animal__", 22)]

        host.shared.opts.set(mc_wildcards_api.OPT_ENABLED, False)
        p = Generation(["a __animal__"] * 2, seed=21)
        script.process(p)
        assert p.all_prompts == ["a __animal__"] * 2

    def test_its_process_never_stops_a_generation(self, host, monkeypatch, caplog):
        import model_chain_wildcards

        def broken(p, *args, **kwargs):
            raise RuntimeError("a prompt's own words")

        monkeypatch.setattr(mc_wildcards_fill, "fill", broken)
        script = model_chain_wildcards.ScriptModelChainWildcards()
        with caplog.at_level(logging.INFO, logger="model_chain"):
            script.process(Generation(["a __animal__"]))
        lines = [record.getMessage() for record in caplog.records]
        assert any("RuntimeError" in line for line in lines)
        assert not any("own words" in line for line in lines)


class TestModelChainDrawsFirst:
    """Model Chain's process records each picture's Stage 2 prompt before the
    wildcards script's process runs (scripts run in file order): it draws first, so
    the record says what the picture was given."""

    def test_the_stage_2_record_and_the_refine_read_the_drawn_prompt(
            self, chain, host, image_factory, folder):
        import test_orchestration as orchestration

        p = orchestration.make_p(host, batch_size=2, prompt="a __animal__ by a lake")
        p.all_seeds = [300, 301]
        settings = {**orchestration.DEFAULTS}
        args = [settings[name] for name in orchestration.UI_ORDER]
        chain.script.before_process(p, *args)
        chain.script.process(p, *args)
        expected = [drawn("a __animal__ by a lake", 300), drawn("a __animal__ by a lake", 301)]
        assert p.all_prompts == expected
        assert p.extra_generation_params[mc_infotext.PROMPT] == expected

        # The wildcards script, after it in the same run, leaves them as they are.
        import model_chain_wildcards

        model_chain_wildcards.ScriptModelChainWildcards().process(p)
        assert p.all_prompts == expected
        processed = orchestration.make_processed(host, p, image_factory)
        chain.script.postprocess(p, processed, *args)
        assert [call.prompt for call in chain.refine_calls] == expected


class TestTheLiteralBoxes:
    """A wildcard in a Literal box is drawn: Creative Mode's hook puts the boxes in
    the prompt in ``before_process``, before Forge builds each picture's prompt from
    it, and the draw is in ``process``. The user writes wildcards there."""

    def test_a_wildcard_in_a_literal_box_is_drawn_with_the_prompts(
            self, krea_script, krea_store, host, folder):
        import test_krea_literals as krea

        p = krea.generate(krea_script, "a __animal__ by a lake", enabled=False,
                          literal_positive="__color__ coat", literal_negative="__weather__")
        typed = p.prompt
        assert "__color__ coat" in typed and "__weather__" in typed
        # What Forge builds from it before scripts.process runs.
        p.all_prompts = [typed, typed]
        p.all_negative_prompts = ["", ""]
        p.seed = 40
        p.all_seeds = [40, 41]

        mc_wildcards_fill.fill(p, opts=ON)

        assert p.all_prompts == [drawn(typed, 40), drawn(typed, 41)]
        assert not any(mc_wildcards.spans(text) for text in p.all_prompts)


@pytest.fixture
def krea_script():
    import model_chain_krea_creative as creative_script

    return creative_script.ScriptKreaCreative()


@pytest.fixture
def krea_store(tmp_path, monkeypatch):
    import mc_llm_paths

    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "llm")
    return tmp_path / "llm"


class TestTheSettings:
    def test_the_section_holds_the_two_switches_and_the_manager(self, host):
        import model_chain  # noqa: F401 -- registers the settings

        templates = host.shared.options_templates
        for key in (mc_wildcards_api.OPT_ENABLED, mc_wildcards_api.OPT_TEMPLATE,
                    mc_wildcards_api.OPT_MANAGER):
            assert templates[key].section == mc_wildcards_api.SECTION, key
        assert mc_wildcards_api.SECTION == ("model_chain_wildcards", "Model Chain: Wildcards")
        assert templates[mc_wildcards_api.OPT_ENABLED].default is True
        assert templates[mc_wildcards_api.OPT_TEMPLATE].default is False

    def test_the_manager_row_is_drawn_and_never_saved(self, host):
        import model_chain  # noqa: F401 -- registers the settings

        row = host.shared.options_templates[mc_wildcards_api.OPT_MANAGER]
        assert row.do_not_save is True
        assert f'id="{mc_wildcards_api.MANAGER_ID}"' in row.default
        assert 'data-mc-wildcards="settings"' in row.default
        script = (Path(__file__).resolve().parent.parent / "javascript" / "mc_wildcards.js")
        assert 'data-mc-wildcards="settings"' in script.read_text(encoding="utf-8")

    def test_the_hosts_own_html_row_is_used_where_it_has_one(self, host, monkeypatch):
        made = []

        def option_html(text):
            made.append(text)
            return types.SimpleNamespace(default=text, do_not_save=True)

        monkeypatch.setattr(host.shared, "OptionHTML", option_html, raising=False)
        options = mc_wildcards_api.settings(host.shared)
        assert made == [mc_wildcards_api.manager_markup()]
        assert options[mc_wildcards_api.OPT_MANAGER].default == made[0]

    def test_each_switch_says_what_it_does_in_a_sentence_or_two(self, host):
        import re

        import model_chain  # noqa: F401 -- registers the settings

        for key in (mc_wildcards_api.OPT_ENABLED, mc_wildcards_api.OPT_TEMPLATE):
            text = re.sub(r"<[^>]+>", "", host.shared.options_templates[key].comment_after)
            assert 0 < len(text) <= 400 and text.count(". ") <= 3, text


class TestDynamicPromptsAtTheStart:
    @pytest.fixture
    def extensions(self, monkeypatch):
        import modules

        found = types.SimpleNamespace(active=lambda: [], extensions=[])
        monkeypatch.setitem(sys.modules, "modules.extensions", found)
        monkeypatch.setattr(modules, "extensions", found, raising=False)
        return found

    def test_one_line_when_both_fill_wildcards(self, extensions, caplog):
        dp = types.SimpleNamespace(name="sd-dynamic-prompts", path="/somewhere/sd-dynamic-prompts")
        extensions.active = lambda: [dp]
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert mc_wildcards_api.note_dynamic_prompts(None, None, opts=ON) is True
        lines = [record.getMessage() for record in caplog.records]
        assert len(lines) == 1 and "Dynamic Prompts" in lines[0] and "both fill" in lines[0]
        assert caplog.records[0].levelno == logging.WARNING
        assert "/somewhere" not in lines[0]

    def test_nothing_without_it_or_with_this_filling_off(self, extensions, caplog):
        other = types.SimpleNamespace(name="sd-webui-controlnet", path="/x")
        extensions.active = lambda: [other]
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert mc_wildcards_api.note_dynamic_prompts(None, None, opts=ON) is False
            extensions.active = lambda: [types.SimpleNamespace(name="sd-dynamic-prompts-main")]
            assert mc_wildcards_api.note_dynamic_prompts(None, None, opts=OFF) is False
        assert caplog.records == []
