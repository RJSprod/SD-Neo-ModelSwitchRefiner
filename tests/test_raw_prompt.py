"""The four boxes as typed, written into every picture and read back on a paste.

2026-12-11, the user's word: "From now on, when user creates an image, our extension
should add its own field ... msr_prompt_positive, msr_prompt_negative, and two more for
literals!" -- and, of the pictures made before it, "I want sv_prompt as a fallback".
A picture's ``Prompt:`` line is the prompt the model was given, every ``__wildcard__``
drawn and the Literal boxes merged in; pasting it back makes the same picture only by
luck. The prompt as typed is what makes a new one of the same kind.
"""

from __future__ import annotations

import logging
import types

import pytest

import mc_infotext
import mc_raw_prompt as raw
import mc_saved_prompt
from modules import infotext_utils


class P:
    """The half of a StableDiffusionProcessing :func:`raw.record` reads."""

    def __init__(self, prompt="a __colour__ cat", negative="", params=None):
        self.prompt = prompt
        self.negative_prompt = negative
        self.extra_generation_params = {} if params is None else params


def infotext(prompt, negative, **params):
    """The text Forge writes for a picture: the prompt, the negative, and the last line
    with every value quoted as Forge's ``create_infotext`` quotes it."""
    base = {"Steps": 20, "Seed": 7, "Size": "1024x1024", "Model": "modelA"}
    base.update(params)
    line = ", ".join(f"{key}: {infotext_utils.quote(value)}" for key, value in base.items())
    return f"{prompt}\nNegative prompt: {negative}\n{line}"


def parsed(text) -> dict:
    """Forge's ``parse_generation_parameters``: the stand-in's reading of the last line,
    with the prompt and the negative read off the lines above it as Forge reads them."""
    params = infotext_utils.parse_generation_parameters(text)
    *lines, _last = text.strip().split("\n")
    prompt, negative, done = "", "", False
    for line in lines:
        line = line.strip()
        if line.startswith("Negative prompt:"):
            done, line = True, line[16:].strip()
        if done:
            negative += ("" if negative == "" else "\n") + line
        else:
            prompt += ("" if prompt == "" else "\n") + line
    params["Prompt"], params["Negative prompt"] = prompt, negative
    return params


def pasted(text) -> dict:
    """What a paste hands every field: Forge's parse, then the paste hooks -- this
    extension's (:func:`mc_saved_prompt.on_infotext_pasted`) last, as Forge's runner of
    the hooks is wrapped to call it last."""
    params = parsed(text)
    mc_saved_prompt.on_infotext_pasted(text, params)
    return params


# --------------------------------------------------------------------------- #
# What a generation records
# --------------------------------------------------------------------------- #


class TestRecord:
    def test_each_box_that_held_something_is_written_as_typed(self):
        p = P("a __colour__ cat,  on a mat", "blurry, __bad__")
        raw.record(p, "<lora:sharp:0.6> masterpiece", "in __light__")
        assert p.extra_generation_params == {
            raw.POSITIVE: "a __colour__ cat,  on a mat",
            raw.NEGATIVE: "blurry, __bad__",
            raw.LITERAL_POSITIVE: "<lora:sharp:0.6> masterpiece",
            raw.LITERAL_NEGATIVE: "in __light__",
        }

    def test_an_empty_box_is_not_written(self):
        """A picture says nothing of a box it left empty: one that names none of the
        four is not one of ours, and one that names some had the rest empty."""
        p = P("a cat", "")
        raw.record(p, "", "   ")
        assert p.extra_generation_params == {raw.POSITIVE: "a cat"}

    def test_the_first_write_of_a_key_wins(self):
        """The Krea script writes first on Txt2Img, before it merges the Literal boxes
        into the prompt; the wildcards script's write after it changes nothing."""
        p = P("a __colour__ cat")
        raw.record(p, "front", "back")
        p.prompt = "front a __colour__ cat back"
        raw.record(p)
        assert p.extra_generation_params[raw.POSITIVE] == "a __colour__ cat"
        assert p.extra_generation_params[raw.LITERAL_POSITIVE] == "front"

    def test_a_batch_of_prompts_records_the_first(self):
        p = P(["a __colour__ cat", "a red cat"], ["dull", "duller"])
        raw.record(p)
        assert p.extra_generation_params == {raw.POSITIVE: "a __colour__ cat",
                                             raw.NEGATIVE: "dull"}

    def test_it_never_raises(self):
        raw.record(types.SimpleNamespace(prompt="a cat"))
        raw.record(types.SimpleNamespace(prompt="a cat", extra_generation_params=None))
        raw.record(None)

    def test_both_scripts_record_before_anything_changes_the_prompt(self):
        """The wildcards script records on both tabs, in ``before_process``, which Forge
        runs before any ``process`` draws a wildcard."""
        import model_chain_wildcards

        script = model_chain_wildcards.ScriptModelChainWildcards()
        p = P("a __colour__ cat", "__bad__")
        script.before_process(p)
        assert p.extra_generation_params == {raw.POSITIVE: "a __colour__ cat",
                                             raw.NEGATIVE: "__bad__"}


# --------------------------------------------------------------------------- #
# What a paste puts back
# --------------------------------------------------------------------------- #


class TestThePaste:
    def test_the_prompt_and_negative_come_back_as_typed(self):
        params = pasted(infotext(
            "a red cat on a mat", "blurry, ugly",
            **{raw.POSITIVE: "a __colour__ cat on a mat", raw.NEGATIVE: "blurry, __bad__"}))
        assert params["Prompt"] == "a __colour__ cat on a mat"
        assert params["Negative prompt"] == "blurry, __bad__"

    def test_every_line_and_quote_survives_the_infotext(self):
        typed = 'line one, "quoted": yes\nline two __x__'
        params = pasted(infotext("drawn", "", **{raw.POSITIVE: typed}))
        assert params["Prompt"] == typed

    def test_a_prompt_typed_like_a_size_comes_back_whole(self):
        """Forge reads a value shaped ``WxH`` as two keys."""
        params = pasted(infotext("drawn", "", **{raw.POSITIVE: "512x768"}))
        assert params["Prompt"] == "512x768"

    def test_a_negative_left_empty_comes_back_empty(self):
        params = pasted(infotext("a red cat", "blurry", **{raw.POSITIVE: "a __colour__ cat"}))
        assert params["Prompt"] == "a __colour__ cat"
        assert params["Negative prompt"] == ""

    def test_the_lora_tags_still_go_to_the_end_of_the_typed_prompt(self):
        params = pasted(infotext("drawn", "", **{raw.POSITIVE: "<lora:sharp:1> a __colour__ cat"}))
        assert params["Prompt"] == "a __colour__ cat\n<lora:sharp:1>"

    def test_a_hook_that_wrote_the_prompt_again_is_undone(self):
        """This extension's hook runs again after every other extension's
        (mc_saved_prompt's wrapper of Forge's runner)."""
        params = parsed(infotext("drawn", "", **{raw.POSITIVE: "a __colour__ cat"}))
        mc_saved_prompt.on_infotext_pasted(None, params)
        params["Prompt"] = "rewritten by another extension"
        mc_saved_prompt.on_infotext_pasted(None, params)
        assert params["Prompt"] == "a __colour__ cat"

    def test_a_paste_says_where_it_found_the_prompt_and_never_the_prompt(self, caplog):
        caplog.set_level(logging.INFO, logger="model_chain")
        pasted(infotext("drawn", "", **{raw.POSITIVE: "a secret __colour__ cat"}))
        lines = [record.getMessage() for record in caplog.records
                 if "as it was typed" in record.getMessage()]
        assert len(lines) == 1
        assert lines[0].endswith("a pasted picture's prompt was put back as it was typed "
                                 "(its own record)")
        assert "secret" not in caplog.text

    def test_a_paste_that_changes_nothing_says_nothing(self, caplog):
        caplog.set_level(logging.INFO, logger="model_chain")
        params = {"Prompt": "a cat", "Negative prompt": "", raw.POSITIVE: "a cat"}
        assert raw.on_paste(params) == raw.MSR
        assert "as it was typed" not in caplog.text


class TestOlderPictures:
    """Pictures made before this round: the prompt as typed is read from what other
    tools wrote -- Style Variables, then Dynamic Prompts -- else the recorded one."""

    def test_style_variables_prompt_is_the_first_fallback(self):
        params = pasted(infotext("a red cat, oil painting", "bad",
                                 sv_prompt="a __colour__ cat, $oil", sv_negative="$bad",
                                 Template="a __colour__ cat, oil painting"))
        assert params["Prompt"] == "a __colour__ cat, $oil"
        assert params["Negative prompt"] == "$bad"

    def test_style_variables_without_a_negative_keeps_the_recorded_one(self):
        params = pasted(infotext("a red cat", "blurry", sv_prompt="a $cat"))
        assert params["Prompt"] == "a $cat"
        assert params["Negative prompt"] == "blurry"

    def test_dynamic_prompts_template_is_the_second(self):
        params = pasted(infotext("a red cat", "blurry", **{
            "Template": "a __colour__ cat", "Negative Template": "__bad__"}))
        assert params["Prompt"] == "a __colour__ cat"
        assert params["Negative prompt"] == "__bad__"

    def test_with_none_the_recorded_prompt_is_left_alone(self):
        params = pasted(infotext("a red cat", "blurry"))
        assert params["Prompt"] == "a red cat"
        assert params["Negative prompt"] == "blurry"
        assert raw.read(params)["source"] == raw.RECORDED

    def test_our_own_record_outranks_the_others(self):
        params = pasted(infotext("drawn", "", **{
            raw.POSITIVE: "ours", "sv_prompt": "style vars", "Template": "dynamic"}))
        assert params["Prompt"] == "ours"


class TestPromptsAFeatureWrote:
    """Creative Mode, Spatial Layout and Neutralize Prompt keep the rule they always
    had (mc_infotext): the finished prompt restored, the feature off."""

    @pytest.mark.parametrize("feature", [mc_infotext.CREATIVE_MODE, mc_infotext.SPATIAL_MODE,
                                         mc_infotext.NEUTRALIZE_MODE])
    def test_the_finished_prompt_is_restored(self, feature):
        params = pasted(infotext("the writer's finished paragraph", "", **{
            feature: "on", raw.POSITIVE: "a __colour__ cat", "sv_prompt": "a $cat",
            raw.LITERAL_POSITIVE: "front"}))
        assert params["Prompt"] == "the writer's finished paragraph"
        assert raw.read(params)["source"] == raw.RECORDED
        assert raw.pasted_literal(params, "positive") is None


# --------------------------------------------------------------------------- #
# The Literal boxes
# --------------------------------------------------------------------------- #


def literal_targets() -> dict:
    """The Krea panel's paste fields for its two Literal boxes, by which box."""
    boxes = {"literal_positive": object(), "literal_negative": object()}
    fields = mc_infotext.build_creative_paste_fields({"enabled": object(), **boxes})
    targets = {}
    for field in fields:
        for name, component in boxes.items():
            if field[0] is component:
                targets[name] = field[1]
    assert set(targets) == set(boxes)
    return targets


class TestTheLiteralBoxes:
    def test_each_box_is_filled_as_typed(self):
        targets = literal_targets()
        params = pasted(infotext("front a red cat back", "", **{
            raw.POSITIVE: "a __colour__ cat", raw.LITERAL_POSITIVE: "front",
            raw.LITERAL_NEGATIVE: "back, __end__"}))
        assert targets["literal_positive"](params) == "front"
        assert targets["literal_negative"](params) == "back, __end__"
        # ... and the prompt holds neither, so nothing is put in twice.
        assert params["Prompt"] == "a __colour__ cat"

    def test_a_box_the_picture_left_empty_is_emptied(self):
        targets = literal_targets()
        params = pasted(infotext("front a cat", "", **{
            raw.POSITIVE: "a cat", raw.LITERAL_POSITIVE: "front"}))
        assert targets["literal_negative"](params) == ""

    def test_an_older_picture_keeps_the_older_rule(self):
        """Its prompt holds the literals merged in, so the boxes are cleared."""
        targets = literal_targets()
        params = pasted(infotext("front a cat back", "", **{
            mc_infotext.LITERAL_POSITIVE: "front", mc_infotext.LITERAL_NEGATIVE: "back"}))
        assert targets["literal_positive"](params) == ""
        assert targets["literal_negative"](params) == ""
        assert params["Prompt"] == "front a cat back"

    def test_a_picture_from_elsewhere_leaves_the_boxes_alone(self):
        targets = literal_targets()
        params = pasted(infotext("a cat", ""))
        assert targets["literal_positive"](params) is None
        assert targets["literal_negative"](params) is None


class TestAPasteIntoImg2Img:
    """Img2Img has no Literal boxes, so its Prompt gets the literals where the Krea hook
    put them on Txt2Img, round the prompt as typed: the words the picture was made
    with, its wildcards to be drawn again."""

    def fields(self, with_boxes=False):
        prompt = object()
        found = [infotext_utils.PasteField(prompt, "Prompt", api="prompt"),
                 infotext_utils.PasteField(object(), "Negative prompt", api="negative_prompt")]
        if with_boxes:
            found.append(infotext_utils.PasteField(object(), lambda params: "",
                                                   api=mc_saved_prompt.LITERAL_BOX_API))
        return prompt, found

    def test_a_tab_without_the_boxes_reads_its_prompt_with_the_literals(self):
        prompt, fields = self.fields()
        changed = mc_saved_prompt.without_boxes(fields)
        assert changed[0][0] is prompt
        assert changed[0].api == "prompt"
        assert changed[1] is fields[1]
        params = pasted(infotext("drawn", "", **{
            raw.POSITIVE: "a __colour__ cat", raw.LITERAL_POSITIVE: "front",
            raw.LITERAL_NEGATIVE: "back"}))
        assert changed[0][1](params) == "front a __colour__ cat back"

    def test_a_tab_with_the_boxes_is_left_as_forge_made_it(self):
        _prompt, fields = self.fields(with_boxes=True)
        assert mc_saved_prompt.without_boxes(fields) == fields
        assert mc_saved_prompt.without_boxes(fields)[0][1] == "Prompt"

    def test_its_typed_literal_commands_are_resolved_as_the_hook_resolved_them(self):
        params = pasted(infotext("drawn", "", **{
            raw.POSITIVE: "[[__colour__ hat]] a cat", mc_infotext.LITERAL_COUNT: 1}))
        assert mc_saved_prompt.prompt_for_a_tab_without_boxes(params) == "__colour__ hat a cat"

    def test_with_no_literals_the_prompt_is_the_typed_one(self):
        params = pasted(infotext("drawn", "", **{raw.POSITIVE: "a [[cat]]"}))
        assert mc_saved_prompt.prompt_for_a_tab_without_boxes(params) == "a [[cat]]"

    def test_an_older_picture_is_pasted_as_forge_pastes_it(self):
        params = pasted(infotext("front a red cat back", "", **{
            mc_infotext.LITERAL_POSITIVE: "front", mc_infotext.LITERAL_COUNT: 1}))
        assert mc_saved_prompt.prompt_for_a_tab_without_boxes(params) == "front a red cat back"

    def test_the_lora_tags_stay_at_the_end(self):
        params = pasted(infotext("drawn", "", **{
            raw.POSITIVE: "<lora:sharp:1> a cat", raw.LITERAL_NEGATIVE: "in rain"}))
        assert mc_saved_prompt.prompt_for_a_tab_without_boxes(params) == \
            "a cat in rain\n<lora:sharp:1>"

    def test_the_wrapper_hands_forge_the_changed_fields(self):
        handed = {}

        def connect_paste(button, paste_fields, input_comp, override_settings_component,
                          tabname, *, negative_prompt_component=None):
            handed[tabname] = paste_fields

        module = types.SimpleNamespace(connect_paste=connect_paste)
        named = {"extras": types.SimpleNamespace(), "images": types.SimpleNamespace(),
                 "script_callbacks": types.SimpleNamespace(), "infotext_utils": module}
        missing = mc_saved_prompt.install_readers(**named)
        try:
            assert "the paste into Img2Img" not in missing
            prompt, fields = self.fields()
            module.connect_paste("button", fields, None, None, "img2img")
            assert handed["img2img"][0][0] is prompt
            assert callable(handed["img2img"][0][1])
            _p, boxed = self.fields(with_boxes=True)
            module.connect_paste("button", boxed, None, None, "txt2img")
            assert handed["txt2img"][0][1] == "Prompt"
        finally:
            mc_saved_prompt.uninstall_readers(**named)
        assert module.connect_paste is connect_paste
