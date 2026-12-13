"""The prompt a macro was made with, kept in it and told only when asked (docs/28 §64).

The user, 2026-12-13: "i would like the prompt that that macro was created with to be in
the macro. The LLM should be able to see it when i ask it to look at it or edit, but
otherwise, it should not."

So a macro answers the prompt its snapshot was taken with -- WanGP's form's, or the tab's
Prompt box's without its LoRA tags, or a picture's own for a macro saved of one -- from the
snapshot it keeps, so a macro saved before has it too; its editor shows it read-only; and a
message that asks to look at the macro, to edit it, or about its prompt sends it with that
macro's guide, for that request alone. A message that asks none of that sends nothing of
it, nor does a macro of an object, whose guide says its prompt already.

The real macro store and thread state; Forge's capture is the shape it keeps.
"""

from __future__ import annotations

import pytest

import mc_plus
import mc_plus_forge
import mc_plus_macros as macros
from prompt_master.chat.history import Message
from test_plus_jobs import SETTINGS, WANGP_SETTINGS, data, key  # noqa: F401

WANGP_PROMPT = "a woman walks through rain at night, neon reflections, slow dolly in"


def you(text):
    return Message(role="user", versions=[text])


def frozen(tab="txt2img", prompt="a red cat on a sofa", extra=()):
    """A Forge capture as a snapshot keeps it: values beside the descriptors that name
    their controls by element id."""
    descriptors = [{"elem_id": f"{tab}_neg_prompt"}, {"elem_id": f"{tab}_prompt"},
                   {"elem_id": f"{tab}_steps"}, *({"elem_id": name} for name, _ in extra)]
    values = ["blurry", prompt, 12, *(value for _, value in extra)]
    return {"values": values, "descriptors": descriptors}


def forge_macro(name="krea.cat", tab="txt2img", prompt="a red cat on a sofa", **fields):
    return macros.create(target=tab, family="krea2", kind="image" if tab == "txt2img" else "edit",
                         name=name, settings=dict(SETTINGS, tab=tab, frozen=frozen(tab, prompt)), **fields)


def wangp_macro(name="ltx.walk", prompt=WANGP_PROMPT, **fields):
    settings = dict(WANGP_SETTINGS, snapshot=dict(WANGP_SETTINGS["snapshot"],
                                                  settings={"prompt": prompt, "num_inference_steps": 8}))
    return macros.create(target="wangp", family="ltx23", kind="video", name=name, settings=settings, **fields)


# ---------------------------------------------------------------- what it keeps --


class TestTheMacroKeepsWhatItWasMadeWith:
    def test_a_wangp_macro_keeps_wangps_form_prompt(self, data):
        assert macros.made_with(wangp_macro(prompt="  " + WANGP_PROMPT + "\n")) == WANGP_PROMPT

    def test_a_forge_macro_keeps_the_tabs_prompt_box_without_its_lora_tags(self, data):
        record = forge_macro(prompt="a red cat <lora:fluffy:0.8>  \non a sofa <lora:warm>\n")
        assert macros.made_with(record) == "a red cat\non a sofa"

    def test_it_is_found_by_the_boxs_id_on_either_tab(self, data):
        record = forge_macro(name="krea.edit", tab="img2img", prompt="make the sky red")
        assert macros.made_with(record) == "make the sky red"
        # Txt2Img's box on an Img2Img snapshot is no prompt of its own.
        other = dict(record, settings=dict(record["settings"],
                                           frozen=frozen("txt2img", "the wrong tab's prompt")))
        assert macros.made_with(other) == ""

    def test_a_wildcard_the_snapshot_moved_to_the_negative_literal_is_still_what_it_was_made_with(self, data):
        record = forge_macro(prompt="a __animal__ in a garden")
        assert macros.made_with(record) == "a __animal__ in a garden"
        assert mc_plus_forge.prompt_held(record["settings"]["frozen"], "txt2img") == "a __animal__ in a garden"

    def test_a_pictures_own_prompt_is_what_a_macro_saved_of_it_was_made_with(self, data):
        record = forge_macro(prompt="the tab's prompt")
        record = dict(record, prompt=dict(record["prompt"], own="  the picture's own prompt "))
        assert macros.made_with(record) == "the picture's own prompt"

    @pytest.mark.parametrize("settings", [
        {}, {"tab": "txt2img"}, {"tab": "txt2img", "frozen": "nonsense"},
        {"tab": "txt2img", "frozen": {"values": ["only one"], "descriptors": [{"elem_id": "txt2img_steps"}]}},
        {"tab": "txt2img", "frozen": {"values": [None], "descriptors": [{"elem_id": "txt2img_prompt"}]}},
        {"tab": "txt2img", "frozen": {"values": ["a cat"], "descriptors": ["not a descriptor"]}},
        {"tab": "txt2img", "frozen": {"values": 5, "descriptors": [{"elem_id": "txt2img_prompt"}]}},
    ])
    def test_a_snapshot_with_no_prompt_to_read_has_none_and_raises_nothing(self, data, settings):
        record = forge_macro()
        assert macros.made_with(dict(record, settings=settings)) == ""

    @pytest.mark.parametrize("snapshot", [None, {}, {"settings": None}, {"settings": {"prompt": 7}}])
    def test_a_wangp_snapshot_with_no_prompt_to_read_has_none(self, data, snapshot):
        record = wangp_macro()
        assert macros.made_with(dict(record, settings=dict(record["settings"], snapshot=snapshot))) == ""

    def test_it_is_held_to_a_fixed_prompts_length(self, data):
        record = wangp_macro(prompt="x" * (macros.MAX_FIXED + 500))
        assert macros.made_with(record) == "x" * macros.MAX_FIXED

    def test_an_update_saves_beside_the_snapshot_and_leaves_it(self, data):
        record = wangp_macro()
        saved = macros.update(record["id"], {"saved": {"num_inference_steps": 12}, "loras": []})
        assert macros.made_with(saved) == WANGP_PROMPT

    def test_the_page_is_shown_it_and_never_the_settings_it_comes_from(self, data):
        shown = macros.public(forge_macro(prompt="a red cat <lora:fluffy:0.8>"))
        assert shown["made_with"] == "a red cat"
        assert "settings" not in shown


# ------------------------------------------------------------- what is asked --


class TestWhatAMessageAsks:
    @pytest.mark.parametrize("text", [
        "look at @ltx.walk", "Look at it and tell me what you think", "inspect @ltx.walk",
        "review @ltx.walk first", "what was @ltx.walk's prompt?", "show me the prompt",
        "edit the prompt of @ltx.walk so it is darker", "edit @ltx.walk so it is night",
        "rewrite its prompt", "tweak the macro", "change the prompt to a beach",
        "the same prompt, but at dawn", "use the original prompt", "the prompt it was made with",
        "change @ltx.walk's mood to rain"])
    def test_a_look_an_edit_or_a_question_about_the_prompt_asks_for_it(self, text):
        assert "prompt" in mc_plus.asked_in(text)

    @pytest.mark.parametrize("text", [
        "@ltx.walk a cat dances in the rain", "make a video with this prompt: a cat",
        "use the prompt: a dog in snow", "make an edit of @image.3 with @krea.edit",
        "an image edit of my photo", "look at @image.3 and make it with @krea.cat",
        "examine @video.2", "the prompts are great, make more", "rewrite it", "make it wider",
        "@look.at.the.prompt a cat", "what is in the negative prompt?",
        "change the negative prompt to blurry"])
    def test_anything_else_asks_nothing_of_it(self, text):
        assert "prompt" not in mc_plus.asked_in(text)

    def test_a_message_that_asks_for_every_setting_asks_for_it_too(self):
        assert {"prompt", "all"} <= mc_plus.asked_in("what are @ltx.walk's settings?")


# ---------------------------------------------------------- what goes with it --


class TestItGoesOnlyWhenAsked:
    def test_asked_it_goes_with_the_macros_guide(self, key):
        record = wangp_macro()
        lines = mc_plus.data_lines(record, key, frozenset({"prompt"}))
        assert lines[-1] == "As the user asked, the prompt it was made with:\n" + WANGP_PROMPT
        assert lines[-1] in mc_plus.guide_block(record, key=key, asked=frozenset({"prompt"}))

    def test_not_asked_nothing_of_it_goes(self, key):
        record = wangp_macro()
        assert WANGP_PROMPT not in mc_plus.guide_block(record, key=key, asked=frozenset({"seed"}))
        assert "made with" not in mc_plus.guide_block(record, key=key)

    def test_asked_of_a_macro_made_with_no_prompt_says_so(self, key):
        record = wangp_macro(prompt="")
        assert mc_plus.data_lines(record, key, frozenset({"prompt"}))[-1] == "It was made with no prompt."

    def test_a_macro_of_an_object_says_its_prompt_in_its_guide_and_never_again(self, key):
        record = dict(forge_macro(prompt="the picture's prompt"), temporary=True)
        assert not [line for line in mc_plus.data_lines(record, key, frozenset({"prompt", "all"}))
                    if "made with" in line]

    def test_a_message_that_names_it_and_asks_has_it_for_that_request(self, key):
        wangp_macro()
        guides = mc_plus.decide(key, [you("look at @ltx.walk and make it a little warmer")], "fresh")["guides"]
        assert "As the user asked, the prompt it was made with:\n" + WANGP_PROMPT in guides

    def test_a_message_that_names_it_and_asks_nothing_has_none_of_it(self, key):
        wangp_macro()
        guides = mc_plus.decide(key, [you("@ltx.walk a woman walks home")], "fresh")["guides"]
        assert guides.startswith("[How to prompt @ltx.walk")
        assert WANGP_PROMPT not in guides and "made with" not in guides

    def test_the_pinned_macro_is_the_one_a_look_is_at(self, key):
        record = wangp_macro()
        mc_plus.set_state(key, pin=record["id"])
        guides = mc_plus.decide(key, [you("look at it, what would you change?")], "fresh")["guides"]
        assert WANGP_PROMPT in guides


# ------------------------------------------------- WanGP's own form, never a setting --


class TestWanGPsFormStateIsNoSetting:
    """WanGP's LoRA-preset box's memory (``lset_name``, ``lset_filter``, ``lset_picks``) is
    WanGP's own form and no setting a generation reads: since Wan2GP v21.10 a task that
    carries ``lset_picks`` is refused ("Unknown setting: lset_picks"), and Mini Paint NEO
    takes the three out of every task. A macro snapshotted before still holds them; its
    Settings list never shows them."""

    def test_a_wangp_macros_settings_list_leaves_them_out(self):
        sheet = macros.wangp_sheet({"num_inference_steps": 8, "lset_name": "", "lset_filter": "user",
                                    "lset_picks": {"user": "a preset"}, "video_length": 121})
        keys = [row["key"] for row in sheet]
        assert "num_inference_steps" in keys and "video_length" in keys
        assert not {"lset_name", "lset_filter", "lset_picks"} & set(keys)
