"""A prompt's capital AND and OR written in lower case before a generator reads it
(``mc_prompt_capitals``; 2026-12-19: "a simple filter on the prompt before it gets sent
to the generator")."""

from __future__ import annotations

import re

import mc_prompt_capitals as capitals


def test_and_and_or_in_capitals_are_written_in_lower_case_and_counted():
    assert capitals.lowered_count("a cat AND a dog OR a bird") == ("a cat and a dog or a bird", 2)
    assert capitals.lowered("AND") == "and"
    # A layout's JSON: inside its strings too.
    assert capitals.lowered('{"description": "red OR blue AND green"}') == \
        '{"description": "red or blue and green"}'


def test_it_finds_the_words_as_forge_finds_and():
    """Forge's own ``re_AND`` is ``\\bAND\\b``, in capitals: a word of its own."""
    forge_and = re.compile(r"\bAND\b")
    for text in ("ANDROID", "HANDS", "ORANGE", "COLOR", "And", "and", "Or", "AND_", "xAND"):
        assert capitals.lowered_count(text) == (text, 0)
        assert not forge_and.search(text)
    for text, lowered in (("pen.AND.ink", "pen.and.ink"), ("(AND)", "(and)"), ("OR-not", "or-not"),
                          ("a,AND,b", "a,and,b")):
        assert capitals.lowered_count(text) == (lowered, 1)
        assert not forge_and.search(lowered)


def test_an_extra_networks_tag_and_a_wildcards_name_are_left_as_written():
    text = "<lora:AND_OR:1> AND __OR__ x <hypernet:OR:0.5> OR"
    assert capitals.lowered_count(text) == ("<lora:AND_OR:1> and __OR__ x <hypernet:OR:0.5> or", 2)
    assert capitals.lowered("<lora:STYLE AND MORE:0.8>") == "<lora:STYLE AND MORE:0.8>"


def test_nothing_to_change_is_the_same_text():
    for text in ("", "a quiet street", "no capitals here"):
        assert capitals.lowered_count(text) == (text, 0)
    assert capitals.lowered_count(None) == (None, 0)
