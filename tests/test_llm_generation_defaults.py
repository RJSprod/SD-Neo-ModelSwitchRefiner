"""Generation defaults kept per model, and a thread's settings in force.

The user's decisions on the Conversation redesign (2026-12-05): "1. per model
2. 512" -- every model keeps its own defaults, starting at its recommended
values, with 512 reply tokens where nothing names a length; Qwen4's
recommended values are its card's, with thinking and without; and "keep off as
default": a new thread, and Qwen4's defaults, start with thinking Off.

A model is known by what it is, not where it is (models move between drives):
its GGUF architecture and ``general.name``, else its file name without its
tier and shard suffix.
"""

from __future__ import annotations

import shutil
import struct

import pytest

import mc_gguf
import mc_llm_generation as generation
import mc_llm_thinking as thinking
from test_conversation_ops import store  # noqa: F401 (fixture: the data root)


# --------------------------------------------------------------------------- #
# Model files, and the model LLM Studio runs
# --------------------------------------------------------------------------- #


def _string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def a_gguf(path, architecture: str, name: str = "", sampling: dict | None = None):
    """A GGUF header: its architecture, its own name and any ``general.sampling.*``
    recommendations, and nothing it would be loaded by."""
    pairs = [_string("general.architecture") + struct.pack("<I", mc_gguf.STRING)
             + _string(architecture)]
    if name:
        pairs.append(_string("general.name") + struct.pack("<I", mc_gguf.STRING)
                     + _string(name))
    for key, value in (sampling or {}).items():
        if isinstance(value, int):
            pairs.append(_string(f"general.sampling.{key}")
                         + struct.pack("<I", mc_gguf.UINT32) + struct.pack("<I", value))
        else:
            pairs.append(_string(f"general.sampling.{key}")
                         + struct.pack("<I", mc_gguf.FLOAT64) + struct.pack("<d", value))
    header = mc_gguf.MAGIC + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(pairs))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"".join(pairs) + b"\0" * 64)
    return path


class Configuration:
    def __init__(self, model=None, profile=None):
        self.model = model
        self.profile = profile


@pytest.fixture(autouse=True)
def running(monkeypatch):
    """The model Setup runs: none until a test says."""
    mc_gguf.forget()
    current = {"model": None}
    monkeypatch.setattr(generation, "_configuration",
                        lambda: Configuration(model=current["model"]))

    def run(model):
        current["model"] = model
        return generation.current()

    yield run
    mc_gguf.forget()


@pytest.fixture
def qwen(tmp_path):
    return a_gguf(tmp_path / "models" / "Qwen4-27B-UD-Q4_K_XL.gguf", "qwen4exp", "Qwen4 27B")


@pytest.fixture
def gemma(tmp_path):
    return a_gguf(tmp_path / "models" / "gemma-4-12b-it-Q4_K_M.gguf", "gemma4", "Gemma 4 12B",
                  {"temp": 1.0, "top_k": 64, "top_p": 0.95})


QWEN_WITHOUT = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 1.5, "repeat_penalty": 1.0, "reply_tokens": 131072}
QWEN_WITH = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
             "presence_penalty": 0.0, "repeat_penalty": 1.0, "reply_tokens": 131072}


# --------------------------------------------------------------------------- #
# A model is known by what it is
# --------------------------------------------------------------------------- #


class TestAModelIsKnownByWhatItIs:
    def test_the_same_file_in_two_places_is_one_model(self, qwen, tmp_path):
        """Models move between drives; their defaults go with them."""
        moved = tmp_path / "other drive" / "renamed.gguf"
        moved.parent.mkdir()
        shutil.copyfile(qwen, moved)

        here, there = generation.model_of(qwen), generation.model_of(moved)

        assert here.key == there.key == "qwen4exp/qwen4 27b"
        assert here.name == "Qwen4 27B" and here.architecture == "qwen4exp"

    def test_without_its_own_name_the_file_name_less_its_tier_and_shard(self, tmp_path):
        found = generation.model_of(a_gguf(
            tmp_path / "Mistral-Small-UD-Q4_K_XL-00001-of-00003.gguf", "llama"))

        assert found.name == "Mistral-Small" and found.key == "llama/mistral-small"

    def test_the_tier_and_shard_suffixes_are_taken_off(self):
        assert generation.plain_name("Qwen4-27B-Q4_K_M.gguf") == "Qwen4-27B"
        assert generation.plain_name("gemma-4-12b-it-bf16.gguf") == "gemma-4-12b-it"
        assert generation.plain_name("Model-UD-IQ2_XS-00002-of-00004.gguf") == "Model"
        assert generation.plain_name("big-model.IQ4_XS.gguf") == "big-model"
        assert generation.plain_name("plain.gguf") == "plain"

    def test_a_file_that_cannot_be_read_is_known_by_its_name(self, tmp_path):
        broken = tmp_path / "Broken-Model-Q8_0.gguf"
        broken.write_bytes(b"not a gguf")

        found = generation.model_of(broken)

        assert found.key == "model/broken-model" and found.architecture == ""
        assert not found.thinks
        assert generation.model_of(None) is None and generation.model_of("") is None

    def test_the_files_own_sampling_is_read_by_setting(self, gemma):
        found = dict(generation.model_of(gemma).sampling)

        assert found == {"temperature": 1.0, "top_k": 64, "top_p": 0.95}

    def test_only_qwen4_thinks_and_it_is_read_from_the_architecture(self, qwen, gemma,
                                                                    tmp_path):
        """A Qwen4 file of the user's own, under any name, thinks too."""
        mine = a_gguf(tmp_path / "my-finetune.gguf", "qwen4exp", "Something I trained")

        assert generation.model_of(qwen).thinks and generation.model_of(mine).thinks
        assert not generation.model_of(gemma).thinks


# --------------------------------------------------------------------------- #
# Recommended values
# --------------------------------------------------------------------------- #


class TestRecommendedValues:
    def test_qwen4_has_its_cards_two_sets_and_starts_off(self, qwen):
        found = generation.recommended(generation.model_of(qwen))

        assert set(found["sets"]) == {"off", "on"}
        assert {key: found["sets"]["off"][key] for key in QWEN_WITHOUT} == QWEN_WITHOUT
        assert {key: found["sets"]["on"][key] for key in QWEN_WITH} == QWEN_WITH
        assert found["model"] == {"thinking": "off", "thinking_length": 262144,
                                  "keep_thinking": True}

    def test_the_rest_of_qwen4s_sets_are_llama_cpps_own(self, qwen):
        found = generation.recommended(generation.model_of(qwen))

        for name in ("off", "on"):
            assert found["sets"][name]["dry_multiplier"] == 0.0
            assert found["sets"][name]["repeat_last_n"] == 64
            assert found["sets"][name]["seed"] == -1

    def test_another_model_has_one_set_its_files_own_and_8192_reply_tokens(self, gemma):
        found = generation.recommended(generation.model_of(gemma))

        assert set(found["sets"]) == {"off"}
        values = found["sets"]["off"]
        assert (values["temperature"], values["top_k"], values["top_p"]) == (1.0, 64, 0.95)
        assert values["min_p"] == 0.05, "llama.cpp's own where the file names none"
        assert values["reply_tokens"] == 8192
        assert found["model"]["thinking"] == "off"

    def test_no_model_is_llama_cpps_defaults_and_8192(self):
        found = generation.recommended(None)

        values = found["sets"]["off"]
        assert (values["temperature"], values["top_p"], values["top_k"], values["min_p"],
                values["reply_tokens"], values["seed"]) == (0.8, 0.95, 40, 0.05, 8192, -1)
        assert set(found["sets"]) == {"off"}

    def test_the_reply_lengths_reach_qwen4s_answer_length(self):
        setting = generation.BY_KEY["reply_tokens"]

        assert setting.default == 8192 and setting.maximum == 131072
        assert generation.REPLY_DEFAULT == 8192
        assert generation.REPLY_LENGTHS[0] == 512 and generation.REPLY_LENGTHS[-1] == 131072
        assert thinking.DEFAULT_LENGTH == max(thinking.LENGTHS) == 262144

    def test_a_length_longer_than_the_context_is_not_offered(self):
        lengths = generation.REPLY_LENGTHS

        assert generation.choices_below(lengths, 8192) == [512, 1024, 2048, 4096, 8192]
        assert generation.choices_below(lengths, 100) == [512]
        assert generation.choices_below(lengths, 0) == list(lengths)
        assert generation.choices_below(lengths, "unknown") == list(lengths)


# --------------------------------------------------------------------------- #
# The user's defaults, per model
# --------------------------------------------------------------------------- #


class TestTheUsersDefaultsPerModel:
    def test_a_default_is_kept_for_its_model_in_the_set_it_was_changed_in(self, qwen):
        model = generation.model_of(qwen)

        generation.set_default(model, "temperature", 0.9)

        found = generation.defaults_for(model)
        assert found["sets"]["off"]["temperature"] == 0.9
        assert found["sets"]["on"]["temperature"] == 1.0, "the other set is untouched"
        assert generation.saved(model) == {"off": {"temperature": 0.9}}
        assert generation.defaults_path().is_file()

    def test_a_default_for_thinking_goes_into_the_set_with_thinking(self, qwen):
        model = generation.model_of(qwen)

        generation.set_default(model, "top_k", 50, level="high")

        found = generation.defaults_for(model)
        assert found["sets"]["on"]["top_k"] == 50 and found["sets"]["off"]["top_k"] == 20

    def test_put_back_to_the_recommended_value_it_is_forgotten(self, qwen):
        model = generation.model_of(qwen)
        generation.set_default(model, "temperature", 0.9)

        generation.set_default(model, "temperature", 0.7)

        assert generation.saved(model) == {}
        assert generation.differing(model) == 0
        assert generation.known_models() == []

    def test_thinking_is_kept_once_for_the_model(self, qwen):
        model = generation.model_of(qwen)

        generation.set_default(model, "thinking", "high")
        generation.set_default(model, "thinking_length", 4096)
        generation.set_default(model, "keep_thinking", False)

        found = generation.defaults_for(model)["model"]
        assert found == {"thinking": "high", "thinking_length": 4096, "keep_thinking": False}
        assert generation.differing(model) == 3

        generation.set_default(model, "thinking", "off")
        assert "thinking" not in generation.saved(model)

    def test_what_a_model_cannot_keep_is_refused(self, qwen, gemma):
        model = generation.model_of(qwen)

        with pytest.raises(generation.Refused, match="does not think"):
            generation.set_default(generation.model_of(gemma), "thinking", "high")
        with pytest.raises(generation.Refused, match="takes a number"):
            generation.set_default(model, "temperature", "warm")
        with pytest.raises(generation.Refused, match="not a generation setting"):
            generation.set_default(model, "warmth", 1)
        with pytest.raises(generation.Refused):
            generation.set_default(model, "thinking", "maximum")
        with pytest.raises(generation.Refused, match="No model"):
            generation.set_default(None, "temperature", 0.9)
        assert generation.saved(model) == {}

    def test_one_models_defaults_are_not_anothers(self, qwen, gemma, running):
        generation.set_default(generation.model_of(qwen), "top_k", 50)

        running(gemma)
        on_gemma = generation.thread_in_force("Ada", "t1")
        running(qwen)
        on_qwen = generation.thread_in_force("Ada", "t1")

        assert on_gemma.values["top_k"] == 64 and on_qwen.values["top_k"] == 50

    def test_back_to_recommended_forgets_every_change(self, qwen):
        model = generation.model_of(qwen)
        generation.set_default(model, "temperature", 0.9)
        generation.set_default(model, "thinking", "low")
        assert generation.differing(model) == 2

        generation.reset_defaults(model)

        assert generation.saved(model) == {} and generation.differing(model) == 0
        assert generation.defaults_for(model) == generation.recommended(model)

    def test_the_models_with_defaults_are_listed_by_name(self, qwen, gemma):
        generation.set_default(generation.model_of(qwen), "temperature", 0.9)
        generation.set_default(generation.model_of(gemma), "temperature", 0.5)

        found = generation.known_models()

        assert [model.name for model in found] == ["Gemma 4 12B", "Qwen4 27B"]
        assert found[1].key == "qwen4exp/qwen4 27b" and found[1].thinks

    def test_a_file_that_cannot_be_read_is_the_recommended_values(self, qwen, caplog):
        model = generation.model_of(qwen)
        generation.defaults_path().write_text("{ not json", encoding="utf-8")

        assert generation.defaults_for(model) == generation.recommended(model)
        assert str(generation.defaults_path()) not in caplog.text


# --------------------------------------------------------------------------- #
# A thread's settings in force
# --------------------------------------------------------------------------- #


class TestAThreadsSettingsInForce:
    def test_a_new_thread_on_qwen4_starts_without_thinking(self, qwen, running):
        running(qwen)

        state = generation.thread_in_force("Ada", "t1")

        assert state.level == "off" and not state.thinks
        assert {key: state.values[key] for key in QWEN_WITHOUT} == QWEN_WITHOUT
        assert state.own == {} and generation.thinking_fields(state) == {}

    def test_a_thread_that_thinks_takes_the_set_with_thinking(self, qwen, running):
        running(qwen)

        state = generation.choose_value("Ada", "t1", "thinking", "high")

        assert state.level == "high" and state.own == {"thinking": "high"}
        assert {key: state.values[key] for key in QWEN_WITH} == QWEN_WITH
        assert generation.thinking_fields(state) == {
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
            "reasoning_budget_tokens": 262144}

    def test_its_length_and_keeping_are_its_own(self, qwen, running):
        running(qwen)
        generation.choose_value("Ada", "t1", "thinking", "xhigh")
        generation.choose_value("Ada", "t1", "thinking_length", 16384)

        state = generation.choose_value("Ada", "t1", "keep_thinking", False)

        assert generation.thinking_fields(state) == {
            "reasoning_effort": "xhigh",
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False},
            "reasoning_budget_tokens": 16384}

    def test_a_value_put_back_to_its_default_is_the_threads_own_no_longer(self, qwen,
                                                                          running):
        running(qwen)
        generation.choose_value("Ada", "t1", "temperature", 0.5)
        assert generation.for_thread("Ada", "t1") == {"temperature": 0.5}

        generation.choose_value("Ada", "t1", "temperature", 0.7)

        assert generation.for_thread("Ada", "t1") == {}

    def test_a_level_put_back_to_the_default_is_forgotten_too(self, qwen, running):
        running(qwen)
        generation.choose_value("Ada", "t1", "thinking", "low")

        state = generation.choose_value("Ada", "t1", "thinking", "Off")

        assert generation.for_thread("Ada", "t1") == {} and state.level == "off"

    def test_new_threads_follow_the_models_thinking_default(self, qwen, running):
        running(qwen)
        generation.set_default(generation.model_of(qwen), "thinking", "high")

        state = generation.thread_in_force("Ada", "t2")

        assert state.level == "high" and state.own == {}
        assert state.values["temperature"] == 1.0

    def test_thinking_is_refused_on_a_model_that_does_not_think(self, gemma, running):
        running(gemma)

        with pytest.raises(generation.Refused, match="does not think"):
            generation.choose_value("Ada", "t1", "thinking", "high")

        assert generation.for_thread("Ada", "t1") == {}

    def test_a_threads_thinking_does_not_follow_it_onto_a_model_that_does_not(
            self, qwen, gemma, running):
        running(qwen)
        generation.choose_value("Ada", "t1", "thinking", "high")

        running(gemma)
        state = generation.thread_in_force("Ada", "t1")

        assert state.level == "off" and generation.thinking_fields(state) == {}

    def test_save_as_defaults_moves_the_threads_own_into_its_models(self, qwen, running):
        running(qwen)
        generation.choose_value("Ada", "t1", "thinking", "high")
        generation.choose_value("Ada", "t1", "temperature", 0.9)
        generation.choose_value("Ada", "t1", "keep_thinking", False)

        state = generation.save_as_defaults("Ada", "t1")

        assert generation.for_thread("Ada", "t1") == {} and state.own == {}
        model = generation.model_of(qwen)
        assert generation.saved(model) == {"thinking": "high", "keep_thinking": False,
                                           "on": {"temperature": 0.9}}
        fresh = generation.thread_in_force("Ada", "t9")
        assert (fresh.level, fresh.values["temperature"], fresh.values["keep_thinking"]) == (
            "high", 0.9, False)

    def test_save_as_defaults_without_a_model_is_refused(self):
        with pytest.raises(generation.Refused, match="No model"):
            generation.save_as_defaults("Ada", "t1")

    def test_the_base_is_the_models_defaults_at_the_thinking_new_threads_start_with(
            self, qwen, running):
        running(qwen)
        generation.choose_value("Ada", "t1", "thinking", "high")

        found = generation.base()

        assert {key: found[key] for key in QWEN_WITHOUT} == QWEN_WITHOUT


# --------------------------------------------------------------------------- #
# What a request carries beyond the four
# --------------------------------------------------------------------------- #


class TestWhatARequestCarries:
    def test_every_value_llama_server_would_not_use_by_itself(self, qwen, running):
        """The card's values are no thread's choice, and still have to be sent:
        llama-server knows only its own defaults and the file's."""
        running(qwen)
        state = generation.thread_in_force("Ada", "t1")

        found = generation.request_fields(state.values,
                                          generation.server_defaults(model=state.model))

        assert found == {"top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}

    def test_what_the_file_already_recommends_is_left_to_the_server(self, gemma, running):
        running(gemma)
        state = generation.thread_in_force("Ada", "t1")

        found = generation.request_fields(state.values,
                                          generation.server_defaults(model=state.model))

        assert found == {}, "the file's own top-k is llama-server's default already"

    def test_without_the_servers_defaults_only_what_was_chosen(self):
        assert generation.request_fields({"top_k": 20, "temperature": 0.5}) == {"top_k": 20}


# --------------------------------------------------------------------------- #
# LLM Studio's pop-up: thinking drawn for Qwen4, and a new front read again
# --------------------------------------------------------------------------- #


@pytest.fixture
def rewarmed(monkeypatch):
    import mc_llm_conversation_ops as ops

    read = []
    monkeypatch.setattr(ops, "rewarm", lambda key: read.append(key) or True)
    return read


class TestThePopUp:
    def drawn(self, answer, order=None):
        import mc_llm_chat_panel as panel

        return dict(zip(order or panel.THREAD_DRAWN, answer))

    def test_thinking_is_drawn_for_a_model_that_thinks_and_off_by_default(self, qwen,
                                                                           running):
        import mc_llm_chat_panel as panel

        running(qwen)

        drawn = self.drawn(panel._generation_view("Ada", "t1"))

        assert drawn["thinking"]["visible"] is True and drawn["thinking"]["value"] == "off"
        assert drawn["more_thinking"] == {"visible": True}
        assert drawn["reply_tokens"]["value"] == 131072, "the card's answer length"

    def test_no_thinking_is_drawn_for_a_model_that_does_not(self, gemma, running):
        import mc_llm_chat_panel as panel

        running(gemma)

        drawn = self.drawn(panel._generation_view("Ada", "t1"))

        assert drawn["thinking"]["visible"] is False
        assert drawn["more_thinking"] == {"visible": False}

    def test_a_change_of_thinking_reads_the_conversation_again(self, qwen, running, rewarmed):
        import mc_llm_chat_panel as panel
        from mc_llm_conversation_store import Key

        running(qwen)

        panel._generation_chosen("thinking")("Ada", "t1", "high")

        assert rewarmed == [Key(character="Ada", thread_id="t1")]
        assert generation.for_thread("Ada", "t1") == {"thinking": "high"}

    def test_keeping_earlier_thinking_is_a_new_front_and_the_length_is_not(
            self, qwen, running, rewarmed):
        """The effort and the keeping are in the prompt; the length is the
        request's own and changes nothing already read."""
        import mc_llm_chat_panel as panel

        running(qwen)
        panel._generation_chosen("thinking")("Ada", "t1", "high")
        rewarmed.clear()

        panel._generation_chosen("thinking_length")("Ada", "t1", 4096)
        panel._generation_chosen("temperature")("Ada", "t1", 0.6)
        assert rewarmed == []

        panel._generation_chosen("keep_thinking")("Ada", "t1", False)
        assert len(rewarmed) == 1

    def test_keeping_changes_nothing_while_the_thread_does_not_think(self, qwen, running,
                                                                     rewarmed):
        import mc_llm_chat_panel as panel

        running(qwen)

        panel._generation_chosen("keep_thinking")("Ada", "t1", False)

        assert rewarmed == []
        assert generation.for_thread("Ada", "t1") == {"keep_thinking": False}

    def test_back_to_its_defaults_reads_it_again_when_it_thought(self, qwen, running,
                                                                 rewarmed):
        import mc_llm_chat_panel as panel

        running(qwen)
        panel._generation_chosen("thinking")("Ada", "t1", "low")
        rewarmed.clear()

        panel._generation_reset("Ada", "t1")

        assert len(rewarmed) == 1 and generation.for_thread("Ada", "t1") == {}

    def test_a_default_changed_under_a_thread_that_follows_it_reads_it_again(
            self, qwen, running, rewarmed):
        import mc_llm_chat_panel as panel

        running(qwen)
        model = generation.model_of(qwen)

        panel._defaults_chosen("thinking")("Ada", "t1", model.key, "high")
        assert len(rewarmed) == 1 and generation.saved(model) == {"thinking": "high"}

        generation.choose_value("Ada", "t2", "thinking", "low")
        rewarmed.clear()
        panel._defaults_chosen("thinking")("Ada", "t2", model.key, "xhigh")
        assert rewarmed == [], "a thread with thinking of its own is not moved"

    def test_defaults_back_to_recommended_read_a_thread_that_follows_them_again(
            self, qwen, running, rewarmed):
        """Back to recommended takes a following thread's thinking from high to
        Off: a new front, read again; a thread with thinking of its own is not."""
        import mc_llm_chat_panel as panel
        from mc_llm_conversation_store import Key

        running(qwen)
        model = generation.model_of(qwen)
        panel._defaults_chosen("thinking")("Ada", "t1", model.key, "high")
        rewarmed.clear()

        panel._defaults_reset("Ada", "t1", model.key)

        assert rewarmed == [Key(character="Ada", thread_id="t1")]
        assert generation.saved(model) == {}

        panel._defaults_chosen("thinking")("Ada", "t1", model.key, "high")
        generation.choose_value("Ada", "t2", "thinking", "low")
        rewarmed.clear()
        panel._defaults_reset("Ada", "t2", model.key)
        assert rewarmed == [], "a thread with thinking of its own is not moved"

    def test_thinking_refused_on_another_model_says_so(self, gemma, running, rewarmed):
        import mc_llm_chat_panel as panel

        running(gemma)

        answered = panel._generation_chosen("thinking")("Ada", "t1", "high")

        assert "does not think" in answered[-1]
        assert rewarmed == [] and generation.for_thread("Ada", "t1") == {}
