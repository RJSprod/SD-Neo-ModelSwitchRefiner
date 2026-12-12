"""Learn runs only on the fastest NVIDIA card (docs/28 §47).

2026-12-12: "this new Learn chat takes a lot of RAM, and if I need to keep it fast, it
has to live on a 5090. Let's make that option only available in the 5090. So yeah, a GPU
dependent feature. Do not allow me to have that chat and waste time loading it on any
other processor."

Learn's prompt is the whole reference, read again whenever its cache is gone, so Ask
about this opens it, and a question in it is sent, only while LLM Studio's model is set
to run (Setup -> Run on) on the NVIDIA card with the most memory -- found by its memory,
never by its name -- and is refused in a sentence before anything loads anywhere else.
Learn's button is greyed with that sentence.

The real Learn module, routes and conversation service; Setup's device list is a
stand-in of the user's machine: an RTX 3090, an RTX 5090, an Intel Arc and the processor.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import mc_llm_conversation_service as service
import mc_llm_setup_panel as setup
import mc_plus_api
import mc_plus_learn as learn
from test_plus_conversation import (Model, chats, current, key_of, store,  # noqa: F401
                                    thread)


def place(token, name, kind, gigabytes=0):
    return SimpleNamespace(token=token, name=name, kind=kind, total_bytes=gigabytes * 1024 ** 3)


THREE_090 = place("card:0", "RTX 3090", "card", 24)
FIVE_090 = place("card:1", "RTX 5090", "card", 32)
ARC = place("sycl:0", "Intel Arc A770", "sycl", 16)
PROCESSOR = place("cpu", "Processor", "cpu")
MACHINE = [THREE_090, FIVE_090, ARC, PROCESSOR]


@pytest.fixture
def machine(monkeypatch):
    """Setup's places, and where LLM Studio's model is set to run (``here``)."""
    state = {"places": list(MACHINE), "here": FIVE_090.token}

    def places(refresh=False):
        found = state["places"]
        if isinstance(found, Exception):
            raise found
        return list(found)

    monkeypatch.setattr(setup, "places", places)
    monkeypatch.setattr(setup, "current_place", lambda configuration=None: state["here"])
    return state


@pytest.fixture
def lines():
    logger = logging.getLogger("model_chain")
    kept = []

    class Keep(logging.Handler):
        def emit(self, record):
            kept.append(record.getMessage().split("]: ", 1)[-1])

    handler = Keep(level=logging.INFO)
    was = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(was)


class TestTheFastestCard:
    def test_the_nvidia_card_with_the_most_memory(self):
        assert learn.fastest_card(MACHINE) is FIVE_090
        assert learn.fastest_card([FIVE_090, THREE_090]) is FIVE_090

    def test_found_by_its_memory_never_its_name(self):
        renamed = place("card:0", "RTX 9999", "card", 12)
        assert learn.fastest_card([renamed, THREE_090]) is THREE_090

    def test_the_intel_gpu_and_the_processor_are_never_it(self):
        big_arc = place("sycl:0", "Intel Arc", "sycl", 96)
        assert learn.fastest_card([big_arc, PROCESSOR]) is None
        assert learn.fastest_card([]) is None and learn.fastest_card(None) is None


class TestWhereItMayRun:
    def test_on_the_fastest_card_nothing_is_refused(self, machine):
        assert learn.device_refusal() == ""
        assert learn.offered() == {"offered": True, "reason": ""}

    @pytest.mark.parametrize("here, shown", [
        ("card:0", "RTX 3090"),
        ("sycl:0", "Intel Arc A770"),
        ("cpu", "the processor"),
        ("card:7", "another device"),
    ])
    def test_anywhere_else_is_refused_naming_both(self, machine, here, shown):
        machine["here"] = here

        said = learn.device_refusal()

        assert said == ("Learn runs only on the RTX 5090, so it never loads anywhere slower. "
                        f"LLM Studio's model is set to run on {shown}: move it there in "
                        "Setup → Run on, then ask again.")
        assert learn.offered() == {"offered": False, "reason": said}

    def test_a_machine_with_no_nvidia_card_cannot_run_it(self, machine):
        machine["places"] = [ARC, PROCESSOR]
        machine["here"] = "sycl:0"

        assert learn.device_refusal() == learn.NO_CARD
        assert learn.NO_CARD == ("Learn runs only on an NVIDIA card, so it never loads anywhere "
                                 "slower, and LLM Studio has none to run on here.")

    @pytest.mark.parametrize("found", [[], RuntimeError("no driver")])
    def test_devices_that_cannot_be_read_refuse_nothing_and_say_so(self, machine, lines, found):
        machine["places"] = found

        assert learn.device_refusal() == ""
        assert lines == ["Conversation+ — the devices could not be read, so Learn "
                         "was not held to the fastest card"]


class TestAskAboutThis:
    def test_it_is_refused_before_the_conversation_is_made(self, machine, chats):
        machine["here"] = "card:0"

        with pytest.raises(learn.Refused) as refusal:
            learn.open_for("Ada")

        assert str(refusal.value).startswith("Learn runs only on the RTX 5090")
        assert not (chats.folder("Ada") / ".learn.json").exists()

    def test_the_route_answers_409_with_the_sentence(self, machine):
        machine["here"] = "cpu"

        status, body = mc_plus_api.learn({"character": "Ada"})

        assert (status, body["error"]["code"]) == (409, "refused")
        assert "set to run on the processor" in body["error"]["message"]

    def test_on_the_fastest_card_it_opens(self, machine, chats):
        assert learn.open_for("Ada")["created"] is True

    def test_the_guide_says_whether_it_is_offered(self, machine):
        status, body = mc_plus_api.guide()
        assert status == 200 and body["learn"] == {"offered": True, "reason": ""}

        machine["here"] = "card:0"
        status, body = mc_plus_api.guide()
        assert body["learn"]["offered"] is False
        assert body["learn"]["reason"].startswith("Learn runs only on the RTX 5090")


class TestAQuestionInIt:
    def test_a_question_is_refused_while_the_model_is_set_anywhere_else(
            self, machine, monkeypatch):
        from test_conversation_service import envelope

        learn.open_for("Ada")
        machine["here"] = "card:0"
        model = Model(monkeypatch)

        outcome = service.submit(envelope("send", current(SimpleNamespace(
            character="Ada", identifier=learn.LEARN_ID)), payload={"text": "What is a macro?"},
            operation_id="op-learn"))

        assert outcome["ok"] is False
        assert outcome["error"]["message"].startswith("Learn runs only on the RTX 5090")
        assert model.requests == []
