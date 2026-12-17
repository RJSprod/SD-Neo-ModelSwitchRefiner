"""@token: a picture's or video's prompt, counted, for the model (docs/28 §77).

The user, 2026-12-17: "Please introduce a tool that does token count @token. I can imagine
a use case where I @token an image or a video, or I ask about an image's metadata, such as
how many tokens is the prompt for this image. I would also like the LLM to be capable of
using this tool without me telling it directly."

So ``@token`` in a Conversation+ message, or a message that asks about tokens or a prompt's
length in words, is given the counts of the prompts it is about -- the pictures and videos
it names or carries, else the macros it names, else the newest picture a macro made here --
for that request alone, as a seed or a size is (docs/28 §55). The real macro store, thread
file and job runner; the counter a stand-in, as no llama-server runs here.
"""

from __future__ import annotations

import json
import time

import mc_plus
import mc_plus_attached as attached
import mc_plus_history as history
import mc_plus_jobs as jobs
import mc_plus_macros as macros
from test_plus_jobs import SHEET, Forge, data, key, macro  # noqa: F401
from test_plus_made_with import forge_macro
from test_plus_read_settings import FORGE, WANGP, finished, thread_with, you


class Counter:
    """A tokenizer that reads every word as two tokens."""

    def __init__(self, exact=True):
        self.exact = exact
        self.asked = []

    def text(self, text):
        self.asked.append(text)
        return 2 * len(text.split())


def made_here(key, prompt="a red fox asleep in the snow", number=1, kind="image"):
    """A picture a macro made in ``key``'s thread from ``prompt``; its number."""
    job_id = finished(key, "krea.cat", [{"kind": kind, "number": number, "seed": 7}], time.time())
    with jobs._lock:
        jobs._jobs[job_id]["prompt"] = prompt
    record = f"{jobs.OUTPUT_PREFIX}{job_id}:1"
    numbers = (mc_plus.number_pictures(key, [record]) if kind == "image"
               else {record: mc_plus.number_videos(key, [record])[record]})
    return numbers[record]


class TestWhatAsksForTheCounts:
    def test_at_token_asks_for_them(self):
        assert "tokens" in mc_plus.asked_in("@token @image.3")
        assert "tokens" in mc_plus.asked_in("@Tokens of @video.2, please")
        # Only the tool's own name: a word that goes on, or a name inside another, is not it.
        assert "tokens" not in mc_plus.asked_in("@tokenizer @image.3")
        assert "tokens" not in mc_plus.asked_in("@token.x @image.3")
        assert "tokens" not in mc_plus.asked_in("mail me@token @image.3")

    def test_words_that_ask_about_tokens_or_length_ask_for_them(self):
        for text in ("how many tokens is the prompt for @image.3?",
                     "what's the token count of it", "give me a word count",
                     "how many words did you write", "is the prompt length a problem?",
                     "what is the length of the prompt", "how long was that prompt"):
            assert "tokens" in mc_plus.asked_in(text), text
        for text in ("make another cat", "how long is the video", "a long prompt please",
                     "what words would you use"):
            assert "tokens" not in mc_plus.asked_in(text), text

    def test_the_settings_as_a_whole_are_no_count(self):
        found = mc_plus.asked_in("what are the settings of @image.3?")
        assert "all" in found and "tokens" not in found
        assert "tokens" in mc_plus.asked_in("its settings, and how many tokens")


class TestTheLine:
    def test_a_picture_a_macro_made_is_counted_from_the_prompt_the_model_wrote(self, key):
        number = made_here(key)
        counter = Counter()
        line = mc_plus.tokens_line(key, media=[("image", number), ("image", 99)], counter=counter)
        assert line == (
            "[Token counts, as the user asked (counted by this conversation's model; the "
            "picture or video model's own text encoder may count a little differently): "
            f"@image.{number}'s prompt: 14 tokens, 7 words, 28 characters; "
            "@image.99's prompt: none is kept.]")
        assert counter.asked == ["a red fox asleep in the snow"]

    def test_with_no_model_running_it_says_the_counts_are_estimated(self, key):
        number = made_here(key)
        line = mc_plus.tokens_line(key, media=[("image", number)], counter=Counter(exact=False))
        assert "(estimated, since no model is running to count them;" in line
        # The real counter, with no server: an estimate, said as one.
        real = mc_plus.tokens_line(key, media=[("image", number)])
        assert "estimated" in real and "7 words, 28 characters" in real

    def test_with_none_named_the_newest_picture_a_macro_made_here(self, key):
        assert mc_plus.tokens_line(key, counter=Counter()) == ""
        made_here(key, "an old cat", number=1)
        number = made_here(key, "a new dog on a red sofa", number=2)
        line = mc_plus.tokens_line(key, counter=Counter())
        assert f"@image.{number}'s prompt: 14 tokens, 7 words" in line

    def test_a_macro_named_is_counted_by_its_own_prompt(self, key):
        fixed = macro("krea.poster", prompt={"mode": macros.FIXED, "text": "a poster of a fox"})
        own = forge_macro("krea.cat", prompt="a grey cat")
        line = mc_plus.tokens_line(key, records=[fixed, own], counter=Counter())
        assert "@krea.poster's fixed prompt: 10 tokens, 5 words" in line
        assert "the prompt @krea.cat was made with: 6 tokens, 3 words" in line
        # Pictures named come first: a macro is counted only when none is.
        number = made_here(key)
        assert "@krea" not in mc_plus.tokens_line(key, media=[("image", number)], records=[fixed],
                                                  counter=Counter())

    def test_a_video_is_counted_as_a_picture_is(self, key):
        number = made_here(key, "a fox runs through tall grass", kind="video")
        line = mc_plus.tokens_line(key, media=[("video", number)], counter=Counter())
        assert f"@video.{number}'s prompt: 12 tokens, 6 words" in line

    def test_it_never_raises(self, key, monkeypatch):
        number = made_here(key)

        class Broken:
            exact = True

            def text(self, text):
                raise RuntimeError("gone")

        assert mc_plus.tokens_line(key, media=[("image", number)], counter=Broken()) == ""


class TestAPictureOfYours:
    def test_the_settings_it_carried_say_its_prompt(self):
        forge = thread_with(image_path="you.png", infos=[
            {"record": "you.png", "name": "photo.png", "kind": "image", "settings": "forge",
             "file": attached.keep("forge", "a red cat\non a mat\n" + FORGE.split("\n", 1)[1])}])
        mc_plus.number_pictures(forge, ["you.png"])
        assert jobs.media_prompt(forge, "image", 1) == "a red cat\non a mat"
        wangp = thread_with(image_path="fox.png", infos=[
            {"record": "fox.png", "name": "fox.png", "kind": "image", "settings": "wangp",
             "file": attached.keep("wangp", WANGP)}])
        mc_plus.number_pictures(wangp, ["fox.png"])
        assert jobs.media_prompt(wangp, "image", 1) == "a fox"
        plain = thread_with(image_path="plain.png")
        mc_plus.number_pictures(plain, ["plain.png"])
        assert jobs.media_prompt(plain, "image", 1) is None

    def test_forges_infotext_is_split_as_forge_splits_it(self):
        assert jobs.prompt_in(FORGE) == "a red cat"
        assert jobs.prompt_in("two\nlines\nSteps: 8, Seed: 1") == "two\nlines"
        assert jobs.prompt_in("no parameters at all") == "no parameters at all"
        assert jobs.prompt_in("Negative prompt: x\nSteps: 8") == ""
        assert jobs.prompt_in("") == ""
        assert attached.prompt_of_kept("forge", "0" * 32 + ".txt") is None
        assert attached.prompt_of_kept("wangp", attached.keep(
            "wangp", json.dumps(dict(json.loads(WANGP), prompt="  ")))) is None


class TestTheMessageIsGivenThem:
    def test_at_token_on_a_picture_gives_its_counts_with_the_message(self, key, monkeypatch):
        number = made_here(key)
        made_here(key, "a newer one", number=2)
        monkeypatch.setattr("mc_llm_tokens.for_server", lambda ratio=0.0: Counter())
        found = mc_plus.decide(key, [you(f"@token @image.{number}")], "fresh")
        assert found["guides"].startswith("[Token counts, as the user asked")
        assert f"@image.{number}'s prompt: 14 tokens" in found["guides"]

    def test_asking_in_words_gives_them_without_the_tool(self, key, monkeypatch):
        number = made_here(key)
        made_here(key, "a newer one", number=2)
        monkeypatch.setattr("mc_llm_tokens.for_server", lambda ratio=0.0: Counter())
        found = mc_plus.decide(key, [you(f"how many tokens is the prompt for @image.{number}?")],
                               "fresh")
        assert f"@image.{number}'s prompt: 14 tokens" in found["guides"]
        # Asked about the newest, with no picture named.
        assert "6 tokens, 3 words" in mc_plus.decide(key, [you("how long was that prompt?")],
                                                     "fresh")["guides"]

    def test_a_message_that_asks_nothing_of_them_is_told_nothing(self, key, monkeypatch):
        number = made_here(key)
        monkeypatch.setattr("mc_llm_tokens.for_server", lambda ratio=0.0: Counter())
        assert mc_plus.decide(key, [you(f"@image.{number} is lovely")], "fresh")["guides"] == ""

    def test_with_a_macro_named_its_prompt_goes_after_its_guide(self, key, monkeypatch):
        forge_macro("krea.cat", prompt="a grey cat", sheet=SHEET)
        monkeypatch.setattr("mc_llm_tokens.for_server", lambda ratio=0.0: Counter())
        found = mc_plus.decide(key, [you("@krea.cat how many tokens was it made with?")], "fresh")
        blocks = found["guides"].split("\n\n")
        assert blocks[-1].startswith("[Token counts") and "@krea.cat was made with: 6 tokens" in blocks[-1]
        # Named without a word of tokens: none.
        assert "Token counts" not in mc_plus.decide(key, [you("@krea.cat a dog")], "fresh")["guides"]

    def test_an_ordinary_thread_is_told_nothing(self, key, monkeypatch):
        number = made_here(key)
        mc_plus.set_state(key, on=False)
        monkeypatch.setattr("mc_llm_tokens.for_server", lambda ratio=0.0: Counter())
        found = mc_plus.decide(key, [you(f"@token @image.{number}")], "fresh")
        assert not found["plus"] and found["guides"] == ""


class TestItsName:
    def test_token_is_no_macros_name(self):
        assert "token" in mc_plus.RESERVED and "token" in macros.RESERVED

    def test_the_at_history_counts_it_as_a_tool(self):
        tools, media = history.used("@token @image.3", macros=[])
        assert tools == ["token"] and media == ["image.3"]
