"""Learn: Conversation+'s guide, served and kept true (docs/28 §26).

The user, 2026-12-10: "Just create a FAQ/tutorial/wiki type section for Conversation
Plus. All these new features and functions, I don't want any of it to get lost. And
the writing should be very simplistic and summarize how to use these features."

So ``guides/conversation-plus.md`` is held three ways here. The route answers it as
written, at every ask, and says why when it cannot. Every label the guide tells you to
press is one the page draws: each is looked for in the file that draws it, so a button
renamed there fails here until the guide says the new word. And it stays plain: short
sentences, nothing of the code named.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

import mc_plus_api as api

ROOT = Path(__file__).resolve().parent.parent
GUIDE_PATH = ROOT / "guides" / "conversation-plus.md"
GUIDE = GUIDE_PATH.read_text(encoding="utf-8")
FLAT = " ".join(GUIDE.split())
"""The guide with its line breaks read as spaces, as the page draws a paragraph."""

SOURCES = {
    "room": ROOT / "javascript" / "forge_assistant_plus.js",
    "media": ROOT / "javascript" / "mc_media.js",
    "trimmer": ROOT / "javascript" / "mc_video_trimmer.js",
    "studio": ROOT / "mc_llm_studio.py",
    "setup": ROOT / "mc_llm_setup_panel.py",
    "generation": ROOT / "mc_llm_generation.py",
    "api": ROOT / "mc_plus_api.py",
    "jobs": ROOT / "mc_plus_jobs.py",
    "chat": ROOT / "mc_llm_chat_panel.py",
    "compare": ROOT / "javascript" / "forge_assistant_compare.js",
    "boxes": ROOT / "javascript" / "forge_assistant_boxes.js",
    "strengths": ROOT / "javascript" / "forge_assistant_strengths.js",
}

LABELS = (
    # Where Conversation+ is, and the room's head and bar.
    ("studio", "☰"), ("studio", "Conversation+"), ("room", "New thread"), ("room", "Macros…"),
    ("room", "Learn"), ("room", "Ask first"), ("room", "Pin"), ("room", "Batch"), ("room", "BBox"),
    ("room", "Wildcards…"),
    # Making and changing a macro.
    ("room", "Snapshot as macro"), ("room", "Save macro"), ("room", "New from"), ("room", "Edit"),
    ("room", "Delete"), ("room", "Retake snapshot"), ("room", "Name"), ("room", "About"),
    ("room", "Prompt"), ("room", "Positive Literal"), ("room", "Negative Literal"), ("room", "Size"),
    ("room", "LoRAs"), ("room", "Settings"), ("room", "How to prompt it"), ("room", "Use system default"),
    ("room", "Use my default"), ("room", "Save as my default"), ("room", "Clear my default"),
    # The cards and full screen.
    ("room", "Run"), ("room", "Not now"), ("room", "Cancel"), ("room", "Again"),
    ("room", "Re-roll prompt"), ("room", "Picture height"), ("room", "⬇ Download"), ("room", "⬇ Folder"),
    ("room", "💾 Save"), ("room", "Changed: "), ("room", "Hide controls"),
    # A tapped message, Edit's branch, and the room's text sizes.
    ("room", "Continue"), ("room", "Branch"), ("room", "Copy"), ("room", "Delete from here"),
    ("room", "Retry"), ("room", "Send again"), ("room", "Branches"), ("room", "Aa"),
    # The Gallery.
    ("room", "Gallery"), ("room", "Per row"), ("room", "Open thread"), ("room", "Clip"),
    # The thread switcher: the room's threads, found, opened, starred, renamed and deleted.
    ("room", "Open now"), ("room", "Rename"),
    # Enhanced deep vision: its switch and one-click Set up, and a note's Spatial view.
    ("room", "Enhanced deep vision"), ("room", "Set up"), ("room", "Depth map detail"),
    # Note what macros make: its switch in Settings (docs/28 §83).
    ("room", "Note what macros make"),
    ("media", "Spatial"), ("media", "Make active"),
    # The @ list and videos.
    ("media", "List"), ("media", "Grid"), ("media", "Video descriptions…"),
    ("trimmer", "Watch it again"), ("setup", "Install ffmpeg"),
    # Learn's chat: Ask about this, Back and Start over (docs/28 §43).
    ("room", "Ask about this"), ("room", "\u2039 Back to"), ("room", "Start over"),
    # Settings, the breakers and where Learn runs (docs/28 §44-§47).
    ("room", "\u2699"), ("generation", "Temperature"), ("generation", "Top-k"),
    ("generation", "Top-p"), ("generation", "Reply length"), ("api", "Thinking"),
    ("room", "Back to the model's defaults"), ("room", "Done"), ("room", "Stop"),
    ("room", "Stop & send"), ("room", "Stopping\u2026"), ("room", "Stop all images"),
    ("room", "Stop all videos"), ("jobs", "Not started"), ("setup", "Run on"),
    # Sizes and seeds (docs/28 §49 to §52): the form's sizes and the Last row.
    ("room", "Sizes it may choose"), ("room", "Last:"),
    # Pictures only with their message, their notes, and the detail the model is sent
    # (2026-12-15).
    ("media", "Picture notes…"), ("setup", "Picture detail the model sees"),
    ("setup", "Standard (640)"), ("setup", "High (1 MP)"), ("setup", "Automatic"),
    ("chat", "Only with its message"), ("chat", "The last one"), ("chat", "Every one"),
    ("chat", "Pictures the model sees"),
    # @lora.compare (docs/28 §103).
    ("compare", "LoRA compare"), ("compare", "Add another LoRA…"), ("compare", "Apply & run"),
    ("compare", "Apply"), ("compare", "Use them in"), ("compare", "Put its own back"),
    # @bbox (docs/28 §121).
    ("boxes", "Ungroup"), ("boxes", "Group"), ("boxes", "Lock"), ("boxes", "New box"),
    ("boxes", "Write it"), ("boxes", "Apply & generate"), ("boxes", "Apply"),
    ("boxes", "Put them back"), ("boxes", "Full view"),
    # A macro saved over another, and a WanGP LoRA's strengths (docs/28 §109).
    ("room", "Replace"), ("strengths", "One strength"), ("strengths", "∿ Per step"), ("strengths", "Drag"),
    ("strengths", "Others follow"), ("strengths", "Fill from phase 1"), ("strengths", "Copy"),
    ("strengths", "Paste"),
)
"""Every label the guide names, and the file that draws it."""


def decoded(path: Path) -> str:
    """A source with its ``\\uXXXX`` escapes read as the characters they write, the two
    halves of a surrogate pair joined (``\\ud83d\\udcbe`` is 💾)."""
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda found: chr(int(found.group(1), 16)), text)
    return text.encode("utf-16", "surrogatepass").decode("utf-16")


# ------------------------------------------------------------------ the route --


class TestTheRoute:
    def test_it_answers_the_file_as_written(self):
        assert api.GUIDE_FILE.resolve() == GUIDE_PATH.resolve()
        status, body = api.guide()
        assert status == 200 and body["ok"] is True and body["text"] == GUIDE
        # And whether Ask about this can start Learn here (mc_plus_learn.offered).
        assert set(body["learn"]) == {"offered", "reason"}

    def test_an_edit_shows_at_the_next_ask(self, monkeypatch, tmp_path):
        where = tmp_path / "guide.md"
        monkeypatch.setattr(api, "GUIDE_FILE", where)
        where.write_text("# Before\n", encoding="utf-8")
        assert api.guide()[1]["text"] == "# Before\n"
        where.write_text("# After\n", encoding="utf-8")
        assert api.guide()[1]["text"] == "# After\n", "read at every ask, never kept"

    def test_one_that_cannot_be_read_says_so_and_the_log_names_no_path(self, monkeypatch, tmp_path, caplog):
        monkeypatch.setattr(api, "GUIDE_FILE", tmp_path / "gone" / "guide.md")
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            status, body = api.guide()
        assert status == 500 and body["ok"] is False
        assert body["error"]["code"] == "unreadable"
        assert body["error"]["message"] == "The guide could not be read; the log says so."
        lines = [record.getMessage() for record in caplog.records]
        assert [line.split("]: ", 1)[-1] for line in lines] == ["Conversation+'s guide could not be read"]
        assert not any(str(tmp_path) in line for line in lines)

    def test_bytes_that_are_not_utf8_are_shown_as_a_mark_not_a_failure(self, monkeypatch, tmp_path):
        where = tmp_path / "guide.md"
        monkeypatch.setattr(api, "GUIDE_FILE", where)
        where.write_bytes(b"# Hi \xff there")
        status, body = api.guide()
        assert status == 200 and body["text"] == "# Hi � there"

    def test_it_is_one_of_the_conversations_routes(self):
        assert api.GUIDE_ROUTE == api.PREFIX + "/guide"
        assert api.GUIDE_ROUTE in api.ROUTES


class TestTheRouteOnFastAPI:
    """The gate and the answer through a real FastAPI app, where there is one."""

    @pytest.fixture
    def http(self, monkeypatch):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import mc_llm_conversation_api as conversation
        import mc_plus_jobs as jobs

        # install() starts the job lanes, threads that outlive a test and write into
        # whatever data folder is current when they wake: never here.
        monkeypatch.setattr(jobs, "start", lambda: None)
        app = fastapi.FastAPI()
        assert api.install(None, app) is True
        methods = {method for route in app.routes if getattr(route, "path", "") == api.GUIDE_ROUTE
                   for method in route.methods}
        assert methods == {"GET"}
        return testclient.TestClient(app), {conversation.HEADER: conversation.session_token()}

    def test_without_the_pages_key_it_is_refused(self, http):
        client, _key = http
        assert client.get(api.GUIDE_ROUTE).status_code == 401

    def test_with_it_the_guide_comes_back_as_written_and_uncached(self, http, monkeypatch):
        client, key = http
        offloaded = []
        offload = api._offload

        async def watched(function, *args):
            offloaded.append(function)
            return await offload(function, *args)

        monkeypatch.setattr(api, "_offload", watched)
        answered = client.get(api.GUIDE_ROUTE, headers=key)
        assert answered.status_code == 200 and answered.headers["cache-control"] == "no-store"
        assert answered.json() == {"ok": True, "text": GUIDE}
        assert offloaded == [api.guide], "the file is read off the event loop"


# ------------------------------------------------------------ what it says --


class TestWhatTheGuideSays:
    def test_it_has_a_title_an_introduction_and_its_sections(self):
        lines = GUIDE.splitlines()
        assert lines[0] == "# Learn Conversation+"
        headings = [line[3:].strip() for line in lines if line.startswith("## ")]
        assert len(headings) == len(set(headings)) >= 10
        assert headings[0].startswith("Start here") and headings[-1] == "Questions"
        parts = re.split(r"^## .*$", GUIDE, flags=re.M)
        assert len(parts[0].split()) > 20, "a few words before the first section"
        assert all(len(part.split()) > 10 for part in parts[1:]), "every section says something"
        questions = re.split(r"^## Questions$", GUIDE, flags=re.M)[1]
        assert len(re.findall(r"^### \S.*$", questions, flags=re.M)) >= 5, "a heading each"
        assert not re.search(r"^#### ", GUIDE, flags=re.M), "no deeper than a question"

    @pytest.mark.parametrize("where, label", LABELS, ids=[label for _, label in LABELS])
    def test_every_label_it_names_is_one_the_page_draws(self, where, label):
        assert label in FLAT, f"the guide does not name {label!r}"
        assert '"' + label in decoded(SOURCES[where]), (
            f"{SOURCES[where].name} draws no {label!r}: say the new word in the guide too")

    def test_each_part_of_conversation_plus_is_in_it(self):
        for words in ("Snapshot as macro", "reference to image", "ImageStitch", "MOSS-Image", "Krea 2",
                      "MiniMax H3", "LTX 2.3", "LTX 2.5", "__wildcard__", "`1;0.5`", "`1,0.8,0.6`",
                      "`1,0.8;0.7,0.5`", "as many as you ask for", "how many replies you get", "five tap zones",
                      "never presses a zone", "Double tap", "Escape",
                      "up to 8", "@image", "@video", "@media", "`@image.3`", "`@video.2.again`",
                      "trimmer", "1 second to 1 minute", "first 20 seconds", "frames as pictures",
                      "What Ada saw", "brings its prompt along", "Tap a message", "second press",
                      "Settings → **WanGP**", "never sees the others", "*3 of 17*",
                      "Swipe a reply sideways", "**Go to message**", "same seed",
                      "**Shift + ← →**", "a thread at a time", "every way this conversation went",
                      "**Model Chain: Forge Assistant**", "have no names under them",
                      "starred threads first", "needs a second press",
                      "the character you are talking to", "in its own voice", "words only"):
            assert words in FLAT, words

    def test_the_waiting_lines_it_explains_are_the_ones_the_pages_show(self):
        import mc_llm_cache_update as cache
        import mc_llm_conversation_ops as ops
        import mc_plus_jobs as jobs

        import mc_llm_sessions as sessions

        import mc_llm_deep_vision as deep

        assert deep.STATUS[deep.ZOOM] in FLAT
        for line in (ops.CHECKING_TEXT, ops.DESCRIBING_TEXT, ops.NOTING_TEXT, cache.RESTORE, cache.RESTORE_WAITING, cache.BACK,
                     cache.WAITING, sessions.RESTORING, ops.THINKING_TEXT, ops.PHASE_TEXT[ops.GENERATING]):
            assert line in FLAT, line
        for line in (jobs.REROLL_READING, jobs.REROLL_WRITING):
            assert line.startswith("Re-rolling its prompt")
        assert "*Re-rolling its prompt…*" in FLAT

    def test_it_names_nothing_of_the_code(self):
        for pattern in (r"\bmc_\w+", r"\w\.py\b", r"\w\.js\b", r"\bdocs/", "§", r"\bjavascript/",
                        r"\blocalStorage\b", r"\w+\(\)", "CLAUDE"):
            assert not re.search(pattern, GUIDE), pattern

    def test_it_is_short_enough_to_read(self):
        # Room for a section each of what round 106 added (2026-12-12: "make sure you have
        # sections in the learn guides for all this"), and for the chat about it that
        # round 107 added ("a highly detailed guide that the LLM can read and a simple
        # one for me, the human": this is the simple one). And for round 108's Settings,
        # Stop and Learn's card (2026-12-10: "I don't want any of it to get lost"). And for
        # round 109's sizes, seeds and the whole run .update saves. And for round 112's
        # Learn with room of its own and the @forge.lora list of what a macro can load.
        # And for a picture sent from Mini Paint NEO's Clipboard, and the reference
        # settings a picture keeps (2026-12-13). And for the prompt a macro was made with,
        # the same day. And for each picture shown once and an edit's Again on your picture
        # (2026-12-14). And for your own how-to-prompt defaults (2026-12-15). And for a
        # picture shown only with its message, its notes, and @deepvision, the same day.
        # And for the @ list's history, and a layout made into a picture (round 135).
        # And for the Count as replies, the swipe between them and the strip (round 137).
        # And for Enhanced deep vision's pose and depth, and its one-click Set up
        # (2026-12-18). And for the notes of what macros make (2026-12-19). And for
        # pictures named in words, and what a message that names none works from (the same day).
        # And for one gallery a reply, full screen's zones and a thread that waits for
        # yours (2026-12-21). And for a waiting frame's own progress (the same day).
        # And for MOSS Ref macros, and @lora.compare (2026-12-22). And for the pictures in
        # The thread list and a video of someone in a picture (2026-12-23). And for a card that
        # says the conversation filled the model's context (2026-12-24). And for @bbox, and
        # what works while a reply is written (2026-12-28). And for every picture in the
        # strip, and Go to message from the Gallery (2026-12-29). And for @inspect, and an
        # upload's own notes (the same day). And for @edit, @mask and @concatenate (2026-12-31).
        assert len(GUIDE.split()) < 8800

    def test_its_sentences_are_short(self):
        """Plain words, the user's: a sentence of more than 25 words is two sentences."""
        prose = re.sub(r"```.*?```", " ", GUIDE, flags=re.S)
        prose = re.sub(r"^(\||#).*$", " ", prose, flags=re.M)
        flat = " ".join(prose.split())
        sentences = [sentence for sentence in re.split(r"(?<=[.!?…])\s+(?=[A-Z*`\-\"])|\s-\s|(?<=;)\s", flat)
                     if sentence.strip()]
        longest = max(sentences, key=lambda sentence: len(sentence.split()))
        assert len(longest.split()) <= 25, longest


class TestObjects:
    """@object (docs/28 §37), in the words the room and the server use."""

    def test_it_says_how_to_name_an_object_and_what_goes_with_it(self):
        for words in ("`@object.`", "`@object.manual.txt`", "`@object.cars/cary.png`",
                      "`@object.info.cars/cary.png`", "`@object.wildcard.colors.txt`",
                      "with that one message only", "each run has a new seed",
                      "can't search them", "It starts at 25%", "### My @object was refused.",
                      "if one of them goes later"):
            assert words in FLAT, words

    def test_the_names_it_gives_are_ones_a_message_is_read_by(self):
        import mc_plus_objects as objects

        refs = objects.references("`@object.manual.txt` `@object.cars/cary.png` "
                                  "`@object.info.cars/cary.png` `@object.wildcard.colors.txt`",
                                  names=["manual.txt", "cars/cary.png"])
        assert [(ref.name, ref.info, ref.status) for ref in refs] == [
            ("manual.txt", False, objects.OK), ("cars/cary.png", False, objects.OK),
            ("cars/cary.png", True, objects.OK)]
        import mc_plus

        assert [(ref["name"], ref["place"]) for ref in mc_plus.wildcard_refs(
            "`@object.wildcard.colors.txt`")] == [("colors", "")]

    def test_the_settings_it_names_are_the_sections_own(self):
        import mc_plus_objects as objects
        from modules import shared

        assert f"**{objects.SECTION[1]}**" in FLAT
        options = objects.settings(shared)
        labels = [option.label for option in options.values()]
        for label in ("Text files", "Pictures", "Videos"):
            assert label in labels and f"**{label}**" in FLAT, label
        assert options[objects.OPT_SHARE].default == objects.DEFAULT_SHARE == 25


class TestWildcardsAndLayouts:
    """@wildcard and BBox (docs/28 §33 and §34), in the words the room and the server use."""

    def test_it_says_how_to_name_a_wildcard_and_where_its_line_goes(self):
        for words in ("`@wildcard.`", "`@wildcard.kangles`", "`@wildcard.kangles.before`",
                      "`@wildcard.kangles.after`", "**Wildcards** folder", "each picture gets a line of its own",
                      "one line goes into the layout's description", "picks new lines",
                      "**Again** keeps the lines it had", "MOSS-Image does this for new pictures and MOSS Ref only"):
            assert words in FLAT, words

    def test_the_names_it_gives_are_ones_a_message_is_read_by(self):
        import mc_plus

        refs = mc_plus.wildcard_refs("`@wildcard.kangles` `@wildcard.kangles.before` "
                                     "`@wildcard.kangles.after` `@wildcard.angles/kangles`")
        assert [(ref["name"], ref["place"]) for ref in refs] == [
            ("kangles", ""), ("kangles", "before"), ("kangles", "after"), ("angles/kangles", "")]

    def test_the_layout_kinds_it_names_are_the_ones_a_layout_is_written_for(self):
        import mc_plus_layout as layout

        assert layout.LAYOUT_KINDS == {layout.KREA2: (layout.IMAGE, layout.EDIT), layout.MOSS: (layout.IMAGE, layout.REF)}
        assert "@wildcard." in decoded(SOURCES["room"]), "the room offers the wildcards after @wildcard."



class TestLorasAttachmentsAndPaste:
    """@forge.lora, @NAME.update, @object.info.attach and a paste (docs/28 §38 to §41), in
    the words the room and the server use."""

    def test_it_says_how_to_add_a_lora_save_it_and_name_an_attachment(self):
        for words in ("`@forge.lora.`", "`@krea.photo @forge.lora.realism.safetensors @-0.5`",
                      '`@forge.lora."photo real".safetensors`', "from -10 to 10",
                      "card's Preferred weight, else 0.5", "until you name the macro again",
                      "else the last Forge macro run", "A LoRA's model is its card's **Preset**",
                      "for another model is not listed, and is refused",
                      "### My LoRA is not in the @forge.lora list.",
                      "`@krea.photo.update` alone", "The status line says what was saved",
                      "`@object.info.attach.photo.png`", "never sends the picture again",
                      "**Paste** pictures or a video", "### My @forge.lora was refused.",
                      "## Pasting into the box", "## Settings of a picture you attached",
                      "`@object.info.attach.`", "`pasted-143502.png`", "only the video is taken",
                      "LLM Studio's box takes one picture", "### @krea.photo.update saved nothing.",
                      "Send it alone"):
            assert words in FLAT, words

    def test_it_says_how_sizes_seeds_and_an_update_go(self):
        import mc_plus_size

        for words in ("## Sizes", "## Seeds", "## Saving a run into a macro", "1, 1.5 and 2 megapixels",
                      "Width and Height sliders", "WanGP's Resolution list recommends", "**Sizes it may choose**",
                      "runs at the nearest one it can", "*1344×768 · 16:9 · seed 2210483*",
                      '"same seed"', "@image.3", "**Again** always draws a new seed",
                      "**Re-roll prompt** keeps the fixed seed", "unless that seed was -1",
                      "A fixed seed stays for every later run of that macro in this thread",
                      '"new seed" or "random seed"', "*(fixed)*", "It saves the seed only when one was fixed",
                      "The **Last:** line", "Untick Size or Seed to lock it",
                      "only the prompt, the **size** and the **seed**", "WanGP macros can be updated too",
                      "**Retake snapshot** clears what was saved", "### The picture isn't the size I asked for."):
            assert words in FLAT, words
        # The areas and the shapes it names are the table's own; "(fixed)" is the card's
        # word, and "new" and "random" the words a call's seed goes back to a new one by.
        assert [label for label, _ in mc_plus_size.AREAS] == ["1 MP", "1.5 MP", "2 MP"]
        assert '" (fixed)"' in (ROOT / "javascript" / "forge_assistant_plus.js").read_text(encoding="utf-8")
        import mc_plus_jobs

        assert {"new", "random"} <= set(mc_plus_jobs.NEW_SEED)
        assert "16:9" in [label for label, _, _ in mc_plus_size.SHAPES]

    def test_it_says_how_to_talk_about_it(self):
        """Learn's conversation (docs/28 §43, §56): where it opens, what it is, the room it
        runs with and when that goes, how to leave it, and what to do when a question does
        not fit -- in the refusal's own advice."""
        import mc_plus_learn

        for words in ("## Asking about Conversation+", "**Ask about this**, at the foot of this guide",
                      "knows your macros by name", "**‹ Back to** returns you to your thread",
                      "**Start over** empties that chat", "### The Learn chat says my question does not fit.",
                      "loads the model with room of its own for the guide; your threads keep theirs",
                      "Leaving it frees that room", "or 15 minutes without a question",
                      "The chat itself is kept", "Choose one that reads more in LLM Studio → **Setup**"):
            assert words in FLAT, words
        assert mc_plus_learn.IDLE_SECONDS == 15 * 60
        assert "Choose a model that reads more in Setup" in mc_plus_learn.refusal_for_fit(40_000, 32_768)

    def test_what_it_says_a_paste_and_an_update_do_is_what_they_do(self):
        shell = decoded(ROOT / "javascript" / "forge_assistant.js")
        studio = decoded(ROOT / "javascript" / "llm_studio.js")
        # A pasted picture's name, a video alone, one picture in LLM Studio's box.
        assert '"pasted-" + stamp' in shell
        for source in (shell, studio):
            assert "A video goes alone in its message, so only the video was taken." in source
        assert "the first one you pasted is attached" in studio
        # An update among other words is refused; one that has nothing to save says so.
        assert "send it alone in its message" in decoded(ROOT / "mc_llm_conversation_ops.py")
        source = decoded(ROOT / "mc_plus_loras.py")
        assert "so there is nothing to save" in source and "used its own settings" in source

    def test_the_names_it_gives_are_ones_a_message_is_read_by(self):
        import mc_plus_attached as attached
        import mc_plus_loras as loras

        refs = loras.references('`@krea.photo @forge.lora.realism.safetensors @-0.5` '
                                '`@forge.lora."photo real".safetensors`')
        assert [(ref.name, ref.weight) for ref in refs] == [("realism.safetensors", -0.5),
                                                            ("photo real.safetensors", None)]
        assert loras.update_names("@krea.photo.update") == ["krea.photo"]
        assert loras.only_updates("@krea.photo.update")
        found = attached.references("`@object.info.attach.photo.png`", ["photo.png"])
        assert [(ref.name, ref.status) for ref in found] == [("photo.png", attached.OK)]

    def test_the_strengths_it_names_are_the_servers_and_the_rooms(self):
        import mc_plus_loras as loras

        assert loras.DEFAULT_WEIGHT == 0.5 and (loras.MIN_WEIGHT, loras.MAX_WEIGHT) == (-10.0, 10.0)
        room = decoded(SOURCES["room"])
        assert "Its card's Preferred weight" in room and "from -10 to 10" in room


class TestSettingsAndStopping:
    """Settings, the breakers, a call cut off and where Learn runs (docs/28 §44-§47), in
    the numbers and words the code uses."""

    def test_the_settings_it_names_are_the_ones_settings_draws(self):
        import mc_llm_generation as generation

        for key in generation.PLUS_KEYS:
            setting = generation.BY_KEY.get(key)
            label = setting.label if setting is not None else "Thinking"
            assert f"**{label}**" in FLAT, label

    def test_the_length_and_the_wait_it_gives_are_the_codes(self):
        import mc_llm_generation as generation

        assert f"{generation.REPLY_DEFAULT:,} tokens long" in FLAT
        page = SOURCES["room"].read_text(encoding="utf-8")
        waited = int(re.search(r"const STOP_SEND_MS = (\d+);", page).group(1))
        assert f"after {waited // 1000} seconds" in FLAT

    def test_its_advice_for_a_call_cut_off_is_the_cards(self):
        import mc_plus_jobs as jobs

        assert "Raise Reply length in \u2699 Settings, then Retry the reply." in jobs.CUT_CALL
        assert "Raise **Reply length** in **Settings**, then **Retry** the reply." in FLAT

    def test_it_sends_you_where_learns_refusal_does(self):
        import mc_plus_learn as learn

        assert "Setup \u2192 Run on" in learn.ONLY_ON
        assert "fastest NVIDIA card" in FLAT and "Setup \u2192 **Run on**" in FLAT
