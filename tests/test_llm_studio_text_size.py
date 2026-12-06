"""LLM Studio's Conversation tab, made easier to read and to type in.

2026-12-06: "this page needs to work more like imessage / other mobile message
apps. I shoudl be able to not only resize the text in the conversation, but
resize the text in the input field i use to send. If i type something that is
long the input field should grow as it wraps text ... my big problem right now
is font size and text editing, because its so small right now."

What Python and the stylesheet hold: the Aa button in the header (the browser's
alone, so no handler), a send box that Gradio lets grow far enough for a bigger
typing size and the stylesheet stops at a share of the workspace, the sizes as
rules keyed on what the page says is chosen, and the Settings page's
Conversation text size reaching this tab at last. The cascade itself is checked
on a real Gradio 4.40 page (``tests/live/llm_studio_text_size_live.py``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import mc_llm_chat_panel
import mc_llm_paths

CSS = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    """The tab draws the faces when it is built, into LLM Studio's data
    folder: never the checkout's."""
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    yield tmp_path


def blocks(selector):
    bare = re.sub(r"/\*.*?\*/", "", CSS, flags=re.DOTALL)
    found = [body for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", bare)
             if selector in [piece.strip() for piece in selectors.split(",")]]
    assert found, selector + " has no rule of its own"
    return "\n".join(found)


class TestTheTab:
    def test_aa_is_in_the_header_beside_the_conversation_button_with_no_handler(
            self, monkeypatch):
        """Sizes are this browser's, so nothing reaches the server."""
        from test_llm_panels import _built, _by_id

        built = _built(monkeypatch)
        button = _by_id(built, "text-size")
        order = [getattr(one, "elem_id", None) for one in built]

        assert button.value == "Aa"
        assert button._callbacks == []
        assert order.index("mc-llm-chat-title") < order.index("mc-llm-chat-text-size") \
            < order.index("mc-llm-chat-to-conversation")

    def test_the_box_has_a_line_of_its_own_and_the_tools_a_row_under_it(self, monkeypatch):
        """2026-12-06: "i want message input box in chat to be full width, make
        a row below contain the buttons, send, microphone, attachment icon, and
        images that are attached ... the message in out field should not share
        horizontal space". The page's order is the order a keyboard reaches
        them in: the box, then the paperclip and its picture, the microphone,
        Send and Stop."""
        from test_llm_panels import _built, _by_id

        built = _built(monkeypatch)
        order = [getattr(one, "elem_id", None) for one in built]
        names = ["composer", "message", "composer-tools", "attach", "image", "voice-track",
                 "voice-mic", "send", "stop"]
        at = [order.index(f"mc-llm-chat-{name}") for name in names]

        assert at == sorted(at), dict(zip(names, at))
        composer, tools = _by_id(built, "composer"), _by_id(built, "composer-tools")
        assert type(composer).__name__ == "Column" and type(tools).__name__ == "Row"
        assert {"mc-llm-composer", "mc-llm-composer-stack"} <= set(composer.elem_classes)
        assert composer.scale == 0, \
            "Gradio writes a column's share inline; at 1 the composer took the transcript's room"
        assert "mc-llm-composer-tools" in tools.elem_classes
        assert getattr(_by_id(built, "message"), "scale", None) in (None, 0), \
            "a box that grows in a column grows downwards"
        assert _by_id(built, "message").placeholder == "Message…"

    def test_the_edit_row_is_laid_out_as_the_composer_with_save_where_send_is(
            self, monkeypatch):
        """The composer's space while a message is edited, so its shape: what
        the row is, a line over the box, the box on a line of its own, then the
        paperclip and the message's picture, Cancel and Save -- the dialog's
        order, the primary at the right end. The line is not in the tools:
        beside a picture, Cancel and Save it made the row wider than a
        phone."""
        from test_llm_panels import _built, _by_id

        built = _built(monkeypatch)
        order = [getattr(one, "elem_id", None) for one in built]
        names = ["edit", "editor", "edit-tools", "edit-attach", "edit-image", "edit-cancel",
                 "edit-save"]
        at = [order.index(f"mc-llm-chat-{name}") for name in names]

        assert at == sorted(at), dict(zip(names, at))
        row, tools = _by_id(built, "edit"), _by_id(built, "edit-tools")
        assert type(row).__name__ == "Column" and type(tools).__name__ == "Row"
        assert {"mc-llm-composer", "mc-llm-composer-edit",
                "mc-llm-composer-stack"} <= set(row.elem_classes)
        assert row.scale == 0 and row.visible is False
        assert "mc-llm-composer-tools" in tools.elem_classes
        label = [one for one in built[at[0]:at[1]] if "Editing" in str(getattr(one, "value", ""))]
        assert label, "what the row is, said over its box"
        box = _by_id(built, "editor")
        assert getattr(box, "scale", None) in (None, 0)
        assert box.max_lines == mc_llm_chat_panel.COMPOSER_MAX_LINES

    def test_the_send_box_starts_at_one_line_and_gradio_lets_it_grow_past_six(
            self, monkeypatch):
        """Gradio grows a box to ``max_lines`` lines of its own 21 pixels
        whatever the text size, so six held a bigger typing size to four."""
        from test_llm_panels import _built, _by_id

        box = _by_id(_built(monkeypatch), "message")

        assert box.lines == 1, "one line is what makes Enter send"
        assert box.max_lines == mc_llm_chat_panel.COMPOSER_MAX_LINES >= 16


class TestTheStylesheet:
    def test_the_box_stops_at_a_share_of_the_workspace_and_scrolls_past_it(self):
        rule = blocks("#mc-llm-studio #mc-llm-chat-message textarea")
        ceiling = re.search(r"max-height:\s*max\([\d.]+em,\s*calc\(var\(--mc-llm-available"
                            r"[^;]*;", rule)

        assert ceiling
        assert ceiling.group(0) in blocks("#mc-llm-studio #mc-llm-chat-editor textarea"), \
            "the edit row's box grows as the send box does"

    def test_nothing_caps_the_composer_below_the_box_and_its_tools(self):
        """The box stops at its own share of the workspace; a cap on the box
        and the tools row together would cut the tools off a short window
        first. The workspaces' own row keeps its cap of a third -- Prompt
        Studio's and MiniMax's composers are rows still -- and the stack, the
        send box's and the edit row's, says none."""
        stack = blocks("#mc-llm-studio .mc-llm-composer.mc-llm-composer-stack")
        row = blocks("#mc-llm-studio .mc-llm-composer")

        assert "max-height: none" in stack
        assert "flex-direction: column" in stack and "align-items: stretch" in stack
        assert "max-height: 33%" in row

    def test_the_tools_row_puts_the_microphone_and_send_at_its_right_end(self):
        assert "margin-left: auto" in blocks(
            "#mc-llm-studio .mc-llm-composer-tools .mc-llm-voice-track")
        assert "flex-wrap: nowrap" in blocks("#mc-llm-studio .mc-llm-composer-tools")

    def test_the_edit_row_s_tools_put_cancel_and_save_at_its_right_end(self):
        assert "margin-left: auto" in blocks(
            "#mc-llm-studio .mc-llm-composer-tools #mc-llm-chat-edit-cancel")

    def test_the_picture_s_chip_is_what_gives_way_in_a_narrow_row(self):
        """On a phone 360 pixels wide the paperclip, a picture, the
        microphone's track and Send came to ten pixels more than the row
        (``tests/live/llm_studio_text_size_live.py``). The track is a gesture
        two handles across and Send has to stay whole, so the chip shrinks."""
        assert "flex: 0 1 auto" in blocks("#mc-llm-studio .mc-llm-attachment")
        assert "flex: 0 0 auto" in blocks("#mc-llm-studio .mc-llm-voice-track")

    def test_what_the_edit_row_is_is_sized_once(self):
        """Gradio puts an HTML block's classes on the block and on the prose
        in it, and the words are a third element with the class: a relative
        size was taken three times, about nine pixels."""
        assert "font-size: inherit" in blocks("#mc-llm-studio .mc-llm-editing .mc-llm-editing")
        assert re.search(r"font-size:\s*0\.9em", blocks("#mc-llm-studio .mc-llm-editing"))

    def test_a_chosen_size_is_read_off_the_tab_s_root_and_nothing_else_is(self):
        """Gradio's own variable for a message's words, declared on the
        transcript only while the page says a size is chosen; the typing size
        on the send box and the edit row's."""
        assert "--chatbot-body-text-size: var(--mc-llm-message-size)" in blocks(
            "#mc-llm-studio[data-mc-message-size] .mc-llm-transcript")
        typing = blocks("#mc-llm-studio[data-mc-typing-size] #mc-llm-chat-message textarea")
        assert "font-size: var(--mc-llm-typing-size)" in typing
        assert typing == blocks("#mc-llm-studio[data-mc-typing-size] #mc-llm-chat-editor textarea")
        bare = re.sub(r"/\*.*?\*/", "", CSS, flags=re.DOTALL)
        unkeyed = [selectors for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", bare)
                   if "--mc-llm-message-size" in body or "--mc-llm-typing-size" in body]
        assert all("[data-mc-" in selectors for selectors in unkeyed), unkeyed

    def test_the_box_is_never_under_16_pixels_until_a_size_is_chosen(self):
        assert "font-size: max(16px, var(--input-text-size, 1em))" in blocks(
            "#mc-llm-studio #mc-llm-chat-message textarea")

    def test_the_sliders_sit_over_the_transcript_and_under_the_sheets(self):
        panel = blocks("#mc-llm-studio .mc-llm-text-sizes")
        sheets = blocks("#mc-llm-studio .mc-llm-chat-workspace .mc-llm-sheet")

        assert "position: absolute" in panel
        layer = int(re.search(r"z-index:\s*(\d+)", panel).group(1))
        assert 3 < layer < int(re.search(r"z-index:\s*(\d+)", sheets).group(1))

    def test_a_face_fills_its_ring(self):
        """Gradio pads the picture six pixels inside the ring it draws: in a
        circle two letters wide that left a twelve-pixel disc."""
        assert "padding: 0" in blocks("#mc-llm-studio .mc-llm-transcript .avatar-container img")

    def test_the_bubbles_are_rounded_with_the_tail_on_the_speaker_s_side(self):
        bubble = blocks("#mc-llm-studio .mc-llm-transcript .message-row > .flex-wrap")

        assert "border-radius: 1.15em" in bubble and "box-shadow: none" in bubble
        assert "border-bottom-right-radius" in blocks(
            "#mc-llm-studio .mc-llm-transcript .message-row.user-row > .flex-wrap")
        assert "border-bottom-left-radius" in blocks(
            "#mc-llm-studio .mc-llm-transcript .message-row.bot-row > .flex-wrap")
        inside = blocks("#mc-llm-studio .mc-llm-transcript .flex-wrap > .message")
        assert "background: transparent" in inside and "border: 0" in inside


class TestTheSettingsPagesSize:
    """"Conversation text size ... overrides it in the transcript and the
    composer", the Settings page has said since the panel had it -- and only
    the panel read it."""

    def test_a_size_reaches_the_transcript_and_both_boxes(self, monkeypatch):
        import mc_assistant_settings

        monkeypatch.setattr(mc_assistant_settings, "text_size", lambda: 18)
        css = mc_assistant_settings.style()

        assert "--forge-assistant-text: 18px;" in css
        assert ("#mc-llm-studio:not([data-mc-message-size]) .mc-llm-transcript"
                "{--chatbot-body-text-size: 18px;}") in css
        assert ("#mc-llm-studio:not([data-mc-typing-size]) #mc-llm-chat-message textarea,"
                "#mc-llm-studio:not([data-mc-typing-size]) #mc-llm-chat-editor textarea"
                "{font-size: 18px;}") in css

    def test_none_set_leaves_both_to_the_page(self, monkeypatch):
        import mc_assistant_settings

        monkeypatch.setattr(mc_assistant_settings, "text_size", lambda: 0)
        css = mc_assistant_settings.style()

        assert "mc-llm-studio" not in css and "--forge-assistant-text" not in css

    def test_it_stands_aside_for_this_browser_s_size_and_outranks_the_floor(
            self, monkeypatch):
        """Forge links style.css after everything Gradio draws, the Settings
        page's ``<style>`` among it, so the box's 16-pixel floor -- the same
        two ids and an element -- won every tie (found on a real page:
        ``tests/live/llm_studio_text_size_live.py``). The Settings page's rules
        are an attribute heavier, and say ``:not`` of the attribute the Aa
        button's rules key on, so the two never apply at once."""
        import mc_assistant_settings

        monkeypatch.setattr(mc_assistant_settings, "text_size", lambda: 18)
        css = mc_assistant_settings.style()

        def weight(selector):
            ids = selector.count("#")
            classes = selector.count(".") + selector.count("[")
            elements = len(re.findall(r"(?:^|\s)[a-z]+", selector))
            return (ids, classes, elements)

        floor = "#mc-llm-studio #mc-llm-chat-message textarea"
        assert "max(16px" in blocks(floor)
        settings = "#mc-llm-studio:not([data-mc-typing-size]) #mc-llm-chat-message textarea"
        assert settings in css
        assert weight(settings) > weight(floor)
        assert weight("#mc-llm-studio[data-mc-typing-size] #mc-llm-chat-message textarea") \
            > weight(floor)
        for kind in ("message", "typing"):
            assert f":not([data-mc-{kind}-size])" in css
