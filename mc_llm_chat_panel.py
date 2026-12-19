"""Conversation: a messaging application first, a control surface second.

Section 4.3 asks for the conversation area to receive most of the visual space
and for configuration to be secondary and collapsible. The first version of
this panel answered that with a drawer beside the transcript; this one answers
it the way a messaging application does, because that is what the thing is:
there is a compact header, a transcript that owns the scrolling, and a composer
on the bottom edge, and *nothing else is in the layout at all*. Threads, the
character, the persona, the model and the per-message actions are surfaces that
open over the conversation and close again, leaving the transcript exactly
where it was.

Why not a drawer
----------------
A drawer is a column, and a column is in the layout. On a desktop that costs a
fifth of the width; on a phone Gradio wraps it to a full-width block *above* the
stage, which pushes the composer off the bottom of the window -- the one thing
a chat window must never do. An overlay costs nothing until it is opened and
nothing after it is closed, at every width, which is why every configuration
surface here is one.

The state lives in the vendored ``prompt_master.chat`` package, unchanged:
characters are files in a folder other tools already understand, chats are
documents filed under the character they belong to, and both are read and
written by ``CharacterStore`` and ``ChatStore`` rather than by anything here.
That is section 16's separation kept by construction -- Conversation's history
cannot leak into Prompt Studio's, because they are not in the same files and
never pass through the same code.

View states
-----------
The panel is built once and the surfaces are shown and hidden, because Gradio
cannot create a control in response to a click. The states are:

``CHAT_HOME``
    Header, transcript, status, composer. Everything else hidden.
``CONVERSATION_SHEET``
    The one pop-up the header's **Conversation** opens (2026-11-06): your
    favourite threads with any character, who you are talking to and that
    character's threads, each with a star, and folded under them Emotion,
    Start the next reply with, Generation, Voice, Character, This thread and
    You. It replaced six chips -- Threads, Character, Emotion, Start with, You
    and Voice -- each opening a menu of its own, some of them inside others:
    "It's time to clean up chat controls ... What we need is a single pop up
    that allows me to configure the CONVERSATION".
``MESSAGE_EDIT_MODE``
    The composer, temporarily replaced by an editor for the selected message.
``ATTACHMENT_PREVIEW``
    The picture for the next message, in a compact row above the composer.

Only one surface is ever open: :func:`_screens` is the single function that
says so, and every handler that opens one returns its whole answer rather than
toggling a component of its own.

Per-message actions, and why they are a row in the bubble
---------------------------------------------------------
Gradio 4.40's ``Chatbot`` renders the value it is given and nothing else, so
there is nowhere to hang a component on a bubble. The actions used to be a
sheet over the bottom of the transcript, opened by the component's ``select``
event, with a line saying which message it applied to. They are a row of icon
buttons *inside* the bubble now, shown by a tap on the message and put away by
the next, drawn by ``javascript/llm_studio.js`` the way the Forge Assistant
draws its own -- "I like how in conversation mode flyout, I can access the
action right in the message" -- for both the character's replies and your own
prompts. Everything the sheet offered is there: edit, regenerate, continue,
send again from here, branch from here, delete, delete from here and the
version pager a regenerate leaves behind; and three the sheet did not have,
Copy, Send to VibeVoice and Play, which are the browser's and the Voice Box's
and never reach this file.

What reaches this file is a **nomination**. A button in a row writes which
message it is on -- ``assistant:2``, the third reply counted down the
transcript, or ``user:0`` -- into one hidden box and presses one hidden button
per action. Each handler turns that into a message index through the
``positions`` map the transcript was drawn with (:func:`_nominated`) and calls
the same function the sheet's button called. The browser nominates; Python
decides, loads, streams and saves. There is no round trip on the tap itself,
which is why the row opens at once.

The row needs two things only Python knows: how many versions a reply has and
which is showing, and a key the Voice Box can file a render under. Both ride
inside the bubble as a hidden marker the browser reads (:func:`_meta`), so
every write of the transcript -- a refresh, a streamed token -- carries them.

**Edit** means two different things and is two different things. A reply is text
on the transcript, so editing it rewrites that text where it sits. One of your
own messages is a *prompt that was sent*, so editing it takes it back out of the
thread and into the composer, where it is an unsent message again -- and if
there were replies after it, that happens in a branch, so the thread it came
from keeps every one of them. The same rule regenerating follows, for the same
reason: nothing a reader typed or was told is thrown away to make room for a
second attempt.

``Chatbot`` pairs turns, so a row of the component is not a message index, and
a reply's ordinal down the transcript is not one either. The map between them
is built with the transcript, in one pass, and carried in a ``gr.State`` --
deriving it a second time somewhere else is how the two would come to disagree.

Multimodal attachment follows the same rule the standalone application used:
an image is offered only when the running model has a projector, and a request
that carries one is refused with a sentence rather than quietly sent blind.
"""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr

import mc_llm_attachments
import mc_llm_compact
import mc_llm_control_vector
import mc_llm_format
import mc_llm_generation
import mc_llm_overlays
import mc_llm_paths
import mc_llm_runtime
import mc_llm_sessions as sessions  # noqa: F401  -- see below
import mc_llm_state
import mc_llm_thinking
import mc_llm_ui as ui
import mc_voice_ui

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

# ``sessions`` is imported and not called. This panel does not run a model any
# more -- a reply belongs to :mod:`mc_llm_conversation_ops` and this file
# follows it -- but the name is part of the module's surface: the tests reach
# ``mc_llm_chat_panel.sessions`` to replace ``conversation`` with a list of
# events, and doing that through the alias keeps them pointing at whichever
# module this panel actually talks to rather than at a second copy of that
# decision.

NO_SELECTION = -1
"""What ``selected`` holds when the action sheet applies to nothing."""

OPEN_SYSTEM_EDITOR = """(who) => {
    const editor = window.forgeAssistant && window.forgeAssistant.systemEditor;
    if (editor) editor.open(who || "");
    else console.warn("Model Chain: the system prompt editor is not on this page");
    return [];
}"""
"""The character screen's ⤢ System prompt, run in the browser and nowhere else.

The full-page editor is ``javascript/forge_assistant_system.js``, shared with
the Forge Assistant's ⋯ menu; this hands it the character in "Talking to". A
Gradio round trip would add nothing: the editor reads and writes through the
assistant's routes itself.
"""

SCREENS = ("conversation",)
"""The overlay surfaces, in the order :func:`_screens` returns them.

One: the Conversation pop-up. There were four -- Threads, Character, You and
Voice, each opened by a chip of its own beside Emotion's and Start with's
pickers -- until 2026-11-06, when the user asked for "a single pop up that
allows me to configure the CONVERSATION", the rest nested. A tuple still,
because the overlay registry (:mod:`mc_llm_overlays`) answers for every
surface in LLM Studio at once: opening this one puts the shell's sheets away,
and ``\u2630``, which opens the shell's own workspace chooser as it does in
every other mode, puts this one away.
"""

STREAM_ORDER = ("operation", "transcript", "positions", "composer", "attachment", "status",
                "send", "stop", "speech_turn", "run_state", "revision")
"""What a reply's follower writes, in order.

Written down for the same reason :data:`SELECTION_ORDER` is: the list is long,
every frame has to be the same length, and a frame one value short would put a
status line into a visibility with nothing raising. The two at the end are the
newest -- the id of the reply being spoken and Python's half of "is the
composer busy" -- and the last is the revision of the thread the frame draws,
so a page whose stream was cut short still holds the revision it last saw.

``operation`` is the first, and it changed meaning rather than moving: it held
a ``Cancellation`` object, and it holds the id of the operation the server is
running. Stop is a request about that id now, not the closing of a generator.
"""

SELECTION_ORDER = ("edit", "edit_box", "edit_image", "composer", "editing")
"""The order :func:`_selection_updates` answers in.

The editor is redrawn from that one function by every handler that changes
the transcript, so the list of controls it writes into has to be written down
once. ``tests/test_llm_panels.py`` asserts the two are the same length: a
handler one value short would put a label into a visibility and nothing would
raise.

Four, since the action sheet went: an edit borrows the composer's space rather
than opening a panel of its own, so "which message is selected" decides the
state of the edit row, of the picture in it, and of the composer -- and because
they are in this list, every refresh returns the panel to CHAT_HOME without a
second handler having to remember to.

Every message is edited the same way, yours and the character's alike. Yours
used to be *taken back* into the composer instead, which meant editing one in
the middle of a thread had to branch, because sending it again would have
destroyed the replies that followed. That made Edit a second Branch. It is now
what it says: the words in the thread change, the thread stays where it is, and
what follows is a conversation whose earlier turn now says something else.

The fifth is not a control: it is whether the editor is open, kept beside the
edit row's visibility by the same answer. ``selected`` cannot say it -- paging a
reply's versions and a refused command keep a message selected with the editor
shut -- and the refresh bridge has to know, because a press from the Forge
Assistant may not put away an edit somebody is in the middle of
(:func:`_refresh_from_event`).
"""


def build() -> dict:
    """Assemble the panel. Returns the handles the shell needs."""
    prefs = mc_llm_state.preferences()
    who = prefs.get("character") or ""
    # Populated at build rather than left for the first character change: the
    # panel opens on the thread it was left on, and a list that starts empty
    # reads as "you have no threads" rather than as "pick a character".
    initial_threads = _threads(who)
    remembered = str(prefs.get("thread") or "")
    # A Conversation+ thread is its room's (a bank of its own): the tab opens on one
    # of its own instead, and remembers it, so the Forge Assistant's panel, seeded
    # from what the tab remembers, opens on the same.
    moved_off = bool(remembered) and remembered in _plus_threads(who)
    if moved_off:
        remembered = ""
    initial_thread = remembered or (initial_threads[0].identifier if initial_threads else "")
    if moved_off:
        _selected(who, initial_thread)
    initial_persona = _persona()
    opened = _load(who, initial_thread)
    initial_rows, initial_map = _view(opened)

    # What Stop is aimed at. It held a ``Cancellation`` object; it holds the id
    # of the operation the server is running, because the reply is the server's
    # now and Stop is a request rather than the closing of a generator.
    cancellation = gr.State("")
    # The revision of the thread as this page last drew it. Every mutation this
    # panel sends carries it, and the service validates it together with the
    # message index under the conversation's own lock -- which is what makes
    # "delete message 4" mean the message the person was looking at rather than
    # whatever is at index 4 by the time it arrives.
    revision_state = gr.State(_token(opened))
    thread_state = gr.State(initial_thread)
    # Which message the editor is open on, and how to get from a nomination
    # to a message index. Both are State rather than recomputed, because a
    # transcript that has been edited since the tap is a different transcript
    # and the nomination has to be read against the one it was made on.
    selected = gr.State(NO_SELECTION)
    # Whether the editor is open, written with the edit row's visibility by
    # every answer that writes it (SELECTION_ORDER): read by the refresh
    # bridge, which leaves an edit in progress alone.
    edit_open = gr.State(False)
    positions = gr.State(initial_map)
    # Which overlay is open, by name. Held here rather than read back off the
    # components because a Column has no value a handler can be given -- and
    # without it the menu button could only ever open the menu, never close it.
    surface = gr.State("")

    # position: relative in the stylesheet, and every sheet below is absolutely
    # positioned inside it. That is the whole of the responsive strategy: a
    # surface that opens takes no room in the layout, so nothing it opens over
    # can be pushed anywhere -- least of all the composer, off the bottom of a
    # phone.
    with gr.Column(elem_id=ui.ident("chat"),
                   elem_classes=ui.classes("workspace", "chat-workspace")):

        # -- CHAT_HOME ------------------------------------------------------ #

        with gr.Column(elem_id=ui.ident("chat", "stage"),
                       elem_classes=ui.classes("chat-stage")):

            with gr.Row(elem_classes=ui.classes("chat-header")):
                # The same button LLM Studio's own bar carries, doing the same
                # thing: it opens the shell's workspace chooser. It used to
                # open a menu of this panel's own, which meant the control in
                # the top-left corner did one thing in Conversation and another
                # everywhere else.
                menu = gr.Button("☰", size="sm", scale=0, min_width=44,
                                 elem_id=ui.ident("chat", "menu"),
                                 elem_classes=ui.classes("icon-button"))
                header = gr.HTML(_heading(who, opened),
                                 elem_id=ui.ident("chat", "title"),
                                 elem_classes=ui.classes("chat-title"))
                # The conversation's text sizes (2026-12-06: "I should be able
                # to not only resize the text in the conversation, but resize
                # the text in the input field i use to send"). Two sliders
                # under this button, drawn and kept by the browser
                # (javascript/llm_studio.js with javascript/mc_text_size.js):
                # a size is how this browser shows the conversation, so
                # nothing here has a handler and nothing is sent anywhere.
                gr.Button("Aa", size="sm", scale=0, min_width=44,
                          elem_id=ui.ident("chat", "text-size"),
                          elem_classes=ui.classes("icon-button", "text-size-button"))
                # One button for everything about the conversation (2026-11-06):
                # "make these all just one "Conversation" button". It opens the
                # one pop-up (CONVERSATION_SHEET above); the dot the stylesheet
                # puts on it while this thread has an emotion or a start set is
                # read off the heading beside it, as the two chips' dots were.
                to_conversation = gr.Button("Conversation", size="sm", scale=0, min_width=0,
                                            elem_id=ui.ident("chat", "to-conversation"),
                                            elem_classes=ui.classes("chip-button",
                                                                    "conversation-chip"))
                # The runtime, as one tappable word. What it opens -- the model
                # chooser, Load, Unload, the route to Setup -- is the shell's,
                # and the shell wires this button to it: Conversation is not
                # the place a model filename, a rescan and two buttons belong
                # on screen at all times.
                model = gr.Button(_MODEL_LABEL, size="sm", scale=0, min_width=0,
                                  elem_id=ui.ident("chat", "model"),
                                  elem_classes=ui.classes("chip-button"))

            # No height= at all. The height is the space the tab has, worked
            # out in the browser and applied in style.css -- a number here
            # would be an inline style and would win over the CSS that makes
            # the transcript fit the window instead of the other way round.
            # No copy button: it put an icon under every message in a
            # transcript whose whole job is to be read, to do something a
            # selection and Ctrl+C already do.
            transcript = gr.Chatbot(
                label=None, show_label=False, show_copy_button=False, render_markdown=True,
                value=initial_rows,
                # Yours on the right of your messages and the character's on the
                # left of its replies, which is where Gradio already puts them
                # -- a reply and a question are otherwise the same grey block,
                # and in a long thread there is nothing to scan for. See
                # :func:`_faces`.
                avatar_images=_faces(who),
                # Following a streamed reply is javascript/llm_studio.js's
                # alone: Gradio's own autoscroll counts the last 100 px as the
                # end and put a reader who had scrolled up less than that back
                # at the end with every chunk.
                autoscroll=False,
                # Math, by the Chatbot's own KaTeX: every piece the rules in
                # mc_llm_format find -- $…$, $$…$$, \(…\), \[…\] and the
                # environments -- reaches it between one of these two
                # invisible pairs (:func:`_body`), and nothing else is a
                # delimiter, so money and code never are.
                latex_delimiters=mc_llm_format.latex_delimiters(),
                elem_id=ui.ident("chat", "transcript"),
                elem_classes=ui.classes("transcript"))

            # THE ACTION ROW IN EVERY BUBBLE, as far as Python is concerned.
            #
            # A Gradio 4.40 Chatbot draws its own bubbles and there is nowhere
            # to put a component on one, so the row itself is drawn in the
            # browser by javascript/llm_studio.js. What a button does when
            # tapped is entirely here: it writes which message it is on into
            # this box -- "assistant:2", "user:0" -- and presses the hidden
            # button for its action, and the handler behind that button is the
            # one the old action sheet's button called. The browser nominates;
            # Python decides, loads, streams and saves.
            #
            # All invisible, and none of them anything to do without the
            # script. One box rather than one per action, because a press is
            # one nomination and one action, and the box's value rides in the
            # same request as the press.
            action_at = gr.Textbox(value="", visible=False, container=False,
                                   elem_id=ui.ident("chat", "action-at"))
            nominated = _nominated_buttons()
            # The Emotion section's rows, the same way: the browser writes
            # which line and what to do with it ({"do": "choose"|"delete",
            # "line": ...}) and presses the button; Python reads it against the
            # list as it is now (:func:`_emotion_pressed`).
            emotion_at = gr.Textbox(value="", visible=False, container=False,
                                    elem_id=ui.ident("chat", "emotion-at"))
            emotion_now = gr.Button("Emotion", visible=False,
                                    elem_id=ui.ident("chat", "emotion-now"))
            # Favourites' and Threads' rows, the same way again: which thread,
            # whose, and whether to open it or star it ({"do": "open"|"star",
            # "character": ..., "thread": ...}), read against what is on disk
            # now (:func:`_thread_pressed`).
            thread_at = gr.Textbox(value="", visible=False, container=False,
                                   elem_id=ui.ident("chat", "thread-at"))
            thread_now = gr.Button("Open or star a thread", visible=False,
                                   elem_id=ui.ident("chat", "thread-now"))

            # THE FORGE ASSISTANT'S PLUMBING, as far as Gradio is concerned.
            #
            # The assistant is a DOM shell appended to document.body, because
            # Forge exposes no callback that mounts a Gradio component outside
            # the tab tree. So the three things it *does* need from Gradio live
            # here, inside the tab, and that asymmetry is accepted rather than
            # worked around.
            #
            # The key is the capability for its HTTP routes, put in the page by
            # Python because that is the one channel a cross-site page cannot
            # read -- the same mechanism, and the same reasoning, as the Voice
            # Chat key beside it.
            # Built and not held: the browser finds it by its id and Python
            # never reads it back, so a reference here would be a reference
            # nothing uses.
            gr.Textbox(value=_conversation_key(), visible=False, container=False,
                       elem_id=ui.ident("chat", "conversation-key"))
            # The refresh bridge. When the Forge Assistant -- the panel, or its
            # conversation in WanGP's studio -- writes to the thread this tab is
            # showing, and when this tab is shown again, the page presses this,
            # and the handler re-reads the conversation and redraws the rows
            # (_refresh_from_event; nothing is held open). It is READ-ONLY
            # and deliberately does not go through ``_open_thread``: that lifts
            # an unanswered last message out of the thread and deletes it,
            # which is fine as something somebody asked for and catastrophic as
            # something an event triggers.
            refresh_at = gr.Textbox(value="", visible=False, container=False,
                                    elem_id=ui.ident("chat", "refresh-at"))
            # The thread the Forge Assistant is on, written beside the refresh
            # bridge on the first showing of this tab in a page: this tab's
            # thread is the one the page was given when Forge built it, and a
            # reload since puts the panel on the thread last chosen while this
            # tab is still on that one (_follow_from_event). Empty otherwise.
            follow_at = gr.Textbox(value="", visible=False, container=False,
                                   elem_id=ui.ident("chat", "follow-at"))
            refresh_now = gr.Button("Refresh this conversation", visible=False,
                                    elem_id=ui.ident("chat", "refresh-now"))
            # The open bridge. A thread started or chosen in the Forge
            # Assistant's panel is this tab's thread too -- "a new thread
            # should make the flyout and conversation mode start from scratch
            # because they are in sync" -- and the tab hears nothing on its
            # own, so the panel writes the thread's id here and presses this.
            # The handler opens that thread the way choosing it in Threads
            # does and remembers it, so the next page and the panel's own looks
            # agree with it. Read-only like the refresh bridge: it never lifts
            # a message out of a thread, which is ``_open_thread``'s business
            # and not something a press from elsewhere may do.
            open_at = gr.Textbox(value="", visible=False, container=False,
                                 elem_id=ui.ident("chat", "open-at"))
            open_now = gr.Button("Open the thread the assistant chose", visible=False,
                                 elem_id=ui.ident("chat", "open-now"))
            # The paste bridge. A picture pasted into this composer is staged
            # over the assistant's own upload route by the browser, which hands
            # back a token; this puts the staged picture into the chip so the
            # tab shows what the flyout shows. A token rather than a synthesised
            # file drop, because a drop is a guess about what the installed
            # Gradio does with a DataTransfer and a token is an answer.
            paste_token = gr.Textbox(value="", visible=False, container=False,
                                     elem_id=ui.ident("chat", "paste-token"))
            paste_now = gr.Button("Attach the pasted picture", visible=False,
                                  elem_id=ui.ident("chat", "paste-now"))
            # A video's clip, cut in the browser's trimmer (mc_video_trimmer.js)
            # and handed over through the same bridge: the chip then shows the
            # clip's contact sheet, and this is what Send sends in its place.
            # Emptied when the chip is given another picture or emptied by hand;
            # a token the chip no longer shows is read as nothing at Send.
            video_token = gr.State("")
            # The presentation settings, as custom properties. A stylesheet
            # variable rather than a class per value: changing the column or the
            # bubble width reloads nothing, resets no scroll and interrupts no
            # reply, because all that changes is one number.
            gr.HTML(_presentation_style(), elem_id=ui.ident("chat", "presentation"))

            # One line, always the same height, immediately above the composer.
            # "Ready." is quiet; a warning or an error is not, and neither of
            # them moves the transcript by a pixel when it arrives.
            status = gr.HTML(ui.notice("Ready."), elem_id=ui.ident("chat", "status"),
                             elem_classes=ui.classes("chat-status"))
            # How full the thread's context is (mc_llm_window), drawn here and
            # shown by javascript/llm_studio.js at the right end of the status
            # line, which it asks for again whenever that line changes -- after a
            # reply, a trim, a compaction, a change of thread. A bridge rather
            # than one more output of every handler that writes the line.
            context_meter = gr.HTML(_context_meter(who, initial_thread), visible=False,
                                    elem_id=ui.ident("chat", "context"))
            context_now = gr.Button("Read how full the context is", visible=False,
                                    elem_id=ui.ident("chat", "context-now"))
            # The pop-up's Stop showing and Show again (``_pictures_note``)
            # press these two: every picture so far out of view, and back.
            pictures_unsee = gr.Button("Put the pictures out of view", visible=False,
                                       elem_id=PICTURES_UNSEE)
            pictures_all = gr.Button("Show every picture again", visible=False,
                                     elem_id=PICTURES_ALL)

            # The composer as a messaging application draws one (2026-12-06:
            # "i want message input box in chat to be full width, make a row
            # below contain the buttons, send, microphone, attachment icon,
            # and images that are attached ... the message in out field should
            # not share horizontal space"): the box on a line of its own, and
            # under it the tools -- the paperclip and the picture it picked at
            # the left, the microphone and Send at the right, where Stop takes
            # Send's place. The order on the page is the order a keyboard
            # reaches them in. The Forge Assistant's panel has drawn its
            # composer this way all along. On a phone the one row could not
            # hold all of it: Send ran off the screen's edge and the box was
            # squeezed to Gradio's 160-pixel floor. ``scale=0``: Gradio writes a
            # column's share of the stage inline, which no rule of the
            # stylesheet's outranks, and at its default the composer took
            # every pixel the transcript did not ask for.
            with gr.Column(scale=0, elem_id=ui.ident("chat", "composer"),
                           elem_classes=ui.classes("composer", "composer-stack")) as composer:
                # One line to start, and it grows as the words wrap, the way a
                # messaging application's box does (2026-12-06: "If i type
                # something that is long the input field should grow as it
                # wraps text"). Gradio grows a box to ``max_lines`` lines of
                # its own 21 pixels whatever the text size, so six held a
                # bigger typing size to four lines: the number here is only
                # Gradio's ceiling, and the real one is the stylesheet's, a
                # share of the workspace's measured height, past which a long
                # message scrolls inside its own box -- the composer stays on
                # screen and the transcript gives way above it. Gradio's own
                # rule for a box declared one line tall is that Enter submits
                # and Shift+Enter breaks the line, which is what a messaging
                # application does -- and the box is bound to ``submit`` as well
                # as to the button below, so the two agree. (Enter was a new line
                # here for the day of 2026-12-07, and sent again at the user's
                # word: "let's restore pressing enter to send. I want to undo
                # that change".) The placeholder is one word, the Forge
                # Assistant's: it said the two keys as well until 2026-12-06,
                # and at a larger typing size or on a phone it wrapped, so an
                # empty box stood two to four lines tall.
                message = gr.Textbox(
                    label=None, lines=1, max_lines=COMPOSER_MAX_LINES, show_label=False,
                    container=False, placeholder="Message…",
                    elem_id=ui.ident("chat", "message"))
                with gr.Row(elem_id=ui.ident("chat", "composer-tools"),
                            elem_classes=ui.classes("composer-tools")):
                    attach = gr.Button("\U0001f4ce", size="sm", scale=0, min_width=44,
                                       elem_id=ui.ident("chat", "attach"),
                                       elem_classes=ui.classes("icon-button"))
                    # A chip beside the paperclip, and nothing at all until there
                    # is a picture in it. It was a full-width drop target above the
                    # composer, opened by the paperclip -- a panel's worth of empty
                    # dashed border to say "no picture yet", on the one surface
                    # that must not grow.
                    #
                    # The paperclip opens the browser's own file picker, which is
                    # what tapping the drop target did anyway; javascript/
                    # llm_studio.js forwards the press to this component's file
                    # input. The Python handler beside it makes the chip visible,
                    # so a browser that never ran the script still gets a target it
                    # can click rather than nothing at all.
                    #
                    # type="pil" and not "filepath": Gradio's filepath preprocess
                    # calls ``processing_utils.save_pil_to_cache`` with a ``name``
                    # argument, and this WebUI replaces that function with an older
                    # one that has no such parameter -- so every filepath image
                    # input in the host raises ``TypeError`` before a handler is
                    # ever reached.
                    # ``sources`` is one, and that is what makes the paperclip
                    # work: with more than one, Gradio draws a chooser and the file
                    # input is not in the DOM until somebody has picked "upload".
                    # A chip this size has room for a picture and nothing else
                    # anyway.
                    #
                    # Shown whenever it holds a picture, as tall as the row's
                    # buttons (2026-12-07: "i want the currently attached image
                    # to always show. It shouldn't have to be revealed by
                    # tapping that attachment button ... i want the buttons and
                    # the image to have the same height"): the visibility this
                    # side writes is what a page whose script never ran goes
                    # by; javascript/llm_studio.js marks the chips it wires, and
                    # for those the stylesheet goes by what the chip holds.
                    attachment = gr.Image(label="Next message", type="pil", visible=False,
                                          sources=["upload"], show_label=False,
                                          show_download_button=False, container=False,
                                          scale=0, min_width=0,
                                          elem_id=ui.ident("chat", "image"),
                                          elem_classes=ui.classes("attachment"))
                    # The thread's earlier pictures that go with the next message
                    # too, in a few quiet words -- "All 17 previous pictures
                    # included" -- where a strip of their thumbnails stood over
                    # the composer, the window's width (2026-12-07: "Images that
                    # are previous in the conversation dont need that wide strip
                    # line. Maybe a very subtle hint somewhere"). Drawn with the
                    # meter from one reading (``_context_now``); a press opens
                    # the Conversation pop-up, where the choice is and Stop
                    # showing puts them out of view.
                    # A class of its own, not the button's: Gradio puts an HTML
                    # block's classes on the block and again on the prose in it.
                    pictures_strip = gr.HTML("", visible=False,
                                             elem_id=ui.ident("chat", "pictures"),
                                             elem_classes=ui.classes("pictures-line"))
                    # Slide right and hold to dictate. Everything it does happens
                    # in the browser -- the gesture, the capture, the encoding -- so
                    # there is no click handler here at all: a Gradio round trip to
                    # start a recording would put a network hop between the gesture
                    # and the microphone opening.
                    # Built and not held: everything it does happens in the
                    # browser, so there is no Python handler to wire it to and
                    # nothing here needs a reference to it afterwards.
                    mc_voice_ui.microphone()
                    # Send and Stop are one control in two states, in one place.
                    # Two components rather than one because a single button cannot
                    # carry two click handlers without both of them firing; only
                    # ever one of them is on screen.
                    send = gr.Button("Send", variant="primary", size="sm", scale=0, min_width=88,
                                     elem_id=ui.ident("chat", "send"))
                    # Hidden, and interactive anyway. Those are two different
                    # questions and building Stop with both answers set to "no" was
                    # the bug: the browser reveals Stop for a Voice-only phase, but
                    # a Gradio button built ``interactive=False`` is rendered
                    # ``disabled``, so what appeared was a Stop that could not be
                    # pressed while the speaker was still talking. Visibility is
                    # shared between Python and the browser; enablement is not
                    # something either of them has a reason to withdraw.
                    stop = gr.Button("Stop", variant="stop", size="sm", scale=0, min_width=88,
                                     visible=False, interactive=True,
                                     elem_id=ui.ident("chat", "stop"))

            # MESSAGE_EDIT_MODE. The composer's space, borrowed: the transcript
            # stays visible above it, which is the whole reason an edit does not
            # open a panel of its own. Laid out as the composer is since
            # 2026-12-06 -- the box on a line of its own, the tools in a row
            # under it -- with Save where Send is and Cancel before it. It is
            # the editor (2026-12-07: "lets remove that edit pop up ... edits
            # take place in the normal prompt input field, and when done
            # editing, whatever was in there before gets returned"): until then
            # the message editor's dialog was drawn over it. The composer is
            # only put out of sight while it shows (``_selection_updates``),
            # never emptied, so its words and picture are there again after
            # Save or Cancel.
            with gr.Column(visible=False, scale=0, elem_id=ui.ident("chat", "edit"),
                           elem_classes=ui.classes("composer", "composer-edit",
                                                   "composer-stack")) as edit_row:
                # Said on the row rather than left to the buttons: a composer
                # that has quietly filled itself with a message from halfway up
                # the transcript is a composer somebody sends by accident. A
                # line over the box, as a messaging application says it, and
                # not in the tools: beside a picture, Cancel and Save, the row
                # was wider than a phone.
                gr.HTML(f'<div class="{ui.PREFIX}-editing">\u270e Editing</div>',
                        elem_classes=ui.classes("editing"))
                # The send box's own: one line to start, growing as the words
                # wrap to the stylesheet's ceiling, at the typing size -- and
                # its keys, Gradio's for a box one line tall: Enter submits,
                # which is Save here (bound below), and Shift+Enter breaks the
                # line. javascript/llm_studio.js gives it the keyboard when the
                # row appears, Ctrl/Cmd+Enter as Save and Escape as Cancel.
                edit_box = gr.Textbox(label="Editing message", lines=1,
                                      max_lines=COMPOSER_MAX_LINES, show_label=False,
                                      container=False, placeholder="Editing this message…",
                                      elem_id=ui.ident("chat", "editor"))
                with gr.Row(elem_id=ui.ident("chat", "edit-tools"),
                            elem_classes=ui.classes("composer-tools")):
                    # The same paperclip and the same chip as the composer, for
                    # the same reason: a message that was sent with a picture
                    # is edited as a whole, so the picture has to be changeable
                    # and removable here rather than only at the moment it was
                    # first attached. Empty for a message that has none, which
                    # is also how one is added to a message that never had one.
                    edit_attach = gr.Button("\U0001f4ce", size="sm", scale=0, min_width=44,
                                            elem_id=ui.ident("chat", "edit-attach"),
                                            elem_classes=ui.classes("icon-button"))
                    edit_image = gr.Image(label="This message", type="pil", visible=False,
                                          sources=["upload"], show_label=False,
                                          show_download_button=False, container=False,
                                          scale=0, min_width=0,
                                          elem_id=ui.ident("chat", "edit-image"),
                                          elem_classes=ui.classes("attachment"))
                    # Named for the browser: javascript/llm_studio.js presses
                    # these for the box's keys and holds a Save made while the
                    # picture uploads.
                    cancel_edit = gr.Button("Cancel", size="sm", scale=0, min_width=80,
                                            elem_id=ui.ident("chat", "edit-cancel"))
                    save_edit = gr.Button("Save", variant="primary", size="sm", scale=0,
                                          min_width=80, elem_id=ui.ident("chat", "edit-save"))

        # -- CONVERSATION_SHEET --------------------------------------------- #
        #
        # The pop-up as screens, one step at a time (2026-12-05: "the views are
        # hard to navigate ... top layer to nest: new thread, system prompt,
        # character, generation settings that are simple not the complicated
        # ones like repeat and penalty"). On top: this thread, the system
        # prompt, who you are talking to, the simple generation settings, and
        # More. Each of the rest is a screen of its own one step down -- every
        # thread, every character, a character's editor, More settings, the
        # model's defaults, and More's six sections, unchanged inside. Which
        # screen shows is the page's (javascript/llm_studio.js keeps the steps
        # and puts ``data-mc-screen`` on the pop-up; the stylesheet shows that
        # screen): a step in or out asks nothing of the server, and every
        # screen is drawn already, by the handlers that keep it current.
        with gr.Column(visible=False, elem_id=ui.ident("chat", "conversation"),
                       elem_classes=ui.classes("sheet", "sheet-screen",
                                               "conversation-sheet")) as conversation_screen:
            with gr.Row(elem_classes=ui.classes("sheet-head", "conversation-head")):
                # Back a step, or -- from the top -- out of the pop-up. The page
                # takes a person's press on a screen below the top for the step
                # back; the press that closes is this button's own handler.
                conversation_back = gr.Button("‹ Chat", size="sm", scale=0, min_width=76,
                                              elem_id=ui.ident("chat", "conversation-back"),
                                              elem_classes=ui.classes("sheet-back"))
                conversation_title = gr.HTML(_screen_title(),
                                             elem_id=ui.ident("chat", "conversation-title"),
                                             elem_classes=ui.classes("conversation-title"))
            # Where a handler sends the pop-up when it is done: a step back
            # after a character is saved, the top after one is deleted. Read by
            # the page, never shown.
            conversation_nav = gr.HTML("", elem_id=ui.ident("chat", "conversation-nav"),
                                       elem_classes=ui.classes("quiet"))
            screen_now = gr.Button("Draw the screen", visible=False,
                                   elem_id=ui.ident("chat", "screen-now"))
            system_now = gr.Button("The system prompt changed", visible=False,
                                   elem_id=ui.ident("chat", "system-now"))
            character_at = gr.Textbox(value="", visible=False, container=False,
                                      elem_id=ui.ident("chat", "character-at"))
            character_now = gr.Button("Talk to a character", visible=False,
                                      elem_id=ui.ident("chat", "character-now"))

            # -- the top ---------------------------------------------------- #
            with gr.Column(elem_id=ui.ident("chat", "screen-top"),
                           elem_classes=ui.classes("screen")):
                # This thread: its title, how long it is, its star and a pencil
                # to rename it; a new thread, and every thread a step in.
                with gr.Column(elem_classes=ui.classes("card", "thread-card")):
                    thread_card = gr.HTML(_thread_card(who, initial_thread),
                                          elem_id=ui.ident("chat", "thread-card"))
                    rename_box = gr.Textbox(label="Title", visible=False, lines=1, max_lines=1,
                                            elem_id=ui.ident("chat", "rename"))
                    with gr.Row(visible=False,
                                elem_classes=ui.classes("card-actions")) as rename_row:
                        cancel_rename = gr.Button("Cancel", size="sm",
                                                  elem_id=ui.ident("chat", "rename-cancel"))
                        save_rename = gr.Button("Save", variant="primary", size="sm",
                                                elem_id=ui.ident("chat", "rename-save"))
                    # The pencil in the card is the page's; it presses this.
                    rename = gr.Button("Rename this thread", visible=False,
                                       elem_id=ui.ident("chat", "rename-start"))
                    with gr.Row(elem_classes=ui.classes("card-actions")):
                        new_thread = gr.Button("+ New thread", size="sm", min_width=0,
                                               elem_id=ui.ident("chat", "new-thread"))
                        gr.Button("All threads ›", size="sm", min_width=0,
                                  elem_id=ui.ident("chat", "go-threads"))
                # The system prompt in force, and the full-window editor --
                # the one place a system prompt changes (2026-12-05: "there is
                # already a full page system prompt editor ... make sure we
                # reuse that whenever we want to edit").
                with gr.Column(elem_classes=ui.classes("card", "system-card")):
                    with gr.Row(elem_classes=ui.classes("card-head")):
                        gr.HTML(_card_title("System prompt"))
                        # The browser's alone: the editor reads and writes
                        # through the assistant's routes itself.
                        system_open = gr.Button("Edit…", size="sm", scale=0, min_width=0,
                                                elem_id=ui.ident("chat", "system-open"),
                                                elem_classes=ui.classes("card-link"))
                    system_card = gr.HTML(_system_card(who, initial_thread),
                                          elem_id=ui.ident("chat", "system-card"))
                # Who you are talking to, every character a step in.
                with gr.Column(elem_classes=ui.classes("card", "character-card")):
                    character_card = gr.HTML(_character_card(who),
                                             elem_id=ui.ident("chat", "character-card"))
                    with gr.Row(elem_classes=ui.classes("card-actions")):
                        edit_character = gr.Button(_edit_label(who), size="sm", min_width=0,
                                                   elem_id=ui.ident("chat", "edit-character"))
                        new_character = gr.Button("+ New character", size="sm", min_width=0,
                                                  elem_id=ui.ident("chat", "new-character"))
                # How this thread's replies are made: its thinking (a model
                # that thinks), the four that change a reply most and its
                # length; the rest a step in, and the model's defaults another.
                generation = {}
                with gr.Column(elem_classes=ui.classes("card", "generation-card")):
                    generation_head = gr.HTML(_generation_head(None),
                                              elem_id=ui.ident("chat", "generation-head"))
                    generation["thinking"] = _thinking_control("thread")
                    for pair in (("temperature", "top_p"), ("top_k", "min_p")):
                        with gr.Row(elem_classes=ui.classes("generation-row")):
                            for key in pair:
                                generation[key] = _generation_control(
                                    mc_llm_generation.BY_KEY[key], "thread")
                    generation["reply_tokens"] = _reply_control("thread")
                    generation_more = gr.HTML(_more_settings_row("thread", None),
                                              elem_id=ui.ident("chat", "generation-more"))
                    with gr.Row(visible=False, elem_classes=ui.classes("generation-bar")) \
                            as generation_bar:
                        generation_bar_line = gr.HTML("", elem_classes=ui.classes("bar-line"))
                        generation_reset = gr.Button("Back to defaults", size="sm", min_width=0,
                                                     elem_id=ui.ident("chat", "generation-reset"))
                        generation_save = gr.Button("Save as defaults", size="sm", min_width=0,
                                                    variant="primary",
                                                    elem_id=ui.ident("chat", "generation-save"))
                # Which of the thread's pictures the model sees (mc_llm_window):
                # the last one, the default, or every one -- and the pictures
                # the ✕ over the composer put out of view, to bring back.
                with gr.Column(elem_classes=ui.classes("card", "pictures-card")):
                    pictures_choice = _pictures_control()
                    pictures_note = gr.HTML("", elem_id=ui.ident("chat", "pictures-note"))
                more_row = gr.HTML(_more_row(who, initial_thread),
                                   elem_id=ui.ident("chat", "more-row"))

            # -- every thread ------------------------------------------------- #
            with gr.Column(elem_id=ui.ident("chat", "screen-threads"),
                           elem_classes=ui.classes("screen")):
                # One line: Gradio draws a box of one line at most as an <input>,
                # with no resize grip in its corner.
                search = gr.Textbox(label="Find a thread", placeholder="Find a thread…",
                                    show_label=False, container=False, lines=1, max_lines=1,
                                    elem_id=ui.ident("chat", "search"))
                # Every starred thread, whoever it is with, there once one is
                # starred; then this character's threads, each with its star.
                # Rows the browser presses (thread_at above) and Python draws.
                with gr.Column(visible=bool(_favourites_of_everyone()),
                               elem_id=ui.ident("chat", "favourites-section"),
                               elem_classes=ui.classes("list-section")) as favourites_section:
                    favourites = gr.HTML(_favourite_rows(who, initial_thread),
                                         elem_id=ui.ident("chat", "favourites"),
                                         elem_classes=ui.classes("favourites-block"))
                threads = gr.HTML(_thread_rows(who, "", initial_thread),
                                  elem_id=ui.ident("chat", "threads"),
                                  elem_classes=ui.classes("threads"))
                # Asks before it deletes: the first press says what goes, Keep
                # or Delete answer it (the page's, ``data-mc-ask``).
                thread_danger = gr.HTML(_thread_danger(who, initial_thread),
                                        elem_id=ui.ident("chat", "thread-danger"))
                with gr.Row(elem_id=ui.ident("chat", "thread-confirm"),
                            elem_classes=ui.classes("danger-confirm")):
                    gr.Button("Keep", size="sm", min_width=0,
                              elem_id=ui.ident("chat", "thread-keep"))
                    delete = gr.Button("Delete", size="sm", variant="stop", min_width=0,
                                       elem_id=ui.ident("chat", "delete-thread"))

            # -- every character ------------------------------------------- #
            with gr.Column(elem_id=ui.ident("chat", "screen-characters"),
                           elem_classes=ui.classes("screen")):
                character_rows = gr.HTML(_character_rows(who),
                                         elem_id=ui.ident("chat", "characters"))
                # Who you are talking to, as Gradio keeps it: the list above
                # chooses through it, and every handler reads it.
                character = gr.Dropdown(
                    label="Talking to", choices=_character_choices(),
                    value=who or None, interactive=True, min_width=0,
                    elem_id=ui.ident("chat", "who"), elem_classes=ui.classes("quiet"))
                with gr.Column(elem_classes=ui.classes("list-actions")):
                    new_character_too = gr.Button(
                        "+ New character", size="sm", min_width=0,
                        elem_id=ui.ident("chat", "new-character-list"))
                    import_card = gr.UploadButton(
                        "Import a character card…", size="sm", min_width=0,
                        file_types=[".json", ".yaml", ".yml", ".png"], file_count="single",
                        elem_id=ui.ident("chat", "import"))
                    refresh_characters = gr.Button(
                        "Reload character files", size="sm", min_width=0,
                        elem_id=ui.ident("chat", "refresh-characters"))

            # -- a character's editor ----------------------------------------- #
            #
            # Which character the editor is *bound to* is this State and never
            # the drop-down. They are the same name while an existing character
            # is being edited and deliberately different while a new one is
            # being written, and reading the drop-down for it is what made New
            # behave as Rename. See the note above ``_open_character``.
            editing = gr.State(NOT_EDITING)
            with gr.Column(elem_id=ui.ident("chat", "screen-character"),
                           elem_classes=ui.classes("screen")):
                with gr.Row(elem_classes=ui.classes("identity")):
                    # Beside the character file as ``<name>.png``, which is
                    # where oobabooga keeps one and where importing a card
                    # already writes it.
                    character_face = gr.Image(label="Picture", type="pil", sources=["upload"],
                                              height=96, width=96, show_download_button=False,
                                              scale=0, min_width=112,
                                              elem_id=ui.ident("chat", "character-face"),
                                              elem_classes=ui.classes("face"))
                    name = gr.Textbox(label="Name", scale=1, min_width=160,
                                      elem_id=ui.ident("chat", "name"))
                # Greeting and Context a tap away in the shared sheet's large
                # box, the system prompt in its own editor: rows the page
                # presses, over boxes it writes (never shown).
                character_texts = gr.HTML(_character_texts(NOT_EDITING, "", "", ""),
                                          elem_id=ui.ident("chat", "character-texts"))
                greeting = gr.Textbox(label="Greeting", lines=4,
                                      elem_id=GREETING_BOX,
                                      elem_classes=ui.classes("long-box"))
                context = gr.Textbox(label="Context", lines=8,
                                     placeholder="Who the character is.",
                                     elem_id=CONTEXT_BOX,
                                     elem_classes=ui.classes("long-box"))
                # Which voice reads this character aloud, and how. Built by the
                # voice module so the compact list here and the full one in
                # Settings cannot drift apart -- see mc_voice_ui.character_panel.
                character_voice = mc_voice_ui.character_panel()
                with gr.Row(elem_classes=ui.classes("editor-actions")):
                    close_editor = gr.Button("Cancel", size="sm", min_width=0,
                                             elem_id=ui.ident("chat", "editor-cancel"))
                    save_character = gr.Button("Save character", variant="primary", size="sm",
                                               min_width=0,
                                               elem_id=ui.ident("chat", "save-character"))
                with gr.Column(visible=False, elem_id=ui.ident("chat", "character-danger"),
                               elem_classes=ui.classes("danger-block")) as character_danger:
                    character_danger_text = gr.HTML(_character_danger(NOT_EDITING),
                                                    elem_id=ui.ident("chat",
                                                                     "character-danger-text"))
                    with gr.Row(elem_id=ui.ident("chat", "character-confirm"),
                                elem_classes=ui.classes("danger-confirm")):
                        gr.Button("Keep", size="sm", min_width=0,
                                  elem_id=ui.ident("chat", "character-keep"))
                        delete_character = gr.Button("Delete", size="sm", variant="stop",
                                                     min_width=0,
                                                     elem_id=ui.ident("chat", "delete-character"))

            # -- More settings, for the thread and for the defaults -------------- #
            with gr.Column(elem_id=ui.ident("chat", "screen-generation-more"),
                           elem_classes=ui.classes("screen")):
                more = _more_settings("thread")
                with gr.Row(visible=False, elem_classes=ui.classes("generation-bar")) \
                        as more_bar:
                    more_bar_line = gr.HTML("", elem_classes=ui.classes("bar-line"))
                    more_reset = gr.Button("Back to defaults", size="sm", min_width=0,
                                           elem_id=ui.ident("chat", "more-reset"))
                    more_save = gr.Button("Save as defaults", size="sm", min_width=0,
                                          variant="primary",
                                          elem_id=ui.ident("chat", "more-save"))
            # The model's defaults (2026-12-05: "1. per model 2. 512"): what a
            # new thread starts from, and a thread uses for every setting it
            # has not changed; its recommended values until changed here.
            with gr.Column(elem_id=ui.ident("chat", "screen-defaults"),
                           elem_classes=ui.classes("screen")):
                defaults = {}
                defaults_model = gr.Dropdown(label="Model", choices=[], value=None,
                                             interactive=True, min_width=0,
                                             elem_id=ui.ident("chat", "defaults-model"))
                defaults_model.do_not_save_to_config = True
                defaults["thinking"] = _thinking_control("defaults")
                defaults_line = gr.HTML("", elem_id=ui.ident("chat", "defaults-line"))
                for pair in (("temperature", "top_p"), ("top_k", "min_p")):
                    with gr.Row(elem_classes=ui.classes("generation-row")):
                        for key in pair:
                            defaults[key] = _generation_control(
                                mc_llm_generation.BY_KEY[key], "defaults")
                defaults["reply_tokens"] = _reply_control("defaults")
                defaults_more_row = gr.HTML(_more_settings_row("defaults", None),
                                            elem_id=ui.ident("chat", "defaults-more"))
                with gr.Row(visible=False, elem_classes=ui.classes("generation-bar")) \
                        as defaults_bar:
                    defaults_bar_line = gr.HTML("", elem_classes=ui.classes("bar-line"))
                    defaults_reset = gr.Button("Back to recommended", size="sm", min_width=0,
                                               elem_id=ui.ident("chat", "defaults-reset"))
                defaults_foot = gr.HTML("", elem_id=ui.ident("chat", "defaults-foot"))
            with gr.Column(elem_id=ui.ident("chat", "screen-defaults-more"),
                           elem_classes=ui.classes("screen")):
                defaults_more = _more_settings("defaults")
                with gr.Row(visible=False, elem_classes=ui.classes("generation-bar")) \
                        as defaults_more_bar:
                    defaults_more_line = gr.HTML("", elem_classes=ui.classes("bar-line"))
                    defaults_more_reset = gr.Button("Back to recommended", size="sm",
                                                    min_width=0,
                                                    elem_id=ui.ident("chat",
                                                                     "defaults-more-reset"))

            # -- More, and its six sections ------------------------------------ #
            with gr.Column(elem_id=ui.ident("chat", "screen-more"),
                           elem_classes=ui.classes("screen")):
                more_rows = gr.HTML(_more_rows(who, initial_thread),
                                    elem_id=ui.ident("chat", "more-rows"))
            # The thread's emotion, from a shared list.
            with gr.Column(elem_id=ui.ident("chat", "screen-emotion"),
                           elem_classes=ui.classes("screen")):
                emotion_section = gr.HTML(_section_status(_emotion_label(who, initial_thread)),
                                          elem_id=ui.ident("chat", "emotion"))
                emotion_list = gr.HTML(_emotion_rows(who, getattr(opened, "identifier", "")))
                with gr.Row(elem_classes=ui.classes("emotion-add")):
                    emotion_new = gr.Textbox(label=None, show_label=False, container=False,
                                             lines=1, max_lines=1, scale=1,
                                             placeholder="*I am so nervous*",
                                             elem_id=ui.ident("chat", "emotion-new"))
                    emotion_add = gr.Button("Add", size="sm", scale=0, min_width=64)
            # The words the next reply starts with (mc_llm_start_with), for one
            # reply: Set keeps them, the reply that starts from them spends them.
            with gr.Column(elem_id=ui.ident("chat", "screen-start"),
                           elem_classes=ui.classes("screen")):
                start_section = gr.HTML(
                    _section_status(_start_label(who, initial_thread), "Not set"),
                    elem_id=ui.ident("chat", "start"))
                start_text = gr.Textbox(value=_start_of(who, getattr(opened, "identifier", "")),
                                        label=None, show_label=False, container=False,
                                        lines=1, max_lines=4, placeholder="The color is blue",
                                        elem_id=ui.ident("chat", "start-text"))
                with gr.Row(elem_classes=ui.classes("start-actions")):
                    start_clear = gr.Button("Clear", size="sm", scale=0, min_width=72,
                                            elem_id=ui.ident("chat", "start-clear"))
                    start_set = gr.Button("Set", size="sm", scale=0, min_width=72,
                                          variant="primary",
                                          elem_id=ui.ident("chat", "start-set"))
            # The thread's context window (mc_llm_window, mc_llm_compact): how
            # full it is; Trim keeps the latest messages and leaves the older
            # ones out, Compact has the model summarize them into a hidden
            # summary sent in their place, Clear puts it back. Between whole
            # messages, never into the last exchange.
            initial_reading = _context_reading(who, initial_thread)
            with gr.Column(elem_id=ui.ident("chat", "screen-context"),
                           elem_classes=ui.classes("screen")):
                context_section = gr.HTML(_section_status(_context_label(initial_reading), "",
                                                          on=False),
                                          elem_id=ui.ident("chat", "context-section"))
                context_info = gr.HTML(_context_info(initial_reading),
                                       elem_id=ui.ident("chat", "context-info"))
                context_keep = gr.Slider(**_keep_slider(initial_reading),
                                         label="Keep the latest (tokens)",
                                         elem_id=ui.ident("chat", "context-keep"))
                context_length = gr.Slider(
                    minimum=mc_llm_compact.SUMMARY_MIN, maximum=mc_llm_compact.SUMMARY_MAX,
                    step=50, value=mc_llm_compact.SUMMARY_DEFAULT,
                    label="Summary length (tokens)", info="For Compact",
                    elem_id=ui.ident("chat", "context-length"))
                with gr.Row(elem_classes=ui.classes("context-actions")):
                    context_trim = gr.Button("Trim", size="sm", scale=0, min_width=72,
                                             elem_id=ui.ident("chat", "context-trim"))
                    context_compact = gr.Button("Compact", size="sm", scale=0, min_width=88,
                                                variant="primary",
                                                elem_id=ui.ident("chat", "context-compact"))
                    context_clear = gr.Button("Clear", size="sm", scale=0, min_width=72,
                                              elem_id=ui.ident("chat", "context-clear"))
                    context_cancel = gr.Button("Cancel compacting", size="sm", scale=0,
                                               min_width=72, visible=False,
                                               elem_id=ui.ident("chat", "context-cancel"))
                context_summary = gr.Textbox(**_summary_box(initial_reading),
                                             label="Summary sent in place of the older "
                                                   "messages", interactive=False, lines=4,
                                             max_lines=12,
                                             elem_id=ui.ident("chat", "context-summary"))
            # Words this thread's replies lean towards, two ways, and the
            # model's control vector (mc_llm_injection, mc_llm_control_vector).
            # The words are a tap away in the shared sheet's large box.
            initial_injection = _injection_record(who, initial_thread)
            initial_vector = _vector_view()
            with gr.Column(elem_id=ui.ident("chat", "screen-injection"),
                           elem_classes=ui.classes("screen")):
                injection_section = gr.HTML(
                    _section_status(_injection_label(who, initial_thread)),
                    elem_id=ui.ident("chat", "injection"))
                injection_words_row = gr.HTML(_words_row(initial_injection.words),
                                              elem_id=ui.ident("chat", "injection-words-row"))
                injection_words = gr.Textbox(
                    value=initial_injection.words, label="Words", lines=4, max_lines=12,
                    placeholder="rain +2\nlantern\ntapestry -4\ndelve ban",
                    info="One a line. A strength after a word: +2 if none, -4 to make it "
                         "rarer, ban to never use it.",
                    elem_id=ui.ident("chat", "injection-words"),
                    elem_classes=ui.classes("long-box"))
                with gr.Row(elem_classes=ui.classes("injection-switches")):
                    injection_odds = gr.Checkbox(
                        value=initial_injection.odds, label="Weigh the odds",
                        info="The model never sees the list: its words just come up more often.",
                        elem_id=ui.ident("chat", "injection-odds"))
                    injection_prompt = gr.Checkbox(
                        value=initial_injection.prompt, label="Tell the model",
                        info="A note at the end of its system prompt, read again at once.",
                        elem_id=ui.ident("chat", "injection-prompt"))
                with gr.Row(elem_classes=ui.classes("injection-actions")):
                    injection_save = gr.Button("Save words", size="sm", scale=0, min_width=104,
                                               variant="primary",
                                               elem_id=ui.ident("chat", "injection-save"))
                injection_read = gr.HTML(_injection_read(who, initial_thread),
                                         elem_id=ui.ident("chat", "injection-read"))
                gr.Markdown("##### Control vector", elem_classes=ui.classes("sheet-label"))
                vector_choice = gr.Dropdown(**_vector_choices(initial_vector), label="Vector",
                                            elem_id=ui.ident("chat", "vector-choice"))
                vector_strength = gr.Slider(
                    minimum=-mc_llm_control_vector.STRENGTH_LIMIT,
                    maximum=mc_llm_control_vector.STRENGTH_LIMIT, step=0.05,
                    value=initial_vector.get("strength", mc_llm_control_vector.DEFAULT_STRENGTH),
                    label="Strength", info="Negative pushes the other way.",
                    elem_id=ui.ident("chat", "vector-strength"))
                with gr.Row(elem_classes=ui.classes("vector-layers")):
                    vector_first = gr.Slider(**_layer_slider(initial_vector, "first_layer"),
                                             label="From layer",
                                             elem_id=ui.ident("chat", "vector-first"))
                    vector_last = gr.Slider(**_layer_slider(initial_vector, "last_layer"),
                                            label="To layer",
                                            elem_id=ui.ident("chat", "vector-last"))
                with gr.Row(elem_classes=ui.classes("vector-actions")):
                    vector_add = gr.UploadButton("Add a vector file…", size="sm", scale=0,
                                                 min_width=150, file_types=[".gguf"],
                                                 file_count="single",
                                                 elem_id=ui.ident("chat", "vector-add"))
                    vector_apply = gr.Button("Apply", size="sm", scale=0, min_width=88,
                                             variant="primary",
                                             elem_id=ui.ident("chat", "vector-apply"))
                vector_state = gr.HTML(_vector_said(initial_vector),
                                       elem_id=ui.ident("chat", "vector-state"))
                for control in (injection_words, injection_odds, injection_prompt, vector_choice,
                                vector_strength, vector_first, vector_last):
                    control.do_not_save_to_config = True
            # Voice: what is ready, and its two switches (mc_voice_ui.section).
            with gr.Column(elem_id=ui.ident("chat", "screen-voice"),
                           elem_classes=ui.classes("screen")):
                voice = mc_voice_ui.section()
            # You: your name, your picture, and about you a tap away in the
            # shared sheet's large box.
            with gr.Column(elem_id=ui.ident("chat", "screen-you"),
                           elem_classes=ui.classes("screen")):
                persona_name = gr.Textbox(label="Your name", value=initial_persona.name,
                                          elem_id=ui.ident("chat", "persona-name"))
                persona_face = gr.Image(label="Your picture", type="pil", sources=["upload"],
                                        height=96, width=96, show_download_button=False,
                                        value=_face_value(_persona_face()),
                                        elem_id=ui.ident("chat", "persona-face"),
                                        elem_classes=ui.classes("face"))
                persona_row = gr.HTML(_about_row(initial_persona.description),
                                      elem_id=ui.ident("chat", "persona-about-row"))
                persona_description = gr.Textbox(label="About you", lines=4,
                                                 value=initial_persona.description,
                                                 elem_id=ui.ident("chat", "persona-about"),
                                                 elem_classes=ui.classes("long-box"))
                save_persona = gr.Button("Save", variant="primary", size="sm",
                                         elem_id=ui.ident("chat", "persona-save"))

        # Two hidden boxes rather than a component with a value anybody can
        # read: one carries this process's page token into the page, and the
        # other carries an opaque one-shot handle to a reply that has finished.
        # Neither ever holds a transcript or a reply.
        voice_plumbing = mc_voice_ui.plumbing()

    # -- wiring ----------------------------------------------------------- #
    #
    # Everything that changes what the transcript is goes through one output
    # list, so a handler cannot leave the transcript, the position map, the
    # header and the editor describing four different conversations.

    selection = {"edit": edit_row, "edit_box": edit_box, "edit_image": edit_image,
                 "composer": composer, "editing": edit_open}
    view = ([transcript, positions, selected, status, header]
            + [selection[key] for key in SELECTION_ORDER] + [revision_state])
    # Two more outputs than V1, and both are hidden values rather than
    # visibilities: the opaque id of the reply being spoken, and Python's half
    # of "is the composer busy". Appended at the end so every existing yield
    # keeps its meaning -- see :data:`LLM_RUNNING`.
    streamed = {"operation": cancellation, "transcript": transcript, "positions": positions,
                "composer": message, "attachment": attachment, "status": status,
                "send": send, "stop": stop, "speech_turn": voice_plumbing["turn"],
                "run_state": voice_plumbing["run_state"], "revision": revision_state}
    stream = [streamed[name] for name in STREAM_ORDER]
    # The thread's Generation card and its More settings, in THREAD_DRAWN
    # order: what ``_generation_view`` answers. The model's defaults and their
    # More settings, in DEFAULTS_DRAWN order: what ``_defaults_view`` answers.
    thread_parts = dict(generation, head=generation_head, more_row=generation_more,
                        bar=generation_bar, bar_line=generation_bar_line, more_bar=more_bar,
                        more_bar_line=more_bar_line, **more)
    generation_drawn = [thread_parts[key] for key in THREAD_DRAWN]
    defaults_parts = dict(defaults, model=defaults_model, line=defaults_line,
                          more_row=defaults_more_row, bar=defaults_bar,
                          bar_line=defaults_bar_line, foot=defaults_foot,
                          more_bar=defaults_more_bar, more_bar_line=defaults_more_line,
                          **defaults_more)
    defaults_drawn = [defaults_parts[key] for key in DEFAULTS_DRAWN]
    # The cards on top and the lists a step in: what ``_conversation_cards``
    # answers, as the pop-up opens and whenever the page steps back to them.
    cards = [thread_card, system_card, character_card, edit_character, more_row, more_rows,
             character_rows, thread_danger, pictures_choice, pictures_note, favourites_section]
    # The Context section and the meter: what ``_context_view`` answers.
    context_drawn = [context_section, context_info, context_keep, context_summary,
                     context_cancel, context_meter]
    # The Injection section: what ``_injection_view`` answers.
    injection_drawn = [injection_section, injection_words, injection_odds, injection_prompt,
                       injection_read, vector_choice, vector_strength, vector_first,
                       vector_last, vector_state, injection_words_row]
    # The State first, then one visibility per surface: the order
    # :func:`_screens` answers in. The tail is the surfaces this panel does not
    # own and closes anyway -- see :mod:`mc_llm_overlays`. It is built from the
    # registry rather than listed, because what is in it depends on what the
    # shell managed to build.
    mc_llm_overlays.register("conversation", conversation_screen)
    mc_llm_overlays.register_state(OVERLAY_OWNER, surface)
    screens = _screen_outputs(surface)

    # -- getting about ---------------------------------------------------- #

    # The workspace chooser is the shell's, so all this panel does is get its
    # own surfaces out of the way; the shell adds the second handler that opens
    # it. Two handlers on one button, which is what makes one control mean the
    # same thing in Conversation as it does in every other mode.
    menu.click(fn=_close_screens, outputs=screens, queue=False)
    conversation_back.click(fn=_close_screens, outputs=screens, queue=False)

    # The one button opens the one pop-up, and each part of it is drawn again
    # from what is stored by a handler of its own on the same press -- the
    # cards and lists, the generation settings and the model's defaults, More's
    # sections, Voice's switches, you -- so what it shows is what is in force,
    # whatever the other window, Setup or Settings changed meanwhile.
    emotions_drawn = [emotion_list, emotion_section, header]
    starts_drawn = [start_section, start_text, header]
    voice_drawn = [voice[name] for name in mc_voice_ui.SECTION_VALUES]
    persona_drawn = [persona_name, persona_description, persona_face, persona_row]
    to_conversation.click(fn=_open_conversation, inputs=[character, thread_state, search],
                          outputs=screens + [threads, favourites, character], queue=False)
    to_conversation.click(fn=_conversation_cards, inputs=[character, thread_state],
                          outputs=cards, queue=False)
    to_conversation.click(fn=_generation_view, inputs=[character, thread_state],
                          outputs=generation_drawn, queue=False)
    to_conversation.click(fn=_defaults_view, outputs=defaults_drawn, queue=False)
    to_conversation.click(fn=_context_view, inputs=[character, thread_state],
                          outputs=context_drawn, queue=False)
    to_conversation.click(fn=_injection_view, inputs=[character, thread_state],
                          outputs=injection_drawn, queue=False)
    to_conversation.click(fn=_emotion_view, inputs=[character, thread_state],
                          outputs=emotions_drawn, queue=False)
    to_conversation.click(fn=_start_view, inputs=[character, thread_state],
                          outputs=starts_drawn, queue=False)
    to_conversation.click(fn=mc_voice_ui.section_values, outputs=voice_drawn, queue=False)
    # Voice is a screen of its own now: its section open on it.
    to_conversation.click(fn=lambda: gr.update(open=True), outputs=[voice["section"]],
                          queue=False)
    to_conversation.click(fn=_persona_view, outputs=persona_drawn, queue=False)
    # A step back to the top or to More draws them again: what a screen below
    # changed -- a star, a rename, an emotion, a character saved -- shows there.
    screen_now.click(fn=_conversation_cards, inputs=[character, thread_state],
                     outputs=cards, queue=False, show_progress="hidden")
    # The full-window editor saved or restored a system prompt (the page hears
    # it: javascript/forge_assistant_system.js).
    system_now.click(fn=_system_views,
                     inputs=[character, thread_state, editing, name, greeting, context],
                     outputs=[system_card, character_texts], queue=False,
                     show_progress="hidden")
    system_open.click(fn=None, inputs=[character], js=OPEN_SYSTEM_EDITOR)

    # -- the thread's emotion ---------------------------------------------- #
    #
    # The rows, the section's status and the bar's heading (whose mark fills
    # the Conversation chip's dot) are drawn again together, so they never
    # disagree about which line is on.
    #
    # A change of emotion is a new end to the thread's system prompt, and the
    # conversation is read again under it in the background at once
    # (mc_llm_cache_update): the status line says so quietly until it is done,
    # as it does after a run.
    # No progress of Gradio's own while the answer is on its way: its spinner
    # would stand out of the one-line status over the rows, now that style.css
    # keeps that status its own height while it waits.
    chosen = emotion_now.click(fn=_emotion_pressed, inputs=[character, thread_state, emotion_at],
                               outputs=emotions_drawn + [status], queue=False,
                               show_progress="hidden")
    chosen.then(fn=_cache_status, inputs=[character, thread_state], outputs=[status],
                show_progress="hidden")
    for event in (emotion_add.click, emotion_new.submit):
        added = event(fn=_emotion_added, inputs=[character, thread_state, emotion_new],
                      outputs=emotions_drawn + [status, emotion_new], queue=False,
                      show_progress="hidden")
        added.then(fn=_cache_status, inputs=[character, thread_state], outputs=[status],
                   show_progress="hidden")
    # -- the start of the next reply --------------------------------------- #
    # Set, or Enter in its box (one line tall, so Gradio's Enter submits and
    # Shift+Enter keeps a line break in the start).
    for event in (start_set.click, start_text.submit):
        event(fn=_start_written, inputs=[character, thread_state, start_text],
              outputs=starts_drawn + [status], queue=False)
    start_clear.click(fn=lambda who, identifier: _start_written(who, identifier, ""),
                      inputs=[character, thread_state], outputs=starts_drawn + [status],
                      queue=False)

    # -- the thread's generation settings ----------------------------------- #
    #
    # Each control keeps what it says for the open thread the moment it moves
    # (``input``: a person moving it, never the server drawing it) and again as
    # it is let go (``release``, a slider's), so the value kept is the last one
    # whichever request lands last. A value put back to what the thread would
    # have anyway is the thread's own no longer. A change of thinking, or of
    # keeping earlier thinking, changes the front of every later prompt, and
    # the conversation is read again in the background, as for an emotion.
    for key in GENERATION_CHOSEN:
        control = thread_parts[key]
        keep = _generation_chosen(key)
        for event in _chosen_events(control):
            done = event(fn=keep, inputs=[character, thread_state, control],
                         outputs=generation_drawn + [status], queue=False,
                         show_progress="hidden", trigger_mode=CHOSEN_TRIGGER)
            if key in REREAD_KEYS:
                done.then(fn=_cache_status, inputs=[character, thread_state],
                          outputs=[status], show_progress="hidden")
    for button in (generation_reset, more_reset):
        reset = button.click(fn=_generation_reset, inputs=[character, thread_state],
                             outputs=generation_drawn + [status], queue=False)
        reset.then(fn=_cache_status, inputs=[character, thread_state], outputs=[status],
                   show_progress="hidden")
    for button in (generation_save, more_save):
        made_defaults = button.click(fn=_generation_saved, inputs=[character, thread_state],
                                     outputs=generation_drawn + [status], queue=False)
        made_defaults.then(fn=_defaults_view, outputs=defaults_drawn, queue=False)

    # -- the model's defaults ------------------------------------------------ #
    defaults_model.input(fn=_defaults_view, inputs=[defaults_model], outputs=defaults_drawn,
                         queue=False)
    for key in GENERATION_CHOSEN:
        control = defaults_parts[key]
        keep = _defaults_chosen(key)
        for event in _chosen_events(control):
            kept = event(fn=keep, inputs=[character, thread_state, defaults_model, control],
                         outputs=defaults_drawn + [status], queue=False,
                         show_progress="hidden", trigger_mode=CHOSEN_TRIGGER)
            # The thread follows its defaults for every setting it has not
            # changed, and is read again when its prompt's front moved.
            kept.then(fn=_generation_view, inputs=[character, thread_state],
                      outputs=generation_drawn, queue=False, show_progress="hidden")
            if key in REREAD_KEYS:
                kept.then(fn=_cache_status, inputs=[character, thread_state],
                          outputs=[status], show_progress="hidden")
    for button in (defaults_reset, defaults_more_reset):
        back = button.click(fn=_defaults_reset,
                            inputs=[character, thread_state, defaults_model],
                            outputs=defaults_drawn + [status], queue=False)
        back.then(fn=_generation_view, inputs=[character, thread_state],
                  outputs=generation_drawn, queue=False)
        back.then(fn=_cache_status, inputs=[character, thread_state], outputs=[status],
                  show_progress="hidden")

    # -- the thread's injected words, and the model's control vector ---------- #
    #
    # Save keeps the box; a switch keeps the box with it, so what was typed is
    # never lost to a press. A change of what the system prompt says reads the
    # conversation again in the background, said quietly on the status line as
    # the emotion's is. The vector is kept on Apply, which starts the model
    # again with it as soon as nothing is being written.
    injection_inputs = [character, thread_state, injection_words, injection_odds,
                        injection_prompt]
    saved = injection_save.click(fn=_injection_saved, inputs=injection_inputs,
                                 outputs=injection_drawn + [status], queue=False)
    saved.then(fn=_cache_status, inputs=[character, thread_state], outputs=[status],
               show_progress="hidden")
    for control in (injection_odds, injection_prompt):
        switched_way = control.input(fn=_injection_saved, inputs=injection_inputs,
                                     outputs=injection_drawn + [status], queue=False)
        switched_way.then(fn=_cache_status, inputs=[character, thread_state],
                          outputs=[status], show_progress="hidden")
    injection_words.change(fn=_words_row, inputs=[injection_words],
                           outputs=[injection_words_row], queue=False, show_progress="hidden")
    vector_apply.click(fn=_vector_applied,
                       inputs=[character, thread_state, vector_choice, vector_strength,
                               vector_first, vector_last],
                       outputs=injection_drawn + [status], queue=False)
    vector_add.upload(fn=_vector_added, inputs=[character, thread_state, vector_add],
                      outputs=injection_drawn + [status], queue=False)

    # -- the thread's context window ----------------------------------------- #
    #
    # The meter is asked for again by the page whenever the status line changes
    # (javascript/llm_studio.js); the section's actions draw it themselves.
    # Compact follows the summary being written until it is done, on the
    # status line, and draws the section again after it.
    context_now.click(fn=_context_now, inputs=[character, thread_state],
                      outputs=[context_meter, pictures_strip], queue=False,
                      show_progress="hidden")
    context_trim.click(fn=_context_trim, inputs=[character, thread_state, context_keep],
                       outputs=context_drawn + [status], queue=False)
    context_clear.click(fn=_context_clear, inputs=[character, thread_state, context_keep],
                        outputs=context_drawn + [status], queue=False)
    context_cancel.click(fn=_context_cancel, inputs=[character, thread_state, context_keep],
                         outputs=context_drawn + [status], queue=False)
    compacted = context_compact.click(
        fn=_context_compact, inputs=[character, thread_state, context_keep, context_length],
        outputs=context_drawn + [status], show_progress="hidden")

    # -- the pictures the model sees ----------------------------------------- #
    #
    # The choice is the person's alone (``input``, never a redraw's change),
    # and the latest of a quick to-and-fro is the one kept; the note's Stop
    # showing and Show again are hidden buttons the page presses. Each draws
    # the note, the meter and the tools row's hint again from the answer's
    # reading.
    pictures_drawn = [pictures_note, context_meter, pictures_strip, status]
    pictures_choice.input(fn=_pictures_chosen,
                          inputs=[character, thread_state, pictures_choice],
                          outputs=pictures_drawn, queue=False, trigger_mode="always_last",
                          show_progress="hidden")
    pictures_unsee.click(fn=_pictures_unseen, inputs=[character, thread_state],
                         outputs=pictures_drawn, queue=False, show_progress="hidden")
    pictures_all.click(fn=_pictures_back, inputs=[character, thread_state],
                       outputs=pictures_drawn, queue=False, show_progress="hidden")
    for done in (compacted,):
        done.then(fn=_cache_status, inputs=[character, thread_state], outputs=[status],
                  show_progress="hidden")

    # -- voice ------------------------------------------------------------- #
    #
    # The two switches are Forge settings and are written the moment they are
    # tapped, so the pop-up and Settings -> Voice Chat are two views of one
    # value rather than two values that have to be kept in step.
    #
    # ``input`` and not ``change``: ``change`` also fires when the server puts
    # a value in, and opening the pop-up puts both stored values in. Listening
    # to it would write the settings file every time somebody looked.
    voice["auto_send"].input(fn=mc_voice_ui.set_auto_send, inputs=[voice["auto_send"]],
                             outputs=[voice["auto_send"]], queue=False)
    voice["auto_speak"].input(fn=mc_voice_ui.set_auto_speak, inputs=[voice["auto_speak"]],
                              outputs=[voice["auto_speak"]], queue=False)

    # -- threads ---------------------------------------------------------- #
    #
    # Favourites and the character's threads are rows Python draws and the
    # browser presses: a row opens its thread, its star keeps it at the top
    # (javascript/llm_studio.js nominates into ``thread_at`` and presses
    # ``thread_now``). The Thread card's star is one of them. A favourite with
    # another character is opened by remembering it and choosing that
    # character, whose own change handler below opens the thread remembered
    # for it (:func:`_select_character`).
    pressed = thread_now.click(fn=_thread_pressed,
                               inputs=[character, thread_at, search, message, thread_state],
                               outputs=([threads, favourites, character, thread_state, message]
                                        + view + screens), queue=False)
    pressed.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                 queue=False)
    pressed.then(fn=_generation_view, inputs=[character, thread_state],
                 outputs=generation_drawn, queue=False)
    pressed.then(fn=_context_view, inputs=[character, thread_state], outputs=context_drawn,
                 queue=False)
    pressed.then(fn=_injection_view, inputs=[character, thread_state],
                 outputs=injection_drawn, queue=False)
    search.change(fn=_thread_rows, inputs=[character, search, thread_state],
                  outputs=[threads], queue=False)
    made = new_thread.click(fn=_new_thread, inputs=[character, search],
                            outputs=[threads, thread_state] + view + screens, queue=False)
    made.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
              queue=False)
    made.then(fn=_generation_view, inputs=[character, thread_state], outputs=generation_drawn,
              queue=False)
    made.then(fn=_context_view, inputs=[character, thread_state], outputs=context_drawn,
              queue=False)
    made.then(fn=_injection_view, inputs=[character, thread_state], outputs=injection_drawn,
              queue=False)
    removed = delete.click(fn=_delete_thread,
                           inputs=[character, thread_state, search, revision_state],
                           outputs=[threads, thread_state] + view, queue=False)
    # The pop-up stays open over a delete: what it shows of the thread that is
    # open now -- its card, a star, its emotion, its start -- is drawn again.
    removed.then(fn=_favourite_rows, inputs=[character, thread_state], outputs=[favourites],
                 queue=False)
    removed.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                 queue=False)
    removed.then(fn=_generation_view, inputs=[character, thread_state],
                 outputs=generation_drawn, queue=False)
    removed.then(fn=_context_view, inputs=[character, thread_state], outputs=context_drawn,
                 queue=False)
    removed.then(fn=_injection_view, inputs=[character, thread_state],
                 outputs=injection_drawn, queue=False)
    removed.then(fn=_emotion_view, inputs=[character, thread_state], outputs=emotions_drawn,
                 queue=False)
    removed.then(fn=_start_view, inputs=[character, thread_state], outputs=starts_drawn,
                 queue=False)

    rename.click(fn=_start_rename, inputs=[character, thread_state],
                 outputs=[rename_box, rename_row], queue=False)
    cancel_rename.click(fn=lambda: (gr.update(value="", visible=False), gr.update(visible=False)),
                        outputs=[rename_box, rename_row], queue=False)
    for control in (rename_box.submit, save_rename.click):
        renamed = control(fn=_rename_thread,
                          inputs=[character, thread_state, rename_box, search, revision_state],
                          outputs=[threads, rename_box, rename_row, status, header], queue=False)
        renamed.then(fn=_favourite_rows, inputs=[character, thread_state],
                     outputs=[favourites], queue=False)
        renamed.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                     queue=False)

    # -- the character and the persona ------------------------------------ #

    # The voice controls, in the order ``_editor_fields`` answers in. Held as a
    # list of its own so the two places that build an editor state -- the fields
    # and the closed-editor no-op -- agree about how many there are.
    voice_fields = ([character_voice["chosen"], character_voice["custom"],
                     character_voice["delivery"]] + character_voice["sliders"])

    # One output list for every handler that touches the editor, in the order
    # ``_editor_fields`` answers in, so none of them can leave the boxes and
    # the character being written to describing different characters.
    editor_core = ([character_texts, editing, name, context, greeting, save_character,
                    character_danger, character_danger_text, character_face] + voice_fields)
    editor = editor_core + [status]

    # A row of the character list, pressed: who you are talking to becomes
    # that character, whose change handler below opens its thread.
    character_now.click(fn=_character_pressed, inputs=[character, character_at],
                        outputs=[character], queue=False)
    switched = character.change(fn=_select_character, inputs=[character, search, message],
                                outputs=[threads, thread_state, message] + view + editor_core,
                                queue=False)
    switched.then(fn=_faces_update, inputs=[character], outputs=[transcript], queue=False)
    # Chosen in the pop-up, which stays open: its lists, its cards, and the
    # sections of the thread the change opened are drawn again.
    switched.then(fn=_favourite_rows, inputs=[character, thread_state], outputs=[favourites],
                  queue=False)
    switched.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                  queue=False)
    switched.then(fn=_emotion_view, inputs=[character, thread_state], outputs=emotions_drawn,
                  queue=False)
    switched.then(fn=_start_view, inputs=[character, thread_state], outputs=starts_drawn,
                  queue=False)
    switched.then(fn=_generation_view, inputs=[character, thread_state],
                  outputs=generation_drawn, queue=False)
    switched.then(fn=_context_view, inputs=[character, thread_state], outputs=context_drawn,
                  queue=False)
    switched.then(fn=_injection_view, inputs=[character, thread_state],
                  outputs=injection_drawn, queue=False)
    edit_character.click(fn=_open_character, inputs=[character], outputs=editor, queue=False)
    for button in (new_character, new_character_too):
        button.click(fn=_new_character, outputs=editor, queue=False)
    refreshed = refresh_characters.click(fn=_refresh_characters, inputs=[character],
                                         outputs=[character, status], queue=False)
    refreshed.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                   queue=False)
    close_editor.click(fn=_cancel_character, inputs=[character], outputs=editor, queue=False)
    # The rows over the editor's Greeting and Context follow what the sheet
    # wrote into their boxes, and the system prompt's row the name.
    for box in (name, greeting, context):
        box.change(fn=_character_texts, inputs=[editing, name, greeting, context],
                   outputs=[character_texts], queue=False, show_progress="hidden")
    saving = save_character.click(
        fn=_save_character,
        inputs=([editing, name, context, greeting] + [character_face]
                + [character_voice["chosen"], character_voice["custom"]]
                + character_voice["sliders"]),
        outputs=[character, editing, status, conversation_nav], queue=False)
    saving.then(fn=_faces_update, inputs=[character], outputs=[transcript], queue=False)
    saving.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                queue=False)
    # Shown and hidden by the checkbox above it, on ``change`` rather than
    # ``input`` so that loading a character which has its own delivery reveals
    # the sliders holding it -- a group left shut over four values that are in
    # force would be four settings nobody can see.
    character_voice["custom"].change(
        fn=lambda wanted: gr.update(visible=bool(wanted)),
        inputs=[character_voice["custom"]], outputs=[character_voice["delivery"]],
        queue=False)
    deleted = delete_character.click(fn=_delete_character, inputs=[editing],
                                     outputs=[character, editing, status, conversation_nav],
                                     queue=False)
    deleted.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                 queue=False)
    imported = import_card.upload(
        fn=_import_character, inputs=[import_card],
        outputs=[character, editing, status], queue=False)
    # A ``.png`` card carries its own picture, and importing one writes it
    # beside the character. The transcript is told, because the character it
    # has just landed on is the one being talked to.
    imported.then(fn=_faces_update, inputs=[character], outputs=[transcript], queue=False)
    imported.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                  queue=False)

    persona_saved = save_persona.click(
        fn=_save_persona, inputs=[persona_name, persona_description, persona_face],
        outputs=[status], queue=False)
    persona_saved.then(fn=_faces_update, inputs=[character], outputs=[transcript],
                       queue=False)
    persona_saved.then(fn=_conversation_cards, inputs=[character, thread_state], outputs=cards,
                       queue=False)
    persona_description.change(fn=_about_row, inputs=[persona_description],
                               outputs=[persona_row], queue=False, show_progress="hidden")

    # -- the per-message actions ------------------------------------------ #
    #
    # Every one of these is pressed by the row in a bubble, with the message
    # it is on nominated in ``action_at``. The nomination rides in the same
    # request as the press, so there is nothing to race: the handler reads it
    # against the map the transcript was drawn with and refuses one that no
    # longer names a message rather than acting on the message now at that
    # place.
    where = [character, thread_state, positions, action_at]

    nominated["back"].click(fn=_page_at(-1), inputs=where + [revision_state],
                            outputs=view, queue=False)
    nominated["forward"].click(fn=_page_at(1), inputs=where + [revision_state],
                               outputs=view, queue=False)
    nominated["drop"].click(fn=_drop_at, inputs=where + [revision_state],
                            outputs=view, queue=False)

    # One shape for both roles now. Edit used to be able to move the panel onto
    # another thread -- editing one of your own messages branched -- and
    # answered with the thread list and the open thread in front of the view to
    # say so. It edits in place, so there is nothing in front of the view. The
    # editor's Save still reads ``selected``, which the open answer set.
    nominated["edit"].click(fn=_edit_at, inputs=where, outputs=view, queue=False)
    # Save, or Enter in the box -- the send box's keys, the box being one line
    # tall as the send box is.
    for event in (save_edit.click, edit_box.submit):
        event(fn=_commit_edit,
              inputs=[character, thread_state, selected, edit_box, edit_image, revision_state],
              outputs=view, queue=False)
    # Cancel puts the editor away and draws the thread as it is now: an edit
    # keeps the revision it began on while the Forge Assistant writes to the
    # thread (_refresh_from_event), so this is where the thread catches up.
    cancel_edit.click(fn=_cancel_edit, inputs=[character, thread_state], outputs=view,
                      queue=False)

    nominated["branch"].click(fn=_branch_at, inputs=where + [search, revision_state],
                              outputs=[threads, thread_state] + view, queue=False)
    nominated["delete"].click(fn=_delete_at, inputs=where + [revision_state],
                              outputs=view, queue=False)
    nominated["delete_from"].click(fn=_delete_from_at, inputs=where + [revision_state],
                                   outputs=view, queue=False)

    # -- the attachment ---------------------------------------------------- #
    #
    # The paperclip only makes the chip visible. Opening the file picker is the
    # browser's own, forwarded to this component's file input by
    # javascript/llm_studio.js -- a press that reaches Python and comes back is
    # a round trip to open a dialog that was already one tap away.
    # Pressed by the page when the Forge Assistant has written to a thread and
    # when this tab is shown again (_refresh_from_event). Two presses close
    # together -- a message accepted, then its reply ended -- are both wanted,
    # and the second is the one that draws the reply: Gradio 4.40's default
    # drops an event fired while the last is on its way, so the latest is sent
    # once that one answers (CHOSEN_TRIGGER).
    refresh_now.click(fn=_follow_from_event,
                      inputs=[character, thread_state, refresh_at, edit_open, revision_state,
                              follow_at, search],
                      outputs=[threads, thread_state] + view, queue=False,
                      trigger_mode=CHOSEN_TRIGGER)
    open_now.click(fn=_open_from_event, inputs=[character, open_at, search],
                   outputs=[threads, thread_state] + view, queue=False)
    paste_now.click(fn=_attach_staged, inputs=[paste_token],
                    outputs=[attachment, status, video_token], queue=False)

    attach.click(fn=_offer_attachment, outputs=[attachment, status], queue=False)
    attachment.clear(fn=_cleared_attachment, outputs=[attachment, status, video_token],
                     queue=False)
    # A picture chosen in the chip takes the place of a clip it showed.
    attachment.upload(fn=_picked_picture, outputs=[video_token], queue=False)
    edit_attach.click(fn=lambda: gr.update(visible=True), outputs=[edit_image], queue=False)
    edit_image.clear(fn=lambda: gr.update(visible=False), outputs=[edit_image], queue=False)

    # -- sending, and the three ways of asking again ---------------------- #

    # No sampling controls among them: a reply is sampled at the thread's own
    # settings, read where its request is built (mc_llm_generation).
    sent = [character, thread_state, message, attachment, revision_state, video_token]
    replying = send.click(fn=_send, inputs=sent, outputs=stream, show_progress="minimal")
    # The same pathway from the keyboard. Gradio fires ``submit`` on Enter for
    # a composer that is one line tall, which is what this one starts as.
    submitted = message.submit(fn=_send, inputs=sent, outputs=stream,
                               show_progress="minimal")
    # The streaming handlers whose outputs carry the thread list and the open
    # thread: regenerating in the middle of a thread branches, and a panel
    # left pointing at the thread it came from would apply the next action to
    # the wrong conversation. Continue and Send again from here can land in a
    # branch too -- Continue on an earlier reply, and Send again from here
    # always (specification S8).
    asking = where + [search, revision_state]
    regenerating = nominated["regenerate"].click(
        fn=_regenerate_reply, inputs=asking,
        outputs=[threads, thread_state] + stream, show_progress="minimal")
    continuing = nominated["continue"].click(
        fn=_continue_at, inputs=asking,
        outputs=[threads, thread_state] + stream, show_progress="minimal")
    resending = nominated["resend"].click(
        fn=_resend_at, inputs=asking,
        outputs=[threads, thread_state] + stream, show_progress="minimal")

    # Built once and attached to every run below, so a sixth way of producing
    # a reply cannot be added without either joining this loop or being visibly
    # absent from it. (Five since the action row: the sheet's Regenerate and the
    # reply's own ↻ were two paths to one action.) Section 49's requirement is
    # exactly that the registration be structurally shared.
    speech_marker = mc_voice_ui.speech_marker(completed_reply, _character_named)

    for run in (replying, submitted, regenerating, continuing, resending):
        # The thread list is refreshed because an untitled thread has just been
        # named, and the view is read back off disk because the message the
        # editor pointed at may not be the message that is there now.
        run.then(fn=_thread_rows, inputs=[character, search, thread_state], outputs=[threads])
        settled = run.then(fn=_settle, inputs=[character, thread_state], outputs=view)
        # After the view is read back, and on its own: a reply started from
        # your words is read again in the background (mc_llm_cache_update), and
        # the status line says so quietly until it is done. Its own event, so
        # Send is never held behind it -- a message sent meanwhile says it is
        # waiting, from its own run.
        settled.then(fn=_cache_status, inputs=[character, thread_state], outputs=[status],
                     show_progress="hidden")
        # ``success`` and deliberately not ``then``. Gradio runs a ``then``
        # continuation whether or not the event before it raised, which would
        # make "the run reached its terminal callback" the trigger for speaking
        # -- and a run that failed reaches it too. ``success`` runs only after
        # an event that did not raise, and the handler still checks what the run
        # actually left behind, because a nominally successful terminal callback
        # is not the same claim as a whole reply.
        # The operation id rides with the character now. The record it reads is
        # that operation's own, so two replies finishing at once cannot take
        # each other's answer -- which one process-global slot could, and did.
        run.success(fn=speech_marker, inputs=[character, cancellation],
                    outputs=[voice_plumbing["token"]])

    # No ``cancels=``. Closing the follower would stop nothing -- the reply is
    # on a service thread -- and closing it used to be how a stopped reply lost
    # the yield that put Send back. Stop asks the service to cancel the
    # operation this page started, which is the same cancellation token this
    # button always set; the follower ends when it sees the terminal phase.
    stop.click(fn=_cancel, inputs=[cancellation],
               outputs=[status, send, stop, voice_plumbing["turn"],
                        voice_plumbing["run_state"]],
               queue=False)

    return {"status": status, "transcript": transcript, "header": header,
            "persona": (persona_name, persona_description),
            # What the shell wires: the state chip opens the model sheet, and
            # the menu opens the workspace chooser -- the same two sheets its
            # own bar opens, from the same corner of the screen.
            "model": [model], "modes": menu, "chip": model}


_MODEL_LABEL = "● Model"
"""What the header's state control says before the shell has told it anything."""


NOMINATED_ACTIONS = (
    ("regenerate", "Regenerate this reply"),
    ("edit", "Edit this message"),
    ("continue", "Continue this reply"),
    ("resend", "Send again from here"),
    ("branch", "Branch from here"),
    ("delete", "Delete this message"),
    ("delete_from", "Delete from here"),
    ("back", "Show the previous version"),
    ("forward", "Show the next version"),
    ("drop", "Delete this version"),
)
"""The hidden buttons the row in a bubble presses, by name, with the label each is built with.

One per action the old sheet had, and the regenerate icon's one before it,
now all of a kind. The id each gets -- ``mc-llm-chat-<name>-now``, with the
underscore of ``delete_from`` a dash -- is what ``javascript/llm_studio.js``
presses; ``tests/test_llm_panels.py`` compares the two files on it.
"""


def _nominated_buttons() -> dict:
    """The hidden buttons of :data:`NOMINATED_ACTIONS`, built where the transcript is."""
    return {name: gr.Button(label, visible=False,
                            elem_id=ui.ident("chat", f"{name.replace('_', '-')}-now"))
            for name, label in NOMINATED_ACTIONS}


# --------------------------------------------------------------------------- #
# Stores
# --------------------------------------------------------------------------- #


def _characters():
    from prompt_master.chat.characters import CharacterStore

    return CharacterStore.from_paths(mc_llm_paths.app_paths())


def _chats():
    from prompt_master.chat.history import ChatStore

    return ChatStore.from_paths(mc_llm_paths.app_paths())


# --------------------------------------------------------------------------- #
# Every change to a conversation, through the one door
# --------------------------------------------------------------------------- #
#
# Fifteen call sites in this file wrote chat files directly. Each was correct on
# its own and none of them could see the others, which is exactly the shape of
# the defect: two windows open on one thread, the second one saving the copy it
# loaded ten seconds ago, every reply that arrived in between gone with nothing
# on screen to say so.
#
# So none of them writes any more. Each builds a command -- what to do, to which
# message, and *which revision the person was looking at* -- and hands it to
# :mod:`mc_llm_conversation_service`, which validates the three together under
# the conversation's own lock. What comes back is an outcome, and a refusal is
# a sentence rather than a silent overwrite.
#
# The revision travels in a ``gr.State`` that :func:`_refresh` keeps current, so
# it is always the revision of the thread as this page last drew it.


def _expected(token):
    """One comparison token, in the shape the envelope takes.

    Two shapes because there are two kinds of file: one this store has written,
    which compares by a counter, and one written before there were counters,
    which compares by the hash of its bytes. ``None`` is for the commands that
    have nothing to compare against yet.
    """
    if isinstance(token, bool) or token is None:
        return None
    if isinstance(token, int):
        return {"kind": "revision", "value": token}
    return {"kind": "legacy", "fingerprint": str(token)}


def _command(action, who, identifier, *, expected=None, index=None, version=None,
             payload=None):
    """Build one command from this panel's inputs and run it. Never raises."""
    import uuid

    import mc_llm_conversation_service as service

    body = {"protocol_version": service.PROTOCOL_VERSION,
            "server_epoch": service.SERVER_EPOCH,
            # Minted here, once per gesture. A retry of *this* press would
            # reuse it; a second press is a second decision and gets its own.
            "operation_id": uuid.uuid4().hex,
            "action": action,
            "conversation": {"character": who or "", "thread_id": identifier or ""},
            "expected_revision": _expected(expected),
            "payload": payload or {}}
    if index is not None:
        body["target"] = {"index": int(index), "version": version}
    return service.submit(body)


def _refused(outcome) -> tuple[str, str]:
    """``(sentence, kind)`` for a command that did not happen."""
    import mc_llm_conversation_service as service

    error = outcome.get("error") or {}
    code = error.get("code") or ""
    message = error.get("message") or "That could not be done."
    kind = "warn" if code in (service.STALE_REVISION, service.THREAD_BUSY,
                              service.INVALID_INPUT, service.NOT_FOUND) else "error"
    return message, kind


def _token(conversation):
    """What the thread on screen compares as, for the next command from it."""
    return getattr(conversation, "comparison", None) if conversation is not None else None


def _persona():
    from prompt_master.chat.characters import load_persona

    return load_persona(mc_llm_paths.app_paths())


def _persona_face():
    from prompt_master.chat.characters import persona_avatar

    try:
        return persona_avatar(mc_llm_paths.app_paths())
    except Exception:
        logger.debug("Model Chain: could not read your picture", exc_info=True)
        return None


def _character_face(who: str):
    try:
        return _characters().avatar_for(who) if who else None
    except Exception:
        logger.debug("Model Chain: could not read %s's picture", who, exc_info=True)
        return None


def _face_value(path):
    """A picture for a picker to show, or nothing.

    The host is asked to serve it on the way past. Gradio shows a path-valued
    Image by handing the browser a ``file=`` URL, and a URL for a file Gradio
    was never told about is a broken picture in a box that is supposed to be
    showing somebody what they already chose.
    """
    if path is None:
        return None
    mc_llm_attachments.allow(Path(path))
    return str(path)


def _faces(who: str) -> list:
    """``[you, the character]`` -- what the transcript draws beside each message.

    In that order because that is the order Gradio's Chatbot takes them, and it
    already puts the first on the right of your messages and the second on the
    left of the replies. Which is the whole request: a long thread of grey
    blocks has nothing to scan for, and "which of these did I write" should not
    be a question the reader has to answer by reading.

    Whoever has not chosen a picture gets a drawn one rather than nothing --
    a face on one side and a gap on the other is worse than either, because the
    gap reads as a message that failed to load. See
    :func:`mc_llm_attachments.default_avatar`, and note the two are drawn at
    opposite hues so they cannot come out the same colour.

    Never raises: a transcript that cannot draw a face is a transcript, and a
    panel that would not build because of one is not.
    """
    try:
        person = _persona()
        yours = _persona_face() or mc_llm_attachments.default_avatar(
            person.display, mc_llm_attachments.OPPOSITE)
        theirs = _character_face(who) or mc_llm_attachments.default_avatar(
            who or "Character")
        return [mc_llm_attachments.file_data(yours), mc_llm_attachments.file_data(theirs)]
    except Exception:
        logger.debug("Model Chain: could not work out the transcript's faces", exc_info=True)
        return [None, None]


def _faces_update(who: str):
    """The transcript, told about a face that has just changed.

    Only the faces: an update carrying no value leaves the messages exactly as
    they are, which matters because this is chained after handlers that have
    already put the right thread on screen.
    """
    return gr.update(avatar_images=_faces(who))


def _character_choices() -> list[str]:
    try:
        return _characters().names()
    except Exception:
        logger.debug("Model Chain: could not list characters", exc_info=True)
        return []


STAR = ('<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false" '
        'fill="{fill}" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 '
        '18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>')
"""A thread's star, filled while it is one of your favourites. Drawn, never
typed: the host's theme swaps an emoji in a button for an icon and takes the
button's words with it (the Lobe trap)."""


def _threads(who: str, filter_text: str = "") -> list:
    """The character's threads: starred first, then the rest, each most recent first.

    ``ChatStore.listing``'s order; the search matches the title alone. Conversation+'s
    threads are a bank of their own, listed in its room and left out here (2026-12-10:
    "The Conversation+ threads should be a separate bank").
    """
    if not who:
        return []
    try:
        listing = _chats().listing(who)
    except Exception:
        logger.debug("Model Chain: could not list threads", exc_info=True)
        return []
    needle = (filter_text or "").strip().casefold()
    plus = _plus_threads(who)
    return [info for info in listing
            if info.identifier not in plus and (not needle or needle in info.title.casefold())]


def _plus_threads(who: str) -> set:
    """The ids of ``who``'s Conversation+ threads; none when they cannot be read."""
    try:
        import mc_plus

        return set(mc_plus.threads_of(who))
    except Exception:
        logger.debug("Model Chain: could not read which threads are Conversation+'s", exc_info=True)
        return set()


def _thread_meta(who: str, info, current: bool, with_who: bool) -> str:
    """Under a thread's title: whether it is the one open, whose it is (a
    favourite) and when it was last written to."""
    prefix = ui.PREFIX
    when = _when(getattr(info, "updated", 0))
    parts = ["Open"] if current else []
    if with_who:
        parts.append(f'with <span class="{prefix}-thread-who">{ui.escape(who)}</span>')
    if when:
        parts.append(ui.escape(when))
    if not parts:
        return ""
    return f'<span class="{prefix}-thread-meta">{" &middot; ".join(parts)}</span>'


def _thread_row(who: str, info, current: bool, with_who: bool = False) -> str:
    """One thread: a tap on it opens it, its star keeps it at the top.

    Two buttons the browser reads (``data-character``, ``data-thread``) and
    Python decides about: see :func:`_thread_pressed`. Under the title, whether
    it is open and when it was written to; favourites say whose thread it is
    as well (``with_who``).
    """
    prefix = ui.PREFIX
    whose, identifier = ui.escape(who), ui.escape(info.identifier)
    title = ui.escape(info.title)
    pinned = bool(getattr(info, "pinned", False))
    flags = (f'data-current="{"true" if current else "false"}" '
             f'data-pinned="{"true" if pinned else "false"}"')
    named = _thread_meta(who, info, current, with_who)
    marked = ' aria-current="true"' if current else ""
    star_says = (f"Unstar {title}: off the top of the list" if pinned
                 else f"Star {title}: keep it at the top")
    return (f'<div class="{prefix}-thread-row" role="listitem" {flags}>'
            f'<button type="button" class="{prefix}-thread-open" data-character="{whose}" '
            f'data-thread="{identifier}"{marked}>'
            f'<span class="{prefix}-thread-title">{title}</span>{named}</button>'
            f'<button type="button" class="{prefix}-thread-star" data-character="{whose}" '
            f'data-thread="{identifier}" aria-pressed="{"true" if pinned else "false"}" '
            f'aria-label="{star_says}" title="{star_says}">'
            f'{STAR.format(fill="currentColor" if pinned else "none")}</button></div>')


def _thread_rows(who: str, filter_text: str = "", current: str = "") -> str:
    """The Threads list: the character's threads as rows, the open one marked."""
    prefix = ui.PREFIX
    if not who:
        return f'<div class="{prefix}-thread-empty">Choose who you are talking to first.</div>'
    found = _threads(who, filter_text)
    if not found:
        typed = (filter_text or "").strip()
        note = (f"No thread matches \u201c{ui.escape(typed)}\u201d." if typed
                else "No threads yet: + New thread starts one.")
        return f'<div class="{prefix}-thread-empty">{note}</div>'
    rows = "".join(_thread_row(who, info, info.identifier == (current or "")) for info in found)
    return (_card_title(f"{who}\u2019s threads")
            + f'<div class="{prefix}-thread-list" role="list" aria-label="Threads">{rows}</div>')


def _favourites_of_everyone() -> list:
    """Every starred thread with every character, ``(character, info)``, most recent first."""
    found = []
    for name in _character_choices():
        try:
            plus = _plus_threads(name)
            found.extend((name, info) for info in _chats().favourites(name)
                         if info.identifier not in plus)
        except Exception:
            logger.debug("Model Chain: could not read a character's starred threads",
                         exc_info=True)
    found.sort(key=lambda pair: -pair[1].updated)
    return found


def _favourite_rows(who: str = "", current: str = "") -> str:
    """Favourites, first on the Threads screen: the starred threads of every character.

    "make it easy to favorite an existing thread i have with one of my
    characters, so i can quickly load and continue" (2026-11-06): one tap from
    the Threads screen to any of them, whoever it is with. Nothing at all while
    none is starred, and no section either (:func:`_favourites_section`): the
    stars on the rows say how one gets here.
    """
    found = _favourites_of_everyone()
    if not found:
        return ""
    prefix = ui.PREFIX
    rows = "".join(_thread_row(name, info, name == who and info.identifier == (current or ""),
                               with_who=True)
                   for name, info in found)
    return (f'<div class="{prefix}-favourites">' + _card_title("Favourites")
            + f'<div class="{prefix}-thread-list" role="list" aria-label="Favourite threads">'
              f'{rows}</div></div>')


THREAD_ACTIONS = ("open", "star")
"""What a press on a row of Favourites or Threads may ask for."""


def _view_saying(note: str, kind: str = "info") -> list:
    """The view's outputs left as they are but for the status line, which says ``note``.

    The status line is the view's fourth output, as :func:`_refresh` builds it.
    """
    view = [gr.update()] * len(_refresh(None, ""))
    view[3] = ui.notice(note, kind)
    return view


def _thread_pressed(who, nomination, filter_text="", typed="", current=""):
    """A row of Favourites or Threads was pressed: open its thread, or star it.

    Answers threads, favourites, the character, the thread open, the composer,
    the view and the surfaces. The nomination names the thread and whose it
    is, read against what is on disk now: a thread deleted in the other window
    meanwhile is said, never opened or starred into a pin to nothing.

    A star changes nothing else. A thread of the character you are talking to
    opens as Threads always opened one. A favourite with another character is
    remembered and that character chosen: its change handler
    (:func:`_select_character`) opens the thread remembered for it, as it opens
    everything else about a character. The pop-up stays open over either, and
    the page takes it back to the top, where the thread opened is the card
    (2026-12-05: one step at a time).
    """
    import json

    surfaces = len(_close_screens())
    unchanged = [gr.update()] * (5 + len(_refresh(None, "")) + surfaces)
    try:
        asked = json.loads(nomination or "{}")
    except ValueError:
        return unchanged
    if not isinstance(asked, dict) or asked.get("do") not in THREAD_ACTIONS:
        return unchanged
    wanted = str(asked.get("thread") or "").strip()
    whose = str(asked.get("character") or who or "").strip()
    if not wanted or not whose:
        return unchanged
    lists = [_thread_rows(who, filter_text, current), _favourite_rows(who, current)]
    try:
        # Another character's only if it is one of yours: Favourites lists no
        # other, so any other name is not a press this page made.
        known = whose == (who or "") or whose in _character_choices()
        there = known and _chats().path_for(whose, wanted).is_file()
    except Exception:
        there = False
    if not there:
        return (lists + [gr.update()] * 3 + _view_saying("That thread is no longer there.", "warn")
                + [gr.update()] * surfaces)
    if asked["do"] == "star":
        try:
            _chats().toggle_pinned(whose, wanted)
        except Exception:
            logger.warning("Model Chain: a thread could not be starred", exc_info=True)
            return (lists + [gr.update()] * 3
                    + _view_saying("That thread could not be starred.", "warn")
                    + [gr.update()] * surfaces)
        return ([_thread_rows(who, filter_text, current), _favourite_rows(who, current)]
                + [gr.update()] * (3 + len(_refresh(None, ""))) + [gr.update()] * surfaces)
    if whose != (who or ""):
        _selected(whose, wanted)
        return ([gr.update(), gr.update(), gr.update(value=whose), gr.update(), gr.update()]
                + [gr.update()] * len(_refresh(None, "")) + [gr.update()] * surfaces)
    return ([_thread_rows(who, filter_text, wanted), _favourite_rows(who, wanted), gr.update()]
            + _open_thread(who, wanted, typed) + [gr.update()] * surfaces)


def _load(who: str, identifier: str):
    """One thread, with its pictures where pictures now live.

    The migration is here rather than in a script somebody has to run: a chat
    written before there was an attachment folder carries its stills inline,
    and the first time it is opened they are written out to files and the chat
    is saved without them. Once, per chat, invisibly -- and a chat that has
    nothing to move is not written at all.
    """
    import mc_llm_conversation_store as guarded

    if not who or not identifier:
        return None
    key = guarded.Key(character=who, thread_id=identifier)
    store = _chats()
    try:
        conversation, _ = guarded.read(store, key)
    except Exception:
        logger.debug("Model Chain: could not load thread %s", identifier, exc_info=True)
        return None
    if not _needs_adoption(conversation):
        return conversation
    try:
        # A guarded maintenance transaction rather than a save inside a read.
        # It takes the same lock every other write takes, so it cannot land on
        # top of another window's edit, and it does nothing at all while a
        # reply is being generated -- a background tidy-up must never be the
        # reason a reply cannot be saved.
        committed = guarded.maintain(store, key,
                                     lambda copy: mc_llm_attachments.adopt(copy, who))
        if committed.written:
            logger.info("Model Chain: moved this thread's attachments onto disk, beside the "
                        "conversation")
            return committed.conversation
    except Exception:
        logger.warning("Model Chain: could not move this thread's attachments onto disk; "
                       "they stay inside the chat file", exc_info=True)
    return conversation


def _needs_adoption(conversation) -> bool:
    """Whether this thread still carries a picture inside the chat file.

    Asked before the transaction rather than inside it so that opening an
    already-migrated thread -- which is every thread, after the first time --
    takes a lock for exactly as long as it takes to answer "no": not at all.
    """
    return any(message.image and not message.image_path
               for message in getattr(conversation, "messages", None) or ())


# --------------------------------------------------------------------------- #
# The transcript, the header, and the map back to the conversation
# --------------------------------------------------------------------------- #


def _view(conversation, live: dict | None = None) -> tuple[list[list[str | None]], list[list[int]]]:
    """The Chatbot value, and where each message ended up in it.

    Gradio 4.40 predates the message-shaped Chatbot value, and section 5 says
    to target the components the host actually has rather than newer Gradio
    assumptions. So a conversation is a list of ``[user, bot]`` pairs, and the
    pairing is what makes a click's ``(row, column)`` not a message index: two
    replies in a row become two rows with an empty left side, and one exchange
    is one row holding two messages.

    Both are produced here, in one pass over the messages, because they are one
    fact. Deriving the map somewhere else -- from the rows, or by pairing again
    -- is how a click would come to name the message beside the one clicked.
    """
    from prompt_master.chat.history import ASSISTANT, USER

    rows: list[list[str | None]] = []
    positions: list[list[int]] = []
    if conversation is None:
        return rows, positions
    kept = _kept_thinking(conversation)
    for index, message in enumerate(conversation.messages):
        thinking, live_now = _thinking_of(message, index, kept, live)
        saw = None if live and index in live else _saw_of(conversation, index)
        body = _body(message, _meta(conversation, message), thinking, live_now, saw)
        if message.role == USER:
            rows.append([body, None])
            positions.append([len(rows) - 1, 0, index])
        elif rows and rows[-1][1] is None and message.role == ASSISTANT:
            rows[-1][1] = body
            positions.append([len(rows) - 1, 1, index])
        else:
            rows.append([None, body])
            positions.append([len(rows) - 1, 1, index])
    return rows, positions


META_CLASS = "mc-llm-meta"
"""The class of the hidden marker in every bubble, which the page script reads.

Four attributes: ``data-mc-role``, ``data-mc-versions`` and ``data-mc-active``
for the row's version pager, and ``data-mc-key`` for the Voice Box. A span
rather than anything cleverer because a span with ``data-`` attributes is what
Gradio's sanitiser lets through a Chatbot message; it holds no text, so it
reads as nothing, and ``style.css`` keeps the paragraph it sits in out of the
layout. In the markdown it is a line of its own at the top, because a line
appended after a code fence would keep the fence open and a span joined to a
heading would unmake it.
"""


def _meta(conversation, message) -> str:
    """The marker for one message, as the markdown the transcript draws.

    The key is the thread and a digest of the role and the words, and not the
    message's index: a message deleted above moves every index below it, and
    the render the Voice Box filed under a key has to stay that message's. Two
    messages with the same words in one thread share a key, and so share a
    render, which is the right answer for the same words. A different version
    of a reply is different words, so it is a key of its own -- the render the
    Play button offers is of the version showing.
    """
    import hashlib

    from prompt_master.chat.history import ASSISTANT

    thread = str(getattr(conversation, "identifier", "") or "")
    digest = hashlib.sha1(f"{message.role}\n{message.text}".encode("utf-8")).hexdigest()[:12]
    versions = max(1, len(getattr(message, "versions", None) or [""]))
    return (f'<span class="{META_CLASS}" '
            f'data-mc-role="{"assistant" if message.role == ASSISTANT else "user"}" '
            f'data-mc-versions="{versions}" '
            f'data-mc-active="{max(0, min(int(getattr(message, "active", 0) or 0), versions - 1))}" '
            f'data-mc-key="{ui.escape(thread)}:{digest}" hidden></span>')


def _body(message, meta: str = "", thinking: str = "", live: bool = False,
          saw: dict | None = None) -> str:
    """One message as the transcript draws it: the marker, the picture, then the words.

    The picture itself rather than its name. A conversation about a photograph
    that shows the reader a line of italic text saying a photograph was
    attached is a conversation missing half of itself -- most of all when it is
    reopened a week later, which is the case this was reported from.

    An image the file for has gone answers with a sentence saying so, because a
    message that was sent with a picture is not the same message without one.

    The words are drawn, not saved, by :func:`mc_llm_format.for_chatbot`: their
    math put between the Chatbot's own delimiters, their quotes marked, a lone
    tilde escaped -- and the thread keeps exactly what was written.
    """
    body = mc_llm_format.for_chatbot(message.text)
    if getattr(message, "attached", False):
        shown = (mc_llm_attachments.markup(message.image_path, message.image_name)
                 if message.image_path
                 # A chat whose pictures could not be moved onto disk still shows
                 # them; there is simply nothing to point the browser at, so the
                 # bytes go inline as they always did. Rare, and better than a
                 # transcript that has lost a picture the file still holds.
                 else f'<img src="{message.image}" alt="{ui.escape(message.image_name or "attached image")}"'
                      f' class="mc-llm-attached">')
        more = [entry for entry in getattr(message, "more_images", None) or ()
                if isinstance(entry, dict) and entry.get("path")] if message.image_path else []
        if more:
            # A message of several pictures: each, side by side, first to last.
            shown = ('<div class="mc-llm-attached-many">' + shown + "".join(
                mc_llm_attachments.markup(entry["path"], str(entry.get("name") or ""))
                for entry in more) + "</div>")
        body = f"{shown}\n\n{body}" if body else shown
    folded = _folded_thinking(thinking, live)
    if folded:
        body = f"{folded}\n\n{body}" if body else folded
    seen = _folded_saw(saw)
    if seen:
        body = f"{body}\n\n{seen}" if body else seen
    return f"{meta}\n\n{body}" if meta and body else (meta or body)


SAW_CLASS = "mc-llm-saw"
"""The class of the box under a reply that watched a video: what the character
wrote down about it (:mod:`mc_llm_media`), which ``llm_studio.js`` opens, edits
and deletes through the library's routes (``mc_media.js``)."""


def _saw_of(conversation, index: int) -> dict | None:
    """What the character wrote down about the video of the message the reply at
    ``index`` answers, or ``None`` -- the transcript is drawn either way."""
    try:
        import mc_llm_conversation_service as service

        return service.saw_of(conversation, index)
    except Exception:
        logger.debug("Model Chain: could not read what was seen in a video", exc_info=True)
        return None


def _folded_saw(saw: dict | None) -> str:
    """"What <character> saw" under a reply, folded shut: the description of the
    video the message it answers carried, with Edit and Delete.

    One line of HTML, every line break a ``<br>``, escaped and never Markdown, the
    Chatbot's math delimiters taken out -- the thinking box's rules
    (:func:`_folded_thinking`). The two actions are spans with a button's role,
    not buttons: a Chatbot message is itself a button, and a press on one inside it
    would be its select."""
    if not saw or not saw.get("id") or not str(saw.get("text") or "").strip():
        return ""
    text = str(saw.get("text") or "").strip()
    for mark in set("".join(mc_llm_format.INLINE_MATH + mc_llm_format.DISPLAY_MATH)):
        text = text.replace(mark, "")
    shown = ui.escape(text).replace("\r\n", "\n").replace("\n", "<br>")
    who = ui.escape(str(saw.get("character") or "the character"))
    where = " · ".join(part for part in (ui.escape(str(saw.get("span") or "")),
                                         "edited" if saw.get("edited") else "") if part)
    name = SAW_CLASS
    action = (f'<span class="{name}-action" role="button" tabindex="0" '
              'data-mc-saw-action="{0}">{1}</span>')
    return (f'<details class="{name}" data-mc-saw="{ui.escape(str(saw["id"]))}">'
            f'<summary class="{name}-head"><span class="{name}-mark" aria-hidden="true"></span>'
            f'<span class="{name}-label">What {who} saw</span>'
            f'<span class="{name}-span">{where}</span></summary>'
            f'<div class="{name}-text">{shown}</div>'
            f'<div class="{name}-actions">{action.format("edit", "Edit")}'
            f'{action.format("delete", "Delete")}</div></details>')


THINKING_SUMMARY, THINKING_LIVE = "Thinking", "Thinking\u2026"
"""The fold's own words: what a reply thought, and a reply still thinking."""


def _folded_thinking(thinking: str, live: bool = False) -> str:
    """A reply's thinking, in a box of its own above its answer (mc_llm_thinking).

    One line of HTML -- every line break a ``<br>`` -- because marked ends an
    HTML block at the first blank line, and a thinking with an empty line in it
    would leave the rest of it to be read as Markdown and the fold unclosed.
    Escaped, never Markdown: it is the model's working, shown as written. The
    Chatbot's own math delimiters (mc_llm_format) cannot be in it either, or
    Gradio would lift a formula out of the middle of the fold.

    Drawn shut, always: whether it is open is the reader's, and the page keeps
    it (``llm_studio.js``, the thinking's section), because this is drawn again
    with every piece of a reply being written and with the whole transcript
    after it, and an ``open`` written here would decide for them. The header is
    the whole of the box's top row, a target the size of a button (2026-12-08:
    "Its too hard to tap it"); ``data-mc-thinking`` says whether the reply is
    still being written, and the count of words what the box holds while shut.
    """
    text = str(thinking or "").strip()
    if not text and not live:
        return ""
    for mark in set("".join(mc_llm_format.INLINE_MATH + mc_llm_format.DISPLAY_MATH)):
        text = text.replace(mark, "")
    shown = ui.escape(text).replace("\r\n", "\n").replace("\n", "<br>")
    summary = THINKING_LIVE if live else THINKING_SUMMARY
    name = _thinking_class()
    return (f'<details class="{name}" data-mc-thinking="{"live" if live else "done"}">'
            f'<summary class="{name}-head"><span class="{name}-mark" aria-hidden="true"></span>'
            f'<span class="{name}-label">{summary}</span>'
            f'<span class="{name}-size">{_thinking_size(text)}</span></summary>'
            f'<div class="{name}-text">{shown}</div></details>')


def _thinking_size(text: str) -> str:
    """How much a box holds, said on its header while it is shut: its words."""
    words = len(str(text or "").split())
    if not words:
        return ""
    return f"{words:,} word" + ("" if words == 1 else "s")


def _thinking_class() -> str:
    import mc_llm_thinking

    return mc_llm_thinking.THINKING_CLASS


def _kept_thinking(conversation) -> dict:
    """Every reasoning the thread keeps, by its answer's digest; ``{}`` when none
    or when it cannot be read -- the transcript is drawn either way."""
    try:
        import mc_llm_thinking

        return mc_llm_thinking.kept(conversation)
    except Exception:
        logger.debug("Model Chain: could not read the replies' thinking", exc_info=True)
        return {}


def _thinking_of(message, index: int, kept: dict, live: dict | None) -> tuple:
    """``(thinking, live)`` for one message: a reply still being written shows
    what it has thought so far, a saved one what was kept with it."""
    from prompt_master.chat.history import ASSISTANT

    if message.role != ASSISTANT:
        return "", False
    if live and index in live:
        return str(live[index] or ""), True
    if not kept or not str(message.text or "").strip():
        return "", False
    import mc_llm_thinking

    return kept.get(mc_llm_thinking.digest(message.text), ""), False


def _transcript(conversation) -> list[list[str | None]]:
    """The Chatbot value alone, for callers that do not need the map."""
    return _view(conversation)[0]


def _heading(who: str | None, conversation) -> str:
    """The header's two lines: who you are talking to, and about what.

    Two lines rather than one sentence, because they are answers to two
    different questions and only the first is asked often. On a narrow display
    the thread title is the one that truncates.

    ``who`` is only consulted when there is no conversation to ask: a thread
    knows which character it belongs to, and a header built from the panel's
    idea of that rather than the thread's is a header that can disagree with
    the transcript under it.
    """
    person = (getattr(conversation, "character", None) or who or "No character").strip()
    title = getattr(conversation, "title", None) or "No thread"
    # Read by the stylesheet: the Conversation chip's dot is filled while the
    # thread has an emotion or a start set. Here because every view is drawn
    # with this heading.
    identifier = getattr(conversation, "identifier", "")
    on = "on" if _emotion_of(person, identifier) else "off"
    start = "on" if _start_of(person, identifier) else "off"
    return (f'<div class="{ui.PREFIX}-heading" data-emotion="{on}" data-start="{start}">'
            f'<span class="{ui.PREFIX}-heading-who">{ui.escape(person)}</span>'
            f'<span class="{ui.PREFIX}-heading-thread">{ui.escape(title)}</span>'
            f'</div>')


# --------------------------------------------------------------------------- #
# The thread's emotion
# --------------------------------------------------------------------------- #


def _emotion_of(who, identifier) -> str:
    """The thread's emotion, ``""`` for Off -- and Off when it cannot be read."""
    if not who or not identifier:
        return ""
    try:
        import mc_llm_emotions

        return mc_llm_emotions.for_thread(who, identifier)
    except Exception:
        logger.debug("Model Chain: could not read this thread's emotion", exc_info=True)
        return ""


def _short(text, limit: int = 40) -> str:
    """``text`` on one line, cut to ``limit`` characters with an ellipsis."""
    words = " ".join(str(text or "").split())
    return words if len(words) <= limit else words[:limit - 1].rstrip() + "\u2026"


def _emotion_label(who, identifier) -> str:
    """The Emotion section's label, saying what is on while it is folded."""
    line = _emotion_of(who, identifier)
    return f"Emotion · {_short(line)}" if line else "Emotion · Off"


EMOTION_TRASH = ('<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true" '
                 'focusable="false" fill="none" stroke="currentColor" stroke-width="2" '
                 'stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/>'
                 '<path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/></svg>')
"""Drawn, never typed: a cross in a span is what Lobe's icon swap replaces."""


def _emotion_rows(who, identifier) -> str:
    """Off and every line, the thread's own checked, each line with Delete.

    Buttons the browser reads (``data-emotion``) and Python decides about: see
    :func:`_emotion_pressed`. With no thread open there is nothing to choose
    for, and only the list can be changed.
    """
    try:
        import mc_llm_emotions

        lines = mc_llm_emotions.listed()
    except Exception:
        logger.debug("Model Chain: could not read the emotion list", exc_info=True)
        lines = []
    chosen = _emotion_of(who, identifier)
    usable = bool(who and identifier)
    rows = [_emotion_row("", "Off", chosen == "", usable)]
    rows += [_emotion_row(line, line, chosen == line, usable) for line in lines]
    return (_emotion_modes()
            + f'<div class="{ui.PREFIX}-emotion-list" role="radiogroup" aria-label="Emotion">'
            + "".join(rows) + "</div>")


EMOTION_MODES = (("system", "System prompt"), ("prefill", "Starts the reply"))
"""How every thread's emotion steers (mc_llm_emotions.MODES), as the picker
names them: at the end of the thread's system prompt, or as the first words of
a new reply, Oobabooga's way."""


def _emotion_modes() -> str:
    """The switch between the two ways, above the list: one choice for every
    thread, nominated as ``{"do": "mode", "line": ...}`` (:func:`_emotion_pressed`)."""
    try:
        import mc_llm_emotions

        current = mc_llm_emotions.mode()
    except Exception:
        logger.debug("Model Chain: could not read how emotions steer", exc_info=True)
        current = "system"
    prefix = ui.PREFIX
    buttons = "".join(
        f'<button type="button" class="{prefix}-emotion-mode" role="radio" '
        f'aria-checked="{"true" if mode == current else "false"}" '
        f'data-emotion-mode="{mode}">{label}</button>'
        for mode, label in EMOTION_MODES)
    return (f'<div class="{prefix}-emotion-modes" role="radiogroup" '
            f'aria-label="How the emotion steers">{buttons}</div>')


def _emotion_row(line: str, label: str, on: bool, usable: bool) -> str:
    prefix, value, checked = ui.PREFIX, ui.escape(line), "true" if on else "false"
    choice = (f'<button type="button" class="{prefix}-emotion-choice" role="radio" '
              f'aria-checked="{checked}" data-emotion="{value}"'
              f'{"" if usable else " disabled"}>'
              f'<span class="{prefix}-emotion-check" aria-hidden="true">{"✓" if on else ""}</span>'
              f'<span class="{prefix}-emotion-text">{ui.escape(label)}</span></button>')
    delete = "" if not line else (
        f'<button type="button" class="{prefix}-emotion-delete" data-emotion="{value}" '
        f'aria-label="Delete {value}" title="Delete {value}">{EMOTION_TRASH}</button>')
    return f'<div class="{prefix}-emotion-row" data-chosen="{checked}">{choice}{delete}</div>'


def _emotion_view(who, identifier) -> tuple:
    """The rows, the screen's status and the bar's heading: everything that shows it."""
    conversation = _load(who, identifier) if who and identifier else None
    return (_emotion_rows(who, identifier), _section_status(_emotion_label(who, identifier)),
            _heading(who, conversation))


def _emotion_choose(who, identifier, line: str) -> tuple[str, str]:
    """Set the thread's emotion through the service. ``("", "")`` when it was
    set -- the check and the chip say so -- or a sentence and its kind."""
    import mc_llm_conversation_service as service

    if not who or not identifier:
        return "Choose a character and a thread first.", "warn"
    outcome = _command(service.SET_EMOTION, who, identifier, payload={"emotion": line})
    return ("", "") if outcome.get("ok") else _refused(outcome)


def _emotion_steer(who, identifier, chosen) -> tuple[str, str]:
    """Choose how every thread's emotion steers. Through the service when a thread
    is open, so it is read again in the background under its new front; straight
    to the store when none is, since there is then nothing to read."""
    import mc_llm_conversation_service as service
    import mc_llm_emotions

    if who and identifier:
        outcome = _command(service.SET_EMOTION_MODE, who, identifier,
                           payload={"emotion_mode": str(chosen or "")})
        return ("", "") if outcome.get("ok") else _refused(outcome)
    try:
        mc_llm_emotions.set_mode(chosen)
    except mc_llm_emotions.Refused as refusal:
        return str(refusal), "warn"
    return "", ""


def _emotion_pressed(who, identifier, nomination) -> tuple:
    """A row of the Emotion section was pressed: choose its line (or Off), or
    delete it -- or one of the two ways it steers was.

    The nomination names the line by its words, not its place, so a list that
    changed in the other window meanwhile cannot turn a press on one line into
    an answer about another.
    """
    import json

    import mc_llm_emotions

    try:
        asked = json.loads(nomination or "{}")
    except ValueError:
        asked = {}
    if not isinstance(asked, dict) or asked.get("do") not in ("choose", "delete", "mode"):
        return _emotion_view(who, identifier) + (gr.update(),)
    if asked["do"] == "mode":
        note, kind = _emotion_steer(who, identifier, asked.get("line"))
        return _emotion_view(who, identifier) + (ui.notice(note, kind) if note else gr.update(),)
    line = mc_llm_emotions.clean(asked.get("line"))
    note, kind = "", "info"
    if asked["do"] == "delete":
        if line:
            mc_llm_emotions.remove(line)
    else:
        note, kind = _emotion_choose(who, identifier, line)
    return _emotion_view(who, identifier) + (ui.notice(note, kind) if note else gr.update(),)


def _emotion_added(who, identifier, text) -> tuple:
    """A new line, added to the end of the list and chosen for this thread."""
    import mc_llm_emotions

    try:
        mc_llm_emotions.add(text)
    except mc_llm_emotions.Refused as refusal:
        return _emotion_view(who, identifier) + (ui.notice(str(refusal), "warn"), gr.update())
    note, kind = _emotion_choose(who, identifier, mc_llm_emotions.clean(text))
    return _emotion_view(who, identifier) + (ui.notice(note, kind) if note else gr.update(), "")


# --------------------------------------------------------------------------- #
# The start of the next reply
# --------------------------------------------------------------------------- #


def _start_of(who, identifier) -> str:
    """The words the thread's next reply starts with, ``""`` for none."""
    if not who or not identifier:
        return ""
    try:
        import mc_llm_start_with

        return mc_llm_start_with.for_thread(who, identifier)
    except Exception:
        logger.debug("Model Chain: could not read this thread's reply start", exc_info=True)
        return ""


def _start_label(who, identifier) -> str:
    """The Start section's label, saying what is kept while it is folded."""
    words = _start_of(who, identifier)
    return (f"Start the next reply with · {_short(words)}" if words
            else "Start the next reply with")


def _start_view(who, identifier) -> tuple:
    """The screen's status, the box with what is kept, and the bar's heading."""
    conversation = _load(who, identifier) if who and identifier else None
    return (_section_status(_start_label(who, identifier), "Not set"),
            _start_of(who, identifier), _heading(who, conversation))


def _start_written(who, identifier, text) -> tuple:
    """Keep ``text`` as the start of the thread's next reply, or clear it with ``""``."""
    import mc_llm_conversation_service as service

    if not who or not identifier:
        return _start_view(who, identifier) + (
            ui.notice("Choose a character and a thread first.", "warn"),)
    outcome = _command(service.SET_START_WITH, who, identifier,
                       payload={"start_with": text or ""})
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        label, _, heading = _start_view(who, identifier)
        return label, gr.update(), heading, ui.notice(note, kind)
    note = ("The next reply starts with your words." if outcome.get("start_with")
            else "The next reply starts freely.")
    return _start_view(who, identifier) + (ui.notice(note),)


# --------------------------------------------------------------------------- #
# The Conversation pop-up, screen by screen
# --------------------------------------------------------------------------- #
#
# The pop-up is screens, one step at a time (2026-12-05: "the views are hard to
# navigate ... top layer to nest"). Which screen shows is the page's
# (javascript/llm_studio.js keeps the steps); what each screen shows is drawn
# here. The cards on top are HTML with presses the page reads: ``data-mc-go``
# steps into a screen, ``data-mc-long`` opens the shared sheet's large box over
# the hidden text box it names (``window.mcSheet.prompt``), ``data-mc-system``
# opens the full-window system prompt editor, ``data-mc-ask`` asks before a
# delete and ``data-mc-press`` presses the hidden button it names. Every
# change still goes through a Gradio component or a nomination, as before.

CHEVRON = ('<svg class="mc-llm-chevron" viewBox="0 0 24 24" width="18" height="18" '
           'aria-hidden="true" focusable="false" fill="none" stroke="currentColor" '
           'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
           '<path d="M9 6l6 6-6 6"/></svg>')
"""The mark at the end of a row that steps in. Drawn, never typed (the Lobe trap)."""

PENCIL = ('<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false" '
          'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
          'stroke-linejoin="round"><path d="M12 20h9"/>'
          '<path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>')

GREETING_BOX = ui.ident("chat", "greeting")
CONTEXT_BOX = ui.ident("chat", "character-context")
WORDS_BOX = ui.ident("chat", "injection-words")
ABOUT_BOX = ui.ident("chat", "persona-about")
"""The hidden boxes a row opens in the shared sheet's large box, by element id.
The boxes stay in the page (``mc-llm-long-box`` hides them by the stylesheet,
never by Gradio's ``visible``, which takes a component out of the page): the
sheet's Done writes the box as typing would, and Gradio hears it."""

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
           "Dec")


def _screen_title(text: str = "Conversation") -> str:
    """The pop-up's heading. The page writes each screen's title into it."""
    return f'<h2 class="{ui.PREFIX}-screen-title">{ui.escape(text)}</h2>'


def _card_title(text: str) -> str:
    return f'<h3 class="{ui.PREFIX}-card-title">{ui.escape(text)}</h3>'


def _nav(where: str) -> str:
    """Where the pop-up goes once a handler is done: ``top`` or ``back`` a step.

    Stamped, because Gradio applies a string equal to the one a component holds
    as no change at all, and two saves in a row must both move the pop-up.
    """
    import time

    return (f'<span class="{ui.PREFIX}-nav" data-mc-nav="{ui.escape(where)}" '
            f'data-mc-stamp="{time.monotonic_ns()}" hidden></span>')


def _when(updated) -> str:
    """When a thread was last written to, as a person says it."""
    import datetime

    try:
        stamp = float(updated or 0)
        if stamp <= 0:
            return ""
        moment = datetime.datetime.fromtimestamp(stamp)
    except (TypeError, ValueError, OverflowError, OSError):
        return ""
    today = datetime.date.today()
    day = moment.date()
    if day == today:
        return f"today {moment:%H:%M}"
    if day == today - datetime.timedelta(days=1):
        return "yesterday"
    month = _MONTHS[day.month - 1]
    return f"{day.day} {month}" if day.year == today.year else f"{day.day} {month} {day.year}"


def _go_row(where: str, label: str, status: str = "", on: bool = False, also: str = "") -> str:
    """A row that steps into the screen ``where``: its name, what is in it, a chevron."""
    prefix = ui.PREFIX
    said = (f'<span class="{prefix}-go-status" data-on="{"true" if on else "false"}">'
            f'{ui.escape(status)}</span>' if status else "")
    lit = f'<span class="{prefix}-go-on">{ui.escape(also)}</span>' if also else ""
    return (f'<button type="button" class="{prefix}-go-row" data-mc-go="{ui.escape(where)}">'
            f'<span class="{prefix}-go-text"><span class="{prefix}-go-label">{ui.escape(label)}</span>'
            f'{said}{lit}</span>{CHEVRON}</button>')


def _long_row(box: str, label: str, text, empty: str, *, title: str = "", subtitle: str = "",
              placeholder: str = "") -> str:
    """A long text as one row: its name and its beginning. A tap opens the
    shared sheet's large box on the hidden box ``box`` (the page's)."""
    prefix = ui.PREFIX
    words = " ".join(str(text or "").split())
    attributes = (f'data-mc-long="{ui.escape(box)}" '
                  f'data-mc-long-title="{ui.escape(title or label)}"')
    if subtitle:
        attributes += f' data-mc-long-subtitle="{ui.escape(subtitle)}"'
    if placeholder:
        attributes += f' data-mc-long-placeholder="{ui.escape(placeholder)}"'
    return (f'<button type="button" class="{prefix}-go-row {prefix}-long-row" '
            f'aria-haspopup="dialog" {attributes}>'
            f'<span class="{prefix}-go-text"><span class="{prefix}-go-label">{ui.escape(label)}</span>'
            f'<span class="{prefix}-go-status" data-empty="{"false" if words else "true"}">'
            f'{ui.escape(_short(words, 90) if words else empty)}</span></span>{CHEVRON}</button>')


def _section_status(label, bare: str = "Off", on=None) -> str:
    """What a section of More has in force, under its title: the part of its
    label after the name (``Emotion · happy`` is ``happy``), else ``bare``.

    Drawn in the accent while something is in force -- not when it says Off
    (``Emotion · Off``, ``Injection · 3 words, off``) -- unless ``on`` says
    otherwise: a reading such as the context window's is never "on"."""
    prefix = ui.PREFIX
    text = str(label or "")
    _, cut, value = text.partition(" · ")
    said = value if cut else bare
    if not said:
        return f'<div class="{prefix}-section-status"></div>'
    if on is None:
        on = bool(cut) and value != "Off" and not value.endswith(", off")
    return (f'<div class="{prefix}-section-status">'
            f'<span class="{prefix}-section-value" data-on="{"true" if on else "false"}">'
            f'{ui.escape(said)}</span></div>')


# -- on top: this thread --------------------------------------------------------- #


def _starred(who, identifier) -> bool:
    try:
        return bool(who and identifier) and str(identifier) in _chats().pinned(who)
    except Exception:
        logger.debug("Model Chain: could not read the starred threads", exc_info=True)
        return False


def _thread_card(who, identifier, conversation=None) -> str:
    """The thread open: its title, how long it is and when, its star and a pencil."""
    prefix = ui.PREFIX
    if conversation is None and who and identifier:
        conversation = _load(who, identifier)
    if conversation is None:
        hint = "+ New thread starts one." if who else "Choose who you are talking to first."
        return (_card_title("Thread")
                + f'<div class="{prefix}-thread-now"><span class="{prefix}-go-text">'
                  f'<span class="{prefix}-go-label">No thread open</span>'
                  f'<span class="{prefix}-go-status">{hint}</span></span></div>')
    count = len(conversation.messages)
    when = _when(getattr(conversation, "updated", 0))
    meta = (f"{count} message{'' if count == 1 else 's'}" + (f" · {when}" if when else "")
            if count else "No messages yet")
    pinned = _starred(who, conversation.identifier)
    star_says = "Remove from favourites" if pinned else "Add to favourites"
    whose, thread = ui.escape(who), ui.escape(conversation.identifier)
    return (_card_title("Thread")
            + f'<div class="{prefix}-thread-now">'
              f'<span class="{prefix}-go-text"><span class="{prefix}-go-label">'
              f'{ui.escape(conversation.title)}</span>'
              f'<span class="{prefix}-go-status">{ui.escape(meta)}</span></span>'
              f'<button type="button" class="{prefix}-thread-star" data-character="{whose}" '
              f'data-thread="{thread}" aria-pressed="{"true" if pinned else "false"}" '
              f'aria-label="{star_says}" title="{star_says}">'
              f'{STAR.format(fill="currentColor" if pinned else "none")}</button>'
              f'<button type="button" class="{prefix}-thread-rename" '
              f'data-mc-press="{ui.ident("chat", "rename-start")}" '
              f'aria-label="Rename this thread" title="Rename this thread">{PENCIL}</button></div>')


def _thread_danger(who, identifier, conversation=None) -> str:
    """The Threads screen's Danger zone: what a delete would take, asked first."""
    prefix = ui.PREFIX
    if conversation is None and who and identifier:
        conversation = _load(who, identifier)
    if conversation is None:
        return ""
    count = len(conversation.messages)
    question = (f"Delete this thread and its {count} message{'' if count == 1 else 's'}?"
                if count else "Delete this thread?")
    return (_card_title("Danger zone")
            + f'<div class="{prefix}-danger-question">{question}</div>'
              f'<button type="button" class="{prefix}-danger-ask" data-mc-ask="thread">'
              f'Delete “{ui.escape(conversation.title)}”…</button>')


def _start_rename(who, identifier):
    """The pencil: the title box, holding the title, and its Cancel and Save."""
    conversation = _load(who, identifier) if who and identifier else None
    if conversation is None:
        return gr.update(visible=False), gr.update(visible=False)
    return gr.update(value=conversation.title, visible=True), gr.update(visible=True)


# -- on top: the system prompt --------------------------------------------------- #


def _loaded_character(who):
    try:
        return _characters().load(who) if str(who or "").strip() else None
    except Exception:
        logger.debug("Model Chain: could not read a character", exc_info=True)
        return None


def _thread_adds(who, identifier) -> list:
    """What the thread puts at the end of its system prompt, in a few words."""
    adds = []
    if not (who and identifier):
        return adds
    reading = _context_reading(who, identifier)
    if reading and reading.get("summary"):
        adds.append("a summary of earlier messages")
    try:
        import mc_llm_injection

        record = _injection_record(who, identifier)
        if record.prompt and mc_llm_injection.entries_of(record):
            adds.append("word choice")
    except Exception:
        logger.debug("Model Chain: could not read this thread's injected words", exc_info=True)
    emotion = _emotion_of(who, identifier)
    try:
        import mc_llm_emotions

        steering = mc_llm_emotions.mode()
    except Exception:
        steering = "system"
    if emotion and steering == "system":
        adds.append(f"Emotion ({_short(emotion, 32)})")
    state = _thread_state(who, identifier)
    if state.thinks and state.model is not None and state.model.thinks:
        adds.append(f"Thinking ({mc_llm_thinking.LEVEL_NAMES.get(state.level, state.level)})")
    return adds


def _system_card(who, identifier) -> str:
    """The system prompt in force for the character, its beginning, and what the
    thread adds to it. Edited in the full-window editor alone (2026-12-05)."""
    import re

    prefix = ui.PREFIX
    loaded = _loaded_character(who)
    if loaded is None:
        return f'<div class="{prefix}-card-line">Choose who you are talking to first.</div>'
    own = bool((loaded.system or "").strip())
    source = (f"Override saved for {loaded.name}" if own
              else f"Default, built from {loaded.name}’s Context and your persona")
    preview = _short(re.sub(r"\n{2,}", "\n", _system_preview(loaded.name, loaded.context,
                                                           loaded.system)), 150)
    adds = _thread_adds(who, identifier)
    return (f'<div class="{prefix}-card-line" data-own="{"true" if own else "false"}">'
            f'{ui.escape(source)}</div>'
            f'<p class="{prefix}-system-preview">{ui.escape(preview)}</p>'
            + (f'<div class="{prefix}-card-line {prefix}-system-adds">This thread adds: '
               f'{ui.escape(", ".join(adds))}</div>' if adds else ""))


def _system_views(who, identifier, editing="", name="", greeting="", context="") -> list:
    """The system card and the editor's rows, after the full-window editor saved
    or restored a system prompt (the page presses for it)."""
    return [_system_card(who, identifier), _character_texts(editing, name, greeting, context)]


# -- on top: the character ------------------------------------------------------- #


def _initial(name) -> str:
    return (str(name or "").strip()[:1] or "?").upper()


def _character_card(who) -> str:
    """Who you are talking to; a tap steps into every character."""
    prefix = ui.PREFIX
    name = str(who or "").strip()
    return (_card_title("Character")
            + f'<button type="button" class="{prefix}-go-row {prefix}-who-row" '
              f'data-mc-go="characters">'
              f'<span class="{prefix}-initial" aria-hidden="true">{ui.escape(_initial(name))}</span>'
              f'<span class="{prefix}-go-text"><span class="{prefix}-go-status">Talking to</span>'
              f'<span class="{prefix}-go-label">{ui.escape(name or "No one yet")}</span></span>'
              f'{CHEVRON}</button>')


def _edit_label(who) -> str:
    name = str(who or "").strip()
    return f"Edit {name}" if name else "Edit"


def _thread_count(name) -> int:
    """How many threads a character has: its folder's chats, its records apart."""
    try:
        folder = _chats().folder(name)
        if not folder.is_dir():
            return 0
        return sum(1 for path in folder.glob("*.json") if not path.name.startswith("."))
    except Exception:
        logger.debug("Model Chain: could not count a character's threads", exc_info=True)
        return 0


def _character_rows(who) -> str:
    """Every character, its threads counted; a tap talks to it (the page
    nominates the name into ``character_at``, :func:`_character_pressed`)."""
    prefix = ui.PREFIX
    names = _character_choices()
    if not names:
        return (f'<div class="{prefix}-thread-empty">No characters yet: + New character writes '
                f'one.</div>')
    rows = []
    for name in names:
        here = name == (who or "")
        count = _thread_count(name)
        meta = f"{count} thread{'' if count == 1 else 's'}" + (" · talking now" if here
                                                              else "")
        rows.append(f'<button type="button" class="{prefix}-character-row" '
                    f'data-character="{ui.escape(name)}"'
                    f'{" aria-current=" + chr(34) + "true" + chr(34) if here else ""}>'
                    f'<span class="{prefix}-initial" aria-hidden="true">'
                    f'{ui.escape(_initial(name))}</span>'
                    f'<span class="{prefix}-go-text"><span class="{prefix}-go-label">'
                    f'{ui.escape(name)}</span><span class="{prefix}-go-status">{meta}</span>'
                    f'</span></button>')
    return (f'<div class="{prefix}-character-list" role="list" aria-label="Characters">'
            f'{"".join(rows)}</div>')


def _character_pressed(who, nomination):
    """A row of the character list, pressed: "Talking to" becomes that character,
    and its change handler opens its thread (:func:`_select_character`)."""
    import json

    try:
        asked = json.loads(nomination or "{}")
    except ValueError:
        return gr.update()
    name = str(asked.get("character") or "").strip() if isinstance(asked, dict) else ""
    if not name or name == (who or ""):
        return gr.update()
    found = _character_choices()
    if name not in found:
        return gr.update()
    return gr.update(choices=found, value=name)


def _character_texts(editing, name="", greeting="", context="") -> str:
    """The editor's long texts as rows: Greeting and Context open the shared
    sheet's large box, the system prompt the full-window editor -- only for a
    character on disk, whose prompt the editor reads and writes."""
    prefix = ui.PREFIX
    existing = str(editing or "").strip()
    whose = str(name or "").strip() or existing or "New character"
    rows = [_long_row(GREETING_BOX, "Greeting", greeting, "Empty", subtitle=whose),
            _long_row(CONTEXT_BOX, "Context", context, "Who the character is.",
                      subtitle=whose, placeholder="Who the character is.")]
    if existing:
        loaded = _loaded_character(existing)
        own = bool(loaded is not None and (loaded.system or "").strip())
        said = "Override saved" if own else "Default, built from Context and your persona"
        rows.append(f'<button type="button" class="{prefix}-go-row {prefix}-long-row" '
                    f'aria-haspopup="dialog" data-mc-system="{ui.escape(existing)}">'
                    f'<span class="{prefix}-go-text"><span class="{prefix}-go-label">'
                    f'System prompt</span><span class="{prefix}-go-status">{said}</span></span>'
                    f'{CHEVRON}</button>')
    title = f"Edit {existing}" if existing else "New character"
    return (f'<div class="{prefix}-character-texts" data-mc-title="{ui.escape(title)}">'
            f'{"".join(rows)}</div>')


def _character_danger(editing) -> str:
    """The editor's Danger zone. A delete takes the character's file and
    picture; its threads stay in their folder (``CharacterStore.delete``)."""
    prefix = ui.PREFIX
    existing = str(editing or "").strip()
    if not existing:
        return ""
    return (_card_title("Danger zone")
            + f'<div class="{prefix}-danger-question">Delete {ui.escape(existing)}? The character '
              f'file and picture go; the threads stay on disk.</div>'
              f'<button type="button" class="{prefix}-danger-ask" data-mc-ask="character">'
              f'Delete {ui.escape(existing)}…</button>')


# -- on top: More, and its six sections ------------------------------------------ #


def _injection_status(who, identifier) -> tuple[str, bool]:
    label = _injection_label(who, identifier)
    _, cut, value = label.partition(" · ")
    on = bool(cut) and not value.endswith(", off")
    return (value if cut else "Off"), on


def _more_row(who, identifier) -> str:
    """The top's last row: More, what is in it, and what of it is on."""
    on = []
    emotion = _emotion_of(who, identifier)
    if emotion:
        on.append(f"Emotion ({_short(emotion, 32)})")
    if _start_of(who, identifier):
        on.append("Start reply with")
    if _injection_status(who, identifier)[1]:
        on.append("Injection")
    return _go_row("more", "More",
                   "Emotion, Start reply with, Context window, Injection, Voice, You",
                   also=("On: " + ", ".join(on)) if on else "")


def _more_rows(who, identifier) -> str:
    """More's six sections, each a row saying what it has in force."""
    emotion = _emotion_of(who, identifier)
    start = _start_of(who, identifier)
    reading = _context_reading(who, identifier)
    if reading:
        context = (f"{int(reading.get('used') or 0):,} of {int(reading.get('limit') or 0):,} "
                   f"tokens" + (" · summary" if reading.get("summary") else ""))
    else:
        context = "No thread open"
    injection, injected = _injection_status(who, identifier)
    rows = [("emotion", "Emotion", _short(emotion, 40) if emotion else "Off", bool(emotion)),
            ("start", "Start reply with", _short(start, 40) if start else "Not set", bool(start)),
            ("context", "Context window", context, False),
            ("injection", "Injection", injection, injected),
            ("voice", "Voice", "Dictation and reading aloud", False),
            ("you", "You", "Your name, picture and about you", False)]
    return (f'<div class="{ui.PREFIX}-more-list">'
            + "".join(_go_row(where, label, status, on) for where, label, status, on in rows)
            + _descriptions_row(who) + _notes_row(who)
            + "</div>")


def _notes_row(who) -> str:
    """Picture notes, as a row beside Video descriptions: what each character noted of
    the pictures it was shown (mc_llm_picture_notes), opened on the pop-over by
    ``llm_studio.js`` (``mcMedia.notesLibrary``)."""
    prefix = ui.PREFIX
    count = 0
    try:
        import mc_llm_picture_notes

        count = len(mc_llm_picture_notes.listing(str(who or "")))
    except Exception:
        logger.debug("Model Chain: could not count the picture notes", exc_info=True)
    status = (f"{count} by {who}" if count and who else "What each character noted of its pictures")
    return (f'<button type="button" class="{prefix}-go-row {prefix}-library-row" '
            f'aria-haspopup="dialog" data-mc-library="picture-notes" '
            f'data-mc-library-character="{ui.escape(str(who or ""))}">'
            f'<span class="{prefix}-go-text"><span class="{prefix}-go-label">Picture notes</span>'
            f'<span class="{prefix}-go-status" data-on="false">{ui.escape(status)}</span></span>'
            f'{CHEVRON}</button>')


def _descriptions_row(who) -> str:
    """Video descriptions as a row of More: what the character wrote down about the
    videos it was shown (mc_llm_video_descriptions), opened on the pop-over by
    ``llm_studio.js`` (``mcMedia.library``) -- read, edited or deleted there."""
    prefix = ui.PREFIX
    count = 0
    try:
        import mc_llm_video_descriptions

        count = len(mc_llm_video_descriptions.listing(str(who or "")))
    except Exception:
        logger.debug("Model Chain: could not count the video descriptions", exc_info=True)
    status = (f"{count} by {who}" if count and who else "What each character saw in its videos")
    return (f'<button type="button" class="{prefix}-go-row {prefix}-library-row" '
            f'aria-haspopup="dialog" data-mc-library="video-descriptions" '
            f'data-mc-library-character="{ui.escape(str(who or ""))}">'
            f'<span class="{prefix}-go-text"><span class="{prefix}-go-label">Video descriptions</span>'
            f'<span class="{prefix}-go-status" data-on="false">{ui.escape(status)}</span></span>'
            f'{CHEVRON}</button>')


def _words_row(words) -> str:
    """Injection's Words as a row: a tap opens them in the shared sheet's large box."""
    return _long_row(WORDS_BOX, "Words", words, "None yet", title="Injection words",
                     subtitle="One a line. A strength after a word: +2 if none, -4 to make "
                              "it rarer, ban to never use it.",
                     placeholder="rain +2\nlantern\ntapestry -4\ndelve ban")


def _about_row(description) -> str:
    """You's About you as a row: a tap opens it in the shared sheet's large box."""
    return _long_row(ABOUT_BOX, "About you", description, "Empty", subtitle="You")


def _conversation_cards(who, identifier) -> list:
    """The cards on top and the lists a step in, in ``cards``' order: the thread,
    the system prompt, the character, Edit, More and its rows, the characters,
    the thread's Danger zone, the pictures the model sees and their note, and
    whether there are favourites."""
    conversation = _load(who, identifier) if who and identifier else None
    return [_thread_card(who, identifier, conversation), _system_card(who, identifier),
            _character_card(who), gr.update(value=_edit_label(who), interactive=bool(who)),
            _more_row(who, identifier), _more_rows(who, identifier), _character_rows(who),
            _thread_danger(who, identifier, conversation),
            *_pictures_card(_context_reading(who, identifier)), _favourites_section()]


# -- the thread's generation settings, and the model's defaults -------------------- #
#
# A thread keeps its own choices, a model its defaults (mc_llm_generation), and
# both are read where every request is built: these controls show what is in
# force and keep what is moved, nothing more. The same controls are built twice
# -- the thread's, on top and in More settings, and the model's defaults -- and
# each set is drawn whole by one function, in one order.

MORE_DRAWN = ("more_context", "more_thinking", "thinking_state", "thinking_length",
              "keep_thinking", "presence_penalty", "repeat_penalty", "frequency_penalty",
              "repeat_last_n", "dry_on", "dry", "dry_multiplier", "dry_allowed_length",
              "dry_base", "dry_penalty_last_n", "dynatemp_range", "xtc_probability",
              "xtc_threshold", "seed_mode", "seed", "more_bar", "more_bar_line")
"""More settings, in the order drawn (:func:`_more_settings` builds them)."""

THREAD_DRAWN = (("head", "thinking") + mc_llm_generation.TOP_KEYS
                + ("reply_tokens", "more_row", "bar", "bar_line") + MORE_DRAWN)
"""What :func:`_generation_view` answers, in order: the Generation card and its
More settings."""

DEFAULTS_DRAWN = (("model", "thinking", "line") + mc_llm_generation.TOP_KEYS
                  + ("reply_tokens", "more_row", "bar", "bar_line", "foot") + MORE_DRAWN)
"""What :func:`_defaults_view` answers, in order: the model's defaults and theirs."""

GENERATION_CHOSEN = (("thinking",) + mc_llm_generation.TOP_KEYS
                     + ("reply_tokens", "thinking_length", "keep_thinking", "presence_penalty",
                        "repeat_penalty", "frequency_penalty", "repeat_last_n", "dry_on",
                        "dry_multiplier", "dry_allowed_length", "dry_base",
                        "dry_penalty_last_n", "dynatemp_range", "xtc_probability",
                        "xtc_threshold", "seed_mode", "seed"))
"""The controls that keep something when a person moves them."""

REREAD_KEYS = frozenset({"thinking", "keep_thinking"})
"""Controls whose change can be a new front for every later prompt: the effort
is written into the prompt's first line, and keeping earlier thinking sends the
past replies' reasoning back. The status line follows the read that follows."""

MORE_OWN = (mc_llm_generation.LENGTH_KEY, mc_llm_generation.KEEP_KEY) + mc_llm_generation.MORE_KEYS

DRY_FLOOR = 0.05
"""DRY's Strength slider starts here: its switch is what turns it off."""

SEED_MODES = (("New each reply", "new"), ("Same every reply", "same"))

LABELS = {
    "temperature": ("Temperature", ""),
    "top_p": ("Top-p", ""),
    "top_k": ("Top-k", ""),
    "min_p": ("Min-p", ""),
    "presence_penalty": ("Presence penalty", "A word already used is less likely again. 0 = off"),
    "repeat_penalty": ("Repeat penalty", "Lowers words seen within the range. 1 = off"),
    "frequency_penalty": ("Frequency penalty",
                          "The more a word is used, the less likely. 0 = off"),
    "repeat_last_n": ("Penalty range", "How far back the penalties look. 0 = off"),
    "dry_multiplier": ("Strength", "0.8 is a usual start"),
    "dry_allowed_length": ("Allowed length", "Repeated before it starts"),
    "dry_base": ("Base", "How fast it grows with the run"),
    "dry_penalty_last_n": ("Range", "How far back DRY looks. 0 = off"),
    "dynatemp_range": ("Dynamic temperature",
                       "Up or down by this, higher where the model is unsure"),
    "xtc_probability": ("XTC", "How often the likeliest words are dropped"),
    "xtc_threshold": ("XTC threshold", "Words likelier than this can be dropped"),
}
"""Each slider's label and the line under it, as the pop-up shows them."""

NAMES = {"thinking": "Thinking", "thinking_length": "Thinking length",
         "keep_thinking": "Keep earlier thinking", "seed": "Seed"}
"""What a setting is called where it is named alone (the bar's line)."""

_CARD_LEVEL = {"qwen4exp": "high"}
"""A card's own thinking default, which the notes name: Qwen4's is High. The
default kept is Off, at the user's word ("keep off as default")."""


def _setting_name(key: str) -> str:
    setting = mc_llm_generation.BY_KEY.get(key)
    return NAMES.get(key) or (setting.label if setting is not None else key)


def _marked(label: str, own: bool, mode: str) -> str:
    """A control's label, saying when its value is the thread's own (or, for
    the defaults, yours) rather than what it would be anyway."""
    if not own:
        return label
    return f"{label} · {'this thread’s own' if mode == 'thread' else 'yours'}"


CHOSEN_TRIGGER = ui.CHOSEN_TRIGGER
"""LLM Studio's one rule for a kept control's event (:data:`mc_llm_ui.CHOSEN_TRIGGER`)."""


def _chosen_events(control) -> list:
    """The events a control keeps its value on: a person moving it (``input``,
    never the server drawing it), and a slider's release as well, so the value
    kept is the last one whichever request lands last."""
    events = [control.input]
    if isinstance(control, gr.Slider):
        events.append(control.release)
    return events


def _which(mode: str) -> str:
    return "generation" if mode == "thread" else "defaults"


def _thinking_control(mode: str):
    """Thinking: Off, Low, High, Extra high -- shown for a model that thinks."""
    control = gr.Radio(
        choices=[(mc_llm_thinking.LEVEL_NAMES[level], level)
                 for level in mc_llm_thinking.LEVELS],
        value=mc_llm_thinking.DEFAULT_LEVEL, visible=False, interactive=True,
        label="Thinking" if mode == "thread" else "Thinking for new threads",
        elem_id=ui.ident("chat", _which(mode) + "-thinking"),
        elem_classes=ui.classes("thinking-levels"))
    control.do_not_save_to_config = True
    return control


def _generation_control(setting, mode: str):
    """One slider of Generation or More settings, for the thread or the defaults.

    Out of Forge's ``ui-config.json``, as the seed box is (:func:`ui.seed_box`):
    the host writes a labelled control's stored value -- and a slider's range --
    back over what is built, and these share their labels with other controls
    in LLM Studio's tab. Their values are the thread's or the model's, and
    nothing else's.
    """
    label, info = LABELS.get(setting.key, (setting.label, ""))
    minimum = DRY_FLOOR if setting.key == "dry_multiplier" else setting.minimum
    value = mc_llm_generation.value_of(setting, setting.default)
    control = gr.Slider(label=label, minimum=minimum, maximum=setting.maximum,
                        step=setting.step, value=max(value, minimum), info=info or None,
                        elem_id=ui.ident("chat", _which(mode) + "-"
                                         + setting.key.replace("_", "-")))
    control.do_not_save_to_config = True
    return control


def _length_choices(lengths, value, recommended) -> list:
    """``(label, value)`` for a length list: the lengths, and the value in force
    when it is not one of them, the recommended one said."""
    found = sorted(set(int(length) for length in lengths) | {int(value)})
    return [(f"{length:,} tokens" + (" · recommended" if length == recommended else ""),
             length) for length in found]


def _reply_control(mode: str):
    """Reply length: up to 131,072 tokens, never more than the context."""
    lengths = mc_llm_generation.REPLY_LENGTHS
    default = mc_llm_generation.REPLY_DEFAULT
    control = gr.Dropdown(label="Reply length", choices=_length_choices(lengths, default, default),
                          value=default, interactive=True, min_width=0,
                          elem_id=ui.ident("chat", _which(mode) + "-reply-tokens"))
    control.do_not_save_to_config = True
    return control


def _more_settings(mode: str) -> dict:
    """More settings: the thinking's length and its keeping (a model that thinks),
    repetition, DRY, variety and the seed, by the keys :data:`MORE_DRAWN` names."""
    built = {}
    which = _which(mode)
    built["more_context"] = gr.HTML("", elem_id=ui.ident("chat", which + "-more-context"))
    with gr.Column(visible=False, elem_classes=ui.classes("more-group")) as thinking_group:
        built["thinking_state"] = gr.HTML(_card_title("Thinking"))
        built["thinking_length"] = gr.Dropdown(
            label="Thinking length",
            choices=_length_choices(mc_llm_thinking.LENGTHS, mc_llm_thinking.DEFAULT_LENGTH,
                                    mc_llm_thinking.DEFAULT_LENGTH),
            value=mc_llm_thinking.DEFAULT_LENGTH, interactive=True, min_width=0,
            info="The most it may think before the answer starts. The answer then has its "
                 "own Reply length.",
            elem_id=ui.ident("chat", which + "-thinking-length"))
        built["keep_thinking"] = gr.Checkbox(
            label="Keep earlier thinking", value=True,
            elem_id=ui.ident("chat", which + "-keep-thinking"))
    built["more_thinking"] = thinking_group
    with gr.Column(elem_classes=ui.classes("more-group")):
        gr.HTML(_card_title("Repetition"))
        for key in ("presence_penalty", "repeat_penalty", "frequency_penalty", "repeat_last_n"):
            built[key] = _generation_control(mc_llm_generation.BY_KEY[key], mode)
    with gr.Column(elem_classes=ui.classes("more-group")):
        built["dry_on"] = gr.Checkbox(label="DRY", value=False,
                                      info="Stops runs of words it has already written",
                                      elem_id=ui.ident("chat", which + "-dry"))
        with gr.Column(visible=False, elem_classes=ui.classes("more-dry")) as dry:
            for key in ("dry_multiplier", "dry_allowed_length", "dry_base",
                        "dry_penalty_last_n"):
                built[key] = _generation_control(mc_llm_generation.BY_KEY[key], mode)
        built["dry"] = dry
    with gr.Column(elem_classes=ui.classes("more-group")):
        gr.HTML(_card_title("Variety"))
        for key in ("dynatemp_range", "xtc_probability", "xtc_threshold"):
            built[key] = _generation_control(mc_llm_generation.BY_KEY[key], mode)
    with gr.Column(elem_classes=ui.classes("more-group")):
        built["seed_mode"] = gr.Radio(choices=list(SEED_MODES), value="new", label="Seed",
                                      interactive=True,
                                      elem_id=ui.ident("chat", which + "-seed-mode"),
                                      elem_classes=ui.classes("seed-modes"))
        built["seed"] = ui.seed_box(info="", label="Seed", value=mc_llm_generation.SAME_SEED,
                                    minimum=0, visible=False,
                                    elem_id=ui.ident("chat", which + "-seed"))
    for control in built.values():
        if isinstance(control, (gr.Dropdown, gr.Checkbox, gr.Radio)):
            control.do_not_save_to_config = True
    return built


def _thread_state(who, identifier):
    """The thread's settings in force (mc_llm_generation.thread_in_force), or the
    package's own defaults when they cannot be read. Never raises."""
    try:
        return mc_llm_generation.thread_in_force(who or "", identifier or "")
    except Exception:
        logger.debug("Model Chain: could not read this thread's generation settings",
                     exc_info=True)
        return _fallback_state()


def _fallback_state():
    values = {setting.key: mc_llm_generation.value_of(setting, setting.default)
              for setting in mc_llm_generation.SETTINGS}
    values.update({mc_llm_generation.THINKING_KEY: mc_llm_thinking.DEFAULT_LEVEL,
                   mc_llm_generation.LENGTH_KEY: mc_llm_thinking.DEFAULT_LENGTH,
                   mc_llm_generation.KEEP_KEY: True})
    return mc_llm_generation.InForce(model=None, level=mc_llm_thinking.DEFAULT_LEVEL, own={},
                                     base=dict(values), values=dict(values))


def _recommended_set(state) -> dict:
    """The model's recommended values for the set the state uses, its thinking
    keys among them."""
    try:
        found = mc_llm_generation.recommended(state.model)
    except Exception:
        logger.debug("Model Chain: could not read a model's recommended values", exc_info=True)
        return dict(state.base)
    values = dict(found["sets"].get(state.set) or found["sets"][mc_llm_generation.OFF_SET])
    values.update(found["model"])
    return values


def _context_tokens() -> int:
    try:
        return int(_context_size())
    except Exception:
        return 0


def _card_name(model) -> str:
    """A thinking model's card's name (Qwen4), else the model's own."""
    if model is None:
        return ""
    card = mc_llm_generation.RECOMMENDED.get(model.architecture, {})
    return str(card.get("name") or model.name)


def _think_note(model, level, mode: str) -> str:
    """What a thinking level does, under the four choices."""
    card = _card_name(model)
    card_level = _CARD_LEVEL.get(getattr(model, "architecture", ""), "")
    if level == "off":
        note = ("No thinking: replies start at once." if mode == "defaults"
                else "No thinking: the reply starts at once.")
        if mode == "defaults" and card_level:
            note += (f" {card}’s own default is "
                     f"{mc_llm_thinking.LEVEL_NAMES[card_level]}.")
    elif level == "low":
        note = "A little thinking first, for quick answers."
    elif level == "high":
        note = "Thinks before it answers, for most things."
        if card_level == "high":
            note += f" {card}’s own default."
    else:
        note = "Thinks longest, where quality matters most."
    if mode == "thread":
        note += " Changing it reads the conversation again in the background."
    return note


def _keep_note(keep: bool, model) -> str:
    if keep:
        card = mc_llm_generation.RECOMMENDED.get(getattr(model, "architecture", ""), {})
        return ("Earlier replies keep their thinking, so a new reply starts sooner."
                + (f" {_card_name(model)}’s default."
                   if card.get(mc_llm_generation.KEEP_KEY) else ""))
    return ("Only the latest reply keeps its thinking: the conversation lasts longer in its "
            "window, and each message reads the last reply again.")


def _reply_note(state) -> str:
    if state.thinks:
        return ("The longest the answer may be. The thinking before it has a length of its "
                "own, in More settings.")
    tokens = _context_tokens()
    return ("The longest one reply may be."
            + (f" The conversation itself holds {tokens:,} tokens, set in Setup."
               if tokens else ""))


def _following(state) -> str:
    """Where the thread's settings come from, under Generation's heading."""
    model = state.model
    if model is None:
        return "This thread, from llama.cpp’s defaults: no model is chosen in Setup."
    try:
        source = ("your defaults" if mc_llm_generation.differing(model)
                  else "the recommended values")
    except Exception:
        source = "the recommended values"
    tail = (" with thinking" if state.thinks else " without thinking") if model.thinks else ""
    return f"This thread, from {source} for {model.name}{tail}"


def _generation_head(state) -> str:
    """Generation's heading, its Defaults… and where the values come from."""
    prefix = ui.PREFIX
    head = (f'<div class="{prefix}-card-head">{_card_title("Generation")}'
            f'<button type="button" class="{prefix}-card-link" data-mc-go="defaults">'
            f'Defaults…</button></div>')
    if state is None:
        return head
    return head + f'<div class="{prefix}-card-line">{ui.escape(_following(state))}</div>'


def _more_settings_row(mode: str, state) -> str:
    """The row into More settings: what is there, and how much of it is the
    thread's own (or yours)."""
    thinks = state is not None and state.model is not None and state.model.thinks
    listed = ("Thinking, repetition, DRY, variety, seed" if thinks
              else "Repetition, DRY, variety, seed")
    count = sum(1 for key in MORE_OWN if state is not None and key in state.own)
    if count:
        listed += (f" · {count} this thread’s own" if mode == "thread"
                   else f" · {count} yours")
    return _go_row("generation-more" if mode == "thread" else "defaults-more", "More settings",
                   listed)


def _bar_line(state) -> str:
    keys = state.own_keys()
    names = [_setting_name(key) for key in keys]
    if not keys:
        return ""
    if len(keys) == 1:
        line = f"{names[0]} is this thread’s own."
    elif len(keys) == 2:
        line = f"{names[0]} and {names[1]} are this thread’s own."
    else:
        line = f"{len(keys)} settings are this thread’s own."
    return f'<span class="{ui.PREFIX}-bar-text">{ui.escape(line)}</span>'


def _defaults_bar_line(count: int) -> str:
    if count <= 0:
        return ""
    line = ("1 setting differs from the recommended values." if count == 1
            else f"{count} settings differ from the recommended values.")
    return f'<span class="{ui.PREFIX}-bar-text">{line}</span>'


def _differing(model) -> int:
    try:
        return mc_llm_generation.differing(model)
    except Exception:
        return 0


def _top_values(state, mode: str, recommended: dict) -> dict:
    """Thinking, the four, Reply length, the row into More settings and the bar."""
    values, own, model = state.values, set(state.own), state.model
    found = {"thinking": gr.update(
        value=state.level, visible=bool(model is not None and model.thinks),
        label=_marked("Thinking" if mode == "thread" else "Thinking for new threads",
                      mc_llm_generation.THINKING_KEY in own, mode),
        info=_think_note(model, state.level, mode))}
    for key in mc_llm_generation.TOP_KEYS:
        found[key] = gr.update(value=values.get(key),
                               label=_marked(LABELS[key][0], key in own, mode))
    reply = int(values.get("reply_tokens") or mc_llm_generation.REPLY_DEFAULT)
    lengths = mc_llm_generation.choices_below(mc_llm_generation.REPLY_LENGTHS,
                                              _context_tokens())
    found["reply_tokens"] = gr.update(
        value=reply, choices=_length_choices(lengths, reply, recommended.get("reply_tokens")),
        label=_marked("Reply length", "reply_tokens" in own, mode),
        **({"info": _reply_note(state)} if mode == "thread" else {}))
    found["more_row"] = _more_settings_row(mode, state)
    if mode == "thread":
        found["bar"] = gr.update(visible=bool(state.own))
        found["bar_line"] = _bar_line(state)
    else:
        count = _differing(model)
        found["bar"] = gr.update(visible=count > 0)
        found["bar_line"] = _defaults_bar_line(count)
    return found


def _more_values(state, mode: str, recommended: dict) -> dict:
    """More settings, by the keys of :data:`MORE_DRAWN`."""
    values, own, model = state.values, set(state.own), state.model
    name = model.name if model is not None else ""
    found = {}
    if mode == "thread":
        found["more_context"] = (f'<div class="{ui.PREFIX}-card-line">This thread'
                                 + (f" · {ui.escape(name)}" if name else "") + "</div>")
        thinking = (f"This thread thinks: {mc_llm_thinking.LEVEL_NAMES[state.level]}."
                    if state.thinks
                    else "This thread doesn’t think now. These apply when it does.")
    else:
        found["more_context"] = (f'<div class="{ui.PREFIX}-card-line">Defaults for '
                                 f'{ui.escape(name or "llama.cpp")}</div>')
        thinking = f"Used whenever a thread on {name} thinks."
    found["more_thinking"] = gr.update(visible=bool(model is not None and model.thinks))
    found["thinking_state"] = (_card_title("Thinking")
                               + f'<div class="{ui.PREFIX}-card-line">{ui.escape(thinking)}</div>')
    length = int(values.get(mc_llm_generation.LENGTH_KEY) or mc_llm_thinking.DEFAULT_LENGTH)
    found["thinking_length"] = gr.update(
        value=length,
        choices=_length_choices(mc_llm_thinking.LENGTHS, length,
                                recommended.get(mc_llm_generation.LENGTH_KEY)),
        label=_marked("Thinking length", mc_llm_generation.LENGTH_KEY in own, mode))
    keep = bool(values.get(mc_llm_generation.KEEP_KEY, True))
    found["keep_thinking"] = gr.update(
        value=keep, info=_keep_note(keep, model),
        label=_marked("Keep earlier thinking", mc_llm_generation.KEEP_KEY in own, mode))
    for key in ("presence_penalty", "repeat_penalty", "frequency_penalty", "repeat_last_n",
                "dry_allowed_length", "dry_base", "dry_penalty_last_n", "dynatemp_range",
                "xtc_probability"):
        found[key] = gr.update(value=values.get(key),
                               label=_marked(LABELS[key][0], key in own, mode))
    dry = float(values.get("dry_multiplier") or 0)
    found["dry_on"] = gr.update(value=dry > 0, label=_marked("DRY", "dry_multiplier" in own, mode))
    found["dry"] = gr.update(visible=dry > 0)
    found["dry_multiplier"] = gr.update(
        value=max(dry, DRY_FLOOR) if dry > 0 else mc_llm_generation.DRY_ON,
        label=_marked(LABELS["dry_multiplier"][0], "dry_multiplier" in own, mode))
    xtc = float(values.get("xtc_probability") or 0)
    found["xtc_threshold"] = gr.update(
        value=values.get("xtc_threshold"), visible=xtc > 0,
        label=_marked(LABELS["xtc_threshold"][0], "xtc_threshold" in own, mode))
    seed = int(values.get("seed", -1) if values.get("seed") is not None else -1)
    found["seed_mode"] = gr.update(value="new" if seed == -1 else "same",
                                   label=_marked("Seed", "seed" in own, mode))
    found["seed"] = gr.update(value=seed if seed != -1 else mc_llm_generation.SAME_SEED,
                              visible=seed != -1)
    if mode == "thread":
        found["more_bar"] = gr.update(visible=bool(state.own))
        found["more_bar_line"] = _bar_line(state)
    else:
        count = _differing(model)
        found["more_bar"] = gr.update(visible=count > 0)
        found["more_bar_line"] = _defaults_bar_line(count)
    return found


def _settled(found: dict, order, moved: str = "") -> list:
    """``found`` in ``order``, with no value for the control a person is moving:
    a slider still under a finger, or a box still being typed in, must not be
    put back to the value of a request that left a moment ago."""
    drawn = [found[key] for key in order]
    if moved and moved in order:
        place = order.index(moved)
        update = drawn[place]
        if isinstance(update, dict):
            update = dict(update)
            update.pop("value", None)
            drawn[place] = update
    return drawn


def _thread_drawn(state, moved: str = "") -> list:
    recommended = _recommended_set(state)
    found = {"head": _generation_head(state)}
    found.update(_top_values(state, "thread", recommended))
    found.update(_more_values(state, "thread", recommended))
    return _settled(found, THREAD_DRAWN, moved)


def _generation_view(who, identifier) -> list:
    """Generation and its More settings for the thread, in :data:`THREAD_DRAWN` order."""
    return _thread_drawn(_thread_state(who, identifier))


def _kept_as(state, key: str, value):
    """``(setting, value)``: what a control's value is kept as. DRY's switch is
    its strength (0 for off, the usual start for on); the seed's two choices are
    -1 and a seed of the thread's own."""
    if key == "dry_on":
        return "dry_multiplier", (mc_llm_generation.DRY_ON if value else 0.0)
    if key == "seed_mode":
        if value == "same":
            seed = state.values.get("seed")
            seed = -1 if seed is None else int(seed)
            return "seed", (seed if seed != -1 else mc_llm_generation.SAME_SEED)
        return "seed", -1
    return key, value


def _front(state) -> dict:
    """What of a thread's thinking is written into its prompt: the effort and
    the keeping, never the length, which is the request's own."""
    try:
        fields = dict(mc_llm_generation.thinking_fields(state))
    except Exception:
        return {}
    fields.pop("reasoning_budget_tokens", None)
    return fields


def _reread(who, identifier, before, after) -> None:
    """Read the conversation again in the background when its prompt's front
    changed (mc_llm_cache_update), as a change of emotion does. Never raises."""
    if not (who and identifier) or _front(before) == _front(after):
        return
    try:
        import mc_llm_conversation_ops as ops
        from mc_llm_conversation_store import Key

        ops.rewarm(Key(character=who, thread_id=identifier))
    except Exception:
        logger.debug("Model Chain: could not read the conversation again under its thinking",
                     exc_info=True)


def _generation_chosen(key: str):
    """The handler for one control of the thread's: keep what it says.

    Answers Generation and More settings whole and the status line, which stays
    as it is unless the choice could not be kept. A value put back to what the
    thread would have anyway is the thread's own no longer, and a box emptied
    forgets the thread's choice.
    """

    def chosen(who, identifier, value):
        before = _thread_state(who, identifier)
        setting, kept = _kept_as(before, key, value)
        try:
            if kept is None:
                mc_llm_generation.choose(who, identifier, setting, None)
                after = _thread_state(who, identifier)
            else:
                after = mc_llm_generation.choose_value(who, identifier, setting, kept)
        except mc_llm_generation.Refused as refusal:
            return _thread_drawn(before, key) + [ui.notice(str(refusal), "warn")]
        except Exception:
            logger.warning("Model Chain: a thread's generation setting could not be kept",
                           exc_info=True)
            return _thread_drawn(before, key) + [
                ui.notice("That setting could not be kept.", "error")]
        _reread(who, identifier, before, after)
        return _thread_drawn(after, key) + [gr.update()]

    chosen.__name__ = f"_generation_chosen_{key}"
    return chosen


def _generation_reset(who, identifier) -> list:
    """Back to defaults: forget every choice of the thread's own."""
    before = _thread_state(who, identifier)
    if not who or not identifier:
        return _thread_drawn(before) + [
            ui.notice("Choose a character and a thread first.", "warn")]
    try:
        mc_llm_generation.reset(who, identifier)
    except Exception:
        logger.warning("Model Chain: a thread's generation settings could not be reset",
                       exc_info=True)
        return _thread_drawn(before) + [ui.notice("The settings could not be reset.", "error")]
    after = _thread_state(who, identifier)
    _reread(who, identifier, before, after)
    return _thread_drawn(after) + [ui.notice("This thread is back to its defaults.")]


def _generation_saved(who, identifier) -> list:
    """Save as defaults: the thread's own values become its model's defaults --
    its thinking the thinking new threads start with, the rest into the set for
    the thinking it uses -- and are its own no longer."""
    before = _thread_state(who, identifier)
    if not who or not identifier:
        return _thread_drawn(before) + [
            ui.notice("Choose a character and a thread first.", "warn")]
    try:
        after = mc_llm_generation.save_as_defaults(who, identifier)
    except mc_llm_generation.Refused as refusal:
        return _thread_drawn(before) + [ui.notice(str(refusal), "warn")]
    except Exception:
        logger.warning("Model Chain: a thread's generation settings could not be saved as "
                       "defaults", exc_info=True)
        return _thread_drawn(before) + [
            ui.notice("The settings could not be saved as defaults.", "error")]
    name = after.model.name if after.model is not None else "this model"
    return _thread_drawn(after) + [ui.notice(f"Saved as the defaults for {name}.")]


def _defaults_model(model_key=None):
    """The model whose defaults are shown: ``model_key``'s, else the one Setup runs."""
    try:
        current = mc_llm_generation.current()
        if not model_key or (current is not None and current.key == model_key):
            return current
        for model in mc_llm_generation.known_models():
            if model.key == model_key:
                return model
        return current
    except Exception:
        logger.debug("Model Chain: could not work out a model's defaults", exc_info=True)
        return None


def _defaults_choices(chosen) -> list:
    """``(name, key)`` of the model Setup runs, then every model with defaults kept."""
    models = []
    try:
        current = mc_llm_generation.current()
        if current is not None:
            models.append(current)
        models.extend(mc_llm_generation.known_models())
    except Exception:
        logger.debug("Model Chain: could not list the models with defaults", exc_info=True)
    if chosen is not None:
        models.append(chosen)
    seen, found = set(), []
    for model in models:
        if model.key not in seen:
            seen.add(model.key)
            found.append((model.name, model.key))
    return found


def _defaults_state(model):
    """``model``'s defaults as the screen draws them: at the thinking new threads
    start with, the user's values over its recommended ones -- and which differ."""
    try:
        defaults = mc_llm_generation.defaults_for(model)
        recommended = mc_llm_generation.recommended(model)
    except Exception:
        logger.debug("Model Chain: could not read a model's defaults", exc_info=True)
        return _fallback_state()
    thinks = model is not None and model.thinks
    level = (mc_llm_thinking.level_of(defaults["model"][mc_llm_generation.THINKING_KEY])
             if thinks else mc_llm_thinking.DEFAULT_LEVEL)
    name = mc_llm_generation.set_of(level) if thinks else mc_llm_generation.OFF_SET
    values = dict(defaults["sets"].get(name) or defaults["sets"][mc_llm_generation.OFF_SET])
    values.update(defaults["model"])
    values[mc_llm_generation.THINKING_KEY] = level
    base = dict(recommended["sets"].get(name)
                or recommended["sets"][mc_llm_generation.OFF_SET])
    base.update(recommended["model"])
    own = {key: value for key, value in values.items() if key in base and base[key] != value}
    return mc_llm_generation.InForce(model=model, level=level, own=own, base=base,
                                     values=values)


def _recommended_line(state) -> str:
    model = state.model
    if model is None:
        line = "No model is chosen in Setup: llama.cpp’s defaults, 512 reply tokens."
    elif model.thinks:
        line = (f"Recommended: {_card_name(model)}’s card, its values "
                f"{'with' if state.thinks else 'without'} thinking")
    else:
        line = "Recommended: what the model file names, else llama.cpp’s"
    return f'<div class="{ui.PREFIX}-card-line">{ui.escape(line)}</div>'


def _defaults_foot(state) -> str:
    foot = ("New threads start from these, and a thread uses them for every setting it "
            "hasn’t changed.")
    if state.model is not None and state.model.thinks:
        foot += " With thinking and without, each keeps its own values."
    return f'<p class="{ui.PREFIX}-card-foot">{foot}</p>'


def _defaults_drawn(state, moved: str = "") -> list:
    recommended = _recommended_set(state)
    model = state.model
    found = {"model": gr.update(choices=_defaults_choices(model),
                                value=model.key if model is not None else None),
             "line": _recommended_line(state), "foot": _defaults_foot(state)}
    found.update(_top_values(state, "defaults", recommended))
    found.update(_more_values(state, "defaults", recommended))
    return _settled(found, DEFAULTS_DRAWN, moved)


def _defaults_view(model_key=None) -> list:
    """The model's defaults, in :data:`DEFAULTS_DRAWN` order: the model Setup runs
    unless another one with defaults kept is chosen."""
    return _defaults_drawn(_defaults_state(_defaults_model(model_key)))


def _defaults_chosen(key: str):
    """The handler for one control of the defaults: keep it as the model's default
    (in the set for the defaults' own thinking), or forget it when it is the
    recommended value. A thread that follows the defaults follows the change,
    and is read again when its prompt's front changed."""

    def chosen(who, identifier, model_key, value):
        model = _defaults_model(model_key)
        state = _defaults_state(model)
        before = _thread_state(who, identifier)
        setting, kept = _kept_as(state, key, value)
        try:
            if setting in mc_llm_generation.MODEL_KEYS:
                mc_llm_generation.set_default(model, setting, kept)
            else:
                mc_llm_generation.set_default(model, setting, kept, level=state.level)
        except mc_llm_generation.Refused as refusal:
            return _defaults_drawn(state, key) + [ui.notice(str(refusal), "warn")]
        except Exception:
            logger.warning("Model Chain: a model's generation default could not be kept",
                           exc_info=True)
            return _defaults_drawn(state, key) + [
                ui.notice("That default could not be kept.", "error")]
        _reread(who, identifier, before, _thread_state(who, identifier))
        return _defaults_drawn(_defaults_state(model), key) + [gr.update()]

    chosen.__name__ = f"_defaults_chosen_{key}"
    return chosen


def _defaults_reset(who, identifier, model_key=None) -> list:
    """Back to recommended: forget every default of the model's that was changed."""
    model = _defaults_model(model_key)
    before = _thread_state(who, identifier)
    if model is None:
        return _defaults_drawn(_defaults_state(None)) + [
            ui.notice("No model is chosen in Setup, so there are no defaults to reset.",
                      "warn")]
    try:
        mc_llm_generation.reset_defaults(model)
    except Exception:
        logger.warning("Model Chain: a model's generation defaults could not be reset",
                       exc_info=True)
        return _defaults_drawn(_defaults_state(model)) + [
            ui.notice("The defaults could not be reset.", "error")]
    _reread(who, identifier, before, _thread_state(who, identifier))
    return _defaults_drawn(_defaults_state(model)) + [
        ui.notice(f"{model.name} is back to its recommended values.")]


# -- injected words, and the control vector ---------------------------------------- #
#
# The words are kept with the thread (mc_llm_injection) and read where every
# request in it is built; the vector is the model's (mc_llm_control_vector).
# These handlers only show what is kept and keep what is pressed.


def _injection_record(who, identifier):
    """What the thread keeps; the defaults for none, or when it cannot be read."""
    import mc_llm_injection

    if not who or not identifier:
        return mc_llm_injection.Record()
    try:
        return mc_llm_injection.for_thread(who, identifier)
    except Exception:
        logger.debug("Model Chain: could not read this thread's injected words", exc_info=True)
        return mc_llm_injection.Record()


def _injection_label(who, identifier) -> str:
    import mc_llm_injection

    label = mc_llm_injection.label(_injection_record(who, identifier))
    vector = _vector_view()
    if vector.get("vector") and vector.get("state") in ("on", "next_start", "waiting"):
        label += " \u00b7 vector"
    return label


def _injection_read(who, identifier) -> str:
    """How each word is read, as HTML: its strength, and a sentence when the
    model's tokenizer splits it. Words are the user's, so every one is escaped."""
    import html as html_module

    import mc_llm_injection
    import mc_llm_tokens

    if not who or not identifier:
        return ""
    try:
        view = mc_llm_injection.view(who, identifier, mc_llm_tokens.for_server())
    except Exception:
        logger.debug("Model Chain: could not read how a thread's words are read", exc_info=True)
        return ""
    rows = []
    for entry in view["entries"]:
        note = (f'<span class="mc-llm-injection-split">{html_module.escape(entry["note"])}'
                "</span>") if entry["note"] else ""
        rows.append(f'<li><span class="mc-llm-injection-word">'
                    f'{html_module.escape(entry["word"])}</span> '
                    f'<span class="mc-llm-injection-strength">'
                    f'{html_module.escape(entry["strength"])}</span>{note}</li>')
    for left in view["left_out"]:
        rows.append(f'<li class="mc-llm-injection-left">Left out: '
                    f"{html_module.escape(left)}</li>")
    if not rows:
        return ""
    said = ("" if view["read"] else
            '<p class="mc-llm-injection-later">Each word is read against the model\'s '
            "tokenizer once the model is running.</p>")
    return f'<ul class="mc-llm-injection-read">{"".join(rows)}</ul>{said}'


def _vector_view() -> dict:
    """The model's control vector as the menus show it; an empty answer when it
    cannot be read."""
    try:
        return mc_llm_control_vector.view()
    except Exception:
        logger.debug("Model Chain: could not read the control vector", exc_info=True)
        return {"vectors": [], "vector": "", "strength": mc_llm_control_vector.DEFAULT_STRENGTH,
                "first_layer": 1, "last_layer": 1, "layers": 0, "state": "unavailable",
                "said": "The control vector could not be read.", "folder": ""}


def _vector_choices(view) -> dict:
    """The Vector dropdown's choices and value: None, then every file in the
    folder, one that does not fit this model marked so."""
    choices = [("None", "")]
    for vector in view.get("vectors") or ():
        label = vector["name"] if vector.get("fits") else f'{vector["name"]} (does not fit)'
        choices.append((label, vector["name"]))
    value = view.get("vector") or ""
    if value not in {choice[1] for choice in choices}:
        value = ""
    return {"choices": choices, "value": value}


def _layer_slider(view, which: str) -> dict:
    top = max(int(view.get("layers") or 0) - 1, 1)
    value = min(max(int(view.get(which) or 1), 1), top)
    return {"minimum": 1, "maximum": top, "step": 1, "value": value}


def _vector_said(view) -> str:
    """Where the vector stands, and where vectors come from."""
    import html as html_module

    where = view.get("folder") or "the control_vectors folder"
    return (f'<p class="mc-llm-vector-state" data-state="{html_module.escape(view.get("state") or "")}">'
            f'{html_module.escape(view.get("said") or "")}</p>'
            '<p class="mc-llm-vector-where">For every conversation on this model, and every '
            "prompt it writes. A vector is made for one model by llama.cpp's "
            "llama-cvector-generator, which its Windows builds do not include: make one "
            f"elsewhere and add it here, or put it in {html_module.escape(where)}.</p>")


def _injection_view(who, identifier) -> list:
    """The screen's status and every control, in ``injection_drawn``'s order:
    the words' row last, which opens them in the shared sheet's large box."""
    record = _injection_record(who, identifier)
    vector = _vector_view()
    return [_section_status(_injection_label(who, identifier)), record.words, record.odds,
            record.prompt, _injection_read(who, identifier),
            gr.update(**_vector_choices(vector)),
            vector.get("strength", mc_llm_control_vector.DEFAULT_STRENGTH),
            gr.update(**_layer_slider(vector, "first_layer")),
            gr.update(**_layer_slider(vector, "last_layer")), _vector_said(vector),
            _words_row(record.words)]


def _injection_saved(who, identifier, words, odds, prompt) -> list:
    """Keep the box and both switches for the open thread."""
    import mc_llm_conversation_service as service

    if not who or not identifier:
        return _injection_view(who, identifier) + [
            ui.notice("Choose a character and a thread first.", "warn")]
    outcome = _command(service.SET_INJECTION, who, identifier,
                       payload={"words": words or "", "odds": bool(odds),
                                "prompt": bool(prompt)})
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _injection_view(who, identifier) + [ui.notice(note, kind)]
    kept = outcome.get("injection") or {}
    count = len(kept.get("entries") or ())
    if not count:
        said = "No injected words in this thread."
    else:
        ways = [way for way, on in (("weighing the odds", kept.get("odds")),
                                    ("telling the model", kept.get("prompt"))) if on]
        said = (f"{count} word{'' if count == 1 else 's'} kept, "
                + (" and ".join(ways) if ways else "used neither way") + ".")
    return _injection_view(who, identifier) + [ui.notice(said)]


def _vector_applied(who, identifier, vector, strength, first, last) -> list:
    """Keep the model's control vector, its strength and its layers."""
    import mc_llm_conversation_service as service

    if not who or not identifier:
        return _injection_view(who, identifier) + [
            ui.notice("Choose a character and a thread first.", "warn")]
    payload = {"vector": vector or ""}
    for name, value in (("strength", strength), ("first_layer", first),
                        ("last_layer", last)):
        if value is not None:
            payload[name] = float(value) if name == "strength" else int(value)
    outcome = _command(service.SET_CONTROL_VECTOR, who, identifier, payload=payload)
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _injection_view(who, identifier) + [ui.notice(note, kind)]
    said = (outcome.get("control_vector") or {}).get("said") or "Kept."
    return _injection_view(who, identifier) + [ui.notice(said)]


def _vector_added(who, identifier, upload) -> list:
    """Copy an uploaded file into the vectors folder when it is a control vector."""
    path = getattr(upload, "name", None) or (upload if isinstance(upload, str) else None)
    if not path:
        return _injection_view(who, identifier) + [gr.update()]
    original = getattr(upload, "orig_name", "") or ""
    try:
        kept = mc_llm_control_vector.add(path, original)
    except mc_llm_control_vector.Refused as refusal:
        return _injection_view(who, identifier) + [
            ui.notice(f"That file was not added: {refusal}", "warn")]
    except OSError:
        logger.warning("Model Chain: a control vector could not be copied into its folder",
                       exc_info=True)
        return _injection_view(who, identifier) + [
            ui.notice("That file could not be copied into the vectors folder.", "error")]
    return _injection_view(who, identifier) + [
        ui.notice(f"Added {kept}. Choose it and press Apply.")]


# -- the context window ---------------------------------------------------------- #


def _context_reading(who, identifier):
    """How full the thread's context is (``mc_llm_conversation_ops.context_reading``),
    or None for no thread, or when it cannot be said."""
    if not who or not identifier:
        return None
    try:
        import mc_llm_conversation_ops as ops
        from mc_llm_conversation_store import Key

        return ops.context_reading(Key(character=who, thread_id=identifier))
    except Exception:
        logger.debug("Model Chain: could not read how full this thread's context is",
                     exc_info=True)
        return None


def _compacting(reading) -> bool:
    progress = (reading or {}).get("compacting") or {}
    return progress.get("phase") in ("waiting", "preparing", "writing")


def _context_state(reading) -> str:
    """``ok``, ``near`` (within a tenth of where the window moves by itself),
    ``full`` (past it: the next message moves it) or ``compacting``."""
    if _compacting(reading):
        return "compacting"
    used, room = int(reading.get("used") or 0), int(reading.get("room") or 0)
    if room and used > room:
        return "full"
    if room and used > room * 0.9:
        return "near"
    return "ok"


def _context_numbers(reading) -> str:
    """``4,401 / 8,192``, with ``≈`` when it is an estimate."""
    mark = "" if reading.get("exact") else "≈"
    return f"{mark}{int(reading.get('used') or 0):,} / {int(reading.get('limit') or 0):,}"


def _context_title(reading) -> str:
    """The meter's longer reading, for its tooltip and the section's first line."""
    sent, total = int(reading.get("sent") or 0), int(reading.get("messages") or 0)
    parts = [f"{int(reading.get('used') or 0):,} of {int(reading.get('limit') or 0):,} "
             f"tokens in context{'' if reading.get('exact') else ' (estimated)'}",
             f"{sent} of {total} messages sent"]
    summary = reading.get("summary")
    if summary:
        parts.append(f"a summary of the {int(summary.get('covers') or 0)} before them "
                     f"({int(summary.get('tokens') or 0):,} tokens)")
    parts.append(f"{int(reading.get('reserve') or 0):,} kept for a reply")
    parts.append(f"older messages leave past {int(reading.get('room') or 0):,}")
    if _compacting(reading):
        parts.append("compacting now")
    return " · ".join(parts)


def _context_meter(who, identifier=None, reading=None) -> str:
    """The meter's markup for the status line: quiet numbers, nothing for no thread."""
    from html import escape

    if reading is None:
        reading = _context_reading(who, identifier)
    if not reading:
        return ""
    return (f'<span class="mc-llm-context" data-state="{_context_state(reading)}" '
            f'title="{escape(_context_title(reading), quote=True)}">'
            f'{escape(_context_numbers(reading))}</span>')


def _context_now(who, identifier) -> list:
    """The meter and the pictures' hint in the composer's tools row, from one
    reading: what the page asks for whenever the status line changes."""
    reading = _context_reading(who, identifier)
    return [_context_meter(who, identifier, reading),
            _pictures_strip(who, identifier, reading)]


# -- the pictures the model sees ------------------------------------------------ #
#
# "for vision capable models, i need an option that lets the model see all
# images in a thread, or just the last one ive shared. By default, it should be
# just the last" (2026-12-06): the thread's own choice (mc_llm_window), a card on
# the Conversation pop-up's top, which says which of them go with the next
# message and has Stop showing to put them out of view. In the composer's tools
# row, a few quiet words say the same (2026-12-07: "Maybe a very subtle hint
# somewhere that says "All previous images included" or something like that,
# but no need to have that strip").

PICTURE_CHOICES = (("Only with its message", "message"), ("The last one", "last"),
                   ("Every one", "every"))
"""The pictures a thread's model sees, as the pop-up offers them."""

PLUS_PICTURES = ("Conversation+ shows the model a picture only with its message, whatever "
                 "this says. After that each picture and video is its number: the model is "
                 "given the notes of the ones in play and looks up any other.")
"""Under the choice in a Conversation+ thread, where it cannot be changed (2026-12-19:
"I need to override the everything or last setting";
mc_llm_conversation_ops._picture_mode). The panel says the same (forge_assistant.js)."""

PICTURES_UNSEE = ui.ident("chat", "pictures-unsee")
PICTURES_ALL = ui.ident("chat", "pictures-all")

COMPOSER_MAX_LINES = 20
"""Gradio's ceiling for the send box, in its own 21-pixel lines (441 pixels).

Not the box's real ceiling, which is the stylesheet's -- a share of the
workspace's height, so a phone's box stops well before this and a long message
scrolls inside it. High enough that a bigger typing size still grows the box
line by line rather than stopping at four lines of six.
"""

PICTURE_GLYPH = ('<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" '
                 'focusable="false"><rect x="2" y="3" width="12" height="10" rx="1.5" '
                 'fill="none" stroke="currentColor" stroke-width="1.4"/><circle cx="6" '
                 'cy="6.5" r="1.2" fill="currentColor"/><path d="M3 12l3.5-3.5 2.5 2.5 '
                 '2-2 2.5 2.5" fill="none" stroke="currentColor" stroke-width="1.4" '
                 'stroke-linejoin="round"/></svg>')
"""The hint's picture, drawn: a theme that swaps glyphs for icons rewrites the
text it finds one in (CLAUDE.md, the Lobe theme's icon swap)."""


def _pictures_of(reading) -> dict:
    return (reading or {}).get("pictures") or {}


def _pictures_control():
    """The last one or every one: what the thread's next message carries."""
    control = gr.Radio(choices=list(PICTURE_CHOICES), value="message", interactive=True,
                       label="Pictures the model sees",
                       elem_id=ui.ident("chat", "pictures-choice"),
                       elem_classes=ui.classes("pictures-choice"))
    # Out of Forge's ui-config.json, as every control of a thread's is: the
    # host would write a stored value back over the thread's own.
    control.do_not_save_to_config = True
    return control


def _pictures_note(reading) -> str:
    """Under the choice: that it is Setup's default until the thread chooses,
    which of the thread's pictures go with the next message, with Stop showing,
    and the pictures out of view, with Show again."""
    pictures = _pictures_of(reading)
    if not pictures:
        return ""
    prefix = ui.PREFIX
    if pictures.get("plus"):
        return (f'<div class="{prefix}-pictures-note"><span>{ui.escape(PLUS_PICTURES)}'
                f'</span></div>')
    lines = []
    if not pictures.get("chosen"):
        lines.append(f'<span>{ui.escape("Setup’s default, until this thread chooses.")}'
                     f'</span>')
    shown = len(pictures.get("in_view") or ())
    if shown:
        if pictures.get("choice") == "every":
            said = "Its picture goes" if shown == 1 else f"All {shown} pictures go"
        else:
            said = "The last picture goes"
        unsee = ("Stop showing the model this picture" if shown == 1
                 else "Stop showing the model these pictures")
        lines.append(f'<span>{ui.escape(said)} with your next message. '
                     f'<button type="button" class="{prefix}-card-link" '
                     f'data-mc-press="{PICTURES_UNSEE}" title="{ui.escape(unsee)}">'
                     f'Stop showing</button></span>')
    hidden = int(pictures.get("out_of_view") or 0)
    if hidden:
        said = "1 earlier picture is" if hidden == 1 else f"{hidden} earlier pictures are"
        lines.append(f'<span>{ui.escape(said)} out of view. '
                     f'<button type="button" class="{prefix}-card-link" '
                     f'data-mc-press="{PICTURES_ALL}">Show again</button></span>')
    if not lines:
        return ""
    return f'<div class="{prefix}-pictures-note">{"".join(lines)}</div>'


def _pictures_card(reading) -> list:
    """The choice in force and its note, in ``cards``' order. Fixed at *Only with its
    message* in a Conversation+ thread (:data:`PLUS_PICTURES`)."""
    pictures = _pictures_of(reading)
    return [gr.update(value=pictures.get("choice") or "message",
                      interactive=bool(pictures) and not pictures.get("plus")),
            _pictures_note(reading)]


def _pictures_strip(who, identifier, reading=None):
    """The thread's earlier pictures that go with the next message, said in the
    composer's tools row: "All 17 previous pictures included" under every one,
    "Last picture included" under the last one. A press on it opens the
    Conversation pop-up at its pictures (javascript/llm_studio.js). Hidden while
    the next message carries none of them; and under the last one, while the
    composer holds a picture of its own, by the stylesheet -- that picture is
    then the last one."""
    if reading is None:
        reading = _context_reading(who, identifier)
    pictures = _pictures_of(reading)
    shown = len(pictures.get("in_view") or ())
    if not shown:
        return gr.update(value="", visible=False)
    choice = "every" if pictures.get("choice") == "every" else "last"
    if choice == "every":
        words = ("Previous picture included" if shown == 1
                 else f"All {shown} previous pictures included")
        title = ("The model sees this thread's earlier picture with your next message too"
                 if shown == 1 else
                 f"The model sees all {shown} of this thread's earlier pictures with your "
                 f"next message too")
    else:
        words = "Last picture included"
        title = "The model sees this thread's last picture with your next message too"
    title += ". Conversation → Pictures the model sees changes it."
    prefix = ui.PREFIX
    # The words, and the count alone for a row with no room for them (a phone
    # with a picture attached): the stylesheet shows one, by the room there is.
    return gr.update(visible=True, value=(
        f'<button type="button" class="{prefix}-pictures-hint" data-choice="{choice}" '
        f'data-count="{shown}" title="{ui.escape(title)}" aria-label="{ui.escape(title)}">'
        f'{PICTURE_GLYPH}<span class="{prefix}-pictures-words">{ui.escape(words)}</span>'
        f'<span class="{prefix}-pictures-count">{shown}</span></button>'))


def _pictures_command(who, identifier, payload, done: str) -> list:
    """One SET_PICTURES, and what it changed drawn again: the note, the meter,
    the tools row's hint and the status line, from the answer's own reading."""
    import mc_llm_conversation_service as service

    if not who or not identifier:
        return ["", _context_meter(who, identifier), gr.update(value="", visible=False),
                ui.notice("Choose a character and a thread first.", "warn")]
    outcome = _command(service.SET_PICTURES, who, identifier, payload=payload)
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        reading = _context_reading(who, identifier)
        notice = ui.notice(note, kind)
    else:
        reading = outcome.get("context") or _context_reading(who, identifier)
        notice = ui.notice(done)
    return [_pictures_note(reading), _context_meter(who, identifier, reading),
            _pictures_strip(who, identifier, reading), notice]


def _pictures_chosen(who, identifier, choice) -> list:
    """The thread's choice of pictures, kept."""
    if choice not in dict((value, label) for label, value in PICTURE_CHOICES):
        return [gr.update(), gr.update(), gr.update(), gr.update()]
    said = {"every": "The model sees every picture in this thread.",
            "last": "The model sees the last picture in this thread."}.get(
        choice, "The model sees a picture with its message, and its note after.")
    return _pictures_command(who, identifier, {"pictures": choice}, said)


def _pictures_unseen(who, identifier) -> list:
    """The pop-up's Stop showing: every picture so far out of view."""
    return _pictures_command(who, identifier, {"sight": "now"},
                             "Out of view: the model no longer sees those pictures.")


def _pictures_back(who, identifier) -> list:
    """Show again: every picture in the thread back in view."""
    return _pictures_command(who, identifier, {"sight": "all"},
                             "Every picture in this thread is back in view.")


def _context_label(reading) -> str:
    """``Context · 4,401 / 8,192``, and ``· summary`` for a compacted thread."""
    if not reading:
        return "Context"
    label = f"Context · {_context_numbers(reading)}"
    if reading.get("summary"):
        label += " · summary"
    return label


def _context_info(reading) -> str:
    if not reading:
        return ui.notice("Choose a thread to see its context.")
    return ui.notice(_context_title(reading) + ".")


def _keep_slider(reading) -> dict:
    """Keep the latest: up to the context, starting at three fifths of it -- the
    5,000 of an 8,192 the request named."""
    limit = int((reading or {}).get("limit") or 8192)
    top = max((limit // 100) * 100, 500)
    return {"minimum": 0, "maximum": top, "step": 100,
            "value": min(max(int(limit * 0.6) // 100 * 100, 500), top)}


def _summary_box(reading) -> dict:
    summary = (reading or {}).get("summary") or {}
    return {"value": summary.get("text") or "", "visible": bool(summary)}


def _context_view(who, identifier, keep=None) -> list:
    """The section's label, its reading, the Keep slider's range (and the value
    already chosen), the summary, Cancel's visibility -- and the meter."""
    reading = _context_reading(who, identifier)
    slider = _keep_slider(reading)
    if keep is not None:
        slider["value"] = min(max(int(keep), 0), slider["maximum"])
    return [_section_status(_context_label(reading), "", on=False), _context_info(reading),
            gr.update(**slider), gr.update(**_summary_box(reading)),
            gr.update(visible=_compacting(reading)),
            _context_meter(who, identifier, reading)]


def _context_trim(who, identifier, keep) -> list:
    """Keep the latest messages that fit in ``keep`` tokens and leave the rest out."""
    import mc_llm_conversation_service as service

    if not who or not identifier:
        return _context_view(who, identifier, keep) + [
            ui.notice("Choose a character and a thread first.", "warn")]
    outcome = _command(service.SET_WINDOW, who, identifier,
                       payload={"keep_tokens": int(keep or 0)})
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _context_view(who, identifier, keep) + [ui.notice(note, kind)]
    kept = outcome.get("kept") or {}
    reading = outcome.get("context") or {}
    note = (f"Sending the latest {int(kept.get('messages') or 0)} of "
            f"{int(reading.get('messages') or 0)} messages "
            f"({int(kept.get('tokens') or 0):,} tokens).")
    return _context_view(who, identifier, keep) + [ui.notice(note)]


def _context_clear(who, identifier, keep) -> list:
    """No summary, and the newest messages that fit again."""
    import mc_llm_conversation_service as service

    if not who or not identifier:
        return _context_view(who, identifier, keep) + [
            ui.notice("Choose a character and a thread first.", "warn")]
    outcome = _command(service.CLEAR_WINDOW, who, identifier)
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _context_view(who, identifier, keep) + [ui.notice(note, kind)]
    return _context_view(who, identifier, keep) + [
        ui.notice("The context sends the newest messages that fit again.")]


def _context_cancel(who, identifier, keep) -> list:
    import mc_llm_conversation_service as service

    if who and identifier:
        _command(service.CANCEL_COMPACT, who, identifier)
    return _context_view(who, identifier, keep) + [gr.update()]


def _context_compact(who, identifier, keep, length):
    """Have the model summarize what goes, and say how it is getting on until it
    is done. A generator: the summary is written on the server's own thread, and
    this only follows it, so leaving the page loses nothing."""
    import time

    import mc_llm_conversation_service as service

    if not who or not identifier:
        yield _context_view(who, identifier, keep) + [
            ui.notice("Choose a character and a thread first.", "warn")]
        return
    outcome = _command(service.COMPACT, who, identifier,
                       payload={"keep_tokens": int(keep or 0),
                                "summary_tokens": int(length or mc_llm_compact.SUMMARY_DEFAULT)})
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        yield _context_view(who, identifier, keep) + [ui.notice(note, kind)]
        return
    asked = outcome.get("compacting") or {}
    yield _context_view(who, identifier, keep) + [
        ui.working(f"Compacting {int(asked.get('messages') or 0)} messages…")]
    from mc_llm_conversation_store import Key

    key = Key(character=who, thread_id=identifier)
    began = time.monotonic()
    while mc_llm_compact.running(key) and time.monotonic() - began < 1800:
        progress = mc_llm_compact.progress(key) or {}
        status = progress.get("status") or "Compacting…"
        written = int(progress.get("written") or 0)
        if progress.get("phase") == "writing" and written:
            status = f"Summarizing… {written:,} characters"
        yield [gr.update()] * 6 + [ui.working(status)]
        time.sleep(0.5)
    ended = mc_llm_compact.progress(key) or {}
    kind = {"done": "info", "cancelled": "warn"}.get(ended.get("phase"), "error")
    yield _context_view(who, identifier, keep) + [
        ui.notice(ended.get("status") or "Compacting ended.", kind)]


# -- Favourites ------------------------------------------------------------------ #


def _favourites_section() -> dict:
    """Whether the Favourites section is there: not until one is starred."""
    return gr.update(visible=bool(_favourites_of_everyone()))


def _share(state) -> float | None:
    """The share of a reading a reply waits on (mc_llm_reading), from its
    operation's description, for the status line's bar; None for none."""
    found = state.get("progress") if isinstance(state, dict) else None
    share = found.get("share") if isinstance(found, dict) else None
    return share if isinstance(share, (int, float)) else None


def _cache_status(who, identifier):
    """The status line while the conversation is read again, and Ready after.

    Quiet -- the info line with a slow dot -- because nothing waits on it unless
    a message is sent meanwhile, and that message's own run says *Waiting for
    the cache update…* in the busy style. Once llama-server says how far it has
    read (mc_llm_reading) the line says it too, with a thin bar that fills,
    twice a second at most (2026-12-08: "I would like to have seen some sort of
    progress dialogue for that waiting"). This stops writing the moment such a
    run is going, so the two never take turns on the line, and when it has heard
    nothing of the update for :data:`mc_llm_cache_update.WAIT_LIMIT`.
    """
    import time

    import mc_llm_cache_update as cache_update

    if not who or not identifier:
        yield gr.update()
        return
    name = f"{who}/{identifier}"
    if not cache_update.pending(name):
        yield gr.update()
        return
    found = cache_update.progress(name)
    yield ui.updating(cache_update.line(found, cache_update.lead(name)),
                      progress=_reading_share(found))
    shown = found
    quiet_since = said = time.monotonic()
    while cache_update.pending(name) and time.monotonic() - quiet_since < cache_update.WAIT_LIMIT:
        if _replying(who, identifier):
            yield gr.update()
            return
        time.sleep(0.25)
        found = cache_update.progress(name)
        now = time.monotonic()
        if found != shown:
            quiet_since = now
            if now - said >= cache_update.TELL_EVERY:
                shown, said = found, now
                yield ui.updating(cache_update.line(found, cache_update.lead(name)),
                                  progress=_reading_share(found))
    yield gr.update() if _replying(who, identifier) else ui.notice("Ready.")


def _reading_share(found) -> float | None:
    import mc_llm_reading

    return mc_llm_reading.share(found) if found else None


def _replying(who, identifier) -> bool:
    """Whether a reply is under way in this thread now."""
    try:
        import mc_llm_conversation_ops as ops
        from mc_llm_conversation_store import Key

        return ops.for_conversation(Key(character=who, thread_id=identifier)) is not None
    except Exception:
        return False


def _message_at(positions, row, column) -> int:
    """The message a click on ``(row, column)`` names, or :data:`NO_SELECTION`."""
    for entry in positions or ():
        try:
            at_row, at_column, index = entry
        except (TypeError, ValueError):
            continue
        if int(at_row) == int(row) and int(at_column) == int(column):
            return int(index)
    return NO_SELECTION


def _reply_at(positions, ordinal) -> int:
    """The message the ``ordinal``-th reply in the transcript is.

    What a button in a reply's row sends back. The browser cannot know a
    message index -- ``_view`` pairs turns, so the row a bubble is on is not
    one -- and it should not be taught to: all it can honestly report is *which
    reply this is*, counted down the transcript, and the map that answers what
    that means is already in the panel's hands.

    Counted against ``positions`` rather than against the conversation, for the
    same reason the map exists at all: the transcript the row was drawn on is
    the one ``positions`` describes, and a reply is only ever the ``n``-th
    thing on screen.
    """
    return _ordinal_at(positions, ordinal, 1)


def _prompt_at(positions, ordinal) -> int:
    """The message the ``ordinal``-th prompt of yours in the transcript is."""
    return _ordinal_at(positions, ordinal, 0)


def _ordinal_at(positions, ordinal, column: int) -> int:
    try:
        wanted = int(str(ordinal).strip())
    except (TypeError, ValueError):
        return NO_SELECTION
    if wanted < 0:
        return NO_SELECTION
    found = []
    for entry in positions or ():
        try:
            _, at_column, index = entry
        except (TypeError, ValueError):
            continue
        if int(at_column) == column:
            found.append(int(index))
    return found[wanted] if wanted < len(found) else NO_SELECTION


def _nominated(positions, text) -> int:
    """The message a row's button named, as an index into the thread it was drawn on.

    ``assistant:2`` is the third reply counted down the transcript, ``user:0``
    your first prompt; a bare number is a reply's ordinal, which is what the
    regenerate icon sent before the row existed. Anything else names nothing,
    and nothing is :data:`NO_SELECTION`, which every handler refuses rather
    than reading as "the message now at that place": a transcript the browser
    is a moment behind on must never cost somebody a message.
    """
    value = str(text or "").strip()
    role, _, ordinal = value.partition(":")
    if not _:
        return _reply_at(positions, value)
    role = role.strip().lower()
    if role == "assistant":
        return _reply_at(positions, ordinal)
    if role == "user":
        return _prompt_at(positions, ordinal)
    return NO_SELECTION


STALE_NOMINATION = "That message is no longer in the thread. Reopen it and try again."
"""What a row says when its message has moved out from under it."""


def _regenerate_reply(who, identifier, positions, at, filter_text="", revision=None):
    """Regenerate the reply whose row was pressed.

    A translation and nothing else: the nomination becomes a message index and
    :func:`_regenerate` does the rest, so the row and the service cannot come
    to mean two different things -- including the branching, which is the
    part it would be worst to have two of.
    """
    index = _nominated(positions, at)
    if index == NO_SELECTION:
        yield _here(identifier, _idle(_load(who, identifier), "", None,
                                      "That reply is no longer in the thread. Reopen it "
                                      "and try again.", "warn"))
        return
    yield from _regenerate(who, identifier, index, filter_text, revision)


def _continue_at(who, identifier, positions, at, filter_text="", revision=None):
    """Continue the reply whose row was pressed; :func:`_continue` does the rest."""
    index = _nominated(positions, at)
    if index == NO_SELECTION:
        yield _here(identifier, _idle(_load(who, identifier), "", None, STALE_NOMINATION,
                                      "warn"))
        return
    yield from _continue(who, identifier, index, filter_text, revision)


def _resend_at(who, identifier, positions, at, filter_text="", revision=None):
    """Answer again the prompt whose row was pressed; :func:`_resend` does the rest."""
    index = _nominated(positions, at)
    if index == NO_SELECTION:
        yield _here(identifier, _idle(_load(who, identifier), "", None, STALE_NOMINATION,
                                      "warn"))
        return
    yield from _resend(who, identifier, index, filter_text, revision)


def _stale(who, identifier) -> list:
    """The view, unchanged, saying the row's message is gone."""
    return _refresh(_load(who, identifier), STALE_NOMINATION, "warn")


def _edit_at(who, identifier, positions, at):
    index = _nominated(positions, at)
    return _stale(who, identifier) if index == NO_SELECTION \
        else _open_editor(who, identifier, index)


def _branch_at(who, identifier, positions, at, filter_text, revision=None):
    index = _nominated(positions, at)
    if index == NO_SELECTION:
        return [gr.update(), identifier or ""] + _stale(who, identifier)
    return _branch_here(who, identifier, index, filter_text, revision)


def _delete_at(who, identifier, positions, at, revision=None):
    index = _nominated(positions, at)
    return _stale(who, identifier) if index == NO_SELECTION \
        else _delete_message(who, identifier, index, revision)


def _delete_from_at(who, identifier, positions, at, revision=None):
    index = _nominated(positions, at)
    return _stale(who, identifier) if index == NO_SELECTION \
        else _delete_from(who, identifier, index, revision)


def _page_at(step: int):
    """Show the previous or next version of the reply whose row was pressed."""
    page = _page_version(step)

    def at_row(who, identifier, positions, at, revision=None):
        index = _nominated(positions, at)
        return _stale(who, identifier) if index == NO_SELECTION \
            else page(who, identifier, index, revision)

    return at_row


def _drop_at(who, identifier, positions, at, revision=None):
    index = _nominated(positions, at)
    return _stale(who, identifier) if index == NO_SELECTION \
        else _drop_version(who, identifier, index, revision)


def _selection_updates(conversation, index: int, editing: bool = False) -> list:
    """What the editor shows for message ``index``.

    Returned in the order :data:`SELECTION_ORDER` lists, which is the one thing
    about this function that has to be kept in step with the layout.

    ``editing`` is the one state that is not a property of the message: the
    in-place editor is open on it. Everywhere else this is left alone, and the
    four answers put the editor away, empty its picture chip and give the
    composer back. Which actions apply to a message is the row's business now,
    drawn in the browser from the marker :func:`_meta` puts in the bubble.
    """
    home = [gr.update(visible=False), gr.update(), gr.update(value=None, visible=False),
            gr.update(visible=True), False]
    if (conversation is None or index < 0 or index >= len(conversation.messages)):
        return home

    message = conversation.messages[index]
    return [
        # The edit row is put away and the composer comes back: a refresh is a
        # return to CHAT_HOME, whatever the panel was doing before it -- unless
        # this refresh is the one that opened the editor.
        gr.update(visible=editing),
        gr.update(value=message.text),
        _editable_picture(message) if editing else gr.update(value=None, visible=False),
        gr.update(visible=not editing),
        # Whether the editor is open: the same fact as the edit row's
        # visibility, as a value a handler can be given.
        bool(editing),
    ]


def _editable_picture(message):
    """The editor's chip, holding this message's picture when there is one.

    A path rather than the bytes: the component is being given a value to show,
    and handing it a file it can fetch costs a URL where handing it a decoded
    photograph would cost the photograph, twice -- once to send and once when
    the edit comes back.

    Nothing to show for a message with no attachment, and nothing to show for
    one whose file has gone. The second is deliberate rather than an oversight:
    an empty chip means "this message has no picture now", and offering to keep
    one that is not there would be offering to keep nothing.
    """
    found = mc_llm_attachments.locate(getattr(message, "image_path", ""))
    if found is None:
        return gr.update(value=None, visible=False)
    mc_llm_attachments.allow(found)
    return gr.update(value=str(found), visible=True)


def _refresh(conversation, note: str, kind: str = "info",
             index: int = NO_SELECTION, editing: bool = False) -> list:
    """Every output the ``view`` list names, for one state of one thread.

    One function for all of them because they are one fact: the rows, the map a
    nomination is read against, the header, the message the editor is open on
    and what the editor shows all come from the same conversation, and a
    handler that returned four of the five would leave the fifth describing a
    thread that is no longer on screen.

    The revision is the newest of them and belongs in the same list for the
    same reason: it is what the *next* command from this page will claim to
    have been looking at, so a redraw that left it behind would be a page
    quietly claiming to have seen a thread it has not.
    """
    rows, positions = _view(conversation)
    return ([rows, positions, index, ui.notice(note, kind), _heading(None, conversation)]
            + _selection_updates(conversation, index, editing)
            + [_token(conversation)])


def _reopen(who, identifier, note: str, kind: str = "info",
            index: int = NO_SELECTION, editing: bool = False) -> list:
    """:func:`_refresh` for a thread read back off disk."""
    return _refresh(_load(who, identifier), note, kind, index, editing)


# --------------------------------------------------------------------------- #
# The surfaces
# --------------------------------------------------------------------------- #


def _screens(name: str = "") -> list:
    """Which surface is open, and one visibility per surface.

    The name comes back first because it is the answer the ``surface`` State
    holds, and the State is what makes ``\u2630`` a toggle rather than a
    control that can only ever open something.

    The decision is :mod:`mc_llm_overlays`' rather than this function's now,
    and the answer is longer than it was: the four screens this panel owns,
    then every other pop surface in LLM Studio that the build registered --
    the shell's two sheets and the message action sheet. Those used to be
    three separate ideas of "only one at a time" that did not know about each
    other, so opening the character editor left the workspace chooser under it.
    Callers see the same first five values they always did, which is why the
    wiring below simply appends components rather than being rewritten.
    """
    wanted = name if name in SCREENS else ""
    return ([wanted] + mc_llm_overlays.updates(wanted, SCREENS)
            + mc_llm_overlays.foreign(SCREENS, OVERLAY_OWNER)[1])


OVERLAY_OWNER = "chat"
"""What this panel's open-surface State is called in the overlay registry."""


def _screen_outputs(surface) -> list:
    """The components :func:`_screens`'s answer lands in, in its order."""
    return ([surface] + mc_llm_overlays.components(SCREENS)
            + mc_llm_overlays.foreign(SCREENS, OVERLAY_OWNER)[0])


def _close_screens() -> list:
    return _screens("")


def _open_conversation(who, identifier, filter_text="") -> list:
    """The pop-up, with its lists and who you are talking to read again."""
    return (_screens("conversation")
            + [_thread_rows(who, filter_text, identifier), _favourite_rows(who, identifier),
               gr.update(choices=_character_choices(), value=who or None)])


def _persona_view() -> list:
    """You, as saved, as the pop-up opens: Settings or the other window may have
    changed it, and a box showing a stale name is a Save that puts it back.
    About you's row last, which opens it in the shared sheet's large box."""
    person = _persona()
    return [person.name, person.description, _face_value(_persona_face()),
            _about_row(person.description)]


def _offer_attachment():
    """Show the picture chip, and say when sending one would be pointless.

    Warned here rather than when the reply fails: whether a picture can be sent
    depends on the model that is running, and finding that out after writing a
    message is finding it out too late.

    All this does is make the chip visible. The file picker is the browser's
    own and is opened by javascript/llm_studio.js, which forwards this press to
    the component's file input -- so the ordinary case is a picker, and the
    case where that script did not run is a small target to click instead of
    nothing at all. A chip the script wired shows by what it holds, not by
    this: an empty one stays out of sight (style.css).
    """
    try:
        sees = mc_llm_runtime.config().sees
    except Exception:
        logger.debug("Model Chain: could not read the vision configuration", exc_info=True)
        sees = True
    if sees:
        return gr.update(visible=True), ui.notice("Choose a picture for the next message.")
    return gr.update(visible=True), ui.notice(
        "The model running has no vision projector, so an attached image cannot be sent to "
        "it. Choose a multimodal backbone in Setup, or send the message without a picture.",
        "warn")


def _cleared_attachment():
    """The component's own ✕. The chip goes away with the picture -- or the
    clip -- it held."""
    return gr.update(visible=False), ui.notice("Ready."), ""


def _picked_picture():
    """A picture chosen in the chip: whatever clip it showed is no longer sent."""
    return ""


def _presentation_style() -> str:
    """The column width, bubble width and text size, as one ``<style>``.

    Read from the host's own settings through :mod:`mc_assistant_settings`,
    which validates them -- a Gradio radio stores whatever string it displayed
    and a hand-edited config can hold anything, so what reaches the page is
    always one of the values that module names.
    """
    try:
        import mc_assistant_settings

        return f"<style>{mc_assistant_settings.style()}</style>"
    except Exception:
        logger.debug("Model Chain: could not read the presentation settings", exc_info=True)
        return ""


def _selected(who, identifier) -> None:
    """Remember which conversation this tab is on, and say so.

    Two things, because they are one fact with two audiences. The preference is
    where the *next* page starts; the event is how the panel already open on
    this one follows along. Before the event existed the flyout seeded itself
    once and then never moved again, so choosing a thread in the tab left the
    two views looking at different conversations with nothing to say they were.

    Publishing fails open, as all publishing does: a window that cannot be told
    shows a thread that is one selection behind, which is a refresh away.
    """
    mc_llm_state.remember(character=who or "", thread=identifier or "")
    try:
        import mc_llm_conversation_service as service

        service.publish(service.CHARACTER_CHANGED,
                        None, character=who or "", thread_id=identifier or "")
    except Exception:
        logger.debug("Model Chain: could not publish the selection", exc_info=True)


def _conversation_key() -> str:
    """This process's capability for the assistant's routes. Never logged.

    Read through a function rather than at import so that a host without
    FastAPI -- or a test -- gets an empty field and a panel that works, rather
    than an import error in a module the conversation does not otherwise need.
    """
    try:
        import mc_llm_conversation_api

        return mc_llm_conversation_api.session_token()
    except Exception:
        logger.debug("Model Chain: the conversation routes have no key to publish",
                     exc_info=True)
        return ""


ELSEWHERE_REPLY = "A reply is being written in the Forge Assistant."
"""What the status line says while a reply the Forge Assistant asked for runs in
the thread this tab shows: the panel or the studio is writing it, and this tab
draws it once it has ended (:func:`_refresh_from_event`)."""

NO_REPLY = "Your last message has no reply."
"""What the status line says over a thread that ends with a message of yours
nothing is answering -- the Forge Assistant's words for the same state."""

CHANGED_WHILE_EDITING = "This thread changed elsewhere: cancel the edit to see it."
"""What the status line says when the thread changed while the editor is open
on one of its messages. The editor is left as it is: a Save is checked against
the thread the edit began on, and refused if it moved."""

READY = "Ready."
"""A thread with nothing to say about it: no reply running, none failed, the
last word not yours alone. A refresh that finds it so and the thread as this tab
last drew it leaves the status line to whatever this tab last said there."""


def _thread_said(key, conversation) -> tuple[str, str]:
    """``(sentence, kind)`` for a thread drawn as it is now, from nothing pressed here.

    The thread's own state, in the words the Forge Assistant uses for it: a
    reply running in it, the reply that last failed in it and why (the
    failure's words and amber, as in the panel and the studio), a message of
    yours with nothing answering it, or ready.
    """
    import mc_llm_conversation_ops as ops
    from prompt_master.chat.history import USER

    running = ops.for_conversation(key)
    if running is not None:
        if running.page_id:
            return ELSEWHERE_REPLY, "info"
        return running.status_text or ops.PHASE_TEXT.get(running.phase, "Working…"), "info"
    failure = ops.last_failure(key, _token(conversation))
    if failure:
        return failure.get("status") or ops.PHASE_TEXT[ops.FAILED], "warn"
    messages = getattr(conversation, "messages", None) or ()
    if messages and messages[-1].role == USER:
        return NO_REPLY, "info"
    return READY, "info"


def _drawn_now(who, identifier, wanted="", edit_open=False, revision=None) -> tuple[list, bool]:
    """:func:`_refresh_from_event`'s answer, and whether it drew the transcript again."""
    import mc_llm_conversation_ops as ops
    import mc_llm_conversation_store as guarded

    unchanged = [gr.update()] * len(_refresh(None, ""))
    if wanted and str(wanted).strip() and str(wanted).strip() != str(identifier or ""):
        return unchanged, False
    if not (who and identifier):
        return unchanged, False
    key = guarded.Key(character=who, thread_id=identifier)
    running = ops.for_conversation(key)
    if running is not None and not running.page_id:
        return unchanged, False
    try:
        conversation, _ = guarded.read(_chats(), key)
    except Exception:
        logger.debug("Model Chain: could not re-read a thread for a refresh", exc_info=True)
        return unchanged, False
    token = _token(conversation)
    moved = not guarded.matches(revision, token)
    if edit_open:
        return (_view_saying(CHANGED_WHILE_EDITING, "warn") if moved else unchanged), False
    note, kind = _thread_said(key, conversation)
    drawn = _view_saying(note, kind) if moved or note != READY else unchanged
    if moved:
        rows, positions = _view(conversation)
        drawn[0], drawn[1] = rows, positions
        drawn[4] = _heading(None, conversation)
        drawn[-1] = token
    return drawn, moved


def _refresh_from_event(who, identifier, wanted="", edit_open=False, revision=None):
    """Draw the thread this tab is showing as it is now. Reads; never writes.

    What keeps this tab current when the Forge Assistant -- the panel, or its
    conversation in WanGP's studio -- writes to the thread, with nothing held
    open between them: the page presses the hidden button once a command of the
    Forge Assistant's is accepted and once the reply it asked for has ended, and
    when this tab is shown again (2026-12-08: "I expect to see content
    reflected in both LLM studio, flyout, and the super focus mode to be in
    sync. I don't want live connection though"). ``wanted`` is the thread the
    press was about, and a mismatch is not an error -- the tab has moved on
    since, and redrawing it with somebody else's conversation is the bug this
    check exists to prevent; an empty ``wanted`` is this tab's own thread,
    whatever it is.

    It never disturbs what is being done here:

    - A reply this tab asked for is drawn by its own follower, a piece at a
      time; the file does not hold it until it ends, so a drawing from the file
      would take it off the screen until the next piece. Left alone.
    - An edit in progress (``edit_open``) keeps its editor, its words and the
      revision it began on; the status line says the thread changed, and Cancel
      draws it (:func:`_cancel_edit`).
    - The editor, the selection and the composer are never answered: a press
      from elsewhere puts nothing away and opens nothing.

    The rows, the header and the revision are drawn only when the file has
    moved past the one this tab last drew (``revision``). The status line is
    said then, and whenever the thread has something to say -- a reply running
    in it, one that failed (which changes no file), a message of yours with no
    reply -- and is otherwise left to what this tab last said there. Attachment
    adoption is deliberately not done here. It is a write, it is a write nobody
    asked for, and a refresh is the one path that must be incapable of changing
    a file.
    """
    return _drawn_now(who, identifier, wanted, edit_open, revision)[0]


def _follow_from_event(who, identifier, wanted="", edit_open=False, revision=None,
                       follow="", filter_text=""):
    """:func:`_refresh_from_event`, the Threads list, and this tab moved onto the Forge Assistant's thread.

    The list is drawn again whenever the transcript is: a thread written to
    moves up it, and its first message names it.

    This tab's thread, its rows and its revision are the ones the page was
    given when Forge built it: a browser reload brings them back, while the
    Forge Assistant starts on the thread last chosen on this machine. So the
    first showing of this tab in a page writes the panel's thread in
    ``follow``, and this tab opens it the way the open bridge does
    (:func:`_open_from_event`: the list, the thread, the rows, remembered) --
    one call, in the refresh's own order, so no redraw of the old thread can
    land after it. Not when there is nothing to move from or to, nor over an
    edit in progress or a reply this tab is drawing, nor onto a thread this
    tab's character does not have: then it is the refresh alone.
    """
    import mc_llm_conversation_ops as ops
    import mc_llm_conversation_store as guarded

    wanted_thread = str(follow or "").strip()
    moving = bool(who and wanted_thread) and wanted_thread != str(identifier or "") \
        and not edit_open
    if moving and identifier:
        running = ops.for_conversation(guarded.Key(character=who, thread_id=identifier))
        moving = running is None or bool(running.page_id)
    conversation = _load(who, wanted_thread) if moving else None
    if conversation is None:
        drawn, moved = _drawn_now(who, identifier, wanted, edit_open, revision)
        listed = _thread_rows(who, filter_text, identifier) if moved else gr.update()
        return [listed, gr.update()] + drawn
    _selected(who, wanted_thread)
    note, kind = _thread_said(guarded.Key(character=who, thread_id=wanted_thread), conversation)
    return ([_thread_rows(who, filter_text, wanted_thread), wanted_thread]
            + _refresh(conversation, note, kind))


def _cancel_edit(who, identifier):
    """Put the editor away, and draw the thread as it is now.

    The editor keeps the revision its edit began on (:func:`_refresh_from_event`
    leaves an edit alone), so putting it away is where the thread is drawn
    again: a thread that changed elsewhere while the edit was open is shown
    then, and the next command from this tab claims the revision it shows. The
    composer comes back as it was left -- nothing here writes the send box --
    and a thread that cannot be read leaves the transcript as it is.
    """
    import mc_llm_conversation_store as guarded

    conversation = _load(who, identifier) if who and identifier else None
    if conversation is None:
        drawn = [gr.update()] * len(_refresh(None, ""))
        drawn[2] = NO_SELECTION
        drawn[5:5 + len(SELECTION_ORDER)] = _selection_updates(None, NO_SELECTION)
        return drawn
    note, kind = _thread_said(guarded.Key(character=who, thread_id=identifier), conversation)
    return _refresh(conversation, note, kind)


def _open_from_event(who, wanted, filter_text=""):
    """Open the thread the Forge Assistant's panel chose, and remember it.

    The panel and this tab are one conversation, so a thread started or chosen
    there is this tab's thread too. Opened the way Threads opens one -- the
    list refilled with it chosen, the thread state moved, the transcript
    redrawn, the selection remembered and published -- and never more than
    that: the composer is left exactly as it is, and nothing is lifted out of
    the thread, which :func:`_open_thread` does for a press that asked for it
    and a press from elsewhere may not. A thread that cannot be read changes
    nothing, and says nothing: the panel has already said what it did.
    """
    identifier = str(wanted or "").strip()
    conversation = _load(who, identifier) if who and identifier else None
    if conversation is None:
        return [gr.update(), gr.update()] + [gr.update()] * len(_refresh(None, ""))
    _selected(who, identifier)
    return ([_thread_rows(who, filter_text, identifier), identifier]
            + _refresh(conversation, conversation.title))


def _attach_staged(token):
    """Put a staged picture into the composer's chip.

    The browser has already uploaded it and had it decoded, checked and
    re-encoded by :mod:`mc_llm_attachment_staging`; what arrives here is a
    token for a picture that is *ready*. So the chip shows exactly what will be
    sent, which is the whole reason staging exists -- a chip filled from a file
    the server has not looked at is a chip that can disagree with the message.
    """
    import mc_llm_attachment_staging as staging

    staged = staging.resolve(token)
    if staged is None:
        return gr.update(), ui.notice("That picture is no longer available. Attach it "
                                      "again.", "warn"), gr.update()
    if not staged.ready:
        return gr.update(), ui.notice(staged.reason or "That picture could not be used.",
                                      "warn"), gr.update()
    if staged.video is not None:
        # A clip: the chip shows its contact sheet, and the clip's token is
        # what Send sends (:func:`_send`).
        sheet = _sheet_of(staged.video)
        if sheet is None:
            return gr.update(), ui.notice("That clip could not be shown. Cut it again.",
                                          "warn"), gr.update()
        return (gr.update(value=sheet, visible=True),
                ui.notice(f"{_clip_words(staged.video)} of {staged.name or 'a video'} is "
                          "attached to the next message."),
                staged.token)
    return (gr.update(value=staged.image, visible=True),
            ui.notice(f"{staged.name or 'Picture'} is attached to the next message."), "")


def _sheet_of(clip):
    """A cut clip's contact sheet as a picture for the chip, or ``None``."""
    try:
        from PIL import Image

        with Image.open(clip.sheet) as found:
            found.load()
            return found.convert("RGB")
    except Exception:
        logger.debug("Model Chain: could not read a clip's contact sheet", exc_info=True)
        return None


def _clip_words(clip) -> str:
    """``A 20 s clip (40 frames, about 4,522 tokens)``."""
    seconds = float(getattr(clip, "seconds", 0) or 0)
    length = f"{seconds:.0f} s" if seconds >= 10 else f"{seconds:.1f} s".replace(".0 s", " s")
    frames = int(getattr(clip, "frames", 0) or 0)
    tokens = int(getattr(clip, "tokens", 0) or 0)
    return f"A {length} clip ({frames} frames, about {tokens:,} tokens)"


def _staged_clip(token) -> str:
    """``token`` when it names a cut clip still waiting to be sent, else ``""``."""
    if not token:
        return ""
    import mc_llm_attachment_staging as staging

    found = staging.resolve(str(token))
    if found is None or not found.ready or found.video is None:
        return ""
    return found.token


def _select_character(who, filter_text, typed=""):
    """Switch character: reload its threads, open one, fill the editor.

    The newest -- or the thread remembered for this character, when the
    selection remembered is this character's: a favourite with another
    character is remembered before that character is chosen
    (:func:`_thread_pressed`), so choosing it opens the favourite. A choice in
    the drop-down remembers nothing first, so it opens the newest, as it did.
    """
    from prompt_master.chat.characters import Character

    choices = _threads(who, filter_text)
    identifier = choices[0].identifier if choices else ""
    remembered = mc_llm_state.preferences()
    wanted = str(remembered.get("thread") or "")
    if wanted and wanted in _plus_threads(who):
        wanted = ""
    if who and wanted and remembered.get("character") == who:
        try:
            if _chats().path_for(who, wanted).is_file():
                identifier = wanted
        except Exception:
            logger.debug("Model Chain: could not look for the thread remembered", exc_info=True)
    conversation = _load(who, identifier)
    lifted, conversation = _lift(who, identifier, conversation, typed)
    try:
        loaded = _characters().load(who) if who else Character(name="")
    except Exception:
        loaded = Character(name=who or "")
    _selected(who, identifier)
    note = f"{len(choices)} thread{'s' if len(choices) != 1 else ''}."
    # The editor follows the selection. It is usually a screen away, and when
    # it is not, leaving it bound to the character that *was* selected would
    # have the next Save write this character's boxes over that one's file.
    return ([_thread_rows(who, filter_text, identifier), identifier, lifted]
            + _refresh(conversation, note)
            + _editor_core(loaded, loaded.name or NOT_EDITING))


def _open_thread(who, identifier, typed=""):
    """Open a thread. Two answers in front of the refresh: which, and the box.

    A thread that ends in a message of yours nobody ever answered opens with
    that message back in the composer -- see :func:`_unanswered`. Never over
    something half-written: ``typed`` is what is in the box now, and a box with
    anything in it is left exactly as it is. The message stays in the thread in
    that case, where **Edit** will still take it back once the box is free.
    """
    conversation = _load(who, identifier)
    if conversation is None:
        return [identifier or "", gr.update()] + _refresh(None, "Choose a thread.", "warn")
    _selected(who, identifier)
    lifted, conversation = _lift(who, identifier, conversation, typed)
    if lifted is not _UNTOUCHED:
        return ([identifier, lifted]
                + _refresh(conversation, "This message never got a reply, so it is back in "
                                         "the box. Send it again when you are ready."))
    return [identifier, gr.update()] + _refresh(conversation, conversation.title)


_UNTOUCHED = gr.update()
"""What ``lifted`` is when nothing was taken back into the composer.

A single shared update rather than a fresh one per call, so that "did the lift
happen" is an identity test rather than a guess about what an update means.
"""


def _lift(who, identifier, conversation, typed):
    """Take an unanswered last message back into the composer. Guarded.

    Navigation writes, and always did: opening a thread that ends in a message
    of yours nobody answered takes it out of the thread and puts it back in the
    box. That is what the owner asked for and it stays -- but it is a *command*
    now (``restore_to_draft``), which means two things it was not before.

    It takes the conversation's lock, so it cannot land on top of another
    window's edit. And it is reachable only from a handler somebody triggered:
    the read-only refresh that keeps a second window current calls the snapshot
    path, which cannot delete anything. That mattered, because the refresh and
    the lift were the same function.
    """
    waiting = (_unanswered(conversation) if conversation is not None
               and not (typed or "").strip() else NO_SELECTION)
    if waiting == NO_SELECTION:
        return _UNTOUCHED, conversation
    import mc_llm_conversation_service as service

    text = conversation.messages[waiting].text
    outcome = _command(service.RESTORE_TO_DRAFT, who, identifier,
                       expected=_token(conversation), index=waiting)
    if not outcome.get("ok"):
        # The thread moved, or a reply is arriving in it. The message stays
        # where it is, which is exactly where Edit and Send again from here
        # still reach it.
        logger.debug("Model Chain: the unanswered message stayed in the thread: %s",
                     (outcome.get("error") or {}).get("message"))
        return _UNTOUCHED, conversation
    return text, _load(who, identifier)


def _new_thread(who, filter_text):
    """Start a thread with ``who``: greeted and opened, the pop-up left open on
    its card (the thread card on top is drawn again after this).

    At the model's defaults, whichever thread was open (2026-11-09: "It should
    be default until I override for a thread").
    """
    stay = [gr.update()] * len(_close_screens())
    if not who:
        return ([gr.update(), ""]
                + _refresh(None, "Choose a character first.", "warn") + stay)
    import mc_llm_conversation_service as service

    outcome = _command(service.CREATE_THREAD, who, "")
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return ([gr.update(), ""] + _refresh(None, note, kind) + stay)
    identifier = (outcome.get("resulting_conversation") or {}).get("thread_id", "")
    conversation = _load(who, identifier)
    _selected(who, identifier)
    return ([_thread_rows(who, filter_text, identifier), identifier]
            + _refresh(conversation, "New thread.") + stay)


def _greet(conversation, who: str) -> None:
    """Open a new thread with the character's greeting, if it has one."""
    from prompt_master.chat.history import ASSISTANT
    from prompt_master.chat.prompt import greeting_text

    try:
        character = _characters().load(who)
    except Exception:
        return
    text = greeting_text(character, _persona())
    if text.strip():
        conversation.append(ASSISTANT, text)


def _delete_thread(who, identifier, filter_text, revision=None):
    import mc_llm_conversation_service as service

    if not (who and identifier):
        return [gr.update(), ""] + _refresh(None, "Choose a thread first.", "warn")
    outcome = _command(service.DELETE_THREAD, who, identifier,
                       expected=_revision_or_read(revision, who, identifier))
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return ([_thread_rows(who, filter_text, identifier), identifier]
                + _reopen(who, identifier, note, kind))
    left = _threads(who, filter_text)
    following = left[0].identifier if left else ""
    return ([_thread_rows(who, filter_text, following), following]
            + _reopen(who, following, "Deleted."))


def _rename_thread(who, identifier, title, filter_text, revision=None):
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None or not (title or "").strip():
        return (gr.update(), gr.update(visible=False), gr.update(visible=False),
                ui.notice("Nothing to rename.", "warn"), gr.update())
    outcome = _command(service.RENAME_THREAD, who, identifier,
                       expected=_revision_or(revision, conversation),
                       payload={"title": title.strip()})
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return (gr.update(), gr.update(visible=False), gr.update(visible=False),
                ui.notice(note, kind), gr.update())
    renamed = _load(who, identifier)
    return (_thread_rows(who, filter_text, identifier),
            gr.update(value="", visible=False), gr.update(visible=False),
            ui.notice("Renamed."), _heading(who, renamed))


def _revision_or(revision, conversation):
    """The revision this page last drew, or the one the thread carries now.

    A handler wired before the revision State existed hands ``None``, and the
    honest answer for it is the token of the copy it is working from -- which
    is what it read a moment ago, under the same gesture. It is a weaker claim
    than a State the browser round-tripped and a far stronger one than no
    comparison at all, and it is never a *silent* overwrite: the transaction
    still refuses if the file moved between that read and this write.
    """
    if revision is None or revision == "":
        return _token(conversation)
    return revision


def _revision_or_read(revision, who, identifier):
    if revision is None or revision == "":
        return _token(_load(who, identifier))
    return revision


# --------------------------------------------------------------------------- #
# Per-message actions
# --------------------------------------------------------------------------- #


def _selection(value) -> int:
    """``value`` as a message index. A State that has never been set is None."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return NO_SELECTION


def _settle(who, identifier):
    """The view read back off disk, with nothing selected: what every run ends on."""
    return _reopen(who, identifier, "Ready.")


def _page_version(step: int):
    """Show the previous or next version of the selected reply."""
    def page(who, identifier, index, revision=None):
        import mc_llm_conversation_service as service

        conversation = _load(who, identifier)
        if conversation is None or not (0 <= index < len(conversation.messages)):
            return _refresh(conversation, "Choose a message first.", "warn")
        message = conversation.messages[index]
        wanted = max(0, min(message.active + step, len(message.versions) - 1))
        outcome = _command(service.SELECT_VERSION, who, identifier,
                           expected=_revision_or(revision, conversation),
                           index=index, version=wanted)
        if not outcome.get("ok"):
            note, kind = _refused(outcome)
            return _reopen(who, identifier, note, kind, index=index)
        # The message stays the one being paged: the row in its bubble reads
        # the version from the marker the refresh draws, so reading three
        # variants is three taps on one control.
        return _reopen(who, identifier,
                       f"Showing version {wanted + 1} of {len(message.versions)}.",
                       index=index)

    return page


def _drop_version(who, identifier, index, revision=None):
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None or not (0 <= index < len(conversation.messages)):
        return _refresh(conversation, "Choose a message first.", "warn")
    message = conversation.messages[index]
    if len(message.versions) <= 1:
        return _refresh(conversation,
                        "This message has only one version — deleting it would delete the "
                        "message.", "warn", index=index)
    outcome = _command(service.DROP_VERSION, who, identifier,
                       expected=_revision_or(revision, conversation),
                       index=index, version=message.active)
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _reopen(who, identifier, note, kind, index=index)
    return _reopen(who, identifier, "Version deleted.", index=index)


def _open_editor(who, identifier, index):
    """Open the editor on one message -- yours or the character’s, alike.

    It used to be two different things wearing one word. A reply was rewritten
    where it sat; one of your own messages was *taken back* into the composer,
    and because sending it again would have destroyed the replies that followed
    it, doing that in the middle of a thread had to branch.

    Which made Edit a second Branch, and that is what was wrong with it. Branch
    already exists, one button along, and says what it does.

    So Edit edits. The words in the thread change and the thread stays where it
    is, replies included. That is not a side effect to be apologised for -- it
    is the feature: a conversation whose second turn now asks about the sun,
    with a reply under it that says "blue", is a conversation you can then ask
    about. What was said is what the file says was said, and the file is the
    only record there is.
    """
    conversation = _load(who, identifier)
    if conversation is None or not (0 <= index < len(conversation.messages)):
        return _refresh(conversation, "Choose a message first.", "warn")
    return _refresh(conversation, "Editing this message. Save when you are done.",
                    index=index, editing=True)


def _unanswered(conversation) -> int:
    """The last message, when it is one of yours that never got a reply.

    The state a cancelled or failed reply leaves behind: your message is saved
    before the request goes out -- deliberately, so it is not lost when the
    reply is -- and ``_tidy`` then takes away the empty bubble that was going to
    hold the answer. What is left is a thread ending in a question nobody
    answered, and the only thing to do with it is ask again.

    So it goes back into the composer when the thread is opened, which is what
    was asked for: *"if the last message in a thread is a user message, it
    should just appear in the user prompt field for me to submit."*

    Not one carrying a picture. The composer's chip is a picture the browser
    uploaded and a saved one is a file beside the chat, and putting the second
    back into the first is machinery for the rarest path here -- so a message
    with an attachment stays in the thread, where **Edit** changes it in place
    and **Send again from here** re-asks it without disturbing it.
    """
    from prompt_master.chat.history import USER

    messages = getattr(conversation, "messages", None) or ()
    if not messages:
        return NO_SELECTION
    index = len(messages) - 1
    message = messages[index]
    if message.role != USER or message.attached or not message.text.strip():
        return NO_SELECTION
    return index


def _commit_edit(who, identifier, index, text, picture, revision=None):
    """Save one edited message -- its words and its picture -- and go home.

    Home rather than back to the action sheet: the sheet covers the bottom of
    the transcript, and reopening it over the message just saved is the panel
    looking stuck on a thing that has finished.

    The picture is taken from the editor's own chip, so removing it there
    removes it from the message and putting a different one there replaces it.
    The one case where the chip is *not* the message's picture is a chat old
    enough to still be carrying it inline and too broken to have been moved
    onto disk when it was opened -- there is nothing to show in the chip then,
    so an empty chip must not be read as "the user took the picture away".
    """
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None or not (0 <= index < len(conversation.messages)):
        return _refresh(conversation, "Choose a message first.", "warn")
    message = conversation.messages[index]
    # The editor's chip *is* the message's picture, except for one case: a chat
    # old enough to still be carrying it inline and too broken to have been
    # moved onto disk when it was opened. There is nothing to show in the chip
    # then, so an empty chip must not be read as "the user took the picture
    # away" -- which is what ``keep`` says and what it is the default for.
    shown = bool(message.image_path) or not message.image
    payload = {"text": (text or "").strip(), "image_action": service.KEEP}
    if shown and picture is not None and _shows_its_clip(message, picture):
        # A video's message, its chip still showing the clip's contact sheet:
        # the clip stays. Replaced by a picture of its sheet it would be gone.
        shown = False
    if shown and picture is not None and getattr(message, "more_images", None) \
            and _same_as_kept(message.image_path, picture):
        # A message of several pictures, its chip still showing the first: they all
        # stay. Replaced, the chip's one picture would be the message's only one.
        shown = False
    if shown:
        payload["image_action"] = service.REMOVE if picture is None else service.REPLACE
        if picture is not None:
            staged = _stage_picture(picture, message.image_name)
            if staged is None:
                return _refresh(conversation, "That picture could not be kept.", "error",
                                index=index, editing=True)
            payload["attachment_token"] = staged
    outcome = _command(service.EDIT_MESSAGE, who, identifier,
                       expected=_revision_or(revision, conversation),
                       index=index, version=message.active, payload=payload)
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _reopen(who, identifier, note, kind, index=index, editing=True)
    return _reopen(who, identifier, "Edited.")


def _shows_its_clip(message, picture) -> bool:
    """Whether ``picture`` -- the edit chip's -- is still the contact sheet of the
    video ``message`` carries, pixel for pixel: the chip was given the sheet's
    file as it is, and Gradio hands back what it was given."""
    try:
        import mc_llm_video

        if not mc_llm_video.is_video(message):
            return False
    except Exception:
        logger.debug("Model Chain: could not compare the edit's picture with its clip",
                     exc_info=True)
        return False
    return _same_as_kept(getattr(message, "image_path", "") or "", picture)


def _same_as_kept(record: str, picture) -> bool:
    """Whether ``picture`` -- the edit chip's -- is the picture kept as ``record``,
    pixel for pixel: the chip was given the kept file as it is, and Gradio hands
    back what it was given."""
    try:
        from PIL import Image, ImageChops

        found = mc_llm_attachments.locate(record or "")
        if found is None:
            return False
        with Image.open(found) as opened:
            kept = opened.convert("RGB")
        shown = picture.convert("RGB")
        if kept.size != shown.size:
            return False
        return ImageChops.difference(kept, shown).getbbox() is None
    except Exception:
        logger.debug("Model Chain: could not compare the edit's picture with the kept one",
                     exc_info=True)
        return False


def _stage_picture(picture, name: str = "") -> str:
    """One decoded picture from a Gradio chip, staged. Its token, or ``None``.

    The chip hands back a PIL image, because asking Gradio for a path raises on
    this host -- the composer's own note has the mechanism, and the note is
    where it stays: a second copy of that sentence is a second thing to update
    when it stops being true. Staging wants bytes, so the image is encoded once
    here, losslessly, rather than losing a generation of quality on the way
    through a second door.
    """
    import io

    import mc_llm_attachment_staging as staging

    try:
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG")
    except Exception:
        logger.warning("Model Chain: could not read the chosen picture", exc_info=True)
        return None
    staged = staging.stage(buffer.getvalue(), name or ui.ATTACHED)
    return staged.token if staged.ready else None


def _attach_to(message, picture, who: str) -> None:
    """Make ``message``'s attachment agree with what the editor's chip holds."""
    if picture is None:
        message.image_path, message.image, message.image_name = "", "", ""
        return
    try:
        kept = mc_llm_attachments.store(picture, who)
    except Exception:
        logger.warning("Model Chain: could not keep the edited attachment; the message keeps "
                       "the picture it had", exc_info=True)
        return
    if kept != message.image_path:
        # A different picture, so the old name is no longer about it. The
        # chip's own round trip through Gradio drops the filename it was
        # uploaded under, which is why there is a name for the case at all.
        message.image_name = ui.ATTACHED
    message.image_path, message.image = kept, ""


def _branch_here(who, identifier, index, filter_text, revision=None):
    """Copy the thread up to this message, so an alternative can be explored.

    A branch is a copy, which is the vendored store's own semantics: the two
    conversations then diverge as ordinary threads with nothing shared, rather
    than as a tree every later operation would have to understand.
    """
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None or not (0 <= index < len(conversation.messages)):
        return ([gr.update(), identifier or ""]
                + _refresh(conversation, "Choose a message first.", "warn"))
    outcome = _command(service.BRANCH, who, identifier,
                       expected=_revision_or(revision, conversation), index=index)
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return ([gr.update(), identifier or ""]
                + _reopen(who, identifier, note, kind, index=index))
    made = (outcome.get("resulting_conversation") or {}).get("thread_id", "")
    branched = _load(who, made)
    _selected(who, made)
    return ([_thread_rows(who, filter_text, made), made]
            + _refresh(branched,
                       "Branched — this is a new thread, and the one it came from is "
                       "untouched."))


def _delete_message(who, identifier, index, revision=None):
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None or not (0 <= index < len(conversation.messages)):
        return _refresh(conversation, "Choose a message first.", "warn")
    outcome = _command(service.DELETE_MESSAGE, who, identifier,
                       expected=_revision_or(revision, conversation), index=index)
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _reopen(who, identifier, note, kind, index=index)
    return _reopen(who, identifier, "Message deleted.")


def _delete_from(who, identifier, index, revision=None):
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None or not (0 <= index < len(conversation.messages)):
        return _refresh(conversation, "Choose a message first.", "warn")
    removed = len(conversation.messages) - index
    # The count travels with the command and is checked under the lock. A
    # "delete 4 messages" that arrives when there are now six is not a delete
    # of six -- it is a question the person has to be asked again.
    outcome = _command(service.DELETE_FROM, who, identifier,
                       expected=_revision_or(revision, conversation), index=index,
                       payload={"confirm_count": removed})
    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        return _reopen(who, identifier, note, kind, index=index)
    return _reopen(who, identifier,
                   f"Deleted {removed} message{'s' if removed != 1 else ''}.")


# --------------------------------------------------------------------------- #
# Replies
# --------------------------------------------------------------------------- #


def _send(who, identifier, text, picture, revision=None, video=""):
    """Add your message to the thread, then follow the reply to it.

    Nothing here streams any more, and nothing here saves. The command goes to
    the service, which appends your turn under the conversation's lock and
    starts the reply on a thread of its own; this generator subscribes and
    draws what it sees.

    That is the whole of specification 7: the reply used to exist *inside* this
    generator, so closing it -- a refresh, a dropped queue entry, Stop wired as
    ``cancels=`` -- was the reply ending. Now closing it loses a subscription.
    """
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None:
        yield _idle(None, text, gr.update(), "Choose a character and a thread first.", "warn")
        return
    if not (text or "").strip() and picture is None:
        yield _idle(conversation, text, gr.update(), "Write a message first.", "warn")
        return

    # No sampling: the thread's own generation settings are read where the
    # request is built (mc_llm_generation), so what is sent is what is kept --
    # and a page drawn before they changed cannot send the old ones.
    payload = {"text": text or ""}
    # The chip shows a cut clip's contact sheet: the clip is what is sent. Only
    # while the chip holds a picture -- the clip's -- so a clip already sent,
    # whose chip Send emptied, is never sent again.
    clip = _staged_clip(video) if picture is not None else ""
    if clip:
        import mc_llm_video

        said = mc_llm_video.refusal()
        if said:
            yield _idle(conversation, text, gr.update(), said, "error")
            return
        payload["attachment_token"] = clip
    elif picture is not None:
        if not mc_llm_runtime.config().sees:
            yield _idle(conversation, text, gr.update(),
                        "The model running has no vision projector, so the attached image "
                        "cannot be sent to it. Choose one in Setup, or remove the image.",
                        "error")
            return
        staged = _stage_picture(picture, ui.picked_name(picture))
        if staged is None:
            yield _idle(conversation, text, gr.update(),
                        "That picture could not be read. Choose another, or send the "
                        "message without one.", "error")
            return
        payload["attachment_token"] = staged

    outcome = _command(service.SEND, who, identifier,
                       expected=_revision_or(revision, conversation), payload=payload)
    yield from _follow(outcome, who, identifier, text, clearing=True)


def _regenerate(who, identifier, index, filter_text="", revision=None):
    """Write this reply again — as a version at the end, as a branch in the middle.

    Two behaviours because there are two situations, and one of them used to be
    handled by throwing away the user's conversation.

    **At the end of the thread**, where nothing follows, regenerating appends a
    version and ``◀ 2/3 ▶`` pages between the attempts. That is what makes it
    reversible: a reply that came back worse is undone rather than re-rolled
    until luck returns, and nothing is lost because there was nothing after it.

    **In the middle**, it branches. The old behaviour was
    ``truncate_after(index)`` — every message after the one being regenerated
    was *deleted*, so paging back to the first version showed that reply with
    the rest of the conversation gone for ever. Reported as exactly that: "if I
    go back to the original response, I expect the entire thread to load."

    Versions cannot answer that. A version is one string; the thing that has to
    come back is every message that followed it, and the store's own word for a
    conversation that diverges is a *branch*. So the thread up to the message
    before this reply is copied into a new one, the new reply is written there,
    and the thread it came from keeps every word of what followed — reachable
    in the thread list, whole.

    The two rules together are also what makes paging safe: versions now only
    ever exist where nothing follows them.

    Both rules are the service's now, and identical from the flyout. What is
    left here is the panel half: which thread the list should be showing when a
    branch is where the reply went.
    """
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None:
        yield _here(identifier, _idle(None, "", None,
                                      "There is no reply to regenerate.", "warn"))
        return
    outcome = _command(service.REGENERATE, who, identifier,
                       expected=_revision_or(revision, conversation),
                       index=_last_reply(conversation, index))
    yield from _follow_thread(outcome, who, identifier, filter_text)


def _continue(who, identifier, index, filter_text="", revision=None):
    """Carry the reply on from where it stopped.

    On the final reply that is what it always was. On an earlier one it now
    *branches* first (specification S8): continuing in place mutated a message
    that had descendants, so the replies under it went on answering a paragraph
    that no longer said what they were answering, and nothing recorded that it
    had changed.
    """
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None:
        yield _here(identifier, _idle(None, "", None,
                                      "There is no reply to continue.", "warn"))
        return
    outcome = _command(service.CONTINUE, who, identifier,
                       expected=_revision_or(revision, conversation),
                       index=_last_reply(conversation, index))
    yield from _follow_thread(outcome, who, identifier, filter_text)


def _resend(who, identifier, index, filter_text="", revision=None):
    """Answer this message of yours again, in a branch.

    It used to drop everything after it. ``truncate_after(index)`` then
    ``save()``: every reply that followed the message, permanently deleted, with
    no branch and nothing to page back to. That is the same defect Regenerate
    was fixed for and the fix was never applied here — specification S8 calls it
    live data loss at HEAD, and it is.

    So it branches, exactly as a mid-thread Regenerate does: the thread up to
    and including your message is copied, the new answer is written in the copy,
    and the conversation it came from keeps every word of what followed.

    Your *last* message has nothing following it to keep, so that one is
    answered in place -- the thread stays the thread, as the Forge Assistant's
    SEND AGAIN expects. See ``mc_llm_conversation_ops._plan_resend``.
    """
    import mc_llm_conversation_service as service

    conversation = _load(who, identifier)
    if conversation is None or not (0 <= _selection(index) < len(conversation.messages)):
        yield _here(identifier, _idle(conversation, "", None,
                                      "Choose one of your messages first.", "warn"))
        return
    outcome = _command(service.RESEND_FROM_USER, who, identifier,
                       expected=_revision_or(revision, conversation), index=index)
    yield from _follow_thread(outcome, who, identifier, filter_text)


# --------------------------------------------------------------------------- #
# Following a reply that belongs to the server
# --------------------------------------------------------------------------- #


def _here(identifier, event):
    """One follower-shaped event, in the thread that is already open.

    The three actions that can land in a branch prefix every yield with the
    thread list and the thread they are in. A refusal never moves, so it says
    so: no change to the list, and the thread that was already open.
    """
    return (gr.update(), identifier or "") + tuple(event)


def _follow(outcome, who, identifier, typed="", clearing: bool = False):
    """Draw one operation as it happens. Writes nothing, saves nothing.

    Its ``finally`` closes a subscription and that is all, which is the point:
    ``cancels=`` used to close this generator with ``GeneratorExit`` -- a
    ``BaseException``, straight past every ``except Exception`` -- and the only
    reason a stopped reply survived was a ``finally`` block written after a bug
    report that said replies were disappearing. A browser refresh went through
    the same hole. There is no hole to go through now.

    ``clearing`` is the composer. It is emptied in the acceptance yield and
    never again: every yield used to write an unconditional ``""`` into it, so
    anything typed while a reply arrived was wiped by the next token.
    """
    import mc_llm_conversation_ops as ops

    if not outcome.get("ok"):
        note, kind = _refused(outcome)
        yield _idle(_load(who, identifier), typed, gr.update(), note, kind)
        return

    operation_id = outcome.get("operation_id", "")
    landed = (outcome.get("resulting_conversation") or {}).get("thread_id") or identifier
    conversation = _load(who, landed)
    working = _working(conversation, outcome.get("target") or {})
    target = (outcome.get("target") or {}).get("index", -1)

    first = True
    for state in ops.listen(operation_id):
        phase = state.get("phase")
        text = state.get("generated_text") or ""
        if phase in ops.TERMINAL:
            # The authority is the file, not the last patch: a completion that
            # was refused because the conversation moved must not leave the
            # reply drawn as though it had been saved.
            settled = _load(who, landed)
            rows, positions = _view(settled)
            note = state.get("status") or "Reply complete."
            kind = "warn" if phase in (ops.STOPPED, ops.INTERRUPTED) else (
                "error" if phase in (ops.FAILED, ops.SAVE_FAILED) else "info")
            if state.get("recovery_status"):
                note = ("Your reply is ready, but the conversation changed. "
                        "It is kept — open the assistant to save or discard it.")
                kind = "warn"
            yield (operation_id, rows, positions,
                   "" if first and clearing else gr.update(),
                   None if first and clearing else gr.update(),
                   ui.notice(note, kind), *IDLE, state.get("speech_turn_id") or "",
                   LLM_IDLE, _token(settled))
            return
        _provisional(working, target, text)
        thinking = state.get("generated_thinking") or ""
        rows, positions = _view(working, {target: thinking} if thinking else None)
        yield (operation_id, rows, positions,
               "" if first and clearing else gr.update(),
               _sent() if first and clearing else gr.update(),
               ui.working(state.get("status") or "Starting…", progress=_share(state)), *BUSY,
               state.get("speech_turn_id") or "", LLM_RUNNING,
               # The revision does not move while a reply is provisional. It is
               # carried anyway so the State is written by every yield rather
               # than only by the last one -- a page whose stream was cut short
               # still holds the revision it was drawing.
               _token(conversation))
        first = False


def _follow_thread(outcome, who, identifier, filter_text=""):
    """:func:`_follow`, for the three actions that can land in another thread.

    Regenerate mid-thread, Continue on an earlier reply and Send again from an
    earlier message all branch, so the panel has to move with the reply: a
    thread list still pointing at the conversation it came from would apply the
    next action to the wrong one. Send again from the *last* message answers in
    place, lands where it started, and moves nothing.
    """
    landed = (outcome.get("resulting_conversation") or {}).get("thread_id") or identifier
    if outcome.get("ok") and landed != identifier:
        _selected(who, landed)
        moved = _thread_rows(who, filter_text, landed)
    else:
        moved = gr.update()
    for event in _follow(outcome, who, landed if outcome.get("ok") else identifier):
        yield (moved, landed if outcome.get("ok") else (identifier or "")) + tuple(event)


def _working(conversation, target: dict):
    """A copy of the thread with room for the reply that is about to arrive.

    A copy, because the reply is *provisional* until the service writes it: it
    is drawn so the reader can watch it, and it is never presented as a saved
    version. The authoritative thread is re-read when the operation ends.
    """
    if conversation is None:
        return None
    from prompt_master.chat.history import ASSISTANT, Conversation

    import mc_llm_conversation_ops as ops

    copy = Conversation.from_dict(conversation.to_dict())
    kind, index = target.get("kind"), target.get("index", -1)
    if kind == ops.APPEND and index == len(copy.messages):
        copy.append(ASSISTANT, "")
    elif kind == ops.VERSION and 0 <= index < len(copy.messages):
        copy.messages[index].add_version("")
    return copy


def _provisional(working, index: int, text: str) -> None:
    if working is None or not (0 <= index < len(working.messages)):
        return
    working.messages[index].text = text


def _last_reply(conversation, index) -> int:
    """``index``, or the last reply in the thread when nothing is selected.

    So Regenerate and Continue still mean what they mean with no message
    nominated -- "again" and "more" are about the end of the thread unless
    somebody has said otherwise.
    """
    from prompt_master.chat.history import ASSISTANT

    try:
        index = int(index)
    except (TypeError, ValueError):
        index = NO_SELECTION
    if index >= 0 or conversation is None:
        return index
    return conversation.last_index(ASSISTANT)


def _sent():
    """What the composer's picture chip becomes once the message carrying it has gone.

    Emptied *and* taken out of the layout, which is one update rather than two
    because they are one fact: a chip with nothing in it is a gap beside the
    composer, and a chip still holding the picture that has just been sent is a
    picture the next message would carry again without anybody asking for it.

    Made afresh for every message, never kept: Gradio 4.40 takes ``value`` out of
    the very dict it is handed (``blocks.postprocess_update_dict`` pops it), so
    one update kept at module level emptied the chip for the first message after
    a start and only hid it for every message after that -- the picture still in
    it, sent again with the next words and back on screen at the next paperclip
    (the owner's report of 2026-12-07; the CLAUDE.md trap). An update with no
    ``value`` in it, such as ``_UNTOUCHED``, has nothing to lose and may be kept.
    """
    return gr.update(value=None, visible=False)


# The composer's primary action, in its two states. Visibility *and*
# interactivity: only one of the two is ever on screen, and the one that is not
# is also disabled, so a keyboard shortcut aimed at a hidden Stop finds a
# control that refuses rather than one that quietly cancels nothing.
BUSY = (gr.update(visible=False, interactive=False), gr.update(visible=True, interactive=True))
IDLE = (gr.update(visible=True, interactive=True), gr.update(visible=False, interactive=True))
"""Send and Stop, as ``(send, stop)`` pairs, for the two states Python knows about.

Stop is left *interactive* in both. Hiding a control and disabling it are
different statements, and only the first is Python's to make here: the language
model going idle is not the end of the response, because the speaker may still
be reading it aloud. The browser reveals Stop for that phase -- and used to
reveal a button Gradio had already rendered ``disabled``, which is a Stop that
is visible during exactly the phase it cannot stop.

So Python owns visibility for its own half and never withdraws enablement.
``javascript/voice_chat.js`` owns the other half of visibility and clears any
``disabled`` a re-render puts back.
"""

LLM_RUNNING = "llm"
LLM_IDLE = "idle"
"""What the hidden run-state component holds, and why it exists.

Section 25. Send/Stop visibility used to be a property of the last Gradio
update, which is correct exactly while the language model is the only thing
that can be busy. Streaming speech breaks that: the reply finishes, this
generator yields IDLE, Gradio puts Send back -- and the speaker is still
talking with nothing on screen to stop it. So Python publishes *its* half of
the answer as a value rather than as a visibility, ``javascript/voice_chat.js``
holds the other half, and one function in the browser combines them. Neither
side sets visibility the other could contradict.
"""


def completed_reply(operation_id: str = "") -> str:
    """What one finished operation produced, read rather than consumed.

    This used to be ``take_completed_reply()`` over a process-global one-shot
    slot: one dictionary, one string, popped by whoever asked first. Two pages
    could pop each other's answer, and the page that lost spoke somebody else's
    reply into somebody else's conversation. Two threads replying at once could
    do it to each other with one page open.

    It is an operation's own record now (:mod:`mc_llm_conversation_ops`), so
    there is nothing to take and nothing to lose. Reading rather than consuming
    is safe for the same reason: a duplicate terminal callback, which a host is
    entitled to deliver, gets the same answer twice instead of somebody else's
    once, and speaking twice is prevented where it always was -- by the
    streamed-turn check in :func:`mc_voice_ui.speech_marker`.
    """
    import mc_llm_conversation_ops as ops

    found = ops.completion(operation_id)
    if found is None or found.status != ops.COMPLETED:
        return ""
    return found.final_text


def _with_pictures(messages, every_picture: bool = False, sight: int = 0):
    """Read the attached stills back for the request about to be built.

    The conversation on disk holds paths; the vendored prompt builder wants the
    embedded bytes, and knows nothing about a folder. Read here, at the one
    moment they are needed, and never written back -- a message that has an
    ``image_path`` never saves an inline copy beside it.

    Only the newest, unless ``every_picture`` (the *Show the model every
    picture* setting) asks for all of them, because that is all a request
    carries: the builder keeps ``stills_carried(n, every_picture)`` of the
    stills that survive trimming, and decoding forty photographs to send one
    would be forty reads a message. The same rule as the builder's, on the
    same count, so that the two never disagree about which stills go -- the
    builder dropping one this read had loaded would rewrite a message the
    cache had, for nothing.

    A picture a message still carries inline -- an old chat whose picture
    could not be moved onto disk -- is sized here to the same cap as the rest,
    so nothing larger than :data:`mc_llm_attachments.VISION_MAX_SIDE` reaches
    the model by any route.

    The pictures on the first ``sight`` messages are out of view
    (``mc_llm_window``, the composer's ✕): none is read, and one a message
    carries inline is left out of a copy of it, so the builder sends the words
    alone and the thread keeps its picture.

    A video's picture is its contact sheet, and what is read back for it is the
    clip (:func:`mc_llm_video.request_url`) while the model running is shown
    pictures -- read as a video, or made its frames as the request is put
    together (:func:`mc_llm_video.way`, asked once a request, and only of a
    request with a video in it) -- and the sheet otherwise, as the picture it is.
    """
    import copy

    from prompt_master.chat.prompt import stills_carried
    from prompt_master.imaging.preprocess import fit_data_url

    messages = messages if isinstance(messages, list) else list(messages or ())
    sight = min(max(int(sight or 0), 0), len(messages))
    for at in range(sight):
        if getattr(messages[at], "image", None):
            unseen = copy.copy(messages[at])
            unseen.image = ""
            messages[at] = unseen
    import mc_llm_media

    # A video is no part of the newest-picture or every-picture choice: the one
    # your last message carries is read back whatever the choice keeps, and the
    # others are what the character wrote down about them (mc_llm_media.as_sent).
    going = mc_llm_media.carried(messages)
    pictures = [message for at, message in enumerate(messages[sight:], start=sight)
                if (getattr(message, "image_path", None) or getattr(message, "image", None))
                and not mc_llm_media.is_video(message)]
    allowance = stills_carried(len(pictures), every_picture)
    how = None
    for message in reversed(pictures):
        if allowance <= 0:
            break
        if message.image_path and not message.image:
            how = _read_back(message, how)
        elif message.image:
            message.image = fit_data_url(message.image)
        allowance -= 1
    if going is not None and going >= sight and not messages[going].image:
        how = _read_back(messages[going], how)
    return messages


def _read_back(message, how):
    """One kept picture read back into ``message``: a video's clip while the model
    is shown pictures (as a video or as its frames), else the picture. Returns how
    a clip goes (:func:`mc_llm_video.way`), once asked."""
    import mc_llm_video

    if mc_llm_video.clip_of(message.image_path) is not None:
        if how is None:
            how = mc_llm_video.way()
        message.image = mc_llm_video.request_url(message.image_path, how)
        return how
    message.image = mc_llm_attachments.data_url(message.image_path)
    # A message's second and later pictures go with its first (Message.more_images);
    # one whose file is gone is left out, as the first would be.
    more = [mc_llm_attachments.data_url(entry.get("path") or "")
            for entry in (getattr(message, "more_images", None) or ())
            if isinstance(entry, dict)] if message.image else []
    message.more_urls = [url for url in more if url]
    return how


def _idle(conversation, text, attachment, note: str, kind: str = "info") -> tuple:
    """One yield that changes nothing and says why.

    ``attachment`` is what the picture slot should become: ``None`` to empty it,
    and ``gr.update()`` to leave whatever is in it alone. The second is what a
    refusal wants -- the user is about to fix the message and press Send again,
    and taking their picture away while telling them why the message could not
    be sent would make them attach it twice. It is also the cheap answer: the
    slot holds a decoded image now, and handing one back is a full re-encode.
    """
    rows, positions = _view(conversation)
    return (None, rows, positions, text, attachment, ui.notice(note, kind)) + IDLE \
        + ("", LLM_IDLE, _token(conversation))


def _spoken_tail(whole: str, opening: str) -> str:
    """The part of a finished reply Voice is responsible for.

    For an ordinary reply that is all of it. For a continuation it is what was
    newly generated: the opening is already on screen and may already have been
    read aloud, and re-speaking it is the surprising behaviour section 7 rules
    out. Checked rather than sliced blindly, because ``clean_reply`` may have
    taken whitespace off the front -- and a slice that was one character out
    would cut a word in half at the join.
    """
    if opening and whole.startswith(opening):
        return whole[len(opening):]
    if opening and whole.strip().startswith(opening.strip()):
        return whole.strip()[len(opening.strip()):]
    return whole


def _tidy(conversation, index: int) -> None:
    """Take away a reply that never arrived, and nothing else.

    "Never arrived" is the message being empty. A continuation that came back
    with nothing still has the reply it was continuing in it and is left
    exactly where it was -- there is a difference between a generation that
    produced no new text and one that produced no reply, and only the second is
    something to clear up after.

    A message that has other versions loses only the empty one, because the
    versions are what a regenerate was risking, and losing them all is not what
    "that attempt failed" should cost.
    """
    if not (0 <= index < len(conversation.messages)):
        return
    message = conversation.messages[index]
    if message.text.strip():
        return
    if len(message.versions) > 1:
        message.drop_version()
    elif index == len(conversation.messages) - 1:
        conversation.delete(index)


def _cancel(operation_id):
    """Stop the reply, and put the controls back.

    A plain callback now, and ``cancels=`` is gone from the button (7.9). It
    used to close the streaming generator where it stood, which is what made
    Stop immediate -- and also what made it dangerous: a closed generator never
    reached the yield that would have put Send back, so the panel was left
    permanently busy, and the reply survived only because of a ``finally``
    written after a bug report about replies disappearing.

    The reply is not in a generator any more. Stop sets the operation's own
    cancellation, which is the same :class:`mc_llm_sessions.Cancellation` this
    button always set and which llama.cpp honours between tokens; the follower
    ends when it sees the terminal phase. Pressing it twice is harmless, and
    pressing it after the reply finished leaves the reply and stops the audio.
    """
    import mc_llm_conversation_ops as ops

    if operation_id:
        ops.stop(str(operation_id))
    # The other half of one Stop. The browser has already silenced the speaker
    # by the time this arrives -- it is on the same button, in the capture phase
    # -- and this is what guarantees the *backend* stops: Kokoro stops being
    # asked for samples, and the turn cannot produce any more audio even if the
    # browser's own request never reached us. Section 26 wants both, and
    # cancelling twice is defined behaviour, so neither has to know about the
    # other.
    mc_voice_ui.cancel_speech("stop")
    return (ui.notice("Stopped.", "warn"),) + IDLE + ("", LLM_IDLE)


def _context_size() -> int:
    """The context the runtime is actually placed at, not the one requested.

    Trimming a conversation against a number llama.cpp was not started with is
    how a thread ends up truncated by the server instead of by the fitter --
    and the fitter is the one that knows which turns matter.

    Three answers, in order of how much they know. What llama.cpp *reported*
    beats what it was asked for, because a build with its own memory fitter
    adjusts the context downwards and then answers with 6,912 tokens against a
    conversation trimmed to fit 7,168. What it was asked for beats the setting,
    for the same reason one step earlier.

    The model's own start's, never Learn's: Learn's conversation runs the model on a
    start of its own at a larger context (:meth:`mc_llm_runtime.Runtime.context_for`,
    2026-12-12), and a thread of the model's own fitted to that would not fit the start
    it gets.
    """
    answer = getattr(mc_llm_runtime.runtime, "context_for", None)
    if callable(answer):
        return int(answer(0))
    report = mc_llm_runtime.runtime.report
    granted = report.offload.granted_context if report.offload else 0
    if granted:
        return int(granted)
    if report.placement is not None:
        return int(report.placement.context)
    return int(mc_llm_runtime.config().context_size)


# --------------------------------------------------------------------------- #
# Characters and persona
# --------------------------------------------------------------------------- #


# Creating a character and editing one are the same screen and *not* the same
# operation, and the difference is one field: which character on disk the
# editor is bound to. That is ``editing`` -- the empty string while a new one
# is being written, and a name once there is a file behind it.
#
# It has to be its own State because the obvious alternative is what shipped
# and what lost somebody's work: Save read the "Talking to" drop-down for the
# name to write over. So pressing New, typing a name and pressing Save renamed
# the character that happened to be selected -- moving its file, taking its
# picture with it, and leaving the user with a list that no longer had the
# character they started from. The drop-down says who you are talking to. It
# has never said what the editor is editing, and it does not decide it now.

NOT_EDITING = ""
"""``editing`` while the editor holds a character that is not on disk yet."""


def _character_named(who):
    """The character being talked to, or ``None``. Never raises.

    Passed to :func:`mc_voice_ui.speech_marker` so that a completed reply is
    remembered against the voice its character asked for. Total, because it is
    read on a success handler attached to every reply-producing run: a character
    file that has gone missing is a reply spoken in the default voice, not a
    reply that fails after it has been written.
    """
    name = str(who or "").strip()
    if not name:
        return None
    try:
        return _characters().load(name)
    except Exception:
        logger.debug("Model Chain: could not read the character %r", name, exc_info=True)
        return None


def _blank_character():
    """A character with the vendored package's own defaults and no name.

    Named rather than copied, for the reason the panel already gives about the
    Advanced accordion: a second set of literals in the UI is how a panel
    quietly stops matching the engine behind it. The seed among them is
    :data:`RANDOM_SEED`, so a character nobody gives a seed to draws a fresh
    one for every reply.
    """
    from prompt_master.chat.characters import Character

    return Character(name="")


def _editor_core(character, editing: str) -> list:
    """The editor drawn for ``character``, bound to ``editing``, in the order the
    outputs are wired (``editor_core``): the rows over its long texts, what it
    is bound to, its boxes, Save's words, its Danger zone, its picture and its
    voice.

    Every handler that touches the editor answers this, so none of them can
    leave the name box and the character being written to describing two
    different characters. The system prompt is not among the boxes: it is
    edited in the full-window editor alone (2026-12-05), and Save leaves the
    one on disk as it is. The generation settings are the thread's
    (:mod:`mc_llm_generation`).
    """
    existing = bool(str(editing or "").strip())
    return ([_character_texts(editing, character.name, character.greeting, character.context),
             editing, character.name, character.context, character.greeting,
             gr.update(value="Save character" if existing else "Create character"),
             gr.update(visible=existing), _character_danger(editing),
             # The picture this character has, if it has one. Read off disk
             # with everything else so the box cannot end up showing the face
             # of the character that *was* open in the editor.
             _face_value(_character_face(character.name))] + _voice_fields(character))


def _editor_fields(character, editing: str, note: str, kind: str = "info") -> list:
    """:func:`_editor_core` and the status line: the order ``editor`` is wired in."""
    return _editor_core(character, editing) + [ui.notice(note, kind)]


def _voice_engine_fields(existing_name: str, voice, delivery: dict) -> dict:
    """The character's voice fields after an edit, scoped to the active engine.

    The character being edited is read back from the store first, so the engine
    the user is *not* looking at keeps exactly what it had. A save that built
    these from the editor alone would silently clear the other engine's voice
    every time somebody changed a name -- which is I-3 broken by an ordinary,
    invisible action nobody would connect to the cause.

    Never fatal: a store that will not answer produces a character with only the
    engine that was edited, which is the same thing a brand-new character has.
    """
    import mc_voice_engines as engines
    # Every engine's fields, from the character format itself
    # (``characters.VOICE_FIELDS``): the list that lived here never gained
    # PocketTTS's, so each Save dropped a character's Pocket voice.
    from prompt_master.chat.characters import VOICE_FIELDS, Character

    found = {}
    try:
        character = _characters().load(str(existing_name or "").strip())
    except Exception:
        character = None
    if character is not None:
        for name in VOICE_FIELDS:
            found[name] = getattr(character, name, None)
    try:
        active = engines.active()
        # Qualified here, at the one place that knows which engine is selected.
        # A picker sends whatever the voice list gave it, and a list painted
        # before this build -- or a character imported from an oobabooga file --
        # sends the engine's own spelling. Both become the backend-qualified id
        # the shared turn contract carries (I-10).
        found.update(Character.voice_fields(
            active, engines.qualify(str(voice or "").strip(), active), delivery))
    except Exception:
        logger.warning("Model Chain: could not scope a character's voice to the active "
                       "engine", exc_info=True)
        found.update(Character.voice_fields("kokoro", str(voice or "").strip(), delivery))
    return {name: found.get(name) if name in found else None
            for name in VOICE_FIELDS}


def _voice_fields(character) -> list:
    """The voice controls for ``character``, in the order they are wired.

    The hidden id, the "its own delivery" checkbox, that group's visibility, and
    then the four sliders. Visibility is in the list rather than left to the
    checkbox's own handler because loading a character is a server-side write:
    Gradio does not fire ``change`` for a value Python put there, so a character
    with its own delivery would open with the box ticked and the sliders hidden
    under it.
    """
    found = mc_voice_ui.character_state(character)
    return ([found["voice"], found["custom"], gr.update(visible=found["custom"])]
            + list(found["values"]))


def _blank_voice_fields() -> list:
    """The same list, all of it left alone. One per control, counted here."""
    return [gr.update()] * (3 + len(mc_voice_ui.delivery_controls()))


def _closed_editor(note: str, kind: str = "info") -> list:
    """The editor left exactly as it was, and a word on the status line."""
    return [gr.update()] * 9 + _blank_voice_fields() + [ui.notice(note, kind)]


def _system_preview(name, context, system) -> str:
    """The system message this character would actually be given, as it stands.

    Composed rather than described. A character's system prompt is *built* --
    the wrapper, the character's own context folded into it, and the persona's
    name and description if there is one -- and the only honest way to answer
    "what is it currently?" is to build the thing and show it. It updates as
    the boxes above it are typed into, so what is on screen is the prompt for
    the character being written rather than for the one on disk.

    Read-only, and the override box under it is where an edit goes. Those are
    two different objects on purpose: this one follows the persona and the name
    for ever, and an override is frozen text that stops following anything. A
    panel that let somebody type into the preview would be converting every
    character they looked at into the second kind.
    """
    try:
        from prompt_master.chat import prompt as chat_prompt
        from prompt_master.chat.characters import Character

        character = Character(name=(name or "").strip(), context=context or "",
                              system=system or "")
        return chat_prompt.system_text(character, _persona())
    except Exception:
        logger.debug("Model Chain: could not compose the system prompt", exc_info=True)
        return ""


def _open_character(who):
    """Open the editor on the character being talked to."""
    if not who:
        return _closed_editor("Choose a character to edit, or press New.", "warn")
    try:
        loaded = _characters().load(who)
    except Exception as exc:
        return _closed_editor(ui.failure(exc), "error")
    return _editor_fields(loaded, loaded.name,
                          f"Editing {loaded.name}. Save writes it back; changing the name "
                          f"renames it.")


def _new_character():
    """Clear the editor for a character that does not exist yet."""
    return _editor_fields(_blank_character(), NOT_EDITING,
                          "New character: a name and Create character make it.")


def _cancel_character(who):
    """Cancel: put the editor's boxes back to the selected character's (the
    page steps back out of it).

    Cancel has to undo what New did to them, or the next Edit opens on a
    character nobody created.
    """
    try:
        loaded = _characters().load(who) if who else None
    except Exception:
        loaded = None
    if loaded is None:
        return _editor_fields(_blank_character(), NOT_EDITING, "Ready.")
    return _editor_fields(loaded, NOT_EDITING, "Ready.")


def _save_character(editing, name, context, greeting, face=None, voice="",
                    voice_custom=False, *voice_values):
    """Write the editor to disk, creating or renaming as ``editing`` says.

    ``editing`` and not the drop-down, which is the whole fix. Creating refuses
    a name that is already taken rather than writing over it -- overwriting a
    character silently is the same loss by a shorter road.

    The sampling in the character's file is left as the file has it (a new one
    gets the package's): the Generation controls are each thread's now, over
    the defaults (:mod:`mc_llm_generation`), and Save is about the boxes the
    editor shows -- it does not drop what it does not show. Nor does it write
    the system prompt: that is the full-window editor's alone (2026-12-05), and
    the one on disk is kept as it is, a new character starting with none.

    Answers the drop-down, what the editor is bound to, the status line and
    where the pop-up goes: the top once a character is made (it is the one
    talked to now), a step back once one is saved.
    """
    from prompt_master.chat.characters import Character

    wanted = (name or "").strip()
    if not wanted:
        return [gr.update(), gr.update(), ui.notice("A character needs a name.", "warn"),
                gr.update()]

    store = _characters()
    creating = not (editing or "").strip()
    if creating and store.exists(wanted):
        return [gr.update(), gr.update(),
                ui.notice(f"There is already a character called {wanted}. Give this one "
                          f"another name, or press Edit to change that one.", "warn"),
                gr.update()]

    kept = _blank_character()
    if not creating:
        try:
            kept = store.load(editing)
        except Exception:
            logger.debug("Model Chain: could not read %r's sampling to keep it", editing,
                         exc_info=True)
    # Values or ``None``s, and the difference is the checkbox: a character with
    # no delivery of its own follows Settings → Voice Chat, and keeps following
    # it when that changes. See mc_voice_ui.character_profile.
    delivery = mc_voice_ui.character_profile(voice_custom, voice_values)
    # Scoped to the *selected* engine, and the other engine's voice and profile
    # are copied through unread. Editing Ada while Sopro is selected cannot
    # change what Ada sounds like on Kokoro (I-3), and it does not give her a
    # Sopro profile she never asked for either -- absence is what inheritance is
    # made of. See Character.voice_fields and _voice_engine_fields below.
    engine_fields = _voice_engine_fields(editing or wanted, voice, delivery)
    character = Character(
        name=wanted, context=context or "", greeting=greeting or "",
        temperature=kept.temperature, top_p=kept.top_p,
        max_reply_tokens=kept.max_reply_tokens, seed=kept.seed,
        system="" if creating else (kept.system or ""), **engine_fields)
    try:
        store.save(character, previous_name=None if creating else editing)
    except Exception as exc:
        return [gr.update(), gr.update(), ui.notice(ui.failure(exc), "error"), gr.update()]

    # After the save, so a rename has already moved the old picture onto the new
    # stem and this writes over the right file. ``face`` is None when the box
    # was emptied, which is how a character's picture is taken away.
    try:
        store.set_avatar(character.name, face)
    except Exception:
        logger.warning("Model Chain: %s was saved but its picture could not be",
                       character.name, exc_info=True)

    # ``editing`` becomes the saved name, so pressing Save a second time edits
    # what was just created rather than trying to create it again.
    return [gr.update(choices=_character_choices(), value=character.name), character.name,
            ui.notice(f"{'Created' if creating else 'Saved'} {character.name}."),
            _nav("top" if creating else "back")]


def _delete_character(who):
    """Remove the character the editor is bound to, land on whichever one is
    left, and send the pop-up to the top. Its threads stay in their folder
    (``CharacterStore.delete`` takes the file and the picture)."""
    if not who:
        return [gr.update(), NOT_EDITING, ui.notice("Choose a character first.", "warn"),
                gr.update()]
    try:
        _characters().delete(who)
    except Exception as exc:
        return [gr.update(), gr.update(), ui.notice(ui.failure(exc), "error"), gr.update()]
    left = _character_choices()
    return [gr.update(choices=left, value=left[0] if left else None), NOT_EDITING,
            ui.notice(f"Deleted {who}." if left else
                      f"Deleted {who}. There are no characters left — press New to write one."),
            _nav("top")]


def _refresh_characters(who):
    """Re-read the characters folder without changing anything in it.

    For the case the panel cannot see on its own: a ``.yaml`` copied in from an
    oobabooga install while the tab was open, or a file deleted by hand.
    """
    found = _character_choices()
    keep = who if who in found else (found[0] if found else None)
    return [gr.update(choices=found, value=keep),
            ui.notice(f"{len(found)} character{'' if len(found) == 1 else 's'}."
                      if found else "No characters yet — press New to write one.")]


def _import_character(upload):
    """A character card, imported: talked to at once, the editor unbound."""
    if not upload:
        return [gr.update(), NOT_EDITING, ui.notice("Choose a card to import.", "warn")]
    try:
        imported = _characters().import_file(Path(getattr(upload, "name", upload)))
    except Exception as exc:
        return [gr.update(), gr.update(), ui.notice(ui.failure(exc), "error")]
    return [gr.update(choices=_character_choices(), value=imported.name), NOT_EDITING,
            ui.notice(f"Imported {imported.name}.")]


def _save_persona(name, description, face=None):
    """Your name, what you are like, and your face. ``face`` of None removes it."""
    from prompt_master.chat.characters import Persona, save_persona, set_persona_avatar

    paths = mc_llm_paths.app_paths()
    try:
        save_persona(paths, Persona(name=(name or "").strip(),
                                    description=description or ""))
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")
    try:
        set_persona_avatar(paths, face)
    except Exception:
        logger.warning("Model Chain: your persona was saved but your picture could not be",
                       exc_info=True)
        return ui.notice("Saved, but your picture could not be written.", "warn")
    return ui.notice("Saved.")
