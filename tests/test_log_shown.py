"""Every error the page shows has a line in the log.

The user's word, 2026-12-06: "i need all errors in logs. it flashes some red
text but you don't see it in logs?" -- a red reply failure was in
``model_chain.log``, but much that the page drew in red or amber was not: a
notice built from an exception logged its traceback at DEBUG, which the
logger drops; a Gradio handler that raised was printed to the console alone;
a thread that died, the same. These hold that every red or amber line the
server draws is written once (``mc_log_shown``), that a failure is written
with its type and, unless it is a sentence and nothing more, its traceback,
and that what escapes a page event or a thread of this extension is written
too (``mc_log_uncaught``). What a page script draws on its own reaches the
log through the journal (``tests/test_assistant_journal.py``,
``tests/test_log_shown_js.py``).
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import re
import threading
import types
from pathlib import Path

import pytest

import mc_gallery_quadrant
import mc_llm_sessions as sessions
import mc_llm_ui as ui
import mc_log_shown as shown
import mc_log_uncaught as uncaught
import mc_lora_render

ROOT = Path(__file__).resolve().parent.parent
ELSEWHERE = os.path.join(os.path.sep, "elsewhere", "another_extension", "handlers.py")
"""A source file outside this extension's folder: Forge's, Gradio's, another
extension's. Code compiled under this name is not this extension's."""


@pytest.fixture(autouse=True)
def fresh():
    shown.forget()
    yield
    shown.forget()


@pytest.fixture
def lines():
    """The ``model_chain`` logger's records, as its own handlers see them."""
    logger = logging.getLogger("model_chain")
    kept = []

    class Keep(logging.Handler):
        def emit(self, record):
            kept.append(record)

    handler = Keep(level=logging.DEBUG)
    was = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(was)


def unstamped(message: str) -> str:
    """The logger's own filter puts the clock after "Model Chain"."""
    return re.sub(r"^Model Chain \[[^\]]+\]: ", "Model Chain: ", message)


def said(records) -> list[tuple[str, str]]:
    return [(record.levelname, unstamped(record.getMessage())) for record in records]


def traced(record) -> bool:
    return bool(record.exc_info) and record.exc_info[0] is not None


def raised(error: BaseException) -> BaseException:
    """``error`` with a traceback, as an ``except`` hands it over."""
    try:
        raise error
    except BaseException as caught:
        return caught


def elsewhere(source: str, name: str):
    """A function whose code is in a file outside this extension's folder."""
    namespace: dict = {}
    exec(compile(source, ELSEWHERE, "exec"), namespace)
    return namespace[name]


class TestTheWords:
    def test_markup_goes_and_entities_are_read(self):
        assert shown.plain("<div class='x'>A <b>bold</b> &amp; plain<br>line</div>") == (
            "A bold & plain line")

    def test_what_a_line_quotes_is_left_out_and_apostrophes_stay(self):
        """A message names a thing of the user's between quotation marks: a
        sample, a render, a library file. None of them is the log's."""
        assert shown.plain('"secret list.csv" is not in the library.') == (
            '"…" is not in the library.')
        assert shown.plain("Speaker 1's sample “My Voice 3” is no longer in the library.") == (
            "Speaker 1's sample “…” is no longer in the library.")
        assert shown.plain("The «draft» was kept.") == "The «…» was kept."
        assert shown.plain("WanGP's card can't take it") == "WanGP's card can't take it"

    def test_a_long_line_is_cut_and_whitespace_is_folded(self):
        long = shown.plain("word " * 400)
        assert len(long) == shown.MAX_TEXT and long.endswith("…")
        assert shown.plain("  one\n\n  two\tthree  ") == "one two three"

    def test_nothing_is_no_line(self, lines):
        assert shown.plain(None) == ""
        assert shown.shown("   ", "error") is False
        assert shown.shown("<br>", "error") is False
        assert lines == []


class TestOnce:
    def test_red_is_an_error_line_amber_a_warning_and_nothing_else_a_line(self, lines):
        assert shown.shown("The model could not start.", "error", "LLM Studio") is True
        assert shown.shown("No model is set up.", "warn", "LLM Studio") is True
        for kind in ("info", "ok", "empty", "", None):
            assert shown.shown("Ready.", kind, "LLM Studio") is False

        assert said(lines) == [
            ("ERROR", "Model Chain: LLM Studio showed: The model could not start."),
            ("WARNING", "Model Chain: LLM Studio showed: No model is set up."),
        ]

    def test_a_line_drawn_again_is_written_again_only_after_it_has_been_away(self, lines,
                                                                             monkeypatch):
        """A status line is drawn again on every poll: one line while it keeps
        being drawn, another once it has been off the screen for the window."""
        now = [1000.0]
        monkeypatch.setattr(shown.time, "monotonic", lambda: now[0])
        written = []
        for at in (0, 200, 450, 450 + shown.WINDOW_SECONDS - 1, 450 + 2 * shown.WINDOW_SECONDS):
            now[0] = 1000.0 + at
            written.append(shown.shown("The server is gone.", "error", "LLM Studio"))

        assert written == [True, False, False, False, True]
        assert len(lines) == 2

    def test_the_same_words_elsewhere_or_at_another_level_are_lines_of_their_own(self, lines):
        assert shown.shown("Refused.", "warn", "LLM Studio")
        assert shown.shown("Refused.", "warn", "the Voice Box")
        assert shown.shown("Refused.", "error", "LLM Studio")
        assert not shown.shown("Refused.", "warn", "LLM Studio")
        assert len(lines) == 3

    def test_what_is_remembered_is_bounded_and_the_oldest_goes_first(self, lines):
        for number in range(shown.MAX_KEYS + 10):
            shown.shown(f"Refusal number {number}.", "warn")
        assert len(shown._seen) == shown.MAX_KEYS

        assert shown.shown("Refusal number 0.", "warn") is True
        assert shown.shown(f"Refusal number {shown.MAX_KEYS + 9}.", "warn") is False

    def test_a_log_that_cannot_be_written_is_never_a_failure(self, monkeypatch):
        def broken(*args, **kwargs):
            raise OSError("the console is gone")

        monkeypatch.setattr(shown.logger, "log", broken)
        monkeypatch.setattr(shown.logger, "warning", broken)

        assert shown.shown("The model could not start.", "error") is False
        assert shown.failed("It broke.", raised(KeyError("x"))) is False

    def test_a_pages_stack_goes_under_its_line_folded_and_capped(self, lines):
        shown.shown("TypeError: x is null", "error", "a page script",
                    detail="TypeError: x is null\n   at f (forge_assistant.js:12:5)\n\n"
                           + "\n".join(f"at g{n} (a.js:{n}:1)" for n in range(40)))

        [record] = lines
        text = unstamped(record.getMessage())
        head, *rest = text.split("\n")
        assert head == "Model Chain: a page script showed: TypeError: x is null"
        assert rest[0] == "    TypeError: x is null"
        assert rest[1] == "    at f (forge_assistant.js:12:5)"
        assert len(rest) == shown.MAX_DETAIL_LINES


class TestTheScreen:
    def test_a_module_names_its_screen(self):
        assert shown.surface("mc_llm_setup_panel") == "LLM Studio's Setup"
        assert shown.surface("mc_llm_chat_panel") == "LLM Studio's Conversation"
        assert shown.surface("mc_llm_studio") == "LLM Studio"
        assert shown.surface("mc_voice_box_ui") == "the Voice Box"
        assert shown.surface("mc_voice_ui") == "Voice Chat"
        assert shown.surface("mc_lora_mix_ui") == "LoRA Details' Mix"
        assert shown.surface("mc_lora_tab") == "LoRA Details"
        assert shown.surface("model_chain_krea_creative.py") == "Creative Mode"
        assert shown.surface("something_else", "the page") == "the page"

    def test_a_notice_is_named_for_the_module_that_drew_it(self, lines):
        """``notice`` is called from a dozen modules; the line says whose screen."""
        exec("ui.notice('No model is set up.', 'warn')",
             {"__name__": "mc_llm_setup_panel", "ui": ui})
        exec("ui.notice('The thread is gone.', 'error')",
             {"__name__": "mc_llm_chat_panel", "ui": ui})

        assert said(lines) == [
            ("WARNING", "Model Chain: LLM Studio's Setup showed: No model is set up."),
            ("ERROR", "Model Chain: LLM Studio's Conversation showed: The thread is gone."),
        ]


class TestTheServersNotices:
    def test_llm_studios_red_and_amber_notices_are_written_and_its_others_are_not(self, lines):
        drawn = ui.notice("No model is set up.", "warn")
        ui.notice("Ready.")
        ui.notice("Reply complete.", "info")

        assert drawn == ('<div class="mc-llm-notice mc-llm-notice-warn">No model is set up.</div>')
        assert said(lines) == [("WARNING", "Model Chain: LLM Studio showed: No model is set up.")]

    def test_a_failure_is_written_with_its_traceback_once_and_its_notice_adds_nothing(self, lines):
        """The line that was missing: ``failure`` logged its traceback at DEBUG."""
        error = raised(ValueError("the projector does not match the model"))

        text = ui.failure(error)
        ui.notice(text, "error")
        ui.notice("Could not start: " + text, "error")
        ui.failure(error)

        assert text == "the projector does not match the model"
        assert said(lines) == [("WARNING", "Model Chain: LLM Studio failed: ValueError: "
                                           "the projector does not match the model")]
        assert traced(lines[0])

    @pytest.mark.parametrize("error", [
        ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host"),
        TimeoutError("timed out"),
        type("ContextRefused", (RuntimeError,), {})("A million tokens do not fit on this card."),
        type("Refused", (ValueError,), {})("That vector is not in the folder any more."),
        RuntimeError("LLM HTTP 500: the request exceeds the available context size"),
        RuntimeError("LLM error: the server is busy"),
    ], ids=["connection", "timeout", "context-refused", "refused", "server-http", "server-said"])
    def test_a_refusal_or_a_lost_connection_is_its_sentence_alone(self, lines, error):
        ui.failure(raised(error))

        [record] = lines
        assert record.levelno == logging.WARNING
        assert f"failed: {type(error).__name__}: " in record.getMessage()
        assert not traced(record), "a sentence needs no traceback"

    def test_a_short_failure_never_stands_for_a_longer_message(self, lines):
        """A failure's words are taken for a notice's only when they say
        something: a bare "timeout" inside another sentence is another failure."""
        ui.failure(raised(RuntimeError("timeout")))
        ui.notice("The download hit a timeout and stopped.", "error")

        assert [record.levelname for record in lines] == ["WARNING", "ERROR"]

    def test_a_lost_connection_the_client_words_as_its_own_is_still_a_sentence(self, lines):
        try:
            try:
                raise ConnectionResetError(10054, "forcibly closed")
            except ConnectionResetError as cause:
                raise RuntimeError("the reply stopped") from cause
        except RuntimeError as error:
            ui.failure(error)

        assert not traced(lines[0])

    def test_a_lora_notice_is_written_as_its_words_and_never_a_csv_name(self, lines):
        drawn = mc_lora_render.library_summary_html({
            "files": 1,
            "errors": [types.SimpleNamespace(name="my private list.csv",
                                             error="Could not read the CSV: line 3 has no name")]})

        assert "my private list.csv" in drawn
        assert said(lines) == [("ERROR", "Model Chain: LoRA Details showed: a library CSV could "
                                         "not be read: Could not read the CSV: line 3 has no name")]

    def test_a_lora_notice_says_its_words_without_the_markup(self, lines):
        mc_lora_render.notice(mc_lora_render.escape("Not mixed: the ranks <differ>."), kind="error")
        mc_lora_render.notice("Fetched 12 LoRAs.", kind="ok")

        assert said(lines) == [("ERROR", "Model Chain: LoRA Details showed: Not mixed: the ranks "
                                         "<differ>.")]

    def test_creative_modes_notice_is_written_as_well(self, lines):
        import model_chain_krea_creative as creative

        creative.notice("Creative Mode needs a Krea 2 checkpoint.", "warn",
                        hint="What Creative Mode does.")
        creative.notice("Spatial Layout: 7 regions", "info")

        assert said(lines) == [("WARNING", "Model Chain: Creative Mode showed: Creative Mode needs "
                                           "a Krea 2 checkpoint.")]

    def test_the_gallery_quadrants_refusals_are_written(self, lines):
        """The page tints the zone red and puts the reason on the console;
        the log has the reason too, which names no file and no folder."""
        elsewhere_page = {"origin": "https://elsewhere.example", "host": "forge.example"}
        this_page = {"origin": "https://forge.example", "host": "forge.example"}

        status, body = mc_gallery_quadrant.handle({"src": "x"}, elsewhere_page,
                                                  opts=types.SimpleNamespace())
        assert status == 403 and body["ok"] is False
        status, body = mc_gallery_quadrant.handle({"src": "x"}, this_page,
                                                  opts=types.SimpleNamespace())
        assert status == 400 and body["ok"] is False

        assert said(lines) == [
            ("WARNING", "Model Chain: the Gallery Quadrant showed: That request did not come "
                        "from this WebUI."),
            ("WARNING", "Model Chain: the Gallery Quadrant showed: The top-left zone is set to "
                        "the browser's downloads."),
        ]


class TestARunsFailure:
    def run(self, error):
        events = [sessions.Event(sessions.STATUS, "Reading…"),
                  sessions.Event(sessions.FAILED, str(error), error=error)]
        return list(sessions._traced("a conversation reply", iter(events)))

    def failures(self, lines):
        return [record for record in lines if "LLM run failed" in record.getMessage()]

    def test_a_failed_run_says_its_type_and_its_traceback(self, lines):
        self.run(raised(KeyError("slot")))

        [record] = self.failures(lines)
        assert record.levelno == logging.WARNING
        assert re.search(r"LLM run failed — a conversation reply after [\d.]+s: KeyError: 'slot'$",
                         record.getMessage())
        assert traced(record)

    def test_a_lost_connection_says_its_type_and_no_traceback(self, lines):
        self.run(raised(ConnectionResetError(10054, "An existing connection was forcibly closed")))

        [record] = self.failures(lines)
        assert "ConnectionResetError: [Errno 10054] An existing connection" in record.getMessage()
        assert not traced(record)

    def test_the_notice_that_shows_a_failed_run_adds_no_line(self, lines):
        """The reply's failure is in the log with its cause; the red line that
        shows it, on LLM Studio or in the panel, is the same failure."""
        error = raised(ConnectionResetError(10054, "An existing connection was forcibly closed"))
        self.run(error)
        ui.notice("Reply failed: " + str(error), "error")
        shown.shown(str(error), "error", "the Forge Assistant")

        written = [record for record in lines if record.levelno >= logging.WARNING]
        assert written == self.failures(lines) and len(written) == 1

    def test_every_run_hands_its_exception_to_its_failure(self):
        """Seven runs end in a failure event; every one carries what it caught,
        or its line has no type and no traceback."""
        source = (ROOT / "mc_llm_sessions.py").read_text(encoding="utf-8")
        failures = re.findall(r"yield Event\(FAILED, str\(exc\)[^\n]*", source)

        assert len(failures) >= 7
        assert all(found.endswith(", error=exc)") for found in failures), failures
        assert "logger.debug(\"Model Chain: conversation run failed\"" not in source


# --------------------------------------------------------------------------- #
# What escapes a page event
# --------------------------------------------------------------------------- #

GRADIOS_CALL = '''
async def call_process_api(app=None, body=None, gr_request=None, fn=None, root_path=None):
    if body == "refused":
        raise ValueError("Gradio could not read what the page sent")
    return {"data": [fn.fn()]}
'''


def stand_in_gradio():
    """``gradio.route_utils`` as far as the wrapper reads it, its function in a
    file of its own outside this extension, as Gradio's is. A body of
    ``"refused"`` fails in Gradio before the handler runs, as Gradio 4.40 did
    with Mini Paint NEO's nested gallery payload."""
    module = types.ModuleType("route_utils")
    module.call_process_api = elsewhere(GRADIOS_CALL, "call_process_api")
    return module


def fails_here():
    raise KeyError("the thread this press named")


def answers_here(word="fine"):
    return word


class TestAPageEvent:
    def press(self, module, handler, *, body=None, positional=False):
        block = types.SimpleNamespace(fn=handler)
        if positional:
            call = module.call_process_api(None, body, None, block, "")
        else:
            call = module.call_process_api(app=None, body=body, gr_request=None, fn=block,
                                           root_path="")
        return asyncio.run(call)

    def test_a_handler_of_ours_that_raises_is_one_error_line_and_still_raises(self, lines):
        module = stand_in_gradio()
        assert uncaught.install(module) is True

        for _ in range(3):
            with pytest.raises(KeyError):
                self.press(module, fails_here)

        assert said(lines) == [("ERROR", "Model Chain: a page event failed in "
                                         "test_log_shown.fails_here: KeyError: 'the thread this "
                                         "press named'")]
        assert traced(lines[0])

    def test_a_press_gradio_refuses_before_our_handler_runs_is_ours(self, lines):
        """Nothing of this extension's ran, so only the handler says whose
        press it was: a payload Gradio cannot read is the case."""
        module = stand_in_gradio()
        uncaught.install(module)

        with pytest.raises(ValueError):
            self.press(module, answers_here, body="refused")

        assert said(lines) == [("ERROR", "Model Chain: a page event failed in "
                                         "test_log_shown.answers_here: ValueError: Gradio could "
                                         "not read what the page sent")]

    def test_a_partial_of_ours_is_ours_and_a_press_passed_by_position_is_heard(self, lines):
        module = stand_in_gradio()
        uncaught.install(module)

        with pytest.raises(ValueError):
            self.press(module, functools.partial(functools.partial(answers_here), "x"),
                       body="refused", positional=True)

        assert said(lines) == [("ERROR", "Model Chain: a page event failed in "
                                         "test_log_shown.answers_here: ValueError: Gradio could "
                                         "not read what the page sent")]

    def test_a_handler_elsewhere_is_left_to_gradio(self, lines):
        module = stand_in_gradio()
        uncaught.install(module)
        theirs = elsewhere("def theirs():\n    raise ValueError('not ours')\n", "theirs")

        with pytest.raises(ValueError):
            self.press(module, theirs)
        with pytest.raises(ValueError):
            self.press(module, theirs, body="refused")

        assert lines == []

    def test_a_handler_elsewhere_that_fails_in_our_code_is_ours(self, lines):
        module = stand_in_gradio()
        uncaught.install(module)
        theirs = elsewhere("def theirs():\n    return ours()\n", "theirs")
        theirs.__globals__["ours"] = fails_here

        with pytest.raises(KeyError):
            self.press(module, theirs)

        assert len(lines) == 1 and "a page event failed in" in lines[0].getMessage()

    def test_a_failure_raised_from_one_in_our_code_is_ours(self, lines):
        module = stand_in_gradio()
        uncaught.install(module)
        theirs = elsewhere(
            "def theirs():\n"
            "    try:\n"
            "        ours()\n"
            "    except KeyError as error:\n"
            "        raise RuntimeError('the handler gave up') from error\n", "theirs")
        theirs.__globals__["ours"] = fails_here

        with pytest.raises(RuntimeError):
            self.press(module, theirs)

        assert len(lines) == 1 and "RuntimeError: the handler gave up" in lines[0].getMessage()

    def test_a_cancelled_event_is_no_failure(self, lines):
        module = stand_in_gradio()
        uncaught.install(module)

        def cancelled():
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            self.press(module, cancelled)

        assert lines == []

    def test_an_event_that_answers_is_answered(self):
        module = stand_in_gradio()
        uncaught.install(module)

        assert self.press(module, answers_here) == {"data": ["fine"]}

    def test_installing_twice_wraps_once_and_uninstalling_puts_gradios_own_back(self):
        module = stand_in_gradio()
        own = module.call_process_api

        assert uncaught.install(module) is True
        wrapped = module.call_process_api
        assert uncaught.install(module) is True
        assert module.call_process_api is wrapped is not own
        assert uncaught.uninstall(module) is True
        assert module.call_process_api is own
        assert uncaught.uninstall(module) is False

    def test_a_gradio_without_the_function_is_left_alone(self):
        assert uncaught.install(types.ModuleType("route_utils")) is False
        sync = types.ModuleType("route_utils")
        sync.call_process_api = lambda **kwargs: None
        assert uncaught.install(sync) is False

    def test_a_wrapper_put_over_this_one_is_left_with_this_one_under_it(self):
        module = stand_in_gradio()
        uncaught.install(module)
        ours = module.call_process_api

        async def theirs(**kwargs):
            return await ours(**kwargs)

        module.call_process_api = theirs
        assert uncaught.uninstall(module) is False
        assert module.call_process_api is theirs


# --------------------------------------------------------------------------- #
# What escapes a thread
# --------------------------------------------------------------------------- #


def dies_here():
    raise OSError(28, "No space left on device")


class TestAThread:
    @pytest.fixture
    def previous(self, monkeypatch):
        heard = []
        monkeypatch.setattr(threading, "excepthook", lambda arguments: heard.append(
            type(arguments.exc_value).__name__))
        yield heard
        uncaught.uninstall_thread_hook()

    def run(self, target, name="model-chain-test"):
        thread = threading.Thread(target=target, name=name)
        thread.start()
        thread.join(10)

    def test_a_thread_of_ours_that_dies_is_one_error_line_and_the_hook_before_still_hears(
            self, lines, previous):
        assert uncaught.install_thread_hook() is True
        self.run(dies_here)
        self.run(dies_here)

        assert said(lines) == [("ERROR", "Model Chain: a background thread (model-chain-test) "
                                         "stopped on an error: OSError: [Errno 28] No space left "
                                         "on device")]
        assert traced(lines[0])
        assert previous == ["OSError", "OSError"]

    def test_a_thread_elsewhere_is_the_hook_befores_alone(self, lines, previous):
        uncaught.install_thread_hook()
        self.run(elsewhere("def theirs():\n    raise ValueError('not ours')\n", "theirs"))

        assert lines == []
        assert previous == ["ValueError"]

    def test_a_thread_that_exits_is_quiet(self, lines, previous):
        uncaught.install_thread_hook()

        def leaves():
            raise SystemExit(0)

        self.run(leaves)
        assert lines == []

    def test_installing_twice_chains_once_and_uninstalling_puts_the_one_before_back(
            self, previous):
        before = threading.excepthook

        assert uncaught.install_thread_hook() is True
        assert uncaught.install_thread_hook() is True
        assert threading.excepthook is uncaught._thread_hook
        assert uncaught._previous_hook is before
        assert uncaught.uninstall_thread_hook() is True
        assert threading.excepthook is before
        assert uncaught.uninstall_thread_hook() is False


class TestAtAppStart:
    def test_both_go_on_at_app_start_and_come_off_at_unload(self, host, monkeypatch):
        import model_chain
        from modules import script_callbacks

        module = stand_in_gradio()
        own_call, own_hook = module.call_process_api, threading.excepthook
        monkeypatch.setattr(uncaught, "_route_utils", lambda: module)
        monkeypatch.setattr(model_chain.mc_memory, "release_all", lambda: None)
        monkeypatch.setattr(model_chain.mc_llm_runtime, "shutdown", lambda: None)
        monkeypatch.setattr(model_chain.mc_broker, "clear", lambda: None)

        assert uncaught.on_app_started in script_callbacks.registered["app_started"]
        uncaught.on_app_started()
        assert getattr(module.call_process_api, uncaught.MARK, False)
        assert threading.excepthook is uncaught._thread_hook

        model_chain._on_script_unloaded()

        assert module.call_process_api is own_call
        assert threading.excepthook is own_hook

    def test_a_gradio_with_nothing_to_wrap_is_said_once_and_the_thread_hook_goes_on(
            self, lines, monkeypatch):
        monkeypatch.setattr(uncaught, "_route_utils", lambda: None)
        before = threading.excepthook
        try:
            uncaught.on_app_started()
            assert threading.excepthook is uncaught._thread_hook
        finally:
            uncaught.uninstall_thread_hook()

        assert threading.excepthook is before
        assert [record.levelname for record in lines] == ["WARNING"]
        assert "call_process_api" in lines[0].getMessage()
