"""Enhanced deep vision in Conversation+'s ⚙ Settings, on the page (docs/30-spatial.md §9.1).

2026-12-18: "I want the switch to be for all thread in conversation+", and "if we need a
setup lets make that, id like a one click setup for these new tools in settings". The
section has the switch, a Set up that installs everything in one press and turns the
tools on, how far that is, the depth map's detail, and Install again and Remove. The
@ list offers ``@deepvision.pose``, ``.depth`` and ``.spatial`` only while it is on.

The room is drawn as ``test_plus_page`` draws it; ``/plus/spatial`` is answered as
``mc_spatial_api.state_set`` answers it (``tests/test_spatial_api.py`` holds that).
"""

from __future__ import annotations

from test_plus_history_page import drawn, room, typed
from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_settings_page import LAYER, opened, serve_settings, settings

SERVE_SPATIAL = """(start) => {
    window.spatial = Object.assign({on: false, ready: false, setting_up: false, on_when_ready: false,
                                    quality: "compact", fraction: 0, text: "", error: ""}, start || {});
    const answer = () => {
        const s = window.spatial;
        return {ok: true, on: s.on, quality: s.quality, ready: s.ready, setting_up: s.setting_up,
                on_when_ready: s.setting_up && s.on_when_ready,
                qualities: [{value: "compact", label: "Compact (about 400 tokens)"},
                            {value: "standard", label: "Standard (about 1,100 tokens)"},
                            {value: "detailed", label: "Detailed (about 3,400 tokens)"}],
                runtime: {supported: true, ready: s.ready, bytes: 168 * 1024 * 1024,
                          message: s.ready ? "Installed: OpenVINO 2026.5.1, 3 models"
                                           : "Not installed: about 168 MB to download",
                          gpu_name: s.ready ? "Intel(R) Arc(TM) Graphics" : "",
                          progress: {running: s.setting_up, fraction: s.fraction, text: s.text,
                                     error: s.error}}};
    };
    window.finishSetup = (ok) => {
        const s = window.spatial;
        s.setting_up = false;
        if (ok === false) { s.error = "A download did not match its checksum."; return; }
        s.ready = true;
        s.text = "Enhanced deep vision is installed.";
        s.fraction = 1;
        if (s.on_when_ready) s.on = true;
        s.on_when_ready = false;
    };
    const serve = window.serve;
    window.serve = (m, p, b) => {
        if (p !== "/plus/spatial") return serve(m, p, b);
        const s = window.spatial;
        if (m === "POST") {
            if (b.setup || b.on === true) {
                if (s.ready) s.on = true;
                else Object.assign(s, {setting_up: true, on_when_ready: true, fraction: 0.1,
                                       text: "Downloading 1 of 3: openvino (52 MB)", error: ""});
            } else if (b.on === false) {
                s.on = false;
                s.on_when_ready = false;
            }
            if (b.quality) s.quality = b.quality;
            if (b.uninstall) Object.assign(s, {on: false, ready: false});
        }
        return answer();
    };
}"""

PART = LAYER + " .mc-plus-spatial"

SHOWN = """() => {
    const part = document.querySelector('%s');
    const seen = (selector) => { const node = part.querySelector(selector);
        return !!node && !node.closest('[hidden]'); };
    const text = (selector) => (part.querySelector(selector) || {}).textContent || '';
    const toggle = part.querySelector('.mc-plus-spatial-switch');
    return {checked: toggle.getAttribute('aria-checked'), role: toggle.getAttribute('role'),
            disabled: toggle.disabled, words: text('.mc-plus-spatial-switch-words'),
            setup: seen('.mc-plus-spatial-setup-button'), setupWords: text('.mc-plus-spatial-setup-words'),
            bar: seen('.mc-plus-spatial-bar'), progress: text('.mc-plus-spatial-progress-words'),
            detail: seen('.mc-plus-spatial-quality'),
            quality: (part.querySelector('.mc-plus-spatial-quality') || {}).value,
            status: seen('.mc-plus-spatial-status') ? text('.mc-plus-spatial-status') : '',
            tools: seen('.mc-plus-spatial-remove')};
}""" % PART


def open_settings(page, start=None):
    opened(page)
    serve_settings(page)
    page.evaluate(SERVE_SPATIAL, start or {})
    settings(page)
    page.wait_for_selector(PART + " .mc-plus-spatial-switch")
    settle(page, 100)


def posted(page):
    return page.evaluate("requests('POST', '/plus/spatial').map((c) => c[3])")


def test_not_set_up_it_offers_one_press_set_up(page):
    open_settings(page)
    shown = page.evaluate(SHOWN)
    assert shown["role"] == "switch" and shown["checked"] == "false"
    assert shown["words"] == "Off: set up first"
    assert shown["setup"] is True
    assert shown["setupWords"] == ("One press downloads about 168 MB once (OpenVINO and three "
                                   "models), checks they run here and turns it on.")
    assert shown["detail"] is False and shown["tools"] is False and shown["bar"] is False
    assert shown["status"] == "Not installed: about 168 MB to download"
    # Its part is under In view, before the @ list's.
    heads = page.evaluate("[...document.querySelectorAll('%s .mc-plus-settings-head')]"
                          ".map((h) => h.textContent)" % LAYER)
    assert heads.index("Enhanced deep vision") == heads.index("Pictures") + 1


def test_set_up_installs_with_its_progress_then_turns_it_on(page):
    open_settings(page)
    page.click(PART + " .mc-plus-spatial-setup-button")
    settle(page, 100)
    assert posted(page) == [{"setup": True}]
    shown = page.evaluate(SHOWN)
    assert shown["bar"] is True and shown["setup"] is False
    assert shown["progress"] == ("Downloading 1 of 3: openvino (52 MB) You can close Settings: "
                                 "it carries on.")
    assert shown["words"] == "Turns on once it is set up"
    assert page.evaluate("document.querySelector('%s .mc-plus-spatial-bar').value"
                         % PART) == 0.1
    page.evaluate("finishSetup()")
    page.wait_for_function("document.querySelector('%s .mc-plus-spatial-switch')"
                           ".getAttribute('aria-checked') === 'true'" % PART, timeout=5000)
    shown = page.evaluate(SHOWN)
    assert shown["words"] == "On for every Conversation+ thread"
    assert shown["bar"] is False and shown["detail"] is True and shown["quality"] == "compact"
    assert shown["status"] == ("Installed: OpenVINO 2026.5.1, 3 models. Runs on Intel(R) Arc(TM) "
                               "Graphics, or on the processor while the language model is there.")
    assert shown["tools"] is True


def test_the_switch_pressed_before_set_up_is_the_same_one_press(page):
    open_settings(page)
    page.click(PART + " .mc-plus-spatial-switch")
    settle(page, 100)
    assert posted(page) == [{"on": True}]
    assert page.evaluate(SHOWN)["words"] == "Turns on once it is set up"
    # Pressed again while it installs: it stays off once it is done.
    page.click(PART + " .mc-plus-spatial-switch")
    settle(page, 100)
    assert posted(page)[-1] == {"on": False}
    page.evaluate("finishSetup()")
    page.wait_for_function("document.querySelector('%s .mc-plus-spatial-quality')"
                           ".closest('[hidden]') === null" % PART, timeout=5000)
    assert page.evaluate(SHOWN)["checked"] == "false"


def test_a_failed_set_up_says_why_and_offers_it_again(page):
    open_settings(page)
    page.click(PART + " .mc-plus-spatial-setup-button")
    settle(page, 100)
    page.evaluate("finishSetup(false)")
    page.wait_for_function("document.querySelector('%s .mc-plus-spatial-progress-words')"
                           ".textContent.indexOf('stopped') > 0" % PART, timeout=5000)
    shown = page.evaluate(SHOWN)
    assert shown["progress"] == "The set-up stopped: A download did not match its checksum."
    assert shown["setup"] is True and shown["checked"] == "false"


def test_set_up_already_the_switch_and_the_detail_are_kept(page):
    open_settings(page, {"ready": True})
    page.click(PART + " .mc-plus-spatial-switch")
    settle(page, 100)
    assert page.evaluate(SHOWN)["checked"] == "true"
    page.select_option(PART + " .mc-plus-spatial-quality", "detailed")
    settle(page, 100)
    assert posted(page) == [{"on": True}, {"quality": "detailed"}]
    assert page.evaluate(SHOWN)["quality"] == "detailed"


def test_remove_asks_twice_and_turns_it_off(page):
    open_settings(page, {"ready": True, "on": True})
    page.click(PART + " .mc-plus-spatial-remove")
    settle(page, 50)
    assert posted(page) == []
    assert page.inner_text(PART + " .mc-plus-spatial-remove") == "Remove? Press again"
    page.click(PART + " .mc-plus-spatial-remove")
    settle(page, 100)
    assert posted(page) == [{"uninstall": True}]
    shown = page.evaluate(SHOWN)
    assert shown["checked"] == "false" and shown["setup"] is True
    assert "What it kept of your pictures stays" in page.inner_text(LAYER + " .mc-sheet-message")


def test_its_state_unread_leaves_the_rest_of_settings_working(page):
    opened(page)
    serve_settings(page)
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) =>
        p === '/plus/spatial' ? new Error('The conversation is not connected yet.') : serve(m, p, b); }""")
    settings(page)
    settle(page, 150)
    shown = page.evaluate(SHOWN)
    assert shown["status"] == "The conversation is not connected yet." and shown["disabled"] is True
    assert page.evaluate("document.querySelector('%s .mc-sheet-message').hidden" % LAYER) is True
    assert page.locator(LAYER + " .mc-plus-settings-row").count() == 5


def test_the_at_list_offers_its_tools_only_while_it_is_on(page):
    page.evaluate(SERVE_SPATIAL, {"ready": True, "on": False})
    room(page)
    typed(page, "@deepvision.")
    assert not [row for row in drawn(page) if row in ("@deepvision.pose", "@deepvision.depth",
                                                      "@deepvision.spatial")]
    page.evaluate("$('.head .plus-settings').click()")
    page.wait_for_selector(PART + " .mc-plus-spatial-switch")
    settle(page, 100)
    page.click(PART + " .mc-plus-spatial-switch")
    settle(page, 100)
    page.evaluate("document.querySelector('%s .mc-sheet-done').click()" % LAYER)
    settle(page, 100)
    typed(page, "@deepvision.")
    rows = drawn(page)
    for name in ("@deepvision.pose", "@deepvision.depth", "@deepvision.spatial"):
        assert name in rows
    typed(page, "@deepvision.sp")
    assert drawn(page) == ["@deepvision.spatial"]
