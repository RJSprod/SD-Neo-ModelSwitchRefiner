"""No macro's name in a log line, and the size a Forge run makes said in it (2026-12-14).

The user, with their model_chain.log: "Any markers worth adding to logs that can confirm
what i experienced? Also, we need to remove the real name of the macros out, that's
leaking PII." Their log named @krea.fokima 778 times; and a run asked for at 1344x768
came out 832x1024, which only the two passes' working VRAM lines showed.
"""

from __future__ import annotations

import logging

import mc_log_privacy
import mc_plus


class TestNoMacroNameInALogLine:
    def test_logged_gives_a_tag_never_the_name(self):
        tag = mc_plus.logged("krea.fokima")
        assert "fokima" not in tag and "krea" not in tag
        assert tag.startswith("macro-")
        assert mc_plus.logged("krea.fokima") == tag
        assert mc_plus.logged("@krea.fokima") == tag
        assert mc_plus.logged("moss.image") != tag

    def test_a_macro_of_an_objects_settings_is_object_info(self):
        assert mc_plus.logged("object.info.my-cat.png") == "object.info"
        assert mc_plus.logged_words("@object.info.attach.cat.png failed") == "@object.info failed"

    def test_the_filter_masks_a_name_a_line_forgot(self):
        text = mc_log_privacy.unmacro("Conversation+ reply called @krea.fokima (queued)")
        assert "fokima" not in text
        assert text == "Conversation+ reply called @" + mc_plus.logged("krea.fokima") + " (queued)"

    def test_a_single_word_name_and_update_and_new_are_masked(self):
        for name, secret in (("@portrait", "portrait"), ("@krea.fokima.update", "fokima"),
                             ("@ltx25.analv1", "analv1")):
            masked = mc_log_privacy.unmacro(name)
            assert secret not in masked and masked.startswith("@macro-")
        assert mc_log_privacy.unmacro("@krea.edit.") .endswith(".")

    def test_the_conversations_own_names_stay(self):
        for words in ("@image.236 goes with it", "@video.3", "@output.last", "@step.2",
                      "@wildcard.hair", "@forge.lora", "@media", "a@b.com", "@macro-ab12"):
            assert mc_log_privacy.unmacro(words) == words

    def test_every_line_through_the_logger_is_masked(self, caplog):
        logger = logging.getLogger("model_chain")
        if not mc_log_privacy.installed(logger):
            mc_log_privacy.install(logger)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            logger.info("Model Chain: Conversation+ macro @%s saved (%s)", "krea.fokima", "Krea 2")
        assert "fokima" not in caplog.text
        assert mc_plus.logged("krea.fokima") in caplog.text

