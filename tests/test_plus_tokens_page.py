"""@token in the room's @ list (docs/28 §77): a row of its own, taken as the word.

The room is drawn as ``test_plus_page`` draws it, its @ history as ``test_plus_history_page``
answers it.
"""

from __future__ import annotations

from test_plus_history_page import drawn, room, typed
from test_plus_page import browser, page, settle  # noqa: F401


def test_typing_at_t_offers_token_and_enter_takes_it(page):
    room(page)
    typed(page, "@tok")
    rows = drawn(page)
    assert rows == ["@token"]
    detail = page.evaluate("$$('.atlist .at-row')[0].textContent")
    assert "Count the tokens" in detail
    page.keyboard.press("Enter")
    settle(page, 80)
    assert page.locator("#mc-plus-room .input").input_value() == "@token "


def test_a_query_that_is_no_start_of_it_offers_no_row(page):
    room(page)
    typed(page, "@tokx")
    assert "@token" not in drawn(page)
