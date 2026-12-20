"""GH #188: Reset text boxes on the Tool Options row, through a real offscreen
ViewerWindow: where it shows, its separator, and that a click clears only the
current mode's stored heights and resets that mode's live boxes."""

from __future__ import annotations

import pytest
from trigger_panel_helpers import (
    _no_install_env,  # noqa: F401 -- autouse fixture
    _row_widget,
    _triggers_window,
    _window,
)

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def _shown(window) -> bool:
    return window.text_box_reset_param_action.isVisible()


def test_the_button_shows_in_messages_and_triggers_only() -> None:
    window = _triggers_window()
    try:
        for mode, shown in [("Triggers", True), ("Messages", True), ("Terrain", False), ("Units", False)]:
            window.mode_combo.setCurrentText(mode)
            assert _shown(window) is shown, mode
            assert window.text_box_reset_button.isEnabled() is shown, mode
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_the_button_is_disabled_with_no_map() -> None:
    window = _window()
    try:
        window.mode_combo.setCurrentText("Messages")
        window._update_tool_enabled()
        assert window.mode == "messages" and _shown(window)
        assert not window.text_box_reset_button.isEnabled()
    finally:
        window.close()


def test_its_separator_shows_only_after_another_param() -> None:
    """Under Pan in Triggers, Edit Area's checkboxes come first; under Pan in Messages nothing does."""
    window = _triggers_window()
    try:
        window._select_tool("pan")
        assert window._area_options_shown()
        assert window.text_box_reset_separator_action.isVisible()
        window.mode_combo.setCurrentText("Messages")
        window._select_tool("pan")
        assert window.tool_param_separator_action.isVisible()
        assert not window.text_box_reset_separator_action.isVisible()
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_a_click_in_messages_resets_its_boxes_and_keeps_the_trigger_heights() -> None:
    from descape import settings

    settings.set_text_box_lines("messages.hints", 11)
    settings.set_text_box_lines("trigger.description", 9)
    window = _triggers_window()
    try:
        window.mode_combo.setCurrentText("Messages")
        hints = window.messages_panel.widget_for("hints")
        assert hints.visible_lines() == 11
        window.text_box_reset_button.click()
        assert hints.visible_lines() == hints.VISIBLE_LINES
        assert settings.get_text_box_lines("messages.hints") is None
        assert settings.get_text_box_lines("trigger.description") == 9
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_a_click_in_triggers_resets_its_boxes_and_keeps_the_messages_heights() -> None:
    from PyQt5.QtWidgets import QApplication

    from descape import settings

    settings.set_text_box_lines("messages.hints", 11)
    settings.set_text_box_lines("trigger.description", 9)
    window = _triggers_window()
    try:
        panel = window.trigger_panel
        panel.tree.setCurrentItem(panel.tree.topLevelItem(0))
        QApplication.processEvents()
        box = _row_widget(panel, "description")
        assert box.visible_lines() == 9
        window.text_box_reset_button.click()
        assert box.visible_lines() == box.VISIBLE_LINES
        assert settings.get_text_box_lines("trigger.description") is None
        assert settings.get_text_box_lines("messages.hints") == 11
    finally:
        window.edit_history.mark_saved()
        window.close()
