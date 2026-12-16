"""Main-window layout (GH #64): the editor panel, the status log and the
minimap (GH #54) are docks that float, re-dock and close, and the arrangement
persists across launches.

The default shape is pinned too: the panel column runs the full height with
the log under the map beside it and the minimap closed, opening right of the
log, which is easy to regress silently because no other test reads it.

Every size assertion runs on a shown window after the layout settles:
resizeDocks() is a request that Qt resolves against real geometry.
"""

from __future__ import annotations

import pytest

from descape import settings
from descape.minimap_panel import DEFAULT_WIDTH as DEFAULT_MINIMAP_WIDTH
from descape.minimap_panel import MIN_HEIGHT as MINIMAP_MIN_HEIGHT
from descape.viewer_toolbar import DEFAULT_PANEL_WIDTH, WINDOW_STATE_VERSION
from testkit.qt_window import panel_width, set_panel_width

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

# resizeDocks() can land a pixel or two off the request.
_SLACK = 3


def _window():
    """A shown, fixed-size offscreen ViewerWindow."""
    return conftest.shown_window(1500, 900)


def _settle() -> None:
    from PyQt5.QtWidgets import QApplication

    QApplication.processEvents()
    QApplication.processEvents()


def _relaunch(window):
    """Close `window` (which saves the layout) and open the next launch's window."""
    conftest.close_window(window)
    return _window()


def _view_menu(window):
    return next(a.menu() for a in window.menuBar().actions() if a.text() == "&View")


def _open_minimap(window) -> None:
    window.minimap_dock.toggleViewAction().trigger()
    _settle()
    assert window.minimap_dock.isVisible()


def _assert_default_layout(window) -> None:
    """Checks the closed minimap, then opens it to check where it lands."""
    from PyQt5.QtCore import Qt

    assert window.dockWidgetArea(window.panel_dock) == Qt.LeftDockWidgetArea
    assert window.dockWidgetArea(window.log_dock) == Qt.BottomDockWidgetArea
    assert window.dockWidgetArea(window.minimap_dock) == Qt.BottomDockWidgetArea
    for dock in (window.panel_dock, window.log_dock):
        assert not dock.isFloating() and dock.isVisible()
    assert not window.minimap_dock.isFloating() and window.minimap_dock.isHidden()
    assert not window.minimap_dock.toggleViewAction().isChecked()
    # GH #387: under the panel, closed outside Triggers mode (tests/test_trigger_detail_dock.py).
    assert window.dockWidgetArea(window.trigger_detail_dock) == Qt.LeftDockWidgetArea
    assert not window.trigger_detail_dock.isFloating() and window.trigger_detail_dock.isHidden()
    assert abs(panel_width(window) - DEFAULT_PANEL_WIDTH) <= _SLACK
    _open_minimap(window)
    log, minimap = window.log_dock.geometry(), window.minimap_dock.geometry()
    assert minimap.left() > log.right() and minimap.top() == log.top(), "the minimap sits right of the log"
    assert abs(minimap.width() - DEFAULT_MINIMAP_WIDTH) <= _SLACK
    assert window.main_toolbar.isVisible() and window.tool_options_toolbar.isVisible()


def test_the_panel_column_runs_full_height_with_the_log_under_the_map_beside_it() -> None:
    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QStyle

    window = _window()
    try:
        column = window.panel_dock.widget()  # the page stack plus the hover readout under it (TASK-824)
        log = window.status_log
        column_bottom = column.mapTo(window, QPoint(0, column.height())).y()
        log_bottom = log.mapTo(window, QPoint(0, log.height())).y()
        assert column_bottom == log_bottom, "the panel column must reach the log's bottom edge"

        column_right = column.mapTo(window, QPoint(column.width(), 0)).x()
        log_left = log.mapTo(window, QPoint(0, 0)).x()
        map_left = window.map_view.mapTo(window, QPoint(0, 0)).x()
        # Flush against the separator, not merely somewhere to the right of it.
        separator = window.style().pixelMetric(QStyle.PM_DockWidgetSeparatorExtent, None, window)
        assert log_left - column_right == separator
        assert map_left == log_left
        _assert_default_layout(window)
    finally:
        conftest.close_window(window)


def test_the_log_height_holds_across_a_window_resize() -> None:
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        window.resizeDocks([window.log_dock], [220], Qt.Vertical)
        _settle()
        before = window.status_log.height()
        window.resize(1500, 1200)
        _settle()
        assert window.status_log.height() == before, "the map, not the log, absorbs a window resize"
    finally:
        conftest.close_window(window)


def test_the_log_at_either_extreme_still_leaves_a_usable_map_and_log() -> None:
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        window.resizeDocks([window.log_dock], [10_000], Qt.Vertical)
        _settle()
        assert window.map_view.height() >= settings.MIN_MAP_PANE
        window.resizeDocks([window.log_dock], [0], Qt.Vertical)
        _settle()
        assert window.status_log.height() >= settings.MIN_LOG_PANE
    finally:
        conftest.close_window(window)


def test_a_float_and_redock_round_trip_keeps_the_pages_in_the_panel() -> None:
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        window.panel_dock.setFloating(True)
        _settle()
        assert window.panel_dock.isFloating() and window.panel_dock.isWindow()
        window.mode_combo.setCurrentText("Triggers")
        assert window.left_stack.currentWidget() is window.trigger_panel
        window.panel_dock.setFloating(False)
        _settle()
        assert window.dockWidgetArea(window.panel_dock) == Qt.LeftDockWidgetArea
        assert window.panel_scroll.widget() is window.left_stack
        window.mode_combo.setCurrentText("Units")
        assert window.left_stack.currentWidget() is window.units_panel
        assert window.units_panel.isVisible()
    finally:
        conftest.close_window(window)


def test_the_arrangement_is_restored_on_the_next_launch() -> None:
    from PyQt5.QtCore import Qt

    window = _window()
    window.addDockWidget(Qt.RightDockWidgetArea, window.panel_dock)
    set_panel_width(window, 500)
    window.log_dock.toggleViewAction().trigger()
    _settle()
    assert window.log_dock.isHidden()
    window = _relaunch(window)
    try:
        assert settings.get_window_state() is not None
        assert window.dockWidgetArea(window.panel_dock) == Qt.RightDockWidgetArea
        assert abs(panel_width(window) - 500) <= _SLACK
        assert window.log_dock.isHidden()
        assert not window.log_dock.toggleViewAction().isChecked()
    finally:
        conftest.close_window(window)


def test_an_opened_minimap_stays_open_and_a_closed_one_closed_on_the_next_launch() -> None:
    window = _window()
    _open_minimap(window)
    window = _relaunch(window)
    assert window.minimap_dock.isVisible() and window.minimap_dock.toggleViewAction().isChecked()
    window.minimap_dock.toggleViewAction().trigger()
    _settle()
    assert window.minimap_dock.isHidden()
    window = _relaunch(window)
    try:
        assert window.minimap_dock.isHidden()
        assert not window.minimap_dock.toggleViewAction().isChecked()
        assert window.log_dock.isVisible()
        _open_minimap(window)
    finally:
        conftest.close_window(window)


def test_a_floating_minimap_hides_with_its_window_and_comes_back_floating() -> None:
    window = _window()
    _open_minimap(window)
    window.minimap_dock.setFloating(True)
    window.minimap_dock.move(60, 70)
    _settle()
    conftest.close_window(window)
    assert not window.minimap_dock.isVisible(), "a closed window's floating minimap must not stay on screen"
    window = _window()
    try:
        assert window.minimap_dock.isFloating() and window.minimap_dock.isVisible()
    finally:
        conftest.close_window(window)


def test_a_wider_window_widens_the_log_not_the_minimap() -> None:
    window = _window()
    try:
        _open_minimap(window)
        before = window.minimap_dock.width()
        log_before = window.log_dock.width()
        window.resize(1900, 900)
        _settle()
        assert window.minimap_dock.width() == before
        assert window.log_dock.width() > log_before
    finally:
        conftest.close_window(window)


def test_a_floating_panel_comes_back_floating_and_hides_with_its_window() -> None:
    window = _window()
    window.panel_dock.setFloating(True)
    window.panel_dock.move(40, 50)
    _settle()
    conftest.close_window(window)
    assert not window.panel_dock.isVisible(), "a closed window's floating panel must not stay on screen"
    window = _window()
    try:
        assert window.panel_dock.isFloating() and window.panel_dock.isVisible()
    finally:
        conftest.close_window(window)


def test_a_float_saved_off_every_screen_comes_back_on_one() -> None:
    """A floating panel left on a monitor that is gone. Qt 5.15 clamps a
    restored float onto a screen itself; this pins that, so no guard of our own."""
    from PyQt5.QtGui import QGuiApplication

    window = _window()
    window.panel_dock.setFloating(True)
    window.panel_dock.move(20_000, 20_000)
    _settle()
    window = _relaunch(window)
    try:
        frame = window.panel_dock.frameGeometry()
        assert window.panel_dock.isFloating()
        assert any(screen.availableGeometry().contains(frame.topLeft()) for screen in QGuiApplication.screens())
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("blob", ["garbage", "newer version", "older version"])
def test_a_state_that_will_not_restore_falls_back_to_the_default_layout(blob: str) -> None:
    from PyQt5.QtCore import Qt

    if blob == "garbage":
        settings.set_window_state(b"\x00not a saved state")
    else:
        window = _window()
        window.addDockWidget(Qt.RightDockWidgetArea, window.panel_dock)
        window.log_dock.hide()
        window.minimap_dock.hide()
        _settle()
        # "older version": a blob from before GH #387's Trigger Details dock.
        version = WINDOW_STATE_VERSION + 1 if blob == "newer version" else WINDOW_STATE_VERSION - 1
        state = bytes(window.saveState(version))
        conftest.close_window(window)
        settings.set_window_state(state)
    window = _window()
    try:
        _assert_default_layout(window)
    finally:
        conftest.close_window(window)


def test_the_first_launch_after_the_splitter_layout_keeps_its_widths(tmp_path) -> None:
    """The pre-GH #64 config held split_sizes and log_height; they seed the docks once."""
    (tmp_path / "config.yaml").write_text("split_sizes: [520, 900]\nlog_height: 250\n")
    window = _window()
    try:
        assert abs(panel_width(window) - 520) <= _SLACK
        assert abs(window.status_log.height() - 250) <= _SLACK
    finally:
        conftest.close_window(window)


def test_a_seeded_log_height_under_the_minimap_floor_holds_until_the_minimap_opens(tmp_path) -> None:
    """The minimap shares the log's row (GH #54), so once opened its minimum height is the row's."""
    seeded = MINIMAP_MIN_HEIGHT - 8
    (tmp_path / "config.yaml").write_text(f"split_sizes: [520, 900]\nlog_height: {seeded}\n")
    window = _window()
    try:
        assert abs(window.status_log.height() - seeded) <= _SLACK, "a closed minimap floors nothing"
        _open_minimap(window)
        assert window.minimap_panel.height() == MINIMAP_MIN_HEIGHT
        assert abs(window.status_log.height() - MINIMAP_MIN_HEIGHT) <= _SLACK
    finally:
        conftest.close_window(window)


def test_opening_the_minimap_keeps_a_row_already_over_its_floor(tmp_path) -> None:
    """GH #404: opening the minimap no longer forces a taller bottom row."""
    (tmp_path / "config.yaml").write_text("split_sizes: [520, 900]\nlog_height: 150\n")
    window = _window()
    try:
        _open_minimap(window)
        assert abs(window.status_log.height() - 150) <= _SLACK
        assert abs(window.minimap_panel.height() - 150) <= _SLACK
    finally:
        conftest.close_window(window)


def test_a_floating_minimap_shrinks_to_its_floor_and_still_fits_the_map() -> None:
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    window = _window()
    try:
        window.load_scenario(BLANK_TEMPLATE_PATH)
        _open_minimap(window)
        dock, panel = window.minimap_dock, window.minimap_panel
        dock.setFloating(True)
        _settle()
        title = dock.height() - panel.height()
        dock.resize(dock.width(), MINIMAP_MIN_HEIGHT + title)
        _settle()
        window._rebuild_minimap()
        assert panel.height() == MINIMAP_MIN_HEIGHT
        assert panel.fit() is not None and panel.viewport_polygon() is not None
    finally:
        conftest.close_window(window)


def test_reset_layout_restores_the_default_from_a_scrambled_one() -> None:
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        window.addDockWidget(Qt.RightDockWidgetArea, window.panel_dock)
        set_panel_width(window, 600)
        window.log_dock.setFloating(True)
        _open_minimap(window)
        window.minimap_dock.setFloating(True)
        window.panel_dock_action.trigger()
        window.main_toolbar.hide()
        _settle()
        assert window.panel_dock.isHidden() and not window.panel_dock_action.isChecked()
        window.reset_layout_action.trigger()
        _settle()
        _assert_default_layout(window)
        assert window.panel_dock_action.isChecked()
    finally:
        conftest.close_window(window)


def test_a_mode_change_titles_the_panel_and_reshows_it_when_closed() -> None:
    window = _window()
    try:
        assert window.panel_dock.windowTitle() == "View"
        window.panel_dock.close()
        _settle()
        assert not window.panel_dock_action.isChecked()
        window.mode_combo.setCurrentText("Map Options")
        _settle()
        assert window.panel_dock.windowTitle() == "Map Options"
        assert window.panel_dock.isVisible() and window.panel_dock_action.isChecked()
        panels = next(a.menu() for a in _view_menu(window).actions() if a.text().replace("&", "") == "Panels")
        # The panel's entry keeps its own name; the dock's toggleViewAction() would read "Map Options".
        assert [a.text().replace("&", "") for a in panels.actions() if not a.isSeparator()] == [
            "Editor Panel",
            "Status Log",
            "Minimap",
            "Trigger Details",
            "Objectives",
            "Reset Layout",
        ]
    finally:
        conftest.close_window(window)


def test_widening_on_mode_entry_docked_floating_and_closed() -> None:
    from descape.trigger_panel import TriggerPanel

    window = _window()
    try:
        set_panel_width(window, settings.MIN_SPLIT_PANE)
        window.mode_combo.setCurrentText("Triggers")
        _settle()
        assert panel_width(window) >= TriggerPanel.MIN_USEFUL_WIDTH

        window.mode_combo.setCurrentText("View")
        window.panel_dock.setFloating(True)
        window.panel_dock.resize(settings.MIN_SPLIT_PANE, 500)
        _settle()
        window.mode_combo.setCurrentText("Triggers")
        _settle()
        assert window.panel_dock.isFloating()
        assert window.panel_dock.width() >= TriggerPanel.MIN_USEFUL_WIDTH

        window.mode_combo.setCurrentText("View")
        window.panel_dock.setFloating(False)
        set_panel_width(window, settings.MIN_SPLIT_PANE)
        window.panel_dock.hide()
        _settle()
        before = window.panel_dock.width()
        window._widen_left_column(TriggerPanel.MIN_USEFUL_WIDTH)
        _settle()
        assert window.panel_dock.isHidden() and window.panel_dock.width() == before
    finally:
        conftest.close_window(window)


def _entry_row_reachable(window) -> bool:
    """TASK-750: scrolled into view, the trigger panel's entry button row sits inside the editor panel's viewport."""
    from PyQt5.QtCore import QPoint, QRect

    scroll, button = window.panel_scroll, window.trigger_panel.entry_copy_button
    scroll.ensureWidgetVisible(button, 0, 0)
    _settle()
    viewport = scroll.viewport()
    top_left = button.mapTo(viewport, QPoint(0, 0))
    return viewport.rect().contains(QRect(top_left, button.size()))


def test_a_short_window_scrolls_the_panel_instead_of_overlapping_trigger_details() -> None:
    """TASK-750: at 1024x600 the panel and Trigger Details together outgrow the column; the
    panel used to keep its minimum and draw its entry buttons over the Trigger Details title bar."""
    from PyQt5.QtCore import QPoint

    from descape.scenario_io import BLANK_TEMPLATE_PATH

    window = conftest.shown_window(1024, 600)
    try:
        window.load_scenario(BLANK_TEMPLATE_PATH)
        window.mode_combo.setCurrentText("Triggers")
        _settle()
        panel, details = window.panel_dock, window.trigger_detail_dock
        assert details.isVisible() and not details.isFloating()
        panel_bottom = panel.mapTo(window, QPoint(0, panel.height())).y()
        assert panel_bottom <= details.mapTo(window, QPoint(0, 0)).y(), "the two docks overlap"
        assert window.panel_scroll.verticalScrollBar().isVisible()
        assert _entry_row_reachable(window)

        window.resize(1500, 900)
        _settle()
        assert not window.panel_scroll.verticalScrollBar().isVisible(), "a column with room does not scroll"
        assert window.left_stack.height() == window.panel_scroll.viewport().height()
    finally:
        conftest.close_window(window)


def test_a_short_floating_panel_scrolls_to_its_trigger_buttons() -> None:
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    window = _window()
    try:
        window.load_scenario(BLANK_TEMPLATE_PATH)
        window.mode_combo.setCurrentText("Triggers")
        window.panel_dock.setFloating(True)
        _settle()
        window.panel_dock.resize(window.panel_dock.width(), 250)
        _settle()
        scroll = window.panel_scroll
        assert window.panel_dock.isFloating() and window.panel_dock.height() <= 250
        assert scroll.verticalScrollBar().isVisible()
        assert scroll.viewport().width() >= window.left_stack.minimumWidth(), "the bar takes no width from the page"
        assert _entry_row_reachable(window)
    finally:
        conftest.close_window(window)


def test_a_click_on_a_no_focus_panel_button_leaves_the_map_focused() -> None:
    """TASK-750 review: the panel's scroll area takes no focus, so a click on a NoFocus button
    (here a catalog category) leaves the map the focus its arrow-key nudge needs."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    from descape.scenario_io import BLANK_TEMPLATE_PATH

    window = _window()
    try:
        window.load_scenario(BLANK_TEMPLATE_PATH)
        window.mode_combo.setCurrentText("Units")
        window.activateWindow()
        window.map_view.setFocus()
        _settle()
        assert window.focusWidget() is window.map_view
        buttons = window.units_panel.catalog_view.category_buttons
        button = next(b for b in buttons.values() if not b.isChecked())
        assert button.focusPolicy() == Qt.NoFocus
        QTest.mouseClick(button, Qt.LeftButton)
        _settle()
        assert button.isChecked(), "the click landed"
        assert window.focusWidget() is window.map_view, window.focusWidget()
    finally:
        conftest.close_window(window)
