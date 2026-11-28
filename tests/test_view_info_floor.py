"""GH #142: View mode's info page gets a minimum pane width like the panels.

Entering View widens the pane to its drag floor, _info_drag_floor() (TASK-597),
so a pane dragged narrow in another mode no longer clips the player-stats table
at 150% scaling (144 DPI). tests/test_gh142_panel_widths.py holds the floor's own checks.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from testkit.qt_window import panel_width, set_panel_width

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

BLANK_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "golden_blank_120x120.aoe2scenario"
_NARROW_PX = 150


@pytest.mark.font_sensitive
def test_entering_view_from_a_narrow_pane_fits_the_info_page() -> None:
    from PyQt5.QtWidgets import QApplication

    from descape.viewer_common import _LEFT_PAGE_INFO

    window = conftest.shown_window(1500, 900)
    try:
        window.load_scenario(BLANK_FIXTURE)
        # Not Units or Terrain: their drag floors are their pages' own widths (TASK-362, TASK-551).
        window.mode_combo.setCurrentText("Players")
        set_panel_width(window, _NARROW_PX)
        QApplication.processEvents()
        assert panel_width(window) == _NARROW_PX, "the narrow setup did not take"

        window.mode_combo.setCurrentText("View")
        QApplication.processEvents()
        page = window.left_stack.widget(_LEFT_PAGE_INFO)
        assert window.left_stack.currentWidget() is page
        assert window.player_stats_rows, "no stats table shown -- the page would measure too narrow"
        left = panel_width(window)
        needed = page.minimumSizeHint().width()
        assert left >= needed, f"View pane {left} px, info page needs {needed} px"
    finally:
        conftest.close_window(window)


def test_a_pane_already_wider_than_the_floor_is_left_alone() -> None:
    from PyQt5.QtWidgets import QApplication

    window = conftest.shown_window(1500, 900)
    try:
        window.load_scenario(BLANK_FIXTURE)
        window.mode_combo.setCurrentText("Units")
        set_panel_width(window, 500)
        window.mode_combo.setCurrentText("View")
        QApplication.processEvents()
        assert panel_width(window) == 500
    finally:
        conftest.close_window(window)
