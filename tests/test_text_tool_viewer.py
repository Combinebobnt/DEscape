"""The Text tool's viewer wiring (GH #297), offscreen on the blank template:
the ghost against the click, the undo record, the Target and Trees, the row's
keys and its place on a narrow window. The tile layout itself is
tests/test_terrain_text.py's."""

from __future__ import annotations

import pytest

from descape import settings, terrain_target, terrain_text

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_GRASS = 15
_FOREST_OAK = 10  # density 1000/1000: one tree per painted tile


def _text_window(text: str = "Hi 297", **options):
    window = conftest.terrain_edit_window()
    window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": False, "paint_eye_candy": False, **options})
    window.text_action.setChecked(True)
    window.terrain_panel.set_terrain(_GRASS)
    window.text_edit.setText(text)
    return window


def _ghost(window, tile) -> list:
    seen = []
    view = window.map_view
    original = view._set_highlight_tiles
    view._set_highlight_tiles = lambda tiles, key: (seen.append(list(tiles)), original(tiles, key))
    try:
        view.refresh_highlight(tile)
    finally:
        del view._set_highlight_tiles
    return seen[-1] if seen else []


def _grass_tiles(window) -> set:
    mm = window.scenario.map_manager
    return {(i % mm.map_width, i // mm.map_width) for i, t in enumerate(mm.terrain) if t.terrain_id == _GRASS}


@pytest.mark.parametrize("direction", terrain_text.DIRECTIONS)
def test_the_ghost_is_the_click_and_one_undo_record(direction):
    window = _text_window(text_direction=direction)
    try:
        mm = window.scenario.map_manager
        tile = (mm.map_width // 2, mm.map_height // 2)
        ghost = _ghost(window, tile)
        before = len(window.edit_history.records)
        snapshot = [(t.terrain_id, t.layer) for t in mm.terrain]
        window.on_click_edit(*tile, None)
        assert ghost and set(ghost) == _grass_tiles(window)
        assert len(window.edit_history.records) == before + 1
        window.undo()
        assert [(t.terrain_id, t.layer) for t in mm.terrain] == snapshot
    finally:
        conftest.close_window(window)


def test_editing_the_wording_refreshes_the_ghost_under_a_still_cursor():
    window = _text_window("I")
    try:
        window._hover_tile = (40, 40)
        first = _ghost(window, (40, 40))
        seen = []
        view = window.map_view
        original = view._set_highlight_tiles
        view._set_highlight_tiles = lambda tiles, key: (seen.append(list(tiles)), original(tiles, key))
        try:
            window.text_edit.setText("II")
        finally:
            del view._set_highlight_tiles
        assert len(seen) == 1 and len(seen[0]) > len(first)
    finally:
        conftest.close_window(window)


def test_layer_target_writes_the_layer():
    window = _text_window()
    try:
        assert window._layer_write_ok()
        window.terrain_target_combo.setCurrentIndex(window.terrain_target_combo.findData(terrain_target.LAYER))
        window.on_click_edit(30, 30, None)
        mm = window.scenario.map_manager
        layered = [t for t in mm.terrain if t.layer == _GRASS]
        assert layered and _grass_tiles(window) == set()
        assert window.edit_history.records[-1].label == "Write layer text"
    finally:
        conftest.close_window(window)


def test_trees_on_a_forest_plant_in_one_composite_record():
    from descape.edit_history import CompositeDiffRecord

    window = _text_window("H", paint_trees=True)
    try:
        window.terrain_panel.set_terrain(_FOREST_OAK)
        before = len(window.edit_history.records)
        window.on_click_edit(30, 30, None)
        assert len(window.edit_history.records) == before + 1
        assert isinstance(window.edit_history.records[-1], CompositeDiffRecord)
    finally:
        conftest.close_window(window)


def test_empty_wording_and_a_declined_large_edit_write_nothing(monkeypatch):
    window = _text_window("", paint_trees=True)
    try:
        lines = []
        monkeypatch.setattr(window, "_log_status", lines.append)
        before = len(window.edit_history.records)
        window.on_click_edit(30, 30, None)
        assert lines == ["Type the text on the Tool Options row"]
        assert len(window.edit_history.records) == before

        window.text_edit.setText("WWW é")
        window.text_scale_spin.setValue(8)
        window.text_direction_combo.setCurrentIndex(window.text_direction_combo.findData(terrain_text.GRID))
        mm = window.scenario.map_manager
        assert len(window._text_place((mm.map_width // 2, 10))[1]) > 2000
        monkeypatch.setattr(window, "_confirm_large", lambda *_a: False)
        lines.clear()
        window.on_click_edit(mm.map_width // 2, 10, None)
        assert lines == [] and _grass_tiles(window) == set()

        # Accepted, the extras follow the write's own line.
        monkeypatch.setattr(window, "_confirm_large", lambda *_a: True)
        window.on_click_edit(mm.map_width // 2, 10, None)
        assert lines[0].startswith("Write text: ") and "tiles off the map" in lines[1] and "Not in the font: é" in lines[1]
    finally:
        conftest.close_window(window)


def test_a_macro_recording_lists_the_text_click_as_not_recorded():
    window = _text_window()
    try:
        window.start_macro_recording()
        window.on_click_edit(30, 30, None)
        recording = window.stop_macro_recording()
        assert len(recording.steps) == 0
        assert recording.unrecorded_text() == "Not recorded: Write text (1)"
    finally:
        conftest.close_window(window)


def test_typing_in_the_box_stays_in_the_box():
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window = _text_window("")
    try:
        window.show()
        window.activateWindow()
        QApplication.setActiveWindow(window)
        QApplication.processEvents()
        assert window.isActiveWindow()
        # The control: D on the map switches to Draw.
        window.map_view.setFocus()
        QTest.keyClick(window.map_view, Qt.Key_D)
        QApplication.processEvents()
        assert window._current_tool == "draw"
        window.text_action.setChecked(True)
        window.text_edit.setText("H")
        window.on_click_edit(30, 30, None)
        written = _grass_tiles(window)
        cursor = window.edit_history.cursor
        assert written and window.undo_action.isEnabled()
        window.text_edit.clear()
        QApplication.processEvents()
        window.text_edit.setFocus()
        QTest.keyClicks(window.text_edit, "DE")
        QApplication.processEvents()
        assert window.text_edit.text() == "DE" and window._current_tool == "text"
        QTest.keyClick(window.text_edit, Qt.Key_Z, Qt.ControlModifier)
        QApplication.processEvents()
        assert window.text_edit.text() != "DE"
        assert window.edit_history.cursor == cursor and _grass_tiles(window) == written
        QTest.keyClick(window.text_edit, Qt.Key_Return)
        QApplication.processEvents()
        assert window.map_view.hasFocus()
        window.text_edit.setFocus()
        QTest.keyClick(window.text_edit, Qt.Key_Escape)
        QApplication.processEvents()
        assert window.map_view.hasFocus()
    finally:
        conftest.close_window(window)


def test_the_row_fits_a_narrow_window():
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window = conftest.shown_terrain_window(width=settings.MIN_WINDOW_WIDTH)
    try:
        window.text_action.setChecked(True)
        QApplication.processEvents()
        for action in window._text_tool_actions():
            assert action.isVisible()
        assert window.text_edit.isVisible() and window.text_edit.isEnabled()
        toolbar = window.text_edit.parentWidget()
        assert toolbar.rect().contains(window.text_edit.geometry())
        QTest.keyClicks(window.text_edit, "Hi")
        assert window.text_edit.text() == "Hi"
        window.draw_action.setChecked(True)
        assert not any(action.isVisible() for action in window._text_tool_actions())
    finally:
        conftest.close_window(window)
