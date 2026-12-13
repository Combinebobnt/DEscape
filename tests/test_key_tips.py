"""TASK-786: a control outside a menu whose command has a key names it in its
tooltip as `Label (Key): tip`, following rebinds, mode scoping and reason
rewrites (descape/key_tips.py).

Every ViewerWindow() constructed here must call edit_history.mark_saved()
before close() -- see tests/test_fill_tool.py's module docstring for why.
"""

from __future__ import annotations

import pytest

from descape import settings

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def _key(text: str) -> str:
    from PyQt5.QtGui import QKeySequence

    return QKeySequence(text).toString(QKeySequence.NativeText)


def _rebind(window, action_id: str, key: str) -> None:
    settings.set_keybind(action_id, key)
    window.apply_keybind(action_id)


def test_compose_and_native():
    from PyQt5.QtGui import QKeySequence
    from PyQt5.QtWidgets import QAction

    from descape import key_tips

    conftest.ensure_qapp()
    assert key_tips.compose("Copy", "Ctrl+C", "Copy it") == "Copy (Ctrl+C): Copy it"
    assert key_tips.compose("Copy", "", "Copy it") == "Copy it"
    action = QAction("x")
    action.setShortcuts([QKeySequence("Ctrl+K"), QKeySequence("F7")])
    assert key_tips.native(action) == f"{_key('Ctrl+K')} / {_key('F7')}"


def test_window_surfaces_follow_rebinds():
    from PyQt5.QtCore import Qt

    from descape import key_tips

    window = conftest.blank_window()
    try:
        units, panel = window.units_panel, window.trigger_panel
        by_mode = {
            "Units": [
                (window.rotate_ccw_toolbar_action, "Rotate ↺", "unit_rotate_ccw"),
                (window.rotate_cw_toolbar_action, "Rotate ↻", "unit_rotate_cw"),
                (window.wall_pick_button, "Last-Used Wall", "unit_wall_pick"),
                (units.garrison_cut_button, "Cut", "edit_cut"),
                (units.garrison_copy_button, "Copy", "edit_copy"),
                (units.garrison_paste_button, "Paste", "edit_paste"),
            ],
            "Triggers": [
                (panel.trigger_clipboard_copy_button, "Copy", "edit_copy"),
                (panel.trigger_paste_button, "Paste", "edit_paste"),
                (panel.trigger_move_up_button, "Move Up", "trigger_move_up"),
                (panel.trigger_move_down_button, "Move Down", "trigger_move_down"),
                (panel.entry_move_up_button, "Move Up", "trigger_move_up"),
                (panel.entry_move_down_button, "Move Down", "trigger_move_down"),
                (panel.variables_button, "Trigger Variables", "trigger_variables"),
            ],
        }
        for mode, surfaces in by_mode.items():
            window.mode_combo.setCurrentText(mode)
            for target, label, action_id in surfaces:
                base = key_tips.base(target)
                assert base and not base.startswith(f"{label} ("), action_id
                _rebind(window, action_id, "Ctrl+Shift+F9")
                assert target.toolTip() == f"{label} ({_key('Ctrl+Shift+F9')}): {base}", action_id
                _rebind(window, action_id, "")
                assert target.toolTip() == base, action_id

        # Two actions on one control: both keys, the keyless tip once neither is bound.
        spin = window.brush_size_spin
        base = key_tips.base(spin)
        assert spin.toolTip() == f"Brush size ({_key(']')} / {_key('[')}): {base}"
        _rebind(window, "adjust_increment", "")
        _rebind(window, "adjust_decrement", "")
        assert spin.toolTip() == base

        # Combo rows, through Qt.ToolTipRole.
        view_row = window.mode_combo.findText("View")
        _rebind(window, "mode_view", "Ctrl+Shift+F8")
        assert window.mode_combo.itemData(view_row, Qt.ToolTipRole).startswith(
            f"View Mode ({_key('Ctrl+Shift+F8')}): "
        )
        combo = window.terrain_style_combo
        flat = combo.findText("Flat")
        bare = combo.itemData(flat, Qt.ToolTipRole)
        assert bare.startswith("Flat: "), "keyless, the row keeps its own name"
        _rebind(window, "elevation_flat", "Ctrl+Shift+F7")
        assert combo.itemData(flat, Qt.ToolTipRole) == f"Flat ({_key('Ctrl+Shift+F7')}): {bare.removeprefix('Flat: ')}"
    finally:
        window.edit_history.mark_saved()
        conftest.close_window(window)


def test_trigger_move_key_is_mode_scoped_and_survives_reason_rewrites():
    from descape import key_tips

    window = conftest.blank_window()
    try:
        panel = window.trigger_panel
        up = panel.trigger_move_up_button
        key = _key(settings.get_keybind("trigger_move_up"))
        assert key, "Move Up has a default key"
        assert not up.toolTip().startswith("Move Up ("), "View mode: the key is not live"
        window.mode_combo.setCurrentText("Triggers")
        assert up.toolTip().startswith(f"Move Up ({key}): ")
        assert panel.entry_move_up_button.toolTip().startswith(f"Move Up ({key}): ")
        panel._update_buttons()
        reason_tip = key_tips.base(up)
        assert reason_tip.endswith(")"), "no trigger selected: the tip carries its reason"
        assert up.toolTip() == f"Move Up ({key}): {reason_tip}"

        paste_key = _key(settings.get_keybind("edit_paste"))
        panel.set_clipboard_state(True, "Copied from another version")
        assert panel.trigger_paste_button.toolTip() == f"Paste ({paste_key}): Copied from another version"

        window.mode_combo.setCurrentText("View")
        assert up.toolTip() == reason_tip
    finally:
        window.edit_history.mark_saved()
        conftest.close_window(window)


def test_variables_dialog_follow_dies_with_the_dialog():
    from PyQt5.QtCore import QEvent
    from PyQt5.QtWidgets import QApplication

    window = conftest.blank_window()
    try:
        window.mode_combo.setCurrentText("Triggers")
        panel = window.trigger_panel
        _rebind(window, "variable_add", "Ctrl+Shift+F6")
        panel._open_variables()
        dialog = panel._variables_dialog
        assert dialog.add_button.toolTip().startswith(f"Add ({_key('Ctrl+Shift+F6')}): ")
        panel.close_variables_dialog()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        _rebind(window, "variable_add", "Ctrl+Shift+F5")  # a live connection would hit a deleted button
        panel._open_variables()
        assert panel._variables_dialog.add_button.toolTip().startswith(f"Add ({_key('Ctrl+Shift+F5')}): ")
        panel.close_variables_dialog()
    finally:
        window.edit_history.mark_saved()
        conftest.close_window(window)


def test_a_row_tip_rewrite_never_re_runs_the_mode_switch():
    window = conftest.blank_window()
    try:
        fired = []
        window.mode_combo.currentTextChanged.connect(fired.append)
        window.terrain_style_combo.currentTextChanged.connect(fired.append)
        _rebind(window, "mode_view", "Ctrl+Shift+F4")  # View is the current row
        _rebind(window, f"elevation_{window._terrain_style}", "Ctrl+Shift+F3")
        assert fired == [], "Qt 5 signals currentTextChanged for a data change on the current row"
    finally:
        window.edit_history.mark_saved()
        conftest.close_window(window)
