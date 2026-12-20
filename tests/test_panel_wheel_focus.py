"""TASK-841: a field inside a scroll area takes the mouse wheel only once it has focus.

Unfocused, a spin box, combo or slider ignores the wheel, so the panel scrolls
instead of the field changing (a plain wheel over the Units inspector's Y box
moved a Castle 12 tiles). The walk below is the guard for future fields: it
visits every page and tool that builds fields and names any that still take an
unfocused wheel.

`QApplication.sendEvent` is not spontaneous, so Qt does not propagate an
ignored wheel to the parent here; "not accepted" is what makes a real wheel
reach the scroll area.
"""

from __future__ import annotations

import pytest
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent, QWheelEvent
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QScrollBar,
    QTabWidget,
)
from trigger_panel_helpers import (  # noqa: F401 (_no_install_env is an autouse fixture)
    TRIGGER_FIXTURE,
    _no_install_env,
    _row_widget,
    _select_armour_split_effect,
)
from unit_edit_viewer_helpers import _REF_ARCHER_P1, _REF_ARCHER_P2, FIXTURE_PATH, _select

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_FIELD_TYPES = (QAbstractSpinBox, QComboBox, QAbstractSlider)


def _wheel(widget, units: int = -120) -> QWheelEvent:
    centre = QPointF(widget.rect().center())
    event = QWheelEvent(centre, centre, QPoint(0, 0), QPoint(0, units), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)
    return event


def _value(widget):
    return widget.currentIndex() if isinstance(widget, QComboBox) else widget.value()


def _scrolled(widget) -> bool:
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            return True
        parent = parent.parentWidget()
    return False


def _describe(widget) -> str:
    path = []
    parent = widget
    while parent is not None and len(path) < 6:
        path.append(parent.objectName() or type(parent).__name__)
        parent = parent.parentWidget()
    return f"{type(widget).__name__} {widget.objectName()!r} tip={widget.toolTip()[:40]!r} in {' < '.join(path[1:])}"


def _offenders(root, page: str, seen: set, checked: dict | None = None) -> list[str]:
    """Every visible, enabled field under `root` in a scroll area that takes an unfocused wheel.
    `checked` collects each page's walked field classes, so a walk that reached nothing fails."""
    found = []
    for widget in root.findChildren(_FIELD_TYPES):
        # An unguarded field's edit can rebuild the form under the walk.
        if sip.isdeleted(widget) or isinstance(widget, QScrollBar):
            continue
        if not widget.isVisible() or not widget.isEnabled():
            continue
        if isinstance(widget.parentWidget(), QAbstractItemView) or not _scrolled(widget):
            continue
        if checked is not None:
            checked.setdefault(page.split(" / ", maxsplit=1)[0], set()).add(type(widget).__name__)
        if widget.hasFocus():
            widget.clearFocus()
        policy = int(widget.focusPolicy())
        before = _value(widget)
        event = _wheel(widget)
        changed = _value(widget) != before
        if (policy & Qt.WheelFocus) == Qt.WheelFocus or event.isAccepted() or changed:
            key = (page, _describe(widget))
            if key not in seen:
                seen.add(key)
                found.append(f"{page}: {key[1]} (policy {policy:#x}, accepted {event.isAccepted()}, changed {changed})")
    return found


def _window():
    window = conftest.shown_window(1500, 900)
    window.load_scenario(FIXTURE_PATH)
    assert window.scenario is not None
    QApplication.processEvents()
    return window


def _settle(window) -> None:
    QApplication.processEvents()
    window.map_view.setFocus()
    QApplication.processEvents()


def _walk_tools(window, mode: str, seen: set, checked: dict) -> list[str]:
    window.mode_combo.setCurrentText(mode)
    _settle(window)
    found = _offenders(window, mode, seen, checked)
    for action in window.pan_action.actionGroup().actions():
        if action.isVisible() and action.isEnabled():
            action.trigger()
            _settle(window)
            found += _offenders(window, f"{mode} / {action.text()}", seen, checked)
    return found


def test_no_field_in_a_scrolled_panel_takes_an_unfocused_wheel() -> None:
    from descape import settings

    window = _window()
    seen: set = set()
    checked: dict = {}
    try:
        found = []
        for label in settings.MODE_LABELS.values():
            if label != "Triggers":
                found += _walk_tools(window, label, seen, checked)
        window.mode_combo.setCurrentText("Units")
        window.pan_action.trigger()
        for refs, page in (((_REF_ARCHER_P1,), "Units / one unit"), ((_REF_ARCHER_P1, _REF_ARCHER_P2), "Units / group")):
            _select(window, *refs)
            _settle(window)
            found += _offenders(window, page, seen, checked)
        window.edit_history.mark_saved()  # an unguarded field the walk found may have edited
        window.load_scenario(TRIGGER_FIXTURE)
        window.mode_combo.setCurrentText("Triggers")
        _settle(window)
        panel = window.trigger_panel
        found += _offenders(window, "Triggers", seen, checked)
        tree, entries = panel.tree, panel.entry_tree
        for i in range(tree.topLevelItemCount()):
            tree.setCurrentItem(tree.topLevelItem(i))
            for t in range(entries.topLevelItemCount()):
                top = entries.topLevelItem(t)
                for c in range(top.childCount()):
                    entries.setCurrentItem(top.child(c))
                    _settle(window)
                    found += _offenders(window, f"Triggers / {top.text(0)} {c}", seen, checked)
        # The fixture's one float row: the armour split effect with a float attribute (WORK_RATE).
        _select_armour_split_effect(panel, 1)
        attribute = _row_widget(panel, "object_attributes")
        attribute.line_edit.setText("13")
        attribute.line_edit.editingFinished.emit()
        _settle(window)
        found += _offenders(window, "Triggers / float row", seen, checked)
        assert found == [], "fields that take an unfocused wheel:\n" + "\n".join(found)
        # The walk reached the inspector's boxes and a trigger's combo, int and float fields.
        assert {"View", "Units", "Map Options", "Players", "Diplomacy", "Triggers"} <= checked.keys(), checked
        assert {"_CoordSpinBox", "_FacingSpinBox", "FocusWheelComboBox"} <= checked["Units"], checked
        assert {"FocusWheelComboBox", "FocusWheelDoubleSpinBox"} <= checked["Triggers"], checked
        assert checked["Triggers"] & {"FocusWheelSpinBox", "IndeterminateSpinBox"}, checked
    finally:
        conftest.close_window(window)


def test_the_settings_and_scatter_dialogs_take_no_unfocused_wheel(monkeypatch) -> None:
    from descape import scatter_dialog
    from descape.settings_dialog import SettingsDialog

    # An unguarded field the walk finds leaves Settings dirty; its prompt would block.
    monkeypatch.setattr(SettingsDialog, "_ask_unapplied", lambda self: "discard")
    window = _window()
    seen: set = set()
    checked: dict = {}
    try:
        found = []
        dialog = SettingsDialog(window)
        dialog.show()
        for tabs in dialog.findChildren(QTabWidget):
            for index in range(tabs.count()):
                tabs.setCurrentIndex(index)
                QApplication.processEvents()
                found += _offenders(dialog, f"Settings: {tabs.tabText(index)}", seen, checked)
        dialog.reject()
        scatter = scatter_dialog.ScatterDialog(window.scenario, (0, 0, 10, 10), 69, 0, window)
        scatter.show()
        QApplication.processEvents()
        found += _offenders(scatter, "Scatter", seen, checked)
        # The tabs that hold fields (Game and Mods hold lists and buttons).
        tabs_with_fields = {f"Settings: {name}" for name in ("General", "Appearance", "Tools", "Keybinds", "Advanced")}
        assert tabs_with_fields | {"Scatter"} <= checked.keys(), checked
        scatter.reject()
        assert found == [], "fields that take an unfocused wheel:\n" + "\n".join(found)
    finally:
        conftest.close_window(window)


def _unit(window, reference_id):
    return next(e.unit for e in window.map_view._unit_index.live() if e.unit.reference_id == reference_id)


def test_a_focused_field_still_takes_the_wheel_notch_after_notch() -> None:
    window = _window()
    try:
        window.mode_combo.setCurrentText("Units")
        for refs in ((_REF_ARCHER_P1,), (_REF_ARCHER_P1, _REF_ARCHER_P2)):
            _select(window, *refs)
            _settle(window)
            spin = window.units_panel.unit_field_editors["x"]
            before = [_unit(window, ref).x for ref in refs]
            spin.setFocus()
            QApplication.processEvents()
            # Wheel up is a step up; two notches show an edit's re-populate keeps the focus.
            assert _wheel(spin, 120).isAccepted()
            assert _wheel(spin, 120).isAccepted()
            assert [_unit(window, ref).x for ref in refs] == [x + 2 * spin.singleStep() for x in before]
        window.place_unit_action.trigger()
        _settle(window)
        combo = window.units_panel.owner_combo
        start = combo.currentIndex()
        assert not _wheel(combo).isAccepted() and combo.currentIndex() == start
        combo.setFocus()
        QApplication.processEvents()
        _wheel(combo)
        _wheel(combo)
        assert combo.currentIndex() == start + 2
    finally:
        conftest.close_window(window)


def _mouse(widget, kind, point, buttons) -> None:
    button = Qt.LeftButton if kind != QEvent.MouseMove else Qt.NoButton
    event = QMouseEvent(kind, point, widget.mapToGlobal(point.toPoint()), button, buttons, Qt.NoModifier)
    QApplication.sendEvent(widget, event)


def test_the_rotation_dial_wheels_only_once_pressed_or_its_box_has_focus() -> None:
    window = _window()
    try:
        window.mode_combo.setCurrentText("Units")
        _select(window, _REF_ARCHER_P1)
        _settle(window)
        dial = window.units_panel.unit_rotation_dial
        spin = window.units_panel.unit_field_editors["rotation"]
        assert dial.isVisible()
        start = spin.value()
        assert not _wheel(dial).isAccepted() and spin.value() == start
        focused = QApplication.focusWidget()
        point = dial.spoke_point(3)
        _mouse(dial, QEvent.MouseButtonPress, point, Qt.LeftButton)
        _mouse(dial, QEvent.MouseButtonRelease, point, Qt.NoButton)
        assert spin.value() == 3
        assert _wheel(dial).isAccepted() and spin.value() == 2
        assert QApplication.focusWidget() is focused, "a dial press must leave the keyboard where it was"
        QApplication.sendEvent(dial, QEvent(QEvent.Leave))
        assert not _wheel(dial).isAccepted() and spin.value() == 2
        spin.setFocus()
        QApplication.processEvents()
        assert _wheel(dial).isAccepted() and spin.value() == 1
        # A second notch on the box itself: the first edit's re-populate kept its focus.
        assert _wheel(spin).isAccepted() and spin.value() == 0
        QApplication.sendEvent(dial, QEvent(QEvent.Leave))
        spin.clearFocus()
        assert not _wheel(dial).isAccepted() and spin.value() == 0
    finally:
        conftest.close_window(window)


def test_an_indeterminate_spin_box_keeps_both_rules() -> None:
    from descape.viewer_common import IndeterminateSpinBox

    conftest.ensure_qapp()
    spin = IndeterminateSpinBox()
    spin.setRange(-1, 10)
    spin.setValue(4)
    spin.set_indeterminate()
    assert spin.text() == "" and spin.focusPolicy() == Qt.StrongFocus
    assert not _wheel(spin, 120).isAccepted() and spin.is_indeterminate()
