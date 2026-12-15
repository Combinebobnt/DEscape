"""Trigger Details' Check Script row under a Script Call body (TASK-784)."""

from __future__ import annotations

import sys

import pytest
from trigger_panel_helpers import _no_install_env, _row_widget, _triggers_window  # noqa: F401 -- autouse fixture

from descape import xs_check

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def _has_build() -> bool:
    try:
        xs_check._bundled()
    except xs_check.Unavailable:
        return False
    return True


live = pytest.mark.skipif(not _has_build(), reason="xs-check has no build for this platform")


def _script_call_id(window) -> int:
    from descape import library_compat

    vocabulary = library_compat.load_vocabulary(window.scenario.scenario_version)
    return next(e.id for e in vocabulary.effects.values() if e.name == "script_call")


def _add_body(window, text: str, trigger: int = 0) -> int:
    """A new Script Call effect on `trigger` through the model, holding `text`; returns its index."""
    window.entry_structural_edit("new", trigger, "effect", -1, _script_call_id(window))
    effect = window.trigger_edits.manager().triggers[trigger].effects[-1]
    effect.message = text
    return len(window.trigger_edits.manager().triggers[trigger].effects) - 1


def _select(window, trigger: int, index: int):
    from descape.script_check_row import ScriptCheckRow

    panel = window.trigger_panel
    panel.select_trigger(trigger)
    panel.refresh_entries(select=("effect", index))
    rows = window.trigger_detail_dock.findChildren(ScriptCheckRow)
    return rows[0] if rows else None


def _close(window) -> None:
    window.edit_history.mark_saved()
    conftest.close_window(window)


@live
def test_check_script_shows_this_body_s_rows_and_the_count_elsewhere() -> None:
    window = _triggers_window()
    try:
        mine = _add_body(window, "void a() {\r  int x = q;\r}")
        _add_body(window, "void b() { int y = r; }", trigger=1)
        row = _select(window, 0, mine)
        row.button.click()
        text = row.result.text()
        assert "Line 2, column 11: xs-check error NameError: Name q is not defined" in text
        assert "1 more in other scripts: Tools > Map Analysis" in text and "Name r" not in text
        assert row.result.isVisible()
    finally:
        _close(window)


@live
def test_typed_text_is_committed_before_the_lint_and_an_edit_clears_the_result() -> None:
    window = _triggers_window()
    try:
        index = _add_body(window, "void a() {}")
        row = _select(window, 0, index)
        widget = _row_widget(window.trigger_panel, "message")
        steps = window.edit_history.cursor
        widget.setPlainText("void a() { int x = q; }")
        row.button.click()
        assert window.edit_history.cursor == steps + 1
        assert "Name q is not defined" in row.result.text()
        widget.appendPlainText("// more")
        assert row.result.text() == "" and not row.result.isVisible()
    finally:
        _close(window)


@live
def test_a_body_behind_another_s_syntax_error_is_not_checked() -> None:
    window = _triggers_window()
    try:
        _add_body(window, "void a() {\r  int x = 1;\r")
        mine = _add_body(window, "void b() {}")
        _add_body(window, "void c() {}")
        row = _select(window, 0, mine)
        row.button.click()
        assert "Not checked by xs-check: another script has a syntax error" in row.result.text()
        assert "No problems found in this script" not in row.result.text()
    finally:
        _close(window)


def test_an_unavailable_linter_gives_its_reason(monkeypatch) -> None:
    window = _triggers_window()
    try:
        row = _select(window, 0, _add_body(window, "void a() {}"))
        monkeypatch.setattr(sys, "platform", "darwin")
        row.button.click()
        assert "xs-check is unavailable: xs-check has no build for this system" in row.result.text()
        assert "No problems found in this script" not in row.result.text()
    finally:
        _close(window)


def test_the_pending_script_filename_reaches_the_check(monkeypatch) -> None:
    from descape import map_analysis_xs
    from descape.options_model import SCRIPT_NAME_FIELD_ID

    seen = []
    monkeypatch.setattr(map_analysis_xs, "check_entry", lambda *args: seen.append(args[-1]) or "ok")
    window = _triggers_window()
    try:
        row = _select(window, 0, _add_body(window, "void a() {}"))
        window._ensure_option_edits().set_value(SCRIPT_NAME_FIELD_ID, "renamed")
        row.button.click()
        assert seen == ["renamed"] and row.result.text() == "ok"
    finally:
        _close(window)


def test_no_row_for_a_multi_entry_selection() -> None:
    window = _triggers_window()
    try:
        first = _add_body(window, "void a() {}")
        second = _add_body(window, "void b() {}")
        assert _select(window, 0, second) is not None
        panel = window.trigger_panel
        tree = panel.entry_tree
        group = next(tree.topLevelItem(i) for i in range(tree.topLevelItemCount()) if tree.topLevelItem(i).childCount() > second)
        group.child(first).setSelected(True)
        group.child(second).setSelected(True)
        assert len(panel.selected_entry_refs()) == 2
        from descape.script_check_row import ScriptCheckRow

        assert window.trigger_detail_dock.findChildren(ScriptCheckRow) == []
    finally:
        _close(window)


@live
def test_the_row_works_with_trigger_details_floating() -> None:
    window = _triggers_window()
    try:
        window.trigger_detail_dock.setFloating(True)
        from PyQt5.QtWidgets import QApplication

        QApplication.processEvents()
        row = _select(window, 0, _add_body(window, "void a() {}"))
        row.button.click()
        assert row.result.text() == "No problems found in this script" and row.result.isVisible()
        assert row.button.width() >= row.button.sizeHint().width()
    finally:
        _close(window)


def test_a_result_below_the_scroll_viewport_is_scrolled_into_view():
    from PyQt5.QtWidgets import QApplication, QScrollArea, QVBoxLayout, QWidget

    from descape.script_check_row import ScriptCheckRow

    conftest.ensure_qapp()
    area = QScrollArea()
    area.setWidgetResizable(True)
    page = QWidget()
    layout = QVBoxLayout(page)
    spacer = QWidget()
    spacer.setMinimumHeight(400)
    layout.addWidget(spacer)
    row = ScriptCheckRow(lambda: "Defines probeDup, which another script also defines")
    layout.addWidget(row)
    area.setWidget(page)
    area.resize(300, 150)
    area.show()
    try:
        QApplication.processEvents()
        area.ensureWidgetVisible(row.button, 0, 0)
        row.button.click()
        for _ in range(3):
            QApplication.processEvents()
        top = row.result.mapTo(area.viewport(), row.result.rect().topLeft()).y()
        bottom = top + row.result.height()
        assert top >= 0 and bottom <= area.viewport().height()
    finally:
        area.close()


def test_a_later_document_change_clears_the_result_and_the_check_s_own_commit_does_not(monkeypatch) -> None:
    from descape import map_analysis_xs, option_fields

    monkeypatch.setattr(map_analysis_xs, "check_entry", lambda *args: "script file x.xs was not found")
    window = _triggers_window()
    try:
        index = _add_body(window, "void a() {}")
        row = _select(window, 0, index)
        _row_widget(window.trigger_panel, "message").setPlainText("void a() { }")
        row.button.click()
        assert row.result.text() == "script file x.xs was not found"
        flag = next(s for s in option_fields.specs_for(window.scenario) if s.field_id == "lock_teams")
        window.set_option_field(flag, 1 - option_fields.current_value(window.scenario, flag))
        assert row.result.text() == "" and not row.result.isVisible()
    finally:
        _close(window)
