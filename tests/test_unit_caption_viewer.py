"""GH #283 end to end: a caption typed in the inspector's Caption box, through
ViewerWindow._on_unit_field_changed and UnitEditModel.set_caption(), to one
undo record and the saved file. units_120x120 is 1.58, so it stores captions
and its Player 2 archer holds one."""

from __future__ import annotations

from pathlib import Path

import pytest

from descape.scenario_io import load_map_and_units
from descape.scenario_write import write_scenario

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

V158 = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
_ARCHER = (1, 201)
_VILLAGER = (2, 301)
_CAPTIONED = (2, 300)


def _window(path: Path = V158):
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    window = ViewerWindow()
    window.load_scenario(path)
    assert window.scenario is not None
    window.mode_combo.setCurrentText("Units")
    return window


def _close(window) -> None:
    window.edit_history.mark_saved()
    window.close()


def _select(window, *keys) -> list:
    window._selection = list(keys)
    window._refresh_selection_view()
    return [window.map_view._unit_index.entry_for_key(key).unit for key in keys]


def _type(window, text: str) -> None:
    edit = window.units_panel.unit_caption_edit
    edit.setText(text)
    edit.setModified(True)
    edit.editingFinished.emit()


def test_a_typed_caption_is_one_undo_record_and_saves(tmp_path: Path) -> None:
    window = _window()
    try:
        (archer,) = _select(window, _ARCHER)
        depth = window.edit_history.cursor
        _type(window, "Gate guard")
        assert archer.caption_string == "Gate guard"
        assert window.edit_history.cursor == depth + 1
        out = tmp_path / "out.aoe2scenario"
        write_scenario(window.scenario, out, backup=False, **window._edit_model_kwargs())
        saved = {u.reference_id: u.caption_string for u in load_map_and_units(out).unit_manager.get_all_units()}
        assert saved[_ARCHER[1]] == "Gate guard"
    finally:
        _close(window)


def test_an_untouched_box_records_nothing() -> None:
    window = _window()
    try:
        _select(window, _ARCHER, _CAPTIONED)
        edit = window.units_panel.unit_caption_edit
        assert edit.text() == "" and edit.placeholderText() == "(mixed)"
        depth = window.edit_history.cursor
        edit.editingFinished.emit()
        assert window.edit_history.cursor == depth
    finally:
        _close(window)


def test_a_group_caption_applies_to_every_member() -> None:
    window = _window()
    try:
        units = _select(window, _ARCHER, _VILLAGER)
        depth = window.edit_history.cursor
        _type(window, "squad")
        assert [u.caption_string for u in units] == ["squad", "squad"]
        assert window.edit_history.cursor == depth + 1
    finally:
        _close(window)


def test_a_late_commit_lands_on_the_units_it_was_typed_for() -> None:
    """A selection change before editingFinished: the typed text goes to the
    first unit, not the newly selected one."""
    from PyQt5.QtWidgets import QApplication

    window = _window()
    try:
        (archer,) = _select(window, _ARCHER)
        edit = window.units_panel.unit_caption_edit
        edit.setText("first")
        edit.setModified(True)
        (villager,) = _select(window, _VILLAGER)
        QApplication.processEvents()
        assert archer.caption_string == "first"
        assert villager.caption_string == ""
    finally:
        _close(window)


def test_a_late_commit_never_lands_in_the_next_document() -> None:
    """A caption typed but not committed when another file opens: its units'
    keys may exist in the new document too, but those are other units."""
    window = _window()
    try:
        _select(window, _ARCHER)
        panel = window.units_panel
        pending = (panel._caption_keys, "stale")
        window.load_scenario(V158)
        # What a flush timer firing after the load reports (a locked document skips the pre-load commit).
        panel._on_unit_field(panel._caption_spec, pending)
        units = window.scenario.unit_manager.get_all_units()
        assert all(u.caption_string != "stale" for u in units)
        assert not window.edit_history.can_undo
    finally:
        _close(window)


def test_an_unreadable_caption_is_read_only() -> None:
    """A caption another load made unreadable (None) is never overwritten from the box."""
    from unittest import mock

    window = _window()
    try:
        with mock.patch("descape.units_panel_caption._caption_or_none", return_value=None):
            _select(window, _ARCHER)
        assert window.units_panel.unit_caption_edit.isReadOnly()
    finally:
        _close(window)


def _caption_keys(window, predicate) -> list:
    return [
        (player_id, unit.reference_id)
        for player_id, units in enumerate(window.scenario.unit_manager.units)
        for unit in units
        if predicate(unit.caption_string)
    ]


@pytest.mark.test_map
def test_a_line_break_caption_is_read_only_alone_and_in_a_group() -> None:
    """The test map's strings region holds lone CR, LF and CRLF captions: a
    populate and commit must never flatten one, alone or as a group member."""
    window = _window(conftest.TEST_MAP_PATH)
    try:
        broken = _caption_keys(window, lambda text: "\r" in text or "\n" in text)
        plain = _caption_keys(window, lambda text: text == "")[:1]
        assert len(broken) == 3 and plain
        edit = window.units_panel.unit_caption_edit
        for keys in ([broken[0]], broken, [broken[0], plain[0]]):
            units = _select(window, *keys)
            before = [u.caption_string for u in units]
            assert edit.isReadOnly() and "line breaks" in edit.toolTip()
            depth = window.edit_history.cursor
            edit.setModified(True)
            edit.editingFinished.emit()
            assert window.edit_history.cursor == depth
            assert [u.caption_string for u in units] == before
        _select(window, *plain)
        assert not edit.isReadOnly() and edit.toolTip() == ""
    finally:
        _close(window)


def test_a_floating_panel_commits_to_the_unit_it_was_typed_for() -> None:
    """Default layout plus floating (AGENTS.md "Panel layouts"): a floating dock
    keeps its own focus, so the commit may arrive after a map click moved the selection."""
    from PyQt5.QtWidgets import QApplication

    window = conftest.shown_window(1500, 900)
    try:
        window.load_scenario(V158)
        window.mode_combo.setCurrentText("Units")
        for floating in (False, True):
            window.panel_dock.setFloating(floating)
            QApplication.processEvents()
            assert window.panel_dock.isFloating() == floating
            edit = window.units_panel.unit_caption_edit
            (archer,) = _select(window, _ARCHER)
            assert edit.isVisible() and edit.isEnabled() and edit.width() > 40
            text = f"float {floating}"
            edit.setText(text)
            edit.setModified(True)
            (villager,) = _select(window, _VILLAGER)
            QApplication.processEvents()
            assert archer.caption_string == text
            assert villager.caption_string == ""
    finally:
        window.edit_history.mark_saved()
        conftest.close_window(window)
