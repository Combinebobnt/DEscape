"""Import Triggers from Scenario through the window (GH #318): the right-click
and File menu entries, the picker, the paste funnel's report and one undo,
and the gates. The file dialog is stubbed; the picker is the real dialog,
driven by a stub exec_() that checks rows and presses Import."""

from __future__ import annotations

import gc

import pytest
from trigger_panel_helpers import (
    TRIGGER_FIXTURE,
    V158_DONOR,
    _action,
    _no_install_env,  # noqa: F401 -- autouse fixture
    _status,
    _triggers_window,
    trigger_clipboard_refs,
)

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_NAME = TRIGGER_FIXTURE.name
LABEL = "Import Triggers from Scenario…"


@pytest.fixture
def new_maps_are_1_58(monkeypatch):
    """File > New Map from the 1.58 donor, the fixture's own version (the shipped donor is 1.59)."""
    from descape import games, scenario_new

    real = scenario_new.blank_template_path_for
    default = real(games.DEFAULT_ID)
    monkeypatch.setattr(scenario_new, "blank_template_path_for", lambda game: V158_DONOR if real(game) == default else real(game))


@pytest.fixture
def picker(monkeypatch):
    """Stubs the file dialog to `picker.path` and the picker's exec_() to check
    `picker.picks`, run `picker.before_import(dialog)`, press Import and return
    its result. `picker.dialogs` keeps each dialog shown, with its status text."""
    from PyQt5.QtWidgets import QFileDialog

    from descape.trigger_import_dialog import TriggerImportDialog
    from testkit.viewer_family import set_viewer_global

    state = type("Picker", (), {})()
    state.path, state.picks, state.before_import, state.dialogs = str(TRIGGER_FIXTURE), [], None, []

    class Stub(TriggerImportDialog):
        def exec_(self):
            self.set_checked(state.picks)
            if state.before_import is not None:
                state.before_import(self)
            self.import_button.click()
            state.dialogs.append((self, self.status.text()))
            return self.result()

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (state.path, "")))
    set_viewer_global(monkeypatch, "TriggerImportDialog", Stub)
    return state


def _new_map_with_two_triggers(window):
    window.edit_history.mark_saved()
    window.new_map()
    window.mode_combo.setCurrentText("Triggers")
    window.trigger_structural_edit("new", [])
    window.trigger_structural_edit("new", [])
    window.edit_history.mark_saved()
    return window.trigger_edits.manager()


@pytest.mark.real_gc_freeze  # asserts the source's parse is not gc.freeze()d
def test_an_import_lands_below_the_clicked_row_and_undoes_in_one_step(new_maps_are_1_58, picker) -> None:
    """From the right-click menu on trigger 0 of a two-trigger 1.58 map, the
    fixture's triggers 0, 2 and 3: they land below trigger 0, 2's link to 0
    follows the import while its link to 1 (not imported) and 3's five unit
    references clear, variable 0 takes its name, the clipboard stays empty,
    the source's parse is never frozen, and one undo removes all of it."""
    window = _triggers_window()
    try:
        manager = _new_map_with_two_triggers(window)
        assert window._trigger_clipboard is None
        frozen = gc.get_freeze_count()
        picker.picks = [0, 2, 3]
        panel = window.trigger_panel
        entry = _action(panel.trigger_context_menu(panel._item_for_index[0]), LABEL)
        assert entry.isEnabled()
        entry.trigger()

        manager = window.trigger_edits.manager()
        assert len(manager.triggers) == 5
        assert list(manager.trigger_display_order) == [0, 2, 3, 4, 1]
        assert [ce.trigger_id for ce in trigger_clipboard_refs(manager.triggers[3])] == [2, -1]
        assert [(v.variable_id, v.name) for v in manager.variables] == [(0, "fixture_var")]
        assert (
            f"Imported 3 triggers from {FIXTURE_NAME}: cleared 1 trigger link and 5 unit references, named 1 variable."
            in _status(window)
        )
        assert window.edit_history.records[-1].label == f"Import 3 triggers from {FIXTURE_NAME}"
        assert window._trigger_clipboard is None, "the import never touches the clipboard"
        assert gc.get_freeze_count() <= frozen, "the source's parse was gc.freeze()d"

        window.undo()
        manager = window.trigger_edits.manager()
        assert (len(manager.triggers), len(manager.variables)) == (2, 0)
        assert not window.edit_history.is_dirty, "the import was one undo step"
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_a_refused_selection_keeps_the_picker_open_and_records_nothing(picker) -> None:
    """File > Import into the 1.58 fixture from a 1.59 file, whose picked
    condition holds an Allow In Fog 1.58 cannot store: the picker shows
    the cross-version refusal and stays open; nothing is pasted or recorded."""
    window = _triggers_window()
    try:
        picker.path = str(conftest.ROOT / "tests" / "fixtures" / "v159_units_triggers.aoe2scenario")
        picker.picks = [0]

        def set_fog(dialog):
            trigger = dialog._source.manager.triggers[0]
            trigger.new_condition.object_visible_multiplayer(source_player=1)
            vars(trigger.conditions[-1])["allow_in_fog"] = 1

        picker.before_import = set_fog
        records = len(window.edit_history.records)
        window.import_triggers_action.trigger()
        dialog, status = picker.dialogs[-1]
        assert status.startswith("Cannot import these triggers: Copied from a 1.59 scenario; this one is 1.58")
        assert "Allow In Fog" in status
        assert not dialog.result(), "the picker closed on a refusal"
        assert len(window.trigger_edits.manager().triggers) == 4
        assert len(window.edit_history.records) == records
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_a_source_of_another_game_is_refused_before_the_picker(picker, tmp_path) -> None:
    from testkit.ror_fixture import ror_copy

    window = _triggers_window()
    warned = []
    window._warn = lambda title, text: warned.append(text)
    try:
        picker.path = str(ror_copy(tmp_path, TRIGGER_FIXTURE))
        window.import_triggers_action.trigger()
        assert picker.dialogs == []
        assert len(warned) == 1 and "Return of Rome" in warned[0]
        assert len(window.trigger_edits.manager().triggers) == 4
    finally:
        window.close()


def test_the_command_is_off_without_a_writable_unlocked_document() -> None:
    from descape import game_dataset, settings

    window = conftest.shown_window()
    try:
        assert not window.import_triggers_action.isEnabled(), "no document"
        window.load_scenario(TRIGGER_FIXTURE)
        window._update_tool_enabled()
        assert window.import_triggers_action.isEnabled()
        window.scenario.trigger_read_supported = False
        window._update_tool_enabled()
        assert not window.import_triggers_action.isEnabled(), "unreadable triggers"
        assert "can't be read" in window.import_triggers_action.toolTip()
        window.scenario.trigger_read_supported, window.scenario.trigger_write_supported = True, False
        window._update_tool_enabled()
        assert not window.import_triggers_action.isEnabled(), "read-only triggers"
        assert "read-only" in window.import_triggers_action.toolTip()
        window.scenario.trigger_read_supported, window.scenario.trigger_write_supported = None, True
        window.set_game_data(game_dataset.ROR)
        try:
            assert window.game_data_lock_reason() is not None
            assert not window.import_triggers_action.isEnabled(), "a locked document"
        finally:
            window.set_game_data(settings.GAME_DATA_DEFAULT)
        assert window.import_triggers_action.isEnabled()
    finally:
        window.close()


def test_the_file_menu_import_lands_below_the_current_trigger_and_keeps_a_held_clipboard(new_maps_are_1_58, picker) -> None:
    window = _triggers_window()
    try:
        _new_map_with_two_triggers(window)
        window.trigger_panel.select_trigger(1)
        window.copy_triggers()
        held = window._trigger_clipboard
        assert held is not None
        window.trigger_panel.select_trigger(0)
        picker.picks = [3]
        window.import_triggers_action.trigger()
        assert list(window.trigger_edits.manager().trigger_display_order) == [0, 2, 1]
        assert window._trigger_clipboard is held, "the import replaced the clipboard"
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_a_cancelled_source_read_ends_the_import_quietly(picker, monkeypatch) -> None:
    from descape import viewer_trigger_import
    from descape.trigger_parse_progress import CANCELLED_MESSAGE, TriggerParseCancelled

    def cancel(self, loaded):
        raise TriggerParseCancelled

    monkeypatch.setattr(viewer_trigger_import._ViewerTriggerImportMixin, "_parse_import_source", cancel)
    window = _triggers_window()
    window._warn = lambda title, text: pytest.fail(f"{title}: {text}")
    try:
        window.import_triggers_action.trigger()
        assert picker.dialogs == []
        assert _status(window).rstrip().endswith(CANCELLED_MESSAGE)
        assert len(window.trigger_edits.manager().triggers) == 4
    finally:
        window.close()


def test_the_picker_checks_sections_shown_rows_and_linked_triggers() -> None:
    """The fixture's trigger 2 activates 0 and deactivates 1. Sections:
    2 and 3 lead, then header 4 over 0, 1 and 5."""
    from PyQt5.QtCore import Qt

    from descape import trigger_import
    from descape.scenario_io import parse_triggers
    from descape.trigger_import_dialog import TriggerImportDialog

    window = _triggers_window()
    try:
        source = trigger_import.read_source(TRIGGER_FIXTURE, window.scenario, parse=parse_triggers)
        source.manager.add_trigger("--- Section ---")
        source.manager.add_trigger("inside")
        source.manager.trigger_display_order = [2, 3, 4, 0, 1, 5]
        source.rows = trigger_import._rows(source.manager)
        dialog = TriggerImportDialog(source, lambda indices: "", window)
        header = dialog._items[4]
        assert [header.child(i).data(0, Qt.UserRole) for i in range(header.childCount())] == [0, 1, 5]

        header.setCheckState(0, Qt.Checked)
        assert dialog.checked_indices() == [4, 0, 1, 5], "a checked header checks its section"
        dialog._check_shown(False)
        assert dialog.checked_indices() == []

        dialog.set_checked([2])
        dialog.select_linked()
        assert dialog.checked_indices() == [2, 0, 1]
        assert dialog.status.text() == "Added 2 linked triggers."

        dialog.filter_box.setText("inside")
        assert [i for i, item in dialog._items.items() if not item.isHidden()] == [4, 5]
        dialog._check_shown(True)
        assert dialog.checked_indices() == [2, 4, 0, 1, 5], "Select All checked the shown row only"
        dialog._check_shown(False)
        assert dialog.checked_indices() == [2, 0, 1], "Select None left the hidden rows checked"
        dialog.deleteLater()
    finally:
        window.close()
