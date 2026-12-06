"""A Settings > Keybinds row per saved macro (descape/macro_keybinds.py)."""

from __future__ import annotations

import pytest
import yaml
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QInputDialog, QMessageBox

from descape import macro, macro_dialogs, macro_keybinds, macro_menu, macro_store, settings, settings_file
from tests import conftest

WATER = 1
KEY = "Ctrl+Alt+F9"


@pytest.fixture(autouse=True)
def _macro_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(macro_store.ENV_MACRO_PATH, str(tmp_path / "macros"))


def _window(shown=False):
    window = conftest.shown_terrain_window() if shown else conftest.terrain_edit_window()
    window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": False, "paint_eye_candy": False})
    return window


def _recording(window, tile=(20, 20)):
    window.macro_record_action.trigger()
    window.draw_action.setChecked(True)
    window.terrain_panel.set_terrain(WATER)
    window.on_edit_stroke_start()
    window.on_edit_stroke_tiles([tile], Qt.NoModifier)
    window.on_edit_stroke_end()
    return window.stop_macro_recording()


def _save(title, recording):
    mac = macro.Macro(
        macro_store.new_name(title), title, macro.ANCHOR_CURSOR, recording.game, recording.legacy,
        recording.map_size, recording.steps,
    )
    macro_store.save(mac)
    return mac


def _stored(tmp_path) -> dict:
    return yaml.safe_load((tmp_path / "config.yaml").read_text()).get("keybinds", {})


def _restart(monkeypatch):
    """A new launch: the memoized keybinds and macro rows are dropped."""
    monkeypatch.setattr(settings, "_keybinds", None)
    monkeypatch.setattr(settings, "_dynamic_rows", None)


def _press(window, key=Qt.Key_F9, modifiers=Qt.ControlModifier | Qt.AltModifier):
    window.activateWindow()
    QApplication.setActiveWindow(window)
    QApplication.processEvents()
    QTest.keyClick(window, key, modifiers)
    QApplication.processEvents()


def test_a_saved_macro_gets_an_unbound_row_after_manage_macros_and_an_action() -> None:
    window = _window()
    try:
        mac = _save("Fish & chips", _recording(window))
        macro_menu.sync_keybinds(window)
        aid = macro_keybinds.action_id(mac.name)
        ids = [row[0] for row in settings.keybind_rows()]
        assert ids[ids.index("macro_manage") + 1] == aid
        assert {a: (lab, d) for a, lab, d in settings.keybind_rows()}[aid] == ("Run Macro: Fish & chips", "")
        prefixes = [a.split("_", 1)[0] for a in ids]
        first, last = prefixes.index("macro"), len(prefixes) - prefixes[::-1].index("macro")
        assert set(prefixes[first:last]) == {"macro"}, "the Macros section is one run"
        assert settings.get_action_label(aid) == "Run Macro: Fish & chips"
        assert window._keybind_actions[aid] is window._macro_key_actions[aid]
        assert set(window._keybind_actions) == {a for a, _l, _d in settings.keybind_rows()}
        assert window._keybind_actions[aid].isEnabled()
    finally:
        conftest.close_window(window)


def test_with_no_map_the_macro_key_is_disabled() -> None:
    window = conftest.shown_window()
    try:
        recording_window = _window()
        try:
            mac = _save("Pond", _recording(recording_window))
        finally:
            conftest.close_window(recording_window)
        macro_menu.sync_keybinds(window)
        assert not window._macro_key_actions[macro_keybinds.action_id(mac.name)].isEnabled()
    finally:
        conftest.close_window(window)


def test_a_bound_key_runs_the_macro_at_the_hovered_tile_and_makes_it_current() -> None:
    window = _window(shown=True)
    try:
        mac = _save("Pond", _recording(window))
        window._macro_current = None
        macro_menu.sync_keybinds(window)
        aid = macro_keybinds.action_id(mac.name)
        settings.set_keybind(aid, KEY)
        window.apply_keybind(aid)
        records = len(window.edit_history.records)
        window._hover_tile = (40, 41)
        _press(window)
        assert len(window.edit_history.records) == records + 1
        assert window.edit_history.records[-1].label == 'Macro "Pond"'
        mm = window.scenario.map_manager
        assert mm.terrain[41 * mm.map_width + 40].terrain_id == WATER
        assert window._macro_current == mac.name
    finally:
        conftest.close_window(window)


def test_the_menu_items_run_at_the_last_hovered_tile_once_the_pointer_left_the_map() -> None:
    """TASK-726: opening the menu clears the hovered tile, so Run Macro Here and a Macros row use the last one."""
    window = _window()
    window._hover_memory.settle_s = 0
    try:
        mac = _save("Pond", _recording(window))
        window._region = None
        macro_menu.refresh_rows(window)
        mm = window.scenario.map_manager
        for tile, trigger in [
            ((40, 41), window.macro_run_action.trigger),
            ((50, 52), next(a for a in window.macros_menu.actions() if a.text() == "Pond").trigger),
        ]:
            window.on_hover(tile)
            window.on_hover(None)
            window._region = None
            trigger()
            assert mm.terrain[tile[1] * mm.map_width + tile[0]].terrain_id == WATER
        assert window._macro_current == mac.name
    finally:
        conftest.close_window(window)


def test_the_binding_survives_a_menu_reopen_a_rename_and_a_restart(tmp_path, monkeypatch) -> None:
    window = _window()
    try:
        mac = _save("Pond", _recording(window))
        aid = macro_keybinds.action_id(mac.name)
        settings.set_keybind(aid, KEY)
        macro_menu.refresh_rows(window)
        assert window._macro_key_actions[aid].shortcut() == QKeySequence(KEY)
        (row,) = [a for a in window.macros_menu.actions() if a.text() == "Pond"]
        assert row.shortcut().isEmpty()
        assert row.toolTip().endswith(f"; key {QKeySequence(KEY).toString(QKeySequence.NativeText)}")
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Lake & shore", True))
        monkeypatch.setattr(macro_dialogs.ManageMacrosDialog, "exec_", lambda dialog: dialog._rename())
        macro_dialogs.manage(window)
        assert settings.get_action_label(aid) == "Run Macro: Lake & shore"
        assert window._macro_key_actions[aid].shortcut() == QKeySequence(KEY)
        from descape.settings_dialog import SettingsDialog

        dialog = SettingsDialog(window)
        try:
            label = next(w[0] for _d, _h, rows in dialog._keybind_sections for i, w in rows if i == aid)
            assert label.text() == "Run Macro: Lake & shore"
            assert dialog._keybind_edits[aid].keySequence() == QKeySequence(KEY)
        finally:
            dialog.close()
        macro_menu.refresh_rows(window)
        assert [a.text() for a in window.macros_menu.actions()] == ["Lake && shore"]
    finally:
        conftest.close_window(window)
    _restart(monkeypatch)
    window = _window()
    try:
        assert window._keybind_actions[aid].shortcut() == QKeySequence(KEY)
        assert _stored(tmp_path)[aid] == KEY
    finally:
        conftest.close_window(window)


def test_delete_drops_the_key_so_a_new_macro_on_the_same_stem_starts_unbound(tmp_path, monkeypatch) -> None:
    window = _window()
    try:
        recording = _recording(window)
        mac = _save("Pond", recording)
        aid = macro_keybinds.action_id(mac.name)
        settings.set_keybind(aid, KEY)
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
        monkeypatch.setattr(macro_dialogs.ManageMacrosDialog, "exec_", lambda dialog: dialog._delete())
        macro_dialogs.manage(window)
        assert aid not in window._keybind_actions and aid not in _stored(tmp_path)
        again = _save("Pond", recording)
        assert again.name == mac.name
        macro_menu.sync_keybinds(window)
        assert settings.get_keybind(aid) == "" and window._keybind_actions[aid].shortcut().isEmpty()
    finally:
        conftest.close_window(window)


def test_a_file_moved_away_keeps_its_stored_key_for_when_it_returns(tmp_path) -> None:
    window = _window()
    try:
        mac = _save("Pond", _recording(window))
        aid = macro_keybinds.action_id(mac.name)
        settings.set_keybind(aid, KEY)
        path = macro_store.macro_root() / f"{mac.name}{macro_store.SUFFIX}"
        away = tmp_path / "away.json"
        path.rename(away)
        macro_menu.refresh_rows(window)
        assert aid not in window._keybind_actions and aid not in {a for a, _l, _d in settings.keybind_rows()}
        assert _stored(tmp_path)[aid] == KEY
        away.rename(path)
        macro_menu.refresh_rows(window)
        assert window._keybind_actions[aid].shortcut() == QKeySequence(KEY)
    finally:
        conftest.close_window(window)


def test_a_key_whose_file_vanished_since_the_last_sync_says_so() -> None:
    window = _window()
    try:
        mac = _save("Pond", _recording(window))
        macro_menu.sync_keybinds(window)
        aid = macro_keybinds.action_id(mac.name)
        macro_store.delete(mac.name)
        window._macro_key_actions[aid].trigger()
        assert f'Macro file "{mac.name}" is gone or unreadable' in window.status_log.toPlainText()
        assert aid not in window._macro_key_actions
    finally:
        conftest.close_window(window)


def _seed(tmp_path, keybinds: dict) -> None:
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"keybinds": keybinds}))


def test_a_clash_with_a_customized_key_clears_the_macro(tmp_path, monkeypatch) -> None:
    window = _window()
    try:
        mac = _save("Pond", _recording(window))
    finally:
        conftest.close_window(window)
    aid = macro_keybinds.action_id(mac.name)
    _seed(tmp_path, {"file_save": KEY, aid: KEY})
    _restart(monkeypatch)
    window = _window()
    try:
        assert _stored(tmp_path)[aid] == "" and _stored(tmp_path)["file_save"] == KEY
        log = window.status_log.toPlainText()
        assert f'Macro "Pond": {KEY} is {settings.get_action_label("file_save")}\'s, so its key was cleared' in log
        assert window._keybind_actions["file_save"].shortcut() == QKeySequence(KEY)
        macro_menu.sync_keybinds(window)
        assert window.status_log.toPlainText() == log, "settled once"
    finally:
        conftest.close_window(window)


def test_a_clash_with_a_default_key_takes_it(tmp_path, monkeypatch) -> None:
    window = _window()
    try:
        mac = _save("Pond", _recording(window))
    finally:
        conftest.close_window(window)
    aid = macro_keybinds.action_id(mac.name)
    save_key = settings.get_default_keybind("file_save")
    assert save_key == "Ctrl+S"
    _seed(tmp_path, {aid: save_key})
    _restart(monkeypatch)
    window = _window(shown=True)
    try:
        assert _stored(tmp_path)["file_save"] == "" and _stored(tmp_path)[aid] == save_key
        assert window._keybind_actions["file_save"].shortcut().isEmpty()
        assert f'Macro "Pond" took {save_key} from {settings.get_action_label("file_save")}' in window.status_log.toPlainText()
        records = len(window.edit_history.records)
        window._hover_tile = (40, 41)
        _press(window, Qt.Key_S, Qt.ControlModifier)
        assert len(window.edit_history.records) == records + 1
    finally:
        conftest.close_window(window)


def test_of_two_macros_on_one_key_the_first_by_title_keeps_it(tmp_path, monkeypatch) -> None:
    window = _window()
    try:
        recording = _recording(window)
        second, first = _save("B second", recording), _save("A first", recording)
    finally:
        conftest.close_window(window)
    _seed(tmp_path, {macro_keybinds.action_id(first.name): KEY, macro_keybinds.action_id(second.name): KEY})
    _restart(monkeypatch)
    window = _window()
    try:
        assert _stored(tmp_path)[macro_keybinds.action_id(first.name)] == KEY
        assert _stored(tmp_path)[macro_keybinds.action_id(second.name)] == ""
        assert 'Macro "B second": Ctrl+Alt+F9 is Run Macro: A first\'s' in window.status_log.toPlainText()
    finally:
        conftest.close_window(window)


def test_of_two_macros_on_a_default_key_the_first_takes_it_and_the_other_is_told(tmp_path, monkeypatch) -> None:
    window = _window()
    try:
        recording = _recording(window)
        second, first = _save("B second", recording), _save("A first", recording)
    finally:
        conftest.close_window(window)
    _seed(tmp_path, {macro_keybinds.action_id(first.name): "Ctrl+S", macro_keybinds.action_id(second.name): "Ctrl+S"})
    _restart(monkeypatch)
    window = _window()
    try:
        stored = _stored(tmp_path)
        assert stored[macro_keybinds.action_id(first.name)] == "Ctrl+S"
        assert stored[macro_keybinds.action_id(second.name)] == "" and stored["file_save"] == ""
        log = window.status_log.toPlainText()
        assert f'Macro "A first" took Ctrl+S from {settings.get_action_label("file_save")}' in log
        assert 'Macro "B second": Ctrl+S is A first\'s, so its key was cleared' in log
    finally:
        conftest.close_window(window)


def _tab_label(dialog, aid):
    return next(w[0] for _d, _h, rows in dialog._keybind_sections for i, w in rows if i == aid)


def test_the_settings_tab_row_shows_plain_text_and_its_key_clears_save() -> None:
    from descape.settings_dialog import SettingsDialog

    window = _window()
    try:
        mac = _save("<b>x</b>", _recording(window))
        macro_menu.sync_keybinds(window)
        aid = macro_keybinds.action_id(mac.name)
        dialog = SettingsDialog(window)
        try:
            label = _tab_label(dialog, aid)
            assert label.textFormat() == Qt.PlainText and label.text() == "Run Macro: <b>x</b>"
            dialog._keybind_edits[aid].setKeySequence(QKeySequence(settings.get_keybind("file_save")))
            assert settings.get_keybind("file_save") == ""
            assert window._keybind_actions[aid].shortcut() == QKeySequence("Ctrl+S")
            warning = dialog._keybind_warning_label
            assert warning.textFormat() == Qt.PlainText
            save = settings.keybind_display_label("file_save")
            assert warning.text() == f"'Ctrl+S' was already assigned to {save}, so that binding has been cleared."
            dialog._keybind_edits["file_save"].setKeySequence(QKeySequence("Ctrl+S"))
            assert "Run Macro: <b>x</b>" in warning.text()
        finally:
            dialog.close()
    finally:
        conftest.close_window(window)


def test_cancel_puts_back_the_key_a_macro_row_took(tmp_path) -> None:
    from descape.settings_dialog import SettingsDialog

    window = _window()
    try:
        mac = _save("Pond", _recording(window))
        macro_menu.sync_keybinds(window)
        aid = macro_keybinds.action_id(mac.name)
        dialog = SettingsDialog(window)
        try:
            dialog._keybind_edits[aid].setKeySequence(QKeySequence("Ctrl+S"))
            assert window._keybind_actions["file_save"].shortcut().isEmpty()
            dialog._cancel()
        finally:
            dialog.close()
        assert window._keybind_actions["file_save"].shortcut() == QKeySequence("Ctrl+S")
        assert window._keybind_actions[aid].shortcut().isEmpty()
        assert _stored(tmp_path).get(aid, "") == ""
    finally:
        conftest.close_window(window)


def test_a_cut_title_shows_whole_in_its_tooltip_and_its_hidden_end_still_searches() -> None:
    from descape.settings_dialog import SettingsDialog

    window = _window()
    try:
        title = "W" * 70 + "tail"
        mac = _save(title, _recording(window))
        macro_menu.sync_keybinds(window)
        aid = macro_keybinds.action_id(mac.name)
        dialog = SettingsDialog(window)
        try:
            label = _tab_label(dialog, aid)
            assert "tail" not in label.text() and label.toolTip() == f"Run Macro: {title}"
            dialog._keybind_filter_edit.setText("tail")
            assert not label.isHidden()
            dialog._keybind_filter_edit.setText("no such row")
            assert label.isHidden()
        finally:
            dialog.close()
    finally:
        conftest.close_window(window)


def test_the_keys_page_lists_a_bound_macro_under_macros() -> None:
    from descape import help_window

    window = _window()
    try:
        mac = _save("Pond", _recording(window))
        macro_menu.sync_keybinds(window)
        settings.set_keybind(macro_keybinds.action_id(mac.name), KEY)
        text = help_window.keys_page_text()
        section = text[text.index("### Macros"):]
        assert "| Run Macro: Pond |" in section.split("###", 2)[1]
    finally:
        conftest.close_window(window)


def test_an_import_carries_a_macro_key_for_a_macro_this_machine_lacks(tmp_path, monkeypatch) -> None:
    aid = macro_keybinds.action_id("pond")
    settings.set_keybind("file_open", "Ctrl+Shift+O")  # config.yaml holds every keybind
    doc = settings_file.build_document()
    source = tmp_path / f"in{settings_file.FILE_SUFFIX}"
    settings_file.write_settings_file(source, doc)
    assert settings_file.describe_changes(settings_file.parse_settings_file(source)) == [
        "Nothing in this file differs from the current settings."
    ]
    doc["settings"]["keybinds"][aid] = ""  # stored "" on one side, absent on the other
    settings_file.write_settings_file(source, doc)
    assert settings_file.describe_changes(settings_file.parse_settings_file(source)) == [
        "Nothing in this file differs from the current settings."
    ]
    doc["settings"]["keybinds"][aid] = KEY
    settings_file.write_settings_file(source, doc)
    plan = settings_file.parse_settings_file(source)
    assert settings_file.describe_changes(plan) == ["Will change:", "  Keybinds: 1 binding differs"]
    settings_file.stage_import(plan, source)
    _restart(monkeypatch)
    settings_file.apply_pending_import()
    assert _stored(tmp_path)[aid] == KEY
    _restart(monkeypatch)
    window = _window()
    try:
        mac = _save("Pond", _recording(window))
        assert mac.name == "pond"
        macro_menu.sync_keybinds(window)
        assert window._keybind_actions[aid].shortcut() == QKeySequence(KEY)
    finally:
        conftest.close_window(window)
