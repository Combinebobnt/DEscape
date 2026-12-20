"""Help > Find Command (descape/command_palette.py, viewer_palette.py,
command_refusal.py, command_recents.py) on a shown offscreen window."""

from __future__ import annotations

import time

import pytest
from test_focused_field_commit import _float_field_dock, _type_into, _window_on
from test_text_box_undo_menu import _history

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


@pytest.fixture(autouse=True)
def _folders(tmp_path, monkeypatch):
    from descape import addon_api, macro_store

    monkeypatch.setenv(macro_store.ENV_MACRO_PATH, str(tmp_path / "macros"))
    addon_api.ADDON_COMMANDS.reset()
    yield
    addon_api.ADDON_COMMANDS.reset()


@pytest.fixture()
def window():
    window = conftest.shown_window()
    yield window
    if window._command_palette is not None:
        window._command_palette.hide()
    conftest.close_window(window)


def _blank(window, mode: str = "View"):
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    window.load_scenario(BLANK_TEMPLATE_PATH)
    window.mode_combo.setCurrentText(mode)


def _open(window):
    from PyQt5.QtWidgets import QApplication

    window.find_command_action.trigger()
    QApplication.processEvents()
    palette = window._command_palette
    assert palette is not None and palette.isVisible()
    return palette


def _type(palette, text: str) -> None:
    palette.edit.setText(text)


def _key(palette, key) -> None:
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    QTest.keyClick(palette.edit, key)
    QApplication.processEvents()


def _counter(action) -> list[bool]:
    fired: list[bool] = []
    action.triggered.connect(lambda *_: fired.append(True))
    return fired


def _save_macro(title: str) -> None:
    from descape import macro, macro_store

    step = macro.MacroStep("select_all", {})
    macro_store.save(macro.Macro(macro_store.new_name(title), title, macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), [step]))


def test_the_bound_key_opens_it_and_a_rebind_moves_it(window) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from descape import settings

    assert window.find_command_action.shortcut().toString() == "Ctrl+Shift+P"
    window.activateWindow()
    QApplication.setActiveWindow(window)
    QTest.keyClick(window.map_view, Qt.Key_P, Qt.ControlModifier | Qt.ShiftModifier)
    QApplication.processEvents()
    assert window._command_palette is not None and window._command_palette.isVisible()
    window._command_palette.hide()

    settings.set_keybind("help_find_command", "Ctrl+Alt+K")
    window.apply_keybind("help_find_command")
    assert window.find_command_action.shortcut().toString() == "Ctrl+Alt+K"
    QTest.keyClick(window.map_view, Qt.Key_P, Qt.ControlModifier | Qt.ShiftModifier)
    QApplication.processEvents()
    assert not window._command_palette.isVisible(), "the old key no longer opens it"
    QTest.keyClick(window.map_view, Qt.Key_K, Qt.ControlModifier | Qt.AltModifier)
    QApplication.processEvents()
    assert window._command_palette.isVisible()
    window._command_palette.hide()
    palette = _open(window)
    assert all(e.id != "help_find_command" for e in palette.visible_entries()), "it does not list itself"


def test_a_rebound_command_shows_and_is_found_by_its_new_key(window) -> None:
    from descape import settings

    settings.set_keybind("help_about", "Ctrl+Alt+J")
    window.apply_keybind("help_about")
    palette = _open(window)
    _type(palette, "ctrl+alt+j")
    first = palette.visible_entries()[0]
    assert first.id == "help_about" and first.keys == ("Ctrl+Alt+J",)
    assert first.path == "Help"


def test_enter_runs_the_selected_command_once_and_notes_it_recent(window) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    from descape import command_recents

    fired = _counter(window.perf_trace_action)
    palette = _open(window)
    _type(palette, "perf trace")
    assert palette.selected_entry().id == "help_perf_trace"
    _key(palette, Qt.Key_Return)
    assert not palette.isVisible()
    QApplication.processEvents()
    assert fired == [True]
    window.perf_trace_action.setChecked(False)
    assert command_recents.get() == ["help_perf_trace"]
    palette = _open(window)
    assert palette.visible_entries()[0].id == "help_perf_trace", "recents first on an empty query"


def test_a_click_runs_the_row_once(window) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    fired = _counter(window.perf_trace_action)
    palette = _open(window)
    _type(palette, "perf trace")
    rect = palette.list.visualItemRect(palette.list.item(0))
    QTest.mouseClick(palette.list.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    QApplication.processEvents()
    QApplication.processEvents()
    assert fired == [True]
    window.perf_trace_action.setChecked(False)


def test_selection_moves_and_clamps(window) -> None:
    from PyQt5.QtCore import Qt

    palette = _open(window)
    count = palette.list.count()
    assert count > 20
    _key(palette, Qt.Key_Up)
    assert palette.list.currentRow() == 0
    _key(palette, Qt.Key_Down)
    assert palette.list.currentRow() == 1
    for _ in range(count // 5 + 2):
        _key(palette, Qt.Key_PageDown)
    assert palette.list.currentRow() == count - 1


def test_a_locked_document_greys_edits_with_the_lock_reason_and_runs_nothing(window) -> None:
    from PyQt5.QtCore import Qt

    from descape import game_dataset, settings

    _blank(window, "Terrain")
    window.set_game_data(game_dataset.ROR)
    try:
        lock = window.game_data_lock_reason()
        assert lock
        before = (_history(window), window.edit_history.is_dirty)
        palette = _open(window)
        _type(palette, "mirror map")
        row = palette.selected_entry()
        assert row.id == "map_mirror" and not row.enabled and row.reason == lock
        _key(palette, Qt.Key_Return)
        assert palette.isVisible() and palette.footer.text() == lock
        _type(palette, "draw line")
        assert palette.selected_entry().reason == window.terrain_lock_reason()
        assert (_history(window), window.edit_history.is_dirty) == before
    finally:
        window.set_game_data(settings.GAME_DATA_DEFAULT)


def _fallbacks(window) -> list[str]:
    from descape import command_refusal

    return [e.id for e in window.palette_entries() if not e.enabled and e.reason == command_refusal.FALLBACK]


# Rows allowed to reach the "Not available right now" fallback, each with why. Starts empty.
FALLBACK_ALLOWED: dict[str, str] = {}


@pytest.mark.parametrize("state", ["no map", "view", "locked", "units"])
def test_no_greyed_row_falls_back_to_the_generic_reason(window, state: str) -> None:
    from descape import game_dataset, settings

    if state != "no map":
        _blank(window, "Units" if state == "units" else "View")
    if state == "locked":
        window.set_game_data(game_dataset.ROR)
    try:
        assert sorted(set(_fallbacks(window)) - set(FALLBACK_ALLOWED)) == []
    finally:
        window.set_game_data(settings.GAME_DATA_DEFAULT)


def test_a_tool_hidden_in_this_mode_is_greyed_with_its_mode(window) -> None:
    _blank(window, "Units")
    entry = next(e for e in window.palette_entries() if e.id == "tool_draw")
    assert not entry.enabled and entry.reason == "A Terrain mode tool: switch to Terrain mode first"
    assert entry.path == "Toolbar"
    moves = next(e for e in window.palette_entries() if e.id == "trigger_move_up")
    assert not moves.enabled and moves.reason == "Works in Triggers mode only"


def test_placeholder_rows_are_not_listed(window) -> None:
    from PyQt5.QtWidgets import QMenu

    from descape import command_refusal

    entries = window.palette_entries()
    placeholders = {
        action.text() for menu in window.menuBar().findChildren(QMenu) for action in menu.actions()
        if not command_refusal.is_command(action)
    }
    assert {"(No macros)", "(No scripts)", "(No addon commands)", "(No recent files)"} <= placeholders
    assert not placeholders & {e.label for e in entries}


def test_the_data_mod_menu_is_not_walked(window) -> None:
    from PyQt5.QtWidgets import QMenu

    menu = next(m for m in window.menuBar().findChildren(QMenu) if m.objectName() == "data_mod_menu")
    shown: list[bool] = []
    menu.aboutToShow.connect(lambda: shown.append(True))
    entries = window.palette_entries()
    assert shown == [] and not any("Data Mod" in e.path for e in entries)


def test_macros_scripts_and_addons_appear_once_and_an_addon_runs(window, tmp_path) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    from descape import addon_api, script_menu, scripting

    _save_macro("Corner Pond")
    root = scripting.script_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "tidy_up.py").write_text("pass\n")
    ran: list[bool] = []
    addon_api.ADDON_COMMANDS.register(addon_api.AddonCommand("spark", "Spark Plug", "tip", lambda editor: ran.append(True)))
    window._macro_any = True
    script_menu.sync_keybinds(window)

    macro_rows = [e for e in window.palette_entries() if e.label == "Corner Pond"]
    assert len(macro_rows) == 1 and macro_rows[0].path == "Tools > Macros"
    assert not macro_rows[0].enabled and macro_rows[0].reason, "no map: the macro's refusal"
    assert [e.path for e in window.palette_entries() if "tidy" in e.label.lower()] == ["Tools > Scripts"]

    _blank(window)
    palette = _open(window)
    _type(palette, "spark plug")
    row = palette.selected_entry()
    assert row.id == "addon_run_spark" and row.path == "Tools > Addons" and row.enabled, row
    assert sum(1 for e in palette.visible_entries() if e.id == "addon_run_spark") == 1
    _key(palette, Qt.Key_Return)
    QApplication.processEvents()
    assert ran == [True]


def test_two_recent_files_with_one_name_are_two_rows(window, tmp_path) -> None:
    import shutil

    from descape import settings
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    paths = []
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        paths.append(tmp_path / folder / "same.aoe2scenario")
        shutil.copy(BLANK_TEMPLATE_PATH, paths[-1])
        settings.add_recent_file(paths[-1])
    window._rebuild_recent_files_menu()
    rows = [e for e in window.palette_entries() if e.id.startswith("recent:")]
    assert sorted(e.id for e in rows) == sorted(f"recent:{p}" for p in paths)
    assert sorted(e.path for e in rows) == sorted(f"File > Open Recent ({p.parent})" for p in paths)


def test_esc_changes_nothing_and_returns_focus_to_the_map(window) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    _blank(window, "Terrain")
    window.draw_action.trigger()
    window.activateWindow()
    QApplication.setActiveWindow(window)
    window.map_view.setFocus()
    QApplication.processEvents()
    before = (_history(window), window.edit_history.is_dirty)
    palette = _open(window)
    assert palette.testAttribute(Qt.WA_NoMouseReplay), "a click outside never reaches the map"
    _type(palette, "save")
    _key(palette, Qt.Key_Escape)
    assert not palette.isVisible()
    assert (_history(window), window.edit_history.is_dirty) == before
    assert QApplication.focusWidget() is window.map_view
    geometry, frame = palette.geometry(), window.frameGeometry()
    assert frame.contains(geometry.topLeft()) and frame.contains(geometry.topRight())


def test_a_floating_fields_focus_and_typed_text_survive(tmp_path) -> None:
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtWidgets import QApplication

    window, box, _path = _window_on(tmp_path, "trigger message box")
    try:
        dock = _float_field_dock(window, "trigger message box")
        area = dock.screen().availableGeometry()
        dock.move(area.topLeft() + QPoint(20, 20))
        _type_into("trigger message box", box)
        typed, before = box.toPlainText(), _history(window)
        assert QApplication.focusWidget() is box
        window._show_find_command()
        palette = window._command_palette
        QApplication.processEvents()
        geometry = palette.geometry()
        assert dock.frameGeometry().contains(geometry.topLeft()), "placed over the window it opened from"
        _type(palette, "zzqx")
        _key(palette, Qt.Key_Escape)
        assert QApplication.focusWidget() is box and box.window() is dock
        assert box.toPlainText() == typed and _history(window) == before

        fired = _counter(window.perf_trace_action)
        focus_at_fire: list = []
        window.perf_trace_action.triggered.connect(lambda *_: focus_at_fire.append(QApplication.focusWidget()))
        window._show_find_command()
        _type(palette, "perf trace")
        _key(palette, Qt.Key_Return)
        QApplication.processEvents()
        assert fired == [True] and focus_at_fire == [box], "focus is back before the action fires"
        window.perf_trace_action.setChecked(False)

        dock.move(dock.x(), area.bottom() - 150)
        QApplication.processEvents()
        window._show_find_command()
        QApplication.processEvents()
        assert palette.list.count() > 1
        assert area.contains(palette.frameGeometry()), "a dock near the screen's foot keeps the popup on screen"
        _type(palette, "a")
        assert area.contains(palette.frameGeometry())
        _key(palette, Qt.Key_Escape)
    finally:
        if window._command_palette is not None:
            window._command_palette.hide()
        conftest.close_window(window)


def test_the_rows_are_built_while_the_focused_box_still_drives_edit(tmp_path) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    window, box, _path = _window_on(tmp_path, "trigger message box")
    try:
        _type_into("trigger message box", box)
        assert QApplication.focusWidget() is box and not window.edit_history.can_undo
        window._show_find_command()
        palette = window._command_palette
        undo = next(e for e in palette._entries if e.id == "edit_undo")
        assert undo.enabled, "Undo is the box's typing undo, as Edit shows it with the box focused"
        assert window._text_undo_box is None, "the popup itself has focus now"
        typed = box.toPlainText()
        _type(palette, "undo")
        assert palette.selected_entry().id == "edit_undo"
        _key(palette, Qt.Key_Return)
        QApplication.processEvents()
        assert box.toPlainText() != typed and not window.edit_history.can_undo, "the box's own undo ran"
    finally:
        if window._command_palette is not None:
            window._command_palette.hide()
        conftest.close_window(window)


def test_a_held_button_or_stroke_opens_nothing(window, monkeypatch) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    from descape import viewer_palette

    lines: list[str] = []
    monkeypatch.setattr(window, "_log_status", lambda message, **_kw: lines.append(message))
    monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.LeftButton))
    window._show_find_command()
    assert window._command_palette is None and lines == [viewer_palette.DRAG_REFUSAL]
    monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.NoButton))
    monkeypatch.setattr(window, "_stroke_in_progress", lambda: True)
    window._show_find_command()
    assert window._command_palette is None


def test_a_command_disabled_or_deleted_before_the_timer_does_not_fire(window, monkeypatch) -> None:
    from PyQt5.QtCore import QEvent
    from PyQt5.QtWidgets import QAction, QApplication

    lines: list[str] = []
    monkeypatch.setattr(window, "_log_status", lambda message, **_kw: lines.append(message))
    window.palette_entries()
    fired = _counter(window.about_action)
    assert window.run_palette_command("help_about")
    window.about_action.setEnabled(False)
    QApplication.processEvents()
    window.about_action.setEnabled(True)
    assert fired == [] and lines

    doomed = QAction("Doomed", window)
    window._palette_actions["menu:Test/Doomed"] = doomed
    assert window.run_palette_command("menu:Test/Doomed")
    doomed.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()
    assert "no longer available" in lines[-1]


@pytest.mark.test_map
def test_open_time_is_measured(window, capsys) -> None:
    from descape import addon_api

    for title in ("One", "Two"):
        _save_macro(title)
    addon_api.ADDON_COMMANDS.register(addon_api.AddonCommand("noop", "Noop", "tip", lambda editor: None))
    window.load_scenario(conftest.TEST_MAP_PATH)
    start = time.perf_counter()
    window.palette_entries()
    with capsys.disabled():
        print(f"\nFind Command open: {(time.perf_counter() - start) * 1000:.0f} ms")
