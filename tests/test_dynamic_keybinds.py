"""Settings > Keybinds rows per script and per addon command
(descape/dynamic_keybinds.py, descape/dynamic_key_actions.py).

The claims:

1. **A row's key runs it.** A bound script key runs the script as one history
   entry; an addon command's key evaluates its refusal first.
2. **Rows join every walk while live.** A built-in key taken by a script row
   is cleared and reported, as for any row; the window's keybind actions
   equal the rows.
3. **A parked binding is kept and silent.** A key saved for a script absent
   this launch survives, is reported by no clash, and is settled like any
   saved binding once the script returns.
4. **Sections.** Scripts and Addons rows sit under their titles on the
   Keybinds tab and the Keyboard and Mouse page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from descape import addon_api, addon_menu, addons, dynamic_keybinds, scripting, settings

import conftest

KEY = "Ctrl+Alt+F9"
_PAINT_ID = 2
PAINT = f"editor.set_terrain(0, 0, {_PAINT_ID})\n"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(settings.ENV_NO_ADDONS, raising=False)
    addon_api.ADDON_COMMANDS.reset()
    yield
    addon_api.ADDON_COMMANDS.reset()
    addons.clear_last_report()
    for name in [name for name in sys.modules if name.startswith(addons.MODULE_PREFIX)]:
        del sys.modules[name]


@pytest.fixture
def scripts(tmp_path) -> Path:
    root = scripting.script_root()  # conftest points it under tmp_path
    root.mkdir(parents=True, exist_ok=True)
    return root


def _script(root: Path, name: str, body: str = PAINT, confirm: bool = True) -> Path:
    path = root / f"{name}.py"
    path.write_text(body)
    if confirm:
        settings.add_confirmed_script(str(path.resolve()), scripting.content_digest(path.read_bytes()))
    return path


def _stored(tmp_path) -> dict:
    return yaml.safe_load((tmp_path / "config.yaml").read_text()).get("keybinds", {})


def _seed(tmp_path, keybinds: dict) -> None:
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"keybinds": keybinds}))


def _restart(monkeypatch):
    monkeypatch.setattr(settings, "_keybinds", None)
    monkeypatch.setattr(settings, "_dynamic_rows", None)


def _entry(name):
    return scripting.ScriptEntry(name, name, Path(f"{name}.py"))


def _press(window):
    window.activateWindow()
    QApplication.setActiveWindow(window)
    QApplication.processEvents()
    QTest.keyClick(window, Qt.Key_F9, Qt.ControlModifier | Qt.AltModifier)
    QApplication.processEvents()


# -- Qt-free: the rows and their clashes --------------------------------------


def test_rows_splice_after_their_folder_rows_and_leave_with_their_files() -> None:
    dynamic_keybinds.sync(dynamic_keybinds.SCRIPT_PREFIX, dynamic_keybinds.script_rows([_entry("a"), _entry("b")]), "Script")
    ids = [row[0] for row in settings.keybind_rows()]
    at = ids.index("script_open_folder")
    assert ids[at + 1:at + 3] == ["script_run_a", "script_run_b"]
    assert settings.get_action_label("script_run_b") == "Run Script: b"
    dynamic_keybinds.sync(dynamic_keybinds.SCRIPT_PREFIX, [], "Script")
    assert "script_run_a" not in {row[0] for row in settings.keybind_rows()}


def test_a_built_in_key_assigned_to_a_script_row_is_cleared_and_reported() -> None:
    dynamic_keybinds.sync(dynamic_keybinds.SCRIPT_PREFIX, dynamic_keybinds.script_rows([_entry("a")]), "Script")
    save = settings.get_keybind("file_save")
    assert settings.set_keybind("script_run_a", save) == ["file_save"]
    assert settings.get_keybind("file_save") == ""
    assert settings.keybind_holder(save) == "script_run_a"


def test_a_parked_binding_survives_unreported_and_is_reconciled_on_return(tmp_path, monkeypatch) -> None:
    _seed(tmp_path, {"script_run_gone": KEY})
    messages, cleared = dynamic_keybinds.sync(dynamic_keybinds.SCRIPT_PREFIX, [], "Script")
    assert (messages, cleared) == ([], [])
    # Another row takes the key while the script is away: nothing parked is reported or cleared.
    assert settings.set_keybind("file_open", KEY) == []
    assert _stored(tmp_path)["script_run_gone"] == KEY
    _restart(monkeypatch)
    rows = dynamic_keybinds.script_rows([_entry("gone")])
    messages, _cleared = dynamic_keybinds.sync(dynamic_keybinds.SCRIPT_PREFIX, rows, "Script")
    opener = settings.get_action_label("file_open")
    assert messages == [f'Script "gone": {KEY} is {opener}\'s, so its key was cleared']
    assert settings.get_keybind("script_run_gone") == "" and settings.get_keybind("file_open") == KEY


def test_a_returning_script_takes_a_default_key_and_loses_to_another_groups_row(tmp_path) -> None:
    save = settings.get_default_keybind("file_save")
    _seed(tmp_path, {"script_run_a": save, "addon_run_b": KEY, "script_run_c": KEY})
    command = addon_api.AddonCommand("b", "Bee", "tip", lambda editor: None)
    dynamic_keybinds.sync(dynamic_keybinds.ADDON_PREFIX, dynamic_keybinds.addon_rows([command]), "Addon command")
    rows = dynamic_keybinds.script_rows([_entry("a"), _entry("c")])
    messages, cleared = dynamic_keybinds.sync(dynamic_keybinds.SCRIPT_PREFIX, rows, "Script")
    assert cleared == ["file_save"] and settings.get_keybind("script_run_a") == save
    assert settings.get_keybind("addon_run_b") == KEY and settings.get_keybind("script_run_c") == ""
    assert messages[1] == f'Script "c": {KEY} is Addon: Bee\'s, so its key was cleared'


# -- the window ---------------------------------------------------------------

@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_a_bound_script_key_runs_it_as_one_history_entry(scripts, tmp_path) -> None:
    _script(scripts, "paint_corner")
    _seed(tmp_path, {"script_run_paint_corner": KEY})
    window = conftest.shown_terrain_window()
    try:
        assert set(window._keybind_actions) == {row[0] for row in settings.keybind_rows()}
        assert "script_run_paint_corner" in window._keybind_actions
        _press(window)
        [record] = window.edit_history.records
        assert record.label == 'Script "paint_corner"'
        assert window.scenario.map_manager.terrain[0].terrain_id == _PAINT_ID
    finally:
        conftest.close_window(window)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_a_script_dropped_in_gets_its_row_on_the_next_menu_open(scripts) -> None:
    window = conftest.blank_window()
    try:
        assert "script_run_late" not in window._keybind_actions
        _script(scripts, "late")
        window.scripts_menu.aboutToShow.emit()
        assert window._keybind_actions["script_run_late"].text() == "Run Script: late"
        (scripts / "late.py").unlink()
        window.scripts_menu.aboutToShow.emit()
        assert "script_run_late" not in window._keybind_actions
    finally:
        conftest.close_window(window)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_an_addon_key_checks_the_refusal_first(monkeypatch) -> None:
    ran: list = []
    command = addon_api.AddonCommand("nope", "Nope", "tip", lambda editor: ran.append(1), refusal=lambda editor: "not today")
    window = conftest.blank_window()
    try:
        addon_api.ADDON_COMMANDS.register(command)
        addon_menu.sync_keybinds(window)
        window._keybind_actions["addon_run_nope"].trigger()
        assert ran == [] and window.edit_history.records == []
        assert 'Addon "Nope" refused: not today' in window.status_log.toPlainText()
    finally:
        conftest.close_window(window)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_scripts_and_addons_rows_sit_under_their_section_titles(scripts) -> None:
    from descape import help_window
    from descape.settings_dialog import SettingsDialog

    _script(scripts, "pond")
    window = conftest.blank_window()
    try:
        addon_api.ADDON_COMMANDS.register(addon_api.AddonCommand("bee", "Bee", "tip", lambda editor: None))
        addon_menu.sync_keybinds(window)
        settings.set_keybind("script_run_pond", KEY)
        settings.set_keybind("addon_run_bee", "Ctrl+Alt+F10")
        text = help_window.keys_page_text()
        assert "| Run Script: pond |" in text[text.index("### Scripts"):].split("###", 2)[1]
        assert "| Addon: Bee |" in text[text.index("### Addons"):].split("###", 2)[1]
        dialog = SettingsDialog(window)
        try:
            titles = {header.text(): [aid for aid, _w in rows] for _d, header, rows in dialog._keybind_sections}
            assert titles["<b>Scripts</b>"] == ["script_open_folder", "script_run_pond"]
            assert titles["<b>Addons</b>"] == ["addon_open_folder", "addon_run_bee"]
        finally:
            dialog.close()
    finally:
        conftest.close_window(window)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_a_saved_addon_key_works_after_startup_loading(tmp_path, monkeypatch) -> None:
    root = tmp_path / "addons"
    root.mkdir()
    (root / "corner.py").write_text(
        "from descape.addon_api import ADDON_COMMANDS, AddonCommand\n"
        f"ADDON_COMMANDS.register(AddonCommand('corner', 'Corner', 'tip', lambda editor: editor.set_terrain(0, 0, {_PAINT_ID})))\n"
    )
    monkeypatch.setenv(addons.ENV_ADDON_PATH, str(root))
    monkeypatch.setattr(sys, "argv", ["descape"])
    monkeypatch.setattr(addon_menu, "_loaded", False)
    monkeypatch.setattr(addon_menu, "confirm_load", lambda _w, _p: True)
    _seed(tmp_path, {"addon_run_corner": KEY})
    window = conftest.blank_window()
    try:
        assert "addon_run_corner" not in window._keybind_actions  # nothing loaded at build
        addon_menu.load_startup(window)
        action = window._keybind_actions["addon_run_corner"]
        assert action.shortcut().toString() == KEY
        action.trigger()
        [record] = window.edit_history.records
        assert record.label == 'Addon "Corner"'
    finally:
        conftest.close_window(window)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
def test_with_scripts_off_a_script_key_stays_parked(scripts, tmp_path, monkeypatch) -> None:
    _script(scripts, "pond")
    save = settings.get_default_keybind("file_save")
    _seed(tmp_path, {"script_run_pond": save})
    monkeypatch.setenv(settings.ENV_NO_ADDONS, "1")
    window = conftest.blank_window()
    try:
        assert "script_run_pond" not in window._keybind_actions
        assert settings.get_keybind("file_save") == save and _stored(tmp_path)["script_run_pond"] == save
    finally:
        conftest.close_window(window)
