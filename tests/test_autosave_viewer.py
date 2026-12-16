"""ViewerWindow's autosave timer, tick and Saving tab -- the half of the
feature that needs a real window. descape/autosave.py's own slot/index
mechanics are tests/test_autosave.py (Qt-free, default tier).

SettingsDialog is constructed directly, never through
ViewerWindow._show_settings(), which exec_()s and would hang offscreen --
the same rule tests/test_elev_step_slider.py documents. Teardown goes
through conftest.close_window(), which mark_saved()s first so closeEvent's
discard prompt can't block forever.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from descape import autosave, settings

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

BLANK_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "golden_blank_120x120.aoe2scenario"


def _dirty(window) -> None:
    """A real terrain edit, so edit_history.is_dirty and the cursor both
    move -- the tick's first two gates read exactly those."""
    tiles = window.scenario.map_manager.terrain
    new_terrain = 15 if tiles[0].terrain_id == 2 else 2
    window.edit_history.apply("paint", tiles, lambda: setattr(tiles[0], "terrain_id", new_terrain))
    # What a real paint's own tail does; the "*" assertion below is only
    # meaningful against a title that was actually put in step first.
    window._update_title()


def _slots() -> list[Path]:
    return sorted(autosave.autosave_dir().glob(f"*{autosave.AUTOSAVE_SUFFIX}"))


def _window_on(tmp_path):
    # Its own subdirectory: tmp_path also holds the isolated config.yaml, and
    # the backup assertions below count what lands beside the scenario.
    map_dir = tmp_path / "maps"
    map_dir.mkdir()
    target = map_dir / "mymap.aoe2scenario"
    shutil.copyfile(BLANK_FIXTURE, target)
    window = conftest.blank_window(load=False)
    window.load_scenario(target)
    assert window.scenario is not None
    return window, target


def test_a_tick_on_a_clean_document_writes_nothing(tmp_path) -> None:
    window, _target = _window_on(tmp_path)
    try:
        window._autosave_tick()
        assert _slots() == []
    finally:
        conftest.close_window(window)


def test_a_tick_on_a_dirty_document_writes_a_slot_and_leaves_it_dirty(tmp_path) -> None:
    """The single most important assertion in this feature. An autosave is a
    recovery snapshot, not a save: clearing the dirty state would drop the
    title's "*" AND make _confirm_discard_changes() return True, so the user
    would close without a prompt and lose the work."""
    window, target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()

        assert len(_slots()) == 1
        assert window.edit_history.is_dirty
        assert window.windowTitle().startswith("*")
        assert target.stat().st_size == BLANK_FIXTURE.stat().st_size  # real file untouched
        assert "Autosaved to" in window.status_log.toPlainText()
    finally:
        conftest.close_window(window)


def test_a_second_tick_with_no_further_edit_writes_nothing(tmp_path) -> None:
    """The _autosaved_content gate: a document edited once and then left
    alone is dirty forever, and would otherwise re-serialize identical bytes
    every interval for the rest of the session."""
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()
        window.status_log.clear()
        window._autosave_tick()

        assert len(_slots()) == 1
        assert "Autosaved to" not in window.status_log.toPlainText()
    finally:
        conftest.close_window(window)


def test_a_ruler_only_cursor_move_does_not_count_as_a_change(tmp_path) -> None:
    """Ruler records move the history cursor but never the file, so a ruler
    add or its undo on a modified document must not re-serialize it."""
    from descape.ruler import Measurement

    def writes() -> int:
        # Slot names are per-second, so count the log lines, not the files.
        return window.status_log.toPlainText().count("Autosaved to")

    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()
        assert writes() == 1
        cursor = window.edit_history.cursor
        window.map_view._pinned_rulers.add(Measurement((1, 1), (5, 5)))
        window.map_view.clear_rulers()
        assert window.edit_history.cursor == cursor + 1, "the Clear rulers record was not pushed"
        window._autosave_tick()
        assert writes() == 1, "a ruler push re-serialized the file"
        window.undo()
        window._autosave_tick()
        assert writes() == 1, "a ruler undo re-serialized the file"
        _dirty(window)
        window._autosave_tick()
        assert writes() == 2
    finally:
        conftest.close_window(window)


def test_undo_then_a_different_edit_at_the_same_cursor_still_autosaves(tmp_path) -> None:
    """The gate keys on the document's content, not a cursor index: the
    replacement edit lands on the cursor the first autosave captured."""
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()
        window.undo()
        tiles = window.scenario.map_manager.terrain
        new_terrain = 15 if tiles[1].terrain_id == 2 else 2
        window.edit_history.apply("paint", tiles, lambda: setattr(tiles[1], "terrain_id", new_terrain))
        window._autosave_tick()
        assert window.status_log.toPlainText().count("Autosaved to") == 2
    finally:
        conftest.close_window(window)


def test_a_busy_tick_writes_nothing_and_arms_the_retry(tmp_path) -> None:
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._busy = True
        window._autosave_tick()

        assert _slots() == []
        assert window._autosave_retry_timer.isActive()
    finally:
        window._busy = False
        conftest.close_window(window)


def test_a_retry_that_saw_a_stroke_re_arms_instead_of_writing(tmp_path) -> None:
    """The settle rule. Without this the retry fires on the first clear
    tick, which can land exactly as the user begins the next stroke -- the
    mid-drag freeze the gates exist to avoid. Both retry behaviours pass
    every other assertion in this file, so this is the only one that pins
    it."""
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._busy = True
        window._autosave_tick()  # arms the retry, flags the stroke
        window._busy = False

        window._autosave_tick()  # the retry firing: clear, but a stroke was seen
        assert _slots() == []
        assert window._autosave_retry_timer.isActive()

        window._autosave_tick()  # the next one, after a clear window
        assert len(_slots()) == 1
    finally:
        conftest.close_window(window)


def test_a_tick_mid_stroke_writes_nothing(tmp_path) -> None:
    """Serializing between begin_stroke() and commit_stroke() would write a
    half-applied stroke."""
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        tiles = window.scenario.map_manager.terrain
        window.edit_history.begin_stroke(tiles[:1])
        window._autosave_tick()

        assert _slots() == []
        assert window._autosave_retry_timer.isActive()
    finally:
        window.edit_history.commit_stroke("paint", tiles[:1])
        conftest.close_window(window)


def test_a_successful_save_discards_that_documents_autosaves(tmp_path) -> None:
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()
        assert len(_slots()) == 1

        window.save()
        assert _slots() == []
        assert autosave.entries() == []
    finally:
        conftest.close_window(window)


def test_save_as_discards_the_untitled_slots_it_was_autosaved_under(tmp_path, monkeypatch) -> None:
    """Pins the captured-old-key rule: save_as() retargets scenario.path and
    clears _untitled BEFORE returning, so a freshly-computed key would name
    the new path, discard nothing, and leak the untitled slots into Recover
    under a stale "Untitled" label -- while still looking green."""
    from PyQt5.QtWidgets import QFileDialog

    dest = tmp_path / "named.aoe2scenario"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(dest), "")),
    )

    window = conftest.blank_window(load=False)
    try:
        window.load_scenario(BLANK_FIXTURE, untitled=True)
        assert window._untitled
        _dirty(window)
        window._autosave_tick()
        assert len(_slots()) == 1

        window.save_as()

        assert not window._untitled
        assert _slots() == []
        assert autosave.entries() == []
    finally:
        conftest.close_window(window)


def test_an_autosave_whose_slot_cannot_be_computed_logs_a_failure(tmp_path, monkeypatch) -> None:
    """Swallowed to a log line like any other autosave failure, never raised
    out of a timer slot into sys.excepthook."""
    def _raise(*args, **kwargs):
        raise RuntimeError("Symlink loop from 'x'")

    real_slot_path = autosave.slot_path
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        monkeypatch.setattr(autosave, "slot_path", _raise)
        window._autosave_tick()
        assert "Autosave failed: RuntimeError" in window.status_log.toPlainText()
        assert _slots() == []
    finally:
        # Not monkeypatch.undo(), which would also drop conftest's autouse isolation patches.
        monkeypatch.setattr(autosave, "slot_path", real_slot_path)
        conftest.close_window(window)


@conftest.requires_symlinks
def test_save_as_starts_beside_a_looped_source_unresolved(tmp_path) -> None:
    loop_a, loop_b = tmp_path / "loop-a", tmp_path / "loop-b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    window, target = _window_on(tmp_path)
    try:
        window.scenario.path = loop_a / target.name
        assert window._save_as_start_path() == str(loop_a / target.name)
    finally:
        window.scenario.path = target
        conftest.close_window(window)


@pytest.mark.parametrize("action", ["save", "save_as"])
@pytest.mark.parametrize("backups_enabled", [True, False])
def test_the_backups_switch_gates_the_bak_and_orig_pair(tmp_path, monkeypatch, backups_enabled: bool, action) -> None:
    """Guards the shipped, already-verified backup path in both directions:
    a one-way assertion would pass on a save() that simply stopped writing
    backups at all. save_as overwrites the open file, so it has one to back up."""
    from PyQt5.QtWidgets import QFileDialog

    settings.set_backups_enabled(backups_enabled)
    window, target = _window_on(tmp_path)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    try:
        _dirty(window)
        getattr(window, action)()

        produced = sorted(p.suffix for p in target.parent.iterdir() if p != target)
        assert (produced != []) is backups_enabled, produced
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("profile", [("compatdata", "813780", "pfx"), ("Games", "Age of Empires 2 DE", "0")])
@pytest.mark.parametrize("action", ["save", "save_as"])
def test_a_save_into_the_game_profile_always_backs_up(tmp_path, monkeypatch, profile, action) -> None:
    """With the switch off, the game's own scenario folder still gets .bak/.orig;
    the switch-off cases above are the outside-the-profile half."""
    from PyQt5.QtWidgets import QFileDialog

    settings.set_backups_enabled(False)
    profile_dir = tmp_path.joinpath(*profile, "scenario")
    profile_dir.mkdir(parents=True)
    target = profile_dir / "mymap.aoe2scenario"
    shutil.copyfile(BLANK_FIXTURE, target)
    window = conftest.blank_window(load=False)
    try:
        if action == "save":
            window.load_scenario(target)
        else:
            window.load_scenario(_copy_elsewhere(tmp_path))
            monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
        _dirty(window)
        getattr(window, action)()

        assert sorted(p.name for p in profile_dir.iterdir()) == [
            "mymap.aoe2scenario", "mymap.aoe2scenario.bak", "mymap.aoe2scenario.orig"
        ]
    finally:
        conftest.close_window(window)


def _copy_elsewhere(tmp_path) -> Path:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    source = elsewhere / "mymap.aoe2scenario"
    shutil.copyfile(BLANK_FIXTURE, source)
    return source


def test_the_saving_tab_controls_persist_and_re_arm_the_timer(tmp_path) -> None:
    from descape.settings_dialog import SettingsDialog

    window = conftest.blank_window(load=False)
    dialog = SettingsDialog(window)
    try:
        dialog.autosave_interval_combo.setCurrentIndex(
            settings.AUTOSAVE_INTERVAL_CHOICES.index(15)
        )
        assert settings.get_autosave_interval_min() == 15
        assert window._autosave_timer.interval() == 15 * 60 * 1000

        dialog.autosave_interval_combo.setCurrentIndex(settings.AUTOSAVE_INTERVAL_CHOICES.index(1))
        assert "Autosave interval: 1 min" in window.status_log.toPlainText()
        assert window._autosave_timer.interval() == 60 * 1000

        dialog.autosave_enabled_check.setChecked(False)
        assert settings.get_autosave_enabled() is False
        assert not window._autosave_timer.isActive()

        dialog.autosave_retention_combo.setCurrentIndex(
            settings.AUTOSAVE_RETENTION_CHOICES.index(10)
        )
        assert settings.get_autosave_retention() == 10
        dialog.autosave_location_combo.setCurrentIndex(1)
        assert settings.get_autosave_location() == "sidecar"
        dialog.backups_enabled_check.setChecked(False)
        assert settings.get_backups_enabled() is False
    finally:
        dialog.close()
        conftest.close_window(window)


# -- GH #127: a custom autosave folder ---------------------------------------


def _pick_folder(monkeypatch, folder: Path) -> None:
    from PyQt5.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(folder))


def _custom_slots(folder: Path) -> list[Path]:
    return sorted(folder.glob(f"*{autosave.AUTOSAVE_SUFFIX}"))


def test_browse_persists_the_folder_and_the_next_tick_writes_there(tmp_path, monkeypatch) -> None:
    from descape.settings_dialog import SettingsDialog

    custom = tmp_path / "custom"
    custom.mkdir()
    window, _target = _window_on(tmp_path)
    dialog = SettingsDialog(window)
    try:
        assert dialog.autosave_location_combo.itemText(0) == "In the autosave folder"
        assert dialog.autosave_dir_edit.text() == ""
        assert dialog.autosave_dir_edit.placeholderText() == f"{autosave.autosave_dir()} (default)"
        _pick_folder(monkeypatch, custom)
        dialog.autosave_dir_browse_button.click()
        assert settings.get_autosave_dir() == str(custom)
        assert dialog.autosave_dir_edit.text() == str(custom)
        assert f"Autosave folder: {custom}" in window.status_log.toPlainText()

        _dirty(window)
        window._autosave_tick()
        assert len(_custom_slots(custom)) == 1
        assert _slots() == []
        assert [e.path for e in autosave.entries()] == _custom_slots(custom)

        dialog.autosave_dir_default_button.click()
        assert settings.get_autosave_dir() == ""
        assert dialog.autosave_dir_edit.text() == ""
    finally:
        dialog.close()
        conftest.close_window(window)


def test_after_use_default_the_next_tick_writes_to_the_config_folder_and_recover_lists_both_folders(
    tmp_path, monkeypatch
) -> None:
    """GH #127, after Browse then Use Default.

    Pass conditions:
    - a tick with the custom folder set writes one slot there and none in the config folder;
    - after Use Default, the next tick (after a fresh edit) writes one slot in the config
      folder (autosave.autosave_dir()) and leaves the custom folder at one;
    - File > Recover from Autosave lists exactly those two slots, one from each folder.
    """
    from PyQt5.QtCore import Qt

    from descape.settings_dialog import SettingsDialog

    custom = tmp_path / "custom"
    custom.mkdir()
    window, _target = _window_on(tmp_path)
    dialog = SettingsDialog(window)
    try:
        _pick_folder(monkeypatch, custom)
        dialog.autosave_dir_browse_button.click()
        _dirty(window)
        window._autosave_tick()
        assert len(_custom_slots(custom)) == 1
        assert _slots() == []

        dialog.autosave_dir_default_button.click()
        assert settings.get_autosave_dir() == ""
        _dirty(window)
        window._autosave_tick()
        assert len(_slots()) == 1
        assert _slots()[0].parent == autosave.autosave_dir() == tmp_path / autosave.AUTOSAVE_DIRNAME
        assert len(_custom_slots(custom)) == 1

        window.show_recover_autosave()
        tree = window._recover_dialog.tree
        listed = {tree.topLevelItem(i).data(0, Qt.UserRole).path for i in range(tree.topLevelItemCount())}
        assert tree.topLevelItemCount() == 2
        assert listed == {*_custom_slots(custom), *_slots()}
    finally:
        dialog.close()
        conftest.close_window(window)


def test_a_subscribed_pick_is_refused_and_leaves_the_setting(tmp_path, monkeypatch) -> None:
    from descape.settings_dialog import SettingsDialog
    from descape.viewer_common import status_color
    from descape.viewer_dialogs import label_ink

    subscribed = tmp_path / "mods" / "subscribed" / "12345"
    subscribed.mkdir(parents=True)
    window = conftest.blank_window(load=False)
    dialog = SettingsDialog(window)
    try:
        _pick_folder(monkeypatch, subscribed)
        dialog.autosave_dir_browse_button.click()
        assert settings.get_autosave_dir() == ""
        assert not (tmp_path / "config.yaml").exists() or "autosave_dir" not in (tmp_path / "config.yaml").read_text()
        assert "mods/subscribed/" in dialog.autosave_dir_status_label.text()
        assert label_ink(dialog.autosave_dir_status_label) == status_color(False, on_tab_page=True)
        assert "Autosave folder refused" in window.status_log.toPlainText()
    finally:
        dialog.close()
        conftest.close_window(window)


def test_a_deleted_custom_folder_falls_back_and_is_not_recreated(tmp_path) -> None:
    custom = tmp_path / "usb-stick"
    custom.mkdir()
    settings.set_autosave_dir(str(custom))
    custom.rmdir()
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()
        assert len(_slots()) == 1
        assert not custom.exists()
        assert (
            f"Autosave folder {custom} can't hold autosaves: it was not found; wrote to the default folder"
            in window.status_log.toPlainText()
        )
    finally:
        conftest.close_window(window)


def _fallback_lines(window) -> list[str]:
    return [line for line in window.status_log.toPlainText().splitlines() if "wrote to the default folder" in line]


def _autosaved_count(window) -> int:
    # Not len(_slots()): two ticks in one second share a slot name.
    return window.status_log.toPlainText().count("Autosaved to ")


@conftest.requires_symlinks
def test_a_custom_folder_relinked_into_mods_subscribed_names_that_reason(tmp_path) -> None:
    """Refused at tick time, not missing: the line says why."""
    custom = tmp_path / "usb-stick"
    custom.mkdir()
    settings.set_autosave_dir(str(custom))
    subscribed = tmp_path / "mods" / "subscribed" / "12345"
    subscribed.mkdir(parents=True)
    custom.rmdir()
    custom.symlink_to(subscribed, target_is_directory=True)
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()
        assert len(_slots()) == 1
        assert list(subscribed.iterdir()) == []
        lines = _fallback_lines(window)
        assert len(lines) == 1
        assert "(mods/subscribed/) folder" in lines[0]
        assert "not found" not in lines[0]
    finally:
        conftest.close_window(window)


def test_the_fallback_line_is_logged_once_while_the_folder_stays_refused(tmp_path) -> None:
    custom = tmp_path / "usb-stick"
    custom.mkdir()
    settings.set_autosave_dir(str(custom))
    custom.rmdir()
    window, _target = _window_on(tmp_path)
    try:
        for _ in range(2):
            _dirty(window)
            window._autosave_tick()
        assert _autosaved_count(window) == 2  # both ticks wrote, so the second had its chance to log
        assert len(_fallback_lines(window)) == 1
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("kind", ["subscribed", "not_text"])
def test_a_saved_folder_refused_at_startup_is_logged_on_the_first_autosave(tmp_path, kind) -> None:
    """After a restart get_autosave_dir() reads a refused value as "", so the
    reason has to come from settings.get_autosave_dir_refusal()."""
    subscribed = tmp_path / "mods" / "subscribed" / "12345"
    subscribed.mkdir(parents=True)
    raw = {"subscribed": f"'{subscribed}'", "not_text": "42"}[kind]
    (tmp_path / "config.yaml").write_text(f"autosave_dir: {raw}\n")  # before anything reads it
    window, _target = _window_on(tmp_path)
    try:
        assert settings.get_autosave_dir() == ""
        for _ in range(2):
            _dirty(window)
            window._autosave_tick()
        assert _autosaved_count(window) == 2
        assert _slots()  # into the default folder
        lines = _fallback_lines(window)
        assert len(lines) == 1
        expected = {"subscribed": f"Autosave folder {subscribed} can't hold autosaves: it is in a subscribed-mods"
                                  " (mods/subscribed/) folder",
                    "not_text": "Autosave folder 42 can't hold autosaves: the saved value is not a folder path"}[kind]
        assert expected in lines[0]
    finally:
        conftest.close_window(window)


def test_a_disabled_autosave_tick_writes_nothing(tmp_path) -> None:
    window, _target = _window_on(tmp_path)
    try:
        settings.set_autosave_enabled(False)
        _dirty(window)
        window._autosave_tick()
        assert _slots() == []
    finally:
        conftest.close_window(window)


def test_the_recover_dialog_lists_a_slot_and_opens_it_untitled(tmp_path) -> None:
    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()

        window.show_recover_autosave()
        dialog = window._recover_dialog
        assert dialog.tree.topLevelItemCount() == 1

        entry = dialog.selected_entry()
        window.edit_history.mark_saved()  # so _confirm_discard_changes() doesn't prompt
        window._open_autosave_entry(entry)

        assert window._untitled
        assert window.scenario is not None
    finally:
        conftest.close_window(window)


def _recover_dialog_with_no_map_open(tmp_path):
    """One autosaved slot, the map closed, and File > Recover opened through
    its own action. Returns (window, target, dialog)."""
    from descape.autosave_dialog import RecoverAutosaveDialog

    window, target = _window_on(tmp_path)
    _dirty(window)
    window._autosave_tick()
    window.edit_history.mark_saved()  # before any assert: a dirty window's close() prompts
    assert len(_slots()) == 1
    window.close_scenario()
    assert window.scenario is None
    assert window.recover_autosave_action.isEnabled()
    window.recover_autosave_action.trigger()
    dialog = window.findChild(RecoverAutosaveDialog)
    assert dialog is not None and dialog.isVisible()
    return window, target, dialog


def test_the_recover_dialog_shows_its_columns_and_opens_with_no_map_open(tmp_path) -> None:
    """GH #97: Original is the source path, Saved at the slot's local time,
    and Open works with nothing loaded."""
    import time

    window, target, dialog = _recover_dialog_with_no_map_open(tmp_path)
    try:
        header = dialog.tree.headerItem()
        assert [header.text(c) for c in range(3)] == ["Original", "Saved at", "Size"]
        row = dialog.tree.topLevelItem(0)
        entry = dialog.selected_entry()
        assert row.text(0) == str(target)
        assert row.text(1) == time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(entry.saved_at))

        dialog.open_button.click()
        assert window.scenario is not None
        assert window._untitled
        assert not dialog.isVisible()
    finally:
        conftest.close_window(window)


def test_delete_in_the_recover_dialog_removes_the_slot_and_disables_the_buttons(tmp_path) -> None:
    window, _target, dialog = _recover_dialog_with_no_map_open(tmp_path)
    try:
        dialog.delete_button.click()
        assert dialog.tree.topLevelItemCount() == 0
        assert _slots() == []
        assert not dialog.delete_button.isEnabled()
        assert not dialog.open_button.isEnabled()
    finally:
        conftest.close_window(window)


def test_the_tick_writes_what_a_real_save_would(tmp_path) -> None:
    """Byte-identity against a write built from the same edit models, not
    from a hand-listed set: the tick is a third write call site that has to
    stay in lockstep with save()/save_as() forever, and the original plan's
    tick call already omitted messages= once, which would have silently
    dropped every Messages-mode edit."""
    from descape.scenario_write import write_scenario

    window, _target = _window_on(tmp_path)
    try:
        _dirty(window)
        window._autosave_tick()
        slot, = _slots()

        reference = tmp_path / "reference.aoe2scenario"
        write_scenario(window.scenario, reference, backup=False, **window._edit_model_kwargs())

        assert slot.read_bytes() == reference.read_bytes()
    finally:
        conftest.close_window(window)


def test_every_write_scenario_edit_model_reaches_the_tick(tmp_path) -> None:
    """The lockstep guard, reflectively: a new edit-model parameter added to
    write_scenario() and wired into save() but not here fails this, rather
    than silently shipping a tick that drops that whole domain's edits."""
    import inspect

    from descape.scenario_write import write_scenario

    window = conftest.blank_window(load=False)
    try:
        params = set(inspect.signature(write_scenario).parameters) - {"scenario", "out_path", "backup"}
        assert params == set(window._edit_model_kwargs())
    finally:
        conftest.close_window(window)


def test_an_autosave_round_trips_a_messages_mode_edit(tmp_path) -> None:
    """The concrete failure the lockstep guard above prevents. A generic
    byte-identity assertion alone would not have caught the original
    omission: both sides would have omitted messages=."""
    from descape.messages_fields import MESSAGE_FIELDS
    from descape.scenario_io import load_map_and_units

    window, _target = _window_on(tmp_path)
    try:
        spec = MESSAGE_FIELDS[0]
        window.set_message_field(spec.field_id, "autosaved instructions")
        window._autosave_tick()
        slot, = _slots()

        recovered = load_map_and_units(slot)
        assert "autosaved instructions" in str(
            recovered._scenario.sections["Messages"].retriever_map[spec.retriever].data
        )
    finally:
        conftest.close_window(window)
