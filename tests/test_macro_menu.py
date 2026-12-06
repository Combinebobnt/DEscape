"""Macro recording (GH #321): the Tools menu's macro rows, the save prompt, the
stop hooks and Manage Macros (descape/macro_menu.py,
descape/macro_dialogs.py). Dialogs are answered by patching their `ask()` /
QMessageBox, never shown."""

from __future__ import annotations

import os

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QCloseEvent
from PyQt5.QtWidgets import QDialogButtonBox, QFileDialog, QInputDialog, QMessageBox

from descape import macro, macro_dialogs, macro_menu, macro_store
from tests.conftest import close_window, terrain_edit_window

WATER = 1


@pytest.fixture(autouse=True)
def _macro_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(macro_store.ENV_MACRO_PATH, str(tmp_path / "macros"))


@pytest.fixture
def window():
    w = terrain_edit_window()
    w.reset_tool_options_to({**w.tool_option_values(), "paint_trees": False, "paint_eye_candy": False})
    yield w
    w._macro_recorder.stop()
    close_window(w)


def _answer(monkeypatch, *choices, title=""):
    """The save prompt answers `choices` in turn, with `title` typed."""
    answers = iter(choices)

    def ask(dialog):
        dialog.title_edit.setText(title)
        return next(answers)

    monkeypatch.setattr(macro_dialogs.SaveMacroDialog, "ask", ask)


def _record_draw(window, tile=(20, 20)):
    window.macro_record_action.trigger()
    assert window._macro_recorder.is_recording
    window.draw_action.setChecked(True)
    window.terrain_panel.set_terrain(WATER)
    window.on_edit_stroke_start()
    window.on_edit_stroke_tiles([tile], Qt.NoModifier)
    window.on_edit_stroke_end()


def _row_texts(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def test_the_tools_menu_holds_the_rows_between_analysis_and_scripts(window) -> None:
    tools = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Tools")
    texts = _row_texts(tools)
    at = texts.index("Map &Analysis…")
    assert texts[at + 1 : at + 6] == ["Re&cord Macro", "Run Macro &Here", "Macro &Orientation", "&Macros", "Ma&nage Macros…"]
    assert texts[at + 6] == "&Scripts"
    assert window.macro_record_action.isCheckable()


def test_stopping_saves_the_recording_and_makes_it_current(window, monkeypatch) -> None:
    assert not window.macro_run_action.isEnabled()  # no macro saved yet
    _record_draw(window)
    assert not window.macro_status_label.isHidden()
    assert window.macro_status_label.text() == "Recording macro: 1 step"
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.SAVE)
    window.macro_record_action.trigger()
    assert not window._macro_recorder.is_recording
    assert not window.macro_record_action.isChecked()
    macros, failures = macro_store.load_all()
    assert failures == [] and [m.title for m in macros] == ["Macro 1"]
    assert window._macro_current == macros[0].name
    assert window.macro_run_action.isEnabled()


def test_a_taken_title_replaces_into_the_same_file_only_on_yes(window, monkeypatch) -> None:
    _record_draw(window)
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.SAVE, title="Hill")
    window.macro_record_action.trigger()
    (first,) = macro_store.load_all()[0]
    _record_draw(window, (25, 25))
    replies = iter([QMessageBox.No, QMessageBox.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: next(replies))
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.SAVE, macro_dialogs.SaveMacroDialog.SAVE, title=" hill ")
    window.macro_record_action.trigger()
    (replaced,) = macro_store.load_all()[0]
    assert replaced.name == first.name and replaced.title == "hill"
    assert replaced.steps != first.steps


def test_a_failed_save_asks_again_with_the_typed_title_and_anchor(window, monkeypatch) -> None:
    _record_draw(window)
    seen = []

    def ask(dialog):
        seen.append((dialog.title_edit.text(), dialog.anchor()))
        if len(seen) == 1:
            dialog.title_edit.setText("Mine")
            dialog.anchor_combo.setCurrentIndex(dialog.anchor_combo.findData(macro.ANCHOR_RECORDED))
        return macro_dialogs.SaveMacroDialog.SAVE

    def refuse_once(saved, _real=macro_store.save):
        if len(seen) == 1:
            raise macro_store.MacroStoreError("disk full")
        return _real(saved)

    monkeypatch.setattr(macro_dialogs.SaveMacroDialog, "ask", ask)
    monkeypatch.setattr(macro_store, "save", refuse_once)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    window.macro_record_action.trigger()
    assert seen == [("Macro 1", macro.ANCHOR_CURSOR), ("Mine", macro.ANCHOR_RECORDED)]
    ((saved,), _failures) = macro_store.load_all()
    assert (saved.title, saved.anchor) == ("Mine", macro.ANCHOR_RECORDED)


def test_discard_and_an_empty_recording_save_nothing(window, monkeypatch) -> None:
    monkeypatch.setattr(macro_dialogs.SaveMacroDialog, "ask", lambda _d: pytest.fail("no prompt for an empty recording"))
    window.macro_record_action.trigger()
    window.macro_record_action.trigger()
    _record_draw(window)
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.DISCARD)
    window.macro_record_action.trigger()
    assert macro_store.load_all() == ([], [])


def test_closing_the_map_stops_the_recording_with_its_prompt(window, monkeypatch) -> None:
    _record_draw(window)
    prompts = []
    monkeypatch.setattr(macro_dialogs, "prompt_save", lambda _w, rec, cancellable=False: prompts.append((rec, cancellable)) or True)
    window.edit_history.mark_saved()
    window.close_scenario()
    assert not window._macro_recorder.is_recording
    assert [(len(rec.steps), cancellable) for rec, cancellable in prompts] == [(1, False)]


def test_opening_a_map_stops_the_recording_with_one_prompt(window, monkeypatch) -> None:
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    _record_draw(window)
    prompts = []
    monkeypatch.setattr(macro_dialogs, "prompt_save", lambda _w, rec, cancellable=False: prompts.append((rec, cancellable)) or True)
    window.edit_history.mark_saved()
    window.load_scenario(BLANK_TEMPLATE_PATH)
    assert not window._macro_recorder.is_recording
    assert [(len(rec.steps), cancellable) for rec, cancellable in prompts] == [(1, False)]


def test_a_game_data_switch_prompts_once_the_map_is_redrawn(window, monkeypatch) -> None:
    _record_draw(window)
    order = []
    refresh = type(window).refresh_map
    monkeypatch.setattr(type(window), "refresh_map", lambda self: order.append("map") or refresh(self))
    prompt = lambda _w, rec, cancellable=False: order.append(("prompt", len(rec.steps), cancellable))  # noqa: E731
    monkeypatch.setattr(macro_dialogs, "prompt_save", prompt)
    window._refresh_game_assets()
    assert order == ["map", ("prompt", 1, False)] and not window._macro_recorder.is_recording


def test_record_macro_again_can_be_cancelled(window, monkeypatch) -> None:
    _record_draw(window)
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.CANCEL)
    window.macro_record_action.trigger()
    assert window._macro_recorder.is_recording and window.macro_record_action.isChecked()
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.SAVE, title="Kept")
    window.macro_record_action.trigger()
    assert not window._macro_recorder.is_recording
    assert [m.title for m in macro_store.load_all()[0]] == ["Kept"]


def test_escape_on_a_prompt_that_cannot_cancel_confirms_the_discard(window, monkeypatch) -> None:
    recording = _recording(window)
    escaped = macro_dialogs.SaveMacroDialog.ESCAPED
    for cancellable, choice in ((False, escaped), (True, macro_dialogs.SaveMacroDialog.CANCEL)):
        dialog = macro_dialogs.SaveMacroDialog(window, recording, "Macro 1", cancellable)
        dialog.reject()
        assert dialog.choice == choice
        dialog.deleteLater()
    # Each button's choice, the real dialog rather than a patched ask().
    sd = macro_dialogs.SaveMacroDialog
    for cancellable in (False, True):
        expected = {"&Save": sd.SAVE, "&Discard": sd.DISCARD} | ({"Cancel": sd.CANCEL} if cancellable else {})
        got = {}
        for text in expected:
            dialog = sd(window, recording, "Macro 1", cancellable)
            box = dialog.findChild(QDialogButtonBox)
            [button] = [b for b in box.buttons() if b.text() == text]
            button.click()
            got[text] = dialog.choice
            dialog.deleteLater()
        assert got == expected and len(box.buttons()) == len(expected)
    _answer(monkeypatch, escaped, escaped)
    replies = iter((QMessageBox.No, QMessageBox.Discard))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: next(replies))
    assert macro_dialogs.prompt_save(window, recording)
    assert next(replies, None) is None and macro_store.load_all() == ([], [])


def test_a_run_that_selects_leaves_the_macro_rows_enabled(window) -> None:
    window.macro_record_action.trigger()
    window._on_region_gesture((5, 5, 10, 10))
    mac = _save("Select", window.stop_macro_recording(), anchor=macro.ANCHOR_RECORDED)
    macro_dialogs.set_current(window, mac.name)
    window.on_region_selected(None)
    assert not window.run_macro(mac).refused
    assert window._region == (5, 5, 10, 10)
    assert window.macro_run_action.isEnabled() and window.macro_record_action.isEnabled()
    assert window.macro_manage_action.isEnabled()


def test_a_file_run_from_its_row_enables_run_macro_here(window, monkeypatch) -> None:
    """A macro file copied into an empty folder counts as saved from its first run."""
    recording = _recording(window)
    assert not window._macro_any
    mac = _save("Copied", recording)
    monkeypatch.setattr(type(window), "run_macro", lambda self, m, anchor_tile=None: None)
    macro_menu._run_row(window, mac)
    assert window._macro_any and window.macro_run_action.isEnabled()


def test_a_failed_delete_keeps_the_macro_current(window, monkeypatch) -> None:
    mac = _save("Stuck", _recording(window))
    macro_dialogs.set_current(window, mac.name)

    def refuse(_name, *_a, **_k):
        raise macro_store.MacroStoreError("read-only folder")

    monkeypatch.setattr(macro_store, "delete", refuse)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    dialog = macro_dialogs.ManageMacrosDialog(window)
    try:
        dialog._delete()
        assert warnings == ["read-only folder"] and window._macro_current == mac.name
    finally:
        dialog.deleteLater()


class _Reached(Exception):
    pass


_GATED = {
    "save": lambda w: w.save(),
    "save_as": lambda w: w.save_as(),
    "open": lambda w: w.load_scenario(__import__("descape.scenario_io").scenario_io.BLANK_TEMPLATE_PATH),
    "undo": lambda w: w.undo(),
    "redo": lambda w: w.redo(),
    "history_jump": lambda w: w._history_jump(0),
    "data_mod_swap": lambda w: w.data_mod_menu._swap(None, None),
}


@pytest.mark.parametrize("entry", sorted(_GATED))
def test_a_replay_gates_each_entry_point(window, monkeypatch, entry) -> None:
    """While a run replays, nothing else may save, open, move the history or swap game data."""
    for _ in range(2):
        _record_draw(window, tile=(30 + len(window.edit_history.records), 30))
        window._macro_recorder.stop()
        window.macro_record_action.setChecked(False)
    window.undo()
    reached = []

    def reach(name):
        # Raises so an ungated entry stops here rather than blocking offscreen on a dialog further on.
        def stop(*_a, **_k):
            reached.append(name)
            raise _Reached

        return stop

    names = ("_commit_focused_field", "macro_stop_and_prompt", "_move_history")
    originals = {name: getattr(type(window), name) for name in names}
    for name in names:
        monkeypatch.setattr(type(window), name, reach(name))
    monkeypatch.setattr(window.data_mod_menu, "_set_effective", reach("_set_effective"))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", reach("dialog"))
    scenario, cursor = window.scenario, window.edit_history.cursor
    window._replaying = True
    try:
        _GATED[entry](window)
    except _Reached:
        pass
    finally:
        # The fixture's close_window() commits the focused field: the real methods again.
        for name, original in originals.items():
            monkeypatch.setattr(type(window), name, original)
        window._replaying = False
        window.data_mod_menu._apply_timer.stop()
        window.data_mod_menu._pending = None
    assert reached == [] and window.scenario is scenario and window.edit_history.cursor == cursor


def test_quitting_while_recording_can_be_cancelled(window, monkeypatch) -> None:
    _record_draw(window)
    window.edit_history.mark_saved()
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.CANCEL)
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted()
    assert window._macro_recorder.is_recording and window._macro_recorder.step_count == 1
    _answer(monkeypatch, macro_dialogs.SaveMacroDialog.SAVE)
    event = QCloseEvent()
    window.closeEvent(event)
    assert event.isAccepted()
    assert not window._macro_recorder.is_recording
    assert len(macro_store.load_all()[0]) == 1


def _save(title, recording, anchor=macro.ANCHOR_CURSOR, game=None):
    mac = macro.Macro(
        macro_store.new_name(title), title, anchor, game or recording.game, recording.legacy, recording.map_size,
        recording.steps,
    )
    macro_store.save(mac)
    return mac


def _recording(window):
    _record_draw(window)
    return window.stop_macro_recording()


def test_rows_grey_out_with_the_reason_and_escape_ampersands(window) -> None:
    recording = _recording(window)
    _save("Fish & chips", recording)
    _save("Other game", recording, game="ror")
    macro_menu.refresh_rows(window)
    rows = {a.text(): a for a in window.macros_menu.actions()}
    assert rows["Fish && chips"].isEnabled()
    other = rows["Other game"]
    assert not other.isEnabled()
    assert "unavailable:" in other.toolTip()


def test_an_empty_folder_shows_a_placeholder_and_a_bad_file_a_summary(window) -> None:
    macro_menu.refresh_rows(window)
    assert _row_texts(window.macros_menu) == ["(No macros)"]
    root = macro_store.macro_root()
    root.mkdir(parents=True)
    (root / "broken.json").write_text("{", encoding="utf-8")
    macro_menu.refresh_rows(window)
    assert _row_texts(window.macros_menu) == ["(No macros)", "1 macro file could not be read"]


def test_run_macro_here_runs_the_current_else_the_newest(window, monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(type(window), "run_macro", lambda self, mac, anchor_tile=None: ran.append(mac.title))
    macro_menu.run_current(window)
    assert ran == []
    recording = _recording(window)
    older = _save("A old", recording)
    newer = _save("B new", recording)
    root = macro_store.macro_root()
    # Newest by write time, which here sorts last by name and is not the first file listed.
    os.utime(root / f"{older.name}{macro_store.SUFFIX}", ns=(1_000_000_000_000_000_000,) * 2)
    os.utime(root / f"{newer.name}{macro_store.SUFFIX}", ns=(2_000_000_000_000_000_000,) * 2)
    macro_menu.run_current(window)
    assert ran == ["B new"] and window._macro_current == newer.name
    window._macro_current = older.name
    macro_menu.run_current(window)
    assert ran == ["B new", "A old"]


def test_the_manager_marks_options_and_renames_reanchors_and_deletes(window, monkeypatch) -> None:
    recording = _recording(window)
    step = recording.steps[0]
    options = dict(step.data["options"])
    dropped = next(iter(options))
    del options[dropped]
    options["gone_option"] = 1
    data = {**step.data, "options": options}
    steps = (macro.MacroStep("stroke", data),)
    stale = macro.Macro("stale", "Stale", macro.ANCHOR_CURSOR, recording.game, False, recording.map_size, steps)
    macro_store.save(stale)
    (line,) = macro_dialogs.step_lines(stale)
    assert "(default)" in line and "gone_option (ignored)" in line
    dialog = macro_dialogs.ManageMacrosDialog(window)
    try:
        assert dialog.selected().name == "stale"
        dialog.anchor_combo.setCurrentIndex(dialog.anchor_combo.findData(macro.ANCHOR_RECORDED))
        dialog._anchor_changed(0)
        assert macro_store.load_all()[0][0].anchor == macro.ANCHOR_RECORDED
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Renamed", True))
        dialog._rename()
        assert [(m.name, m.title) for m in macro_store.load_all()[0]] == [("stale", "Renamed")]
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
        dialog._delete()
        assert macro_store.load_all() == ([], [])
        assert dialog.selected() is None and window._macro_current is None
    finally:
        dialog.deleteLater()


def test_opening_the_manager_leaves_the_current_macro_alone(window) -> None:
    """The reload's own selection made the first macro current, defeating the newest-file fallback."""
    recording = _recording(window)
    _save("A first", recording)
    _save("B second", recording)
    window._macro_current = None
    dialog = macro_dialogs.ManageMacrosDialog(window)
    try:
        assert dialog.selected().title == "A first"
        assert window._macro_current is None
        dialog.macro_list.setCurrentRow(1)
        assert window._macro_current == dialog.selected().name
    finally:
        dialog.deleteLater()
