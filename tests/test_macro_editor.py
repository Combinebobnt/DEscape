"""Manage Macros' Edit Steps (descape/macro_editor.py): list edits on a draft,
Save writing the loaded step objects back untouched, Cancel leaving the file."""

from __future__ import annotations

import json

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest

from descape import games, macro, macro_dialogs, macro_editor, macro_step_values, macro_store, terrain_target, tool_options
from tests.conftest import close_window, terrain_edit_window

WATER, GRASS = 1, 0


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


def _draw(window, terrain, tiles):
    window.draw_action.setChecked(True)
    window.terrain_panel.set_terrain(terrain)
    window.on_edit_stroke_start()
    window.on_edit_stroke_tiles(tiles, Qt.NoModifier)
    window.on_edit_stroke_end()


def _record(window, strokes):
    window.macro_record_action.trigger()
    for terrain, tiles in strokes:
        _draw(window, terrain, tiles)
    return window.stop_macro_recording()


def _three_steps(window):
    """Three strokes; the second's file omits one Tool Options row, and a fourth step is an unknown kind."""
    recording = _record(window, [(WATER, [(20, 20)]), (GRASS, [(21, 20)]), (WATER, [(22, 20)])])
    steps = list(recording.steps)
    options = dict(steps[1].data["options"])
    omitted = next(iter(options))
    del options[omitted]
    steps[1] = macro.MacroStep("stroke", {**steps[1].data, "options": options})
    steps.append(macro.MacroStep("teleport", {"to": [1, 2]}))
    mac = macro.Macro("three", "Three", macro.ANCHOR_RECORDED, recording.game, recording.legacy, recording.map_size, steps)
    macro_store.save(mac)
    return mac, omitted


def _path(mac):
    return macro_store.macro_root() / f"{mac.name}{macro_store.SUFFIX}"


def _step_lines(path):
    """Each step's JSON line exactly as the file holds it."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index('  "steps": [') + 1
    return [line.strip().rstrip(",") for line in lines[start:-2]]


@pytest.fixture
def editor(window):
    mac, omitted = _three_steps(window)
    dialog = macro_editor.MacroEditorDialog(window, window, mac)
    yield dialog, mac, omitted
    dialog.deleteLater()


def test_reorder_duplicate_remove_saves_untouched_steps_byte_identical(editor) -> None:
    dialog, mac, omitted = editor
    before = _step_lines(_path(mac))
    dialog.step_list.setCurrentRow(1)
    dialog.up_button.click()
    dialog.step_list.setCurrentRow(2)
    dialog.duplicate_button.click()
    dialog.step_list.setCurrentRow(4)
    dialog.remove_button.click()
    assert dialog.save_button.isEnabled()
    dialog._save()
    assert dialog.result() == dialog.Accepted
    after = _step_lines(_path(mac))
    assert after == [before[1], before[0], before[2], before[2]]
    assert omitted not in json.loads(after[0])["options"]
    (loaded,) = macro_store.load_all()[0]
    assert loaded.name == mac.name and loaded.title == mac.title and loaded.anchor == mac.anchor


def test_save_is_greyed_when_unchanged_or_empty_and_cancel_leaves_the_file(editor) -> None:
    dialog, mac, _omitted = editor
    path = _path(mac)
    stamp = (path.read_bytes(), path.stat().st_mtime_ns)
    assert not dialog.save_button.isEnabled()
    assert dialog.save_button.toolTip() == macro_editor.UNCHANGED_TIP
    dialog.step_list.setCurrentRow(0)
    dialog.down_button.click()
    assert dialog.save_button.isEnabled()
    dialog.up_button.click()
    assert not dialog.save_button.isEnabled()
    for _ in range(len(mac.steps)):
        dialog.remove_button.click()
    assert dialog.draft == [] and not dialog.save_button.isEnabled()
    assert dialog.save_button.toolTip() == macro_editor.EMPTY_TIP
    dialog._save()
    dialog.step_list.setFocus()
    QTest.keyClick(dialog, Qt.Key_Escape)
    assert dialog.result() == dialog.Rejected and dialog.saved is None
    assert (path.read_bytes(), path.stat().st_mtime_ns) == stamp


def test_a_store_error_keeps_the_editor_open_with_the_draft(editor, monkeypatch) -> None:
    dialog, _mac, _omitted = editor

    def refuse(*_a, **_k):
        raise macro_store.MacroWriteBlocked("read-only folder")

    monkeypatch.setattr(macro_store, "save", refuse)
    dialog.step_list.setCurrentRow(0)
    dialog.remove_button.click()
    draft = list(dialog.draft)
    dialog._save()
    assert dialog.saved is None and dialog.result() != dialog.Accepted
    assert dialog.draft == draft
    assert "read-only folder" in dialog.status_label.text() and not dialog.status_label.isHidden()


def test_every_step_that_cannot_run_carries_its_own_mark_and_still_moves(window, editor) -> None:
    dialog, mac, _omitted = editor
    bad = macro.MacroStep("stroke", {**mac.steps[0].data, "mods": ["hyper"]})
    dialog.draft.insert(0, bad)
    dialog._fill(0)
    lines = [dialog.step_list.item(i).text() for i in range(dialog.step_list.count())]
    assert "[cannot run:" in lines[0] and "hyper" in lines[0]
    assert "[cannot run:" in lines[-1] and "does not have" in lines[-1]
    dialog.step_list.setCurrentRow(len(lines) - 1)
    assert dialog.up_button.isEnabled() and dialog.remove_button.isEnabled()
    dialog.up_button.click()
    assert dialog.draft[-2].kind == "teleport"


def test_the_manager_opens_the_editor_and_lists_the_new_order(window, monkeypatch) -> None:
    mac, _omitted = _three_steps(window)
    dialog = macro_dialogs.ManageMacrosDialog(window)
    try:
        assert dialog.edit_button.isEnabled()

        def reverse(_parent, _window, opened):
            assert opened == mac
            edited = macro.Macro(
                opened.name, opened.title, opened.anchor, opened.game, opened.legacy, opened.map_size,
                tuple(reversed(opened.steps)),
            )
            macro_store.save(edited)
            return edited

        monkeypatch.setattr(macro_editor, "edit_steps", reverse)
        window._macro_current = mac.name
        dialog.macro_list.itemDoubleClicked.emit(dialog.macro_list.item(0))
        assert dialog.selected().steps == tuple(reversed(mac.steps))
        assert dialog.step_list.item(0).text().startswith("1. ") and "does not have" in dialog.step_list.item(0).text()
        assert window._macro_current == mac.name
    finally:
        dialog.deleteLater()
    empty = macro_dialogs.ManageMacrosDialog(window)
    try:
        macro_store.delete(mac.name)
        empty.reload()
        assert not empty.edit_button.isEnabled()
    finally:
        empty.deleteLater()


def test_an_edited_order_runs_like_a_recording_in_that_order(window) -> None:
    """Water then grass on one tile, reversed in the editor, lands as grass then water recorded."""
    tile = (30, 30)
    forward = _record(window, [(WATER, [tile]), (GRASS, [tile])])
    mac = macro.Macro("fw", "Forward", macro.ANCHOR_RECORDED, forward.game, forward.legacy, forward.map_size, forward.steps)
    macro_store.save(mac)
    dialog = macro_editor.MacroEditorDialog(window, window, mac)
    try:
        dialog.step_list.setCurrentRow(1)
        dialog.up_button.click()
        dialog._save()
        edited = dialog.saved
    finally:
        dialog.deleteLater()
    mm = window.scenario.map_manager

    def terrain_at():
        return mm.terrain[tile[1] * mm.map_width + tile[0]].terrain_id

    _draw(window, GRASS, [tile])
    assert window.run_macro(edited).applied
    edited_result = terrain_at()
    _draw(window, GRASS, [tile])
    backward = _record(window, [(GRASS, [tile]), (WATER, [tile])])
    _draw(window, GRASS, [tile])
    by_recording = macro.Macro("bw", "Backward", macro.ANCHOR_RECORDED, backward.game, backward.legacy, backward.map_size, backward.steps)
    assert window.run_macro(by_recording).applied
    assert edited_result == terrain_at() == WATER


# -- Edit Values ---------------------------------------------------------------

def _draw_macro(window, events_options=None, options=None, game=None):
    recording = _record(window, [(WATER, [(20, 20)])])
    data = dict(recording.steps[0].data)
    if options is not None:
        data["options"] = options
    if events_options is not None:
        data["events"] = [{**data["events"][0], "options": events_options}]
    step = macro.MacroStep("stroke", data)
    return macro.Macro("d", "D", macro.ANCHOR_RECORDED, game or recording.game, recording.legacy, recording.map_size, (step,))


def _values(window, mac, step=None):
    return macro_step_values.StepValuesDialog(window, window, mac, 0, step or mac.steps[0])


def _pick(combo, value):
    combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i) == value))


def test_edit_values_stores_full_options_with_only_the_edited_rows_and_leaves_the_window(window) -> None:
    mac = _draw_macro(window)
    before = (window.tool_option_values(), window.terrain_panel.terrain_id(), window._terrain_target())
    dialog = _values(window, mac)
    try:
        resolved = dict(dialog.ready.options)
        _pick(dialog.pick_combos["terrain_id"], GRASS)
        _pick(dialog.pick_combos["target"], terrain_target.LAYER)
        dialog.rows.controls["brush_size"].setValue(4)
        shape = dialog.rows.controls["brush_shape"]
        other = next(shape.itemData(i) for i in range(shape.count()) if shape.itemData(i) != resolved["brush_shape"])
        _pick(shape, other)
        dialog.rows.controls["auto_beach"].setChecked(not resolved["auto_beach"])
        edited = dialog.edited_step()
    finally:
        dialog.deleteLater()
    assert edited.data["picks"]["terrain_id"] == GRASS and edited.data["picks"]["target"] == terrain_target.LAYER
    assert edited.data["options"] == {
        **resolved, "brush_size": 4, "brush_shape": other, "auto_beach": not resolved["auto_beach"],
    }
    assert (window.tool_option_values(), window.terrain_panel.terrain_id(), window._terrain_target()) == before


def test_an_unchanged_edit_values_returns_nothing(window) -> None:
    mac = _draw_macro(window)
    dialog = _values(window, mac)
    try:
        assert dialog.edited_step() is None
    finally:
        dialog.deleteLater()


def test_a_clamped_value_and_an_ignored_key_survive_an_edit_of_another_row(window) -> None:
    """Pins the outcome only: the spin's range equals the schema's, so a read-back of every control would pass too."""
    mac = _draw_macro(window)
    options = {**mac.steps[0].data["options"], "beach_width": 99, "gone_option": 7}
    mac = _draw_macro(window, options=options)
    dialog = _values(window, mac)
    try:
        dialog.rows.controls["brush_size"].setValue(2)
        edited = dialog.edited_step()
    finally:
        dialog.deleteLater()
    spec = tool_options.option("beach_width")
    assert edited.data["options"]["beach_width"] == spec.maximum
    assert edited.data["options"]["gone_option"] == 7 and edited.data["options"]["brush_size"] == 2


def test_a_row_the_stroke_changes_midway_is_read_only(window) -> None:
    mac = _draw_macro(window, events_options={"brush_size": 3})
    dialog = _values(window, mac)
    try:
        spin = dialog.rows.controls["brush_size"]
        assert not spin.isEnabled() and spin.toolTip() == macro_step_values.MID_STROKE
        assert dialog.rows.controls["brush_shape"].isEnabled()
    finally:
        dialog.deleteLater()


def _unit_step(tool, kind, **extra):
    data = {"mode": "units", "tool": tool, "options": {}, "picks": {"owner": 1}, **extra}
    return macro.MacroStep(kind, data)


def test_owner_and_a_set_row_on_a_convert_stroke(window) -> None:
    step = _unit_step("convert", "stroke", events=[{"tiles": [[5, 5]], "mods": []}])
    mac = macro.Macro("c", "C", macro.ANCHOR_RECORDED, _draw_macro(window).game, False, (240, 240), (step,))
    dialog = _values(window, mac)
    try:
        _pick(dialog.pick_combos["owner"], 3)
        action = next(iter(dialog.rows._set_actions["convert_sources"].values()))
        action.toggle()
        expected = dialog.rows.ticked("convert_sources")
        edited = dialog.edited_step()
    finally:
        dialog.deleteLater()
    assert edited.data["picks"]["owner"] == 3
    assert list(edited.data["options"]["convert_sources"]) == expected


def test_a_place_steps_off_grid_and_free_placement_are_read_only(window) -> None:
    step = macro.MacroStep(
        "place", {"mode": "units", "tool": "place_unit", "options": {}, "picks": {"owner": 1, "object_id": 4}, "point": [10.5, 10.5]}
    )
    mac = macro.Macro("p", "P", macro.ANCHOR_RECORDED, _draw_macro(window).game, False, (240, 240), (step,))
    dialog = _values(window, mac)
    try:
        for name in ("off_grid", "free_placement"):
            assert not dialog.rows.controls[name].isEnabled()
            assert dialog.rows.controls[name].toolTip() == macro_step_values.PLACED
        assert dialog.rows.controls["place_random"].isEnabled()
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("which", ["shown", "file"])
def test_id_rows_are_read_only_under_another_games_data(window, monkeypatch, which) -> None:
    mac = _draw_macro(window)
    here = mac.game
    other = next(g for g in games.ids() if g != here)
    monkeypatch.setattr(window, "_shown_game_dataset", lambda: other if which == "shown" else here)
    monkeypatch.setattr(window, "_file_game_dataset", lambda: other if which == "file" else here)
    dialog = _values(window, mac)
    try:
        assert not dialog.pick_combos["terrain_id"].isEnabled()
        assert not dialog.rows.controls["beach_terrain"].isEnabled()
        assert "game data" in dialog.rows.controls["beach_terrain"].toolTip()
        assert dialog.pick_combos["target"].isEnabled() and dialog.rows.controls["brush_size"].isEnabled()
    finally:
        dialog.deleteLater()
    cliff = _unit_step("cliff", "stroke", events=[{"tiles": [[5, 5]], "mods": []}])
    cliff_mac = macro.Macro("k", "K", macro.ANCHOR_RECORDED, here, False, (240, 240), (cliff,))
    dialog = _values(window, cliff_mac)
    try:
        assert all(not dialog.rows.controls[n].isEnabled() for n in ("cliff_family", "cliff_piece", "cliff_frame"))
    finally:
        dialog.deleteLater()


def test_a_new_cliff_family_refreshes_the_piece_list_and_resets_piece_and_frame(window) -> None:
    families = [window.cliff_family_combo.itemData(i) for i in range(window.cliff_family_combo.count())]
    if len(families) < 2:
        pytest.skip("this game data has fewer than two cliff families")
    pieces = window._cliff_families[families[0]]
    # The recorder stores the first family as None, the row's first entry.
    options = {"cliff_family": None, "cliff_piece": pieces[-1].unit_const, "cliff_frame": 1}
    cliff = _unit_step("cliff", "stroke", options=options, events=[{"tiles": [[5, 5]], "mods": []}])
    mac = macro.Macro("k", "K", macro.ANCHOR_RECORDED, _draw_macro(window).game, False, (240, 240), (cliff,))
    dialog = _values(window, mac)
    try:
        _pick(dialog.rows.controls["cliff_family"], families[1])
        piece_combo = dialog.rows.controls["cliff_piece"]
        listed = [piece_combo.itemText(i) for i in range(piece_combo.count())]
        assert listed == [piece.label for piece in window._cliff_families[families[1]]]
        edited = dialog.edited_step()
    finally:
        dialog.deleteLater()
    assert edited.data["options"]["cliff_family"] == families[1]
    assert edited.data["options"]["cliff_piece"] is None and edited.data["options"]["cliff_frame"] == 0


def test_an_ignored_key_only_in_a_strokes_events_stays_there(window) -> None:
    mac = _draw_macro(window, events_options={"old_row": 1})
    dialog = _values(window, mac)
    try:
        assert "old_row" in dialog.ready.ignored
        _pick(dialog.pick_combos["terrain_id"], GRASS)
        edited = dialog.edited_step()
    finally:
        dialog.deleteLater()
    assert "old_row" not in edited.data["options"] and edited.data["events"][0]["options"] == {"old_row": 1}


def test_a_row_changed_and_changed_back_is_no_edit(window) -> None:
    mac = _draw_macro(window)
    dialog = _values(window, mac)
    try:
        spin = dialog.rows.controls["brush_size"]
        start = spin.value()
        spin.setValue(start + 1)
        spin.setValue(start)
        assert dialog.edited_step() is None
    finally:
        dialog.deleteLater()


def test_a_save_error_clears_once_the_draft_changes(editor, monkeypatch) -> None:
    dialog, _mac, _omitted = editor
    monkeypatch.setattr(macro_store, "save", lambda *_a, **_k: (_ for _ in ()).throw(macro_store.MacroStoreError("full")))
    dialog.step_list.setCurrentRow(0)
    dialog.remove_button.click()
    dialog._save()
    assert not dialog.status_label.isHidden()
    dialog.remove_button.click()
    assert dialog.status_label.isHidden()


def test_the_editor_offers_edit_values_only_for_runnable_tool_steps(editor, monkeypatch) -> None:
    dialog, mac, _omitted = editor
    dialog.step_list.setCurrentRow(0)
    assert dialog.values_button.isEnabled()
    dialog.step_list.setCurrentRow(len(mac.steps) - 1)
    assert not dialog.values_button.isEnabled()
    dialog.step_list.setCurrentRow(0)
    replaced = macro.MacroStep("stroke", {**mac.steps[0].data, "picks": {**mac.steps[0].data["picks"], "terrain_id": GRASS}})
    monkeypatch.setattr(macro_step_values, "edit_values", lambda *_a: replaced)
    dialog.values_button.click()
    assert dialog.draft[0] == replaced and dialog.save_button.isEnabled()
