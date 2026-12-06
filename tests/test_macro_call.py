"""A macro that calls another (TASK-731 phase 3): `macro.expand()`, the run on
the expansion with a per-step frame, and the manager and editor around call steps."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtWidgets import QMessageBox

from descape import macro, macro_call_dialog, macro_dialogs, macro_editor, macro_menu, macro_steps, macro_store, settings, shape_tools
from descape.macro import Macro, MacroStep, expand

import conftest
from conftest import close_window, terrain_edit_window

GRASS, WATER = 2, 1
CLICK = {"mode": "terrain", "tool": "fill", "options": {}, "picks": {"terrain_id": 1}, "tile": [10, 10], "mods": []}
UNITS_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
VILLAGER, P1 = 83, 1


@pytest.fixture(autouse=True)
def _macro_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(macro_store.ENV_MACRO_PATH, str(tmp_path / "macros"))


def _click(x, y):
    return MacroStep("click", {**CLICK, "tile": [x, y]})


def _call(stem, x, y):
    return MacroStep(macro_steps.CALL, {"macro": stem, "at": [x, y]})


def _mac(name, *steps, size=(220, 220), anchor="cursor", title=None):
    return Macro(name, title or name.title(), anchor, "aoe2", False, size, steps)


def _resolve(*macros, broken=None):
    found = {m.name: m for m in macros}
    found.update(broken or {})
    return found.get


def _tiles_of(expanded):
    return [tuple(flat.step.data["tile"]) for flat in expanded.steps]


# -- expand(), Qt-free -------------------------------------------------------


def test_a_macro_with_no_call_expands_to_itself():
    mac = _mac("plain", _click(3, 4), MacroStep("select_all", {}))
    expanded, reason = expand(mac, _resolve())
    assert reason == "" and [flat.step for flat in expanded.steps] == list(mac.steps)
    assert {flat.offset for flat in expanded.steps} == {(0, 0)} and expanded.extent() == macro.extent(mac)
    assert [flat.label for flat in expanded.steps] == [macro.step_label(i, s) for i, s in enumerate(mac.steps)]


def test_a_call_lands_the_callees_corner_on_at_and_nested_offsets_sum():
    hill = _mac("hill", _click(10, 10), _click(12, 11), title="Hill")
    outer = _mac("outer", _click(1, 1), _call("hill", 30, 40))
    expanded, reason = expand(outer, _resolve(hill))
    assert reason == "" and _tiles_of(expanded) == [(1, 1), (30, 40), (32, 41)]
    assert [flat.offset for flat in expanded.steps] == [(0, 0), (20, 30), (20, 30)]
    assert expanded.steps[2].label == 'Step 2 (Macro "Hill"), its step 2 (fill)'
    top = _mac("top", _call("outer", 100, 100))
    expanded, _reason = expand(top, _resolve(hill, outer))
    assert _tiles_of(expanded) == [(100, 100), (129, 139), (131, 140)]
    assert expanded.steps[1].offset == (119, 129)
    assert expanded.steps[2].label == 'Step 1 (Macro "Outer"), its step 2 (Macro "Hill"), its step 2 (fill)'
    assert [m.name for m in expanded.macros()] == ["top", "outer", "hill"]


def test_an_inner_callee_setting_the_outer_callees_corner_lands_as_the_outer_alone_does():
    inner = _mac("inner", _click(50, 50))
    outer = _mac("outer", _click(20, 20), _call("inner", 5, 5))
    alone, _reason = expand(outer, _resolve(inner))
    assert _tiles_of(alone) == [(20, 20), (5, 5)] and alone.extent()[:2] == (5, 5)
    top = _mac("top", _call("outer", 100, 100))
    expanded, _reason = expand(top, _resolve(inner, outer))
    assert _tiles_of(expanded) == _tiles_of(alone.moved(95, 95)) == [(115, 115), (100, 100)]


@pytest.mark.parametrize(
    "macros, broken, wording",
    [
        ((), None, 'Step 1 calls macro file "hill", which is not saved'),
        ((), {"hill": "bad json"}, 'Step 1 calls macro file "hill", which cannot be read: bad json'),
        ((_mac("hill", _call("top", 0, 0), title="Hill"),), None, 'macro "Top" calls itself through "Hill"'),
        ((_mac("hill", _call("hill", 0, 0), title="Hill"),), None, 'macro "Hill" calls itself'),
        (
            (_mac("hill", _call("ridge", 0, 0), title="Hill"), _mac("ridge", _click(1, 1), _call("top", 0, 0), title="Ridge")),
            None,
            'macro "Top" calls itself through "Hill", "Ridge"',
        ),
    ],
)
def test_a_missing_unreadable_or_cyclic_call_refuses(macros, broken, wording):
    top = _mac("top", _call("hill", 0, 0), title="Top")
    expanded, reason = expand(top, _resolve(*macros, broken=broken))
    assert expanded is None and reason == wording


def test_a_call_chain_past_the_depth_cap_refuses_by_name():
    chain = [_mac(f"m{i}", _call(f"m{i + 1}", 0, 0)) for i in range(macro.MAX_CALL_DEPTH + 5)]
    chain.append(_mac(f"m{macro.MAX_CALL_DEPTH + 5}", _click(1, 1)))
    expanded, reason = expand(chain[0], _resolve(*chain))
    assert expanded is None and f"more than {macro.MAX_CALL_DEPTH} deep" in reason
    ok, reason = expand(chain[5], _resolve(*chain))
    assert ok is not None, reason


def test_a_call_tree_doubling_thirty_times_stops_at_the_step_cap_promptly():
    levels = [_mac("l0", _click(1, 1))] + [_mac(f"l{i}", _call(f"l{i - 1}", 0, 0), _call(f"l{i - 1}", 0, 0)) for i in range(1, 31)]
    start = time.monotonic()
    expanded, reason = expand(levels[-1], _resolve(*levels))
    assert expanded is None and f"more than {macro.MAX_EXPANDED_STEPS} steps" in reason
    assert time.monotonic() - start < 10


def test_the_extent_uses_the_callees_map_size_and_counts_a_moved_step_once():
    shape = {"mode": "terrain", "tool": "draw_rect", "options": {}, "picks": {"terrain_id": 2}, "span": [50, 10, 58, 13], "mods": ["shift"]}
    edge = _mac("edge", MacroStep("shape", shape), size=(55, 55))
    caller = _mac("caller", _call("edge", 100, 100), _call("dot", 20, 30))
    dot = _mac("dot", _click(10, 10))
    expanded, _reason = expand(caller, _resolve(edge, dot))
    # Clipped at x 54 on the 55-wide map it was recorded on: (50, 10)-(54, 18), landed at (100, 100).
    assert expanded.extent() == (20, 30, 104, 108)
    assert expanded.moved(1, 1).extent() == (21, 31, 105, 109)


def test_an_older_build_refuses_an_unexpanded_call_as_an_unknown_step():
    text = json.dumps(_mac("caller", _click(1, 1), _call("hill", 3, 3)).to_json_ready())
    loaded = Macro.from_json_ready(json.loads(text), "caller")
    assert loaded.steps[1] == _call("hill", 3, 3)
    prepared, index, reason = macro.prepare(loaded, macro_steps.option_names_for)
    assert prepared is None and index == 1 and "uses a step this program does not have" in reason


@pytest.mark.parametrize("data", [{"macro": "../x", "at": [1, 1]}, {"macro": "hill", "at": [-1, 1]}, {"macro": "", "at": [1, 1]}])
def test_a_malformed_call_step_does_not_load(data):
    with pytest.raises(macro.MacroError):
        MacroStep(macro_steps.CALL, data)


# -- Runs -------------------------------------------------------------------


def _quiet(window):
    window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": False, "paint_eye_candy": False})


def _terrain(window):
    return [(t.terrain_id, t.elevation) for t in window.scenario.map_manager.terrain]


def _changed(before, window):
    width = window.scenario.map_manager.map_width
    return {(i % width, i // width) for i, (a, b) in enumerate(zip(before, _terrain(window), strict=True)) if a != b}


def _record(window, act):
    window.start_macro_recording()
    act()
    return window.stop_macro_recording()


def _draw(window, terrain, tiles):
    window.draw_action.setChecked(True)
    window.terrain_panel.set_terrain(terrain)
    window.brush_size_spin.setValue(1)
    window.on_edit_stroke_start()
    window.on_edit_stroke_tiles(tiles, Qt.NoModifier)
    window.on_edit_stroke_end()


def _rect_step(window, span, shift):
    def act():
        window.draw_rect_action.setChecked(True)
        window.terrain_panel.set_terrain(WATER)
        window.brush_size_spin.setValue(1)
        mm = window.scenario.map_manager
        tiles = shape_tools.committed_tiles("rect", shape_tools.snapped_span("rect", span, shift), mm.map_width, mm.map_height)
        window.on_shape_commit(tiles, span=span, shift=shift)

    (step,) = _record(window, act).steps
    window.undo()
    return step


@pytest.fixture
def window():
    w = terrain_edit_window()
    _quiet(w)
    yield w
    w._macro_recorder.stop()
    close_window(w)


def _save(*macros):
    for mac in macros:
        macro_store.save(mac)


def test_paint_then_call_runs_as_the_two_by_hand_and_undoes_as_one(window) -> None:
    rec = _record(window, lambda: _draw(window, WATER, [(20, 20), (21, 20)]))
    hill_rec = _record(window, lambda: _draw(window, GRASS, [(5, 5), (5, 6)]))
    for _ in range(2):
        window.undo()
    game, size = rec.game, rec.map_size
    hill = Macro("hill", "Hill", "cursor", game, False, size, hill_rec.steps)
    paint = Macro("paint", "Paint", "cursor", game, False, size, rec.steps)
    caller = Macro("caller", "Caller", "cursor", game, False, size, (*rec.steps, _call("hill", 21, 21)))
    _save(hill, paint, caller)
    before = _terrain(window)
    outcome = window.run_macro(caller, anchor_tile=(40, 40))
    assert outcome.applied, outcome.message
    assert window.edit_history.peek_undo().label == 'Macro "Caller"'
    called = _terrain(window)
    window.undo()
    assert _terrain(window) == before
    # By hand: Paint at (40, 40), then Hill with its corner on (41, 41), the call's (21, 21) moved as Paint was.
    assert window.run_macro(paint, anchor_tile=(40, 40)).applied
    assert window.run_macro(hill, anchor_tile=(41, 41)).applied
    assert _terrain(window) == called


def test_a_callee_on_a_smaller_map_clips_at_its_own_edge_and_lands_at(window) -> None:
    """The per-step frame: a Shift-snapped rectangle clipped by its 55-wide recorded map, and an unsnapped one at a call offset."""
    snapped = _rect_step(window, (50, 10, 58, 13), shift=True)
    plain = _rect_step(window, (5, 5, 8, 7), shift=False)
    mm = window.scenario.map_manager
    game = window._file_game_dataset()
    edge = Macro("edge", "Edge", "cursor", game, False, (55, 55), (snapped,))
    box = Macro("box", "Box", "cursor", game, False, (55, 55), (plain,))
    caller = Macro(
        "caller", "Caller", "recorded", game, False, (mm.map_width, mm.map_height), (_call("edge", 70, 30), _call("box", 40, 60))
    )
    _save(edge, box, caller)
    before = _terrain(window)
    outcome = window.run_macro(caller)
    assert outcome.applied, outcome.message
    filled = snapped.data["options"]["rect_filled"]
    clipped = shape_tools.committed_tiles("rect", shape_tools.snapped_span("rect", (50, 10, 58, 13), True), 55, 55, rect_filled=filled)
    assert max(x for x, _y in clipped) == 54
    want = {(x + 20, y + 20) for x, y in clipped}
    want |= {(x + 35, y + 55) for x, y in shape_tools.committed_tiles("rect", (5, 5, 8, 7), 55, 55, rect_filled=filled)}
    assert _changed(before, window) == want


def test_a_hanging_off_grid_place_in_a_callee_is_placed_as_its_click_placed() -> None:
    """Hanging past its 60-wide recorded map's edge, so placed hanging past this map's too; by the caller's
    120-wide frame it would have fit whole and been refused."""
    conftest.ensure_qapp()
    from descape.place_rotation import PlaceRotation
    from descape.viewer import ViewerWindow

    window = conftest._raise_on_warn(ViewerWindow())
    try:
        window.load_scenario(UNITS_FIXTURE)
        window.mode_combo.setCurrentText(settings.MODE_LABELS["units"])
        window.place_unit_action.setChecked(True)
        assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(VILLAGER)
        window.reset_tool_options_to({**window.tool_option_values(), "off_grid": True, "place_random": False})
        window._place_rotation = PlaceRotation(facing=0.0)
        tp = window.map_view._tile_pixels
        (step,) = _record(window, lambda: window.on_unit_place(QPointF(59.9 * tp, 30.5 * tp), Qt.NoModifier)).steps
        window.undo()
        units = sum(len(units) for units in window.scenario.unit_manager.units)
        game = window._file_game_dataset()
        hanger = Macro("hanger", "Hanger", "cursor", game, False, (60, 60), (step,))
        caller = Macro("caller", "Caller", "recorded", game, False, (120, 120), (_call("hanger", 119, 30),))
        _save(hanger, caller)
        outcome = window.run_macro(caller)
        assert outcome.applied, outcome.message
        assert sum(len(units) for units in window.scenario.unit_manager.units) == units + 1
    finally:
        close_window(window)


def test_a_refusal_inside_a_callee_undoes_the_whole_run_and_names_the_path(window, monkeypatch) -> None:
    rec = _record(window, lambda: _draw(window, WATER, [(20, 20)]))
    hill_rec = _record(window, lambda: (_draw(window, GRASS, [(5, 5)]), _draw(window, WATER, [(6, 6)])))
    for _ in range(3):
        window.undo()
    game, size = rec.game, rec.map_size
    hill = Macro("hill", "Hill", "cursor", game, False, size, hill_rec.steps)
    caller = Macro("caller", "Caller", "recorded", game, False, size, (*rec.steps, _call("hill", 30, 30)))
    _save(hill, caller)
    before = _terrain(window)
    real = type(window)._macro_run_stroke
    calls = []

    def refuse_third(self, ready):
        calls.append(ready)
        if len(calls) == 3:
            raise ValueError("no")
        real(self, ready)

    monkeypatch.setattr(type(window), "_macro_run_stroke", refuse_third)
    outcome = window.run_macro(caller)
    assert outcome.refused and 'step 2 (Macro "Hill"), its step 2 (Draw)' in outcome.message, outcome.message
    assert _terrain(window) == before


def test_a_caller_greys_when_its_callee_is_deleted_and_whole_map_callees_read_so(window) -> None:
    rec = _record(window, lambda: _draw(window, WATER, [(20, 20)]))
    window.undo()
    game, size = rec.game, rec.map_size
    everywhere = Macro("everywhere", "Everywhere", "cursor", game, False, size, (MacroStep("select_all", {}),))
    uses_it = Macro("uses", "Uses It", "cursor", game, False, size, (_call("everywhere", 3, 3),))
    hill = Macro("hill", "Hill", "cursor", game, False, size, rec.steps)
    caller = Macro("caller", "Caller", "cursor", game, False, size, (_call("hill", 3, 3),))
    _save(everywhere, uses_it, hill, caller)
    macro_menu.refresh_rows(window)
    rows = {a.text(): a for a in window.macros_menu.actions()}
    assert rows["Uses It"].isEnabled() and rows["Uses It"].toolTip().startswith("Runs on the whole map")
    assert rows["Caller"].isEnabled() and rows["Caller"].toolTip().startswith("Runs at the hovered tile")
    macro_store.delete("hill")
    macro_menu.refresh_rows(window)
    row = next(a for a in window.macros_menu.actions() if a.text() == "Caller")
    assert not row.isEnabled() and 'calls macro file "hill", which is not saved' in row.toolTip()
    dialog = macro_dialogs.ManageMacrosDialog(window)
    try:
        dialog.macro_list.setCurrentRow([m.name for m in dialog.macros].index("caller"))
        assert dialog.step_list.item(0).text() == '1. Run macro file "hill" (not saved)'
        dialog.macro_list.setCurrentRow([m.name for m in dialog.macros].index("uses"))
        assert dialog.where_label.text().startswith("Runs on the whole map")
        assert dialog.step_list.item(0).text() == '1. Run macro "Everywhere" at (3, 3)'
    finally:
        dialog.deleteLater()


def test_deleting_a_called_macro_names_its_callers_and_no_keeps_it(window, monkeypatch) -> None:
    rec = _record(window, lambda: _draw(window, WATER, [(20, 20)]))
    window.undo()
    game, size = rec.game, rec.map_size
    hill = Macro("hill", "Hill", "cursor", game, False, size, rec.steps)
    ridge = Macro("ridge", "Ridge", "cursor", game, False, size, (_call("hill", 1, 1),))
    valley = Macro("valley", "Valley", "cursor", game, False, size, (_call("hill", 2, 2),))
    _save(hill, ridge, valley)
    asked = []

    def answer(_parent, _title, text, *_a):
        asked.append(text)
        return QMessageBox.No

    monkeypatch.setattr(QMessageBox, "question", answer)
    dialog = macro_dialogs.ManageMacrosDialog(window)
    try:
        dialog.macro_list.setCurrentRow([m.name for m in dialog.macros].index("hill"))
        dialog._delete()
        assert asked == ['Delete the macro "Hill"? 2 macros call it (Ridge, Valley); they will refuse to run until that step is removed.']
        assert {m.name for m in macro_store.load_all()[0]} == {"hill", "ridge", "valley"}
    finally:
        dialog.deleteLater()


def test_add_call_greys_a_cycle_defaults_at_and_edit_values_moves_it(window) -> None:
    rec = _record(window, lambda: _draw(window, WATER, [(20, 21)]))
    window.undo()
    game, size = rec.game, rec.map_size
    edited = Macro("edited", "Edited", "cursor", game, False, size, rec.steps)
    back = Macro("back", "Back", "cursor", game, False, size, (_call("edited", 0, 0),))
    fixed = Macro("fixed", "Fixed", "recorded", game, False, size, (_click(40, 44),))
    loose = Macro("loose", "Loose", "cursor", game, False, size, (_click(7, 7),))
    _save(edited, back, fixed, loose)
    editor = macro_editor.MacroEditorDialog(window, window, edited)
    try:
        assert editor.call_button.isEnabled()
        dialog = macro_call_dialog.CallDialog(editor, edited, editor.draft, editor.macros, editor.resolve)
        model = dialog.callee_combo.model()
        entries = {dialog.callee_combo.itemData(i): model.item(i) for i in range(dialog.callee_combo.count())}
        assert set(entries) == {"back", "fixed", "loose"}
        assert not entries["back"].isEnabled() and "calls itself" in entries["back"].toolTip()
        dialog.callee_combo.setCurrentIndex(dialog.callee_combo.findData("fixed"))
        assert (dialog.x_spin.value(), dialog.y_spin.value()) == (40, 44)
        dialog.callee_combo.setCurrentIndex(dialog.callee_combo.findData("loose"))
        assert (dialog.x_spin.value(), dialog.y_spin.value()) == (20, 21)
        dialog._ok()
        assert dialog.result_step == _call("loose", 20, 21)
        dialog.deleteLater()
        editor.draft.append(_call("loose", 20, 21))
        editor._fill(1)
        assert editor.step_list.item(1).text() == '2. Run macro "Loose" at (20, 21)'
        assert editor.values_button.isEnabled()
        values = macro_call_dialog.CallDialog(editor, edited, editor.draft, editor.macros, editor.resolve, editor.draft[1])
        assert values.chosen_step() is None
        values.x_spin.setValue(25)
        assert values.chosen_step() == _call("loose", 25, 21)
        values.deleteLater()
        editor._save()
        assert macro_store.load_all()[0][1].steps[-1] == _call("loose", 20, 21)
    finally:
        editor.deleteLater()


def test_a_call_to_an_unreadable_file_says_so_not_unsaved(window) -> None:
    rec = _record(window, lambda: _draw(window, WATER, [(20, 20)]))
    window.undo()
    caller = Macro("caller", "Caller", "cursor", rec.game, False, rec.map_size, (_call("bad", 3, 3),))
    _save(caller)
    (macro_store.macro_root() / "bad.json").write_text("{", encoding="utf-8")
    dialog = macro_dialogs.ManageMacrosDialog(window)
    try:
        assert 'Run macro file "bad"  [cannot run: it cannot be read: ' in dialog.step_list.item(0).text()
        values = macro_call_dialog.CallDialog(dialog, caller, list(caller.steps), dialog.macros, dialog.resolve, caller.steps[0])
        assert values.callee_combo.currentText() == "bad (cannot be read)" and values.chosen_step() is None
        values.deleteLater()
    finally:
        dialog.deleteLater()


def test_add_call_shows_a_long_title_whole_at_its_default_size() -> None:
    """TASK-757: Qt sized the combo from the title's bounding rect, a pixel or two inside its advance under some
    fonts (Noto Sans 9, DejaVu LGC Sans 12), so Fusion cut the last glyph. Offscreen metrics reproduce it."""
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication

    from descape import gc_hold
    from descape.viewer_common import combo_item_text_width, combo_text_room

    conftest.ensure_qapp()
    app = QApplication.instance()
    saved = app.font()
    edited = _mac("edited", _click(3, 3))
    callee = _mac("hill", _click(5, 5), title="Hill raise then cliff ring long title macro")
    short = []
    try:
        for family, sizes in (("", (8, 9, 10, 11, 12, 14)), ("Noto Sans", (9, 10)), ("DejaVu Sans", (9, 12)), ("Liberation Sans", (10,))):
            for size in sizes:
                font = QFont(saved)
                if family:
                    font.setFamily(family)
                font.setPointSize(size)
                with gc_hold.paused():
                    app.setFont(font)
                dialog = macro_call_dialog.CallDialog(None, edited, [], [edited, callee], _resolve(edited, callee))
                dialog.show()
                QApplication.processEvents()
                combo = dialog.callee_combo
                room, need = combo_text_room(combo, combo.width()), combo_item_text_width(combo)
                if room < need:
                    short.append(f"{combo.font().family()} {size}pt: room {room} < text {need}")
                dialog.close()
                dialog.deleteLater()
    finally:
        with gc_hold.paused():
            app.setFont(saved)
    assert not short, short
