"""Macro recording (GH #321): recording through the hooked handlers and
replaying through the same handlers (descape/viewer_macros.py)."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox

from descape import macro
from descape.hover_memory import HoverMemory
from tests.conftest import close_window, terrain_edit_window

GRASS, WATER = 0, 1


def _tiles(window):
    return [(t.terrain_id, t.elevation, getattr(t, "layer", None)) for t in window.scenario.map_manager.terrain]


def _quiet(window):
    """Trees and Eye candy off, so a replay rolls nothing."""
    window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": False, "paint_eye_candy": False})


def _tool(window, tool):
    getattr(window, f"{tool}_action").setChecked(True)
    assert window._current_tool == tool


def _stroke(window, tiles, modifiers=Qt.NoModifier):
    window.on_edit_stroke_start()
    for tile in tiles:
        window.on_edit_stroke_tiles([tile], modifiers)
    window.on_edit_stroke_end()


def _record(window):
    """Draw, Elevate (Shift lowers), Paint Can, Draw Rectangle and a Select region, as hand edits."""
    window.start_macro_recording()
    _tool(window, "draw")
    window.terrain_panel.set_terrain(WATER)
    window.brush_size_spin.setValue(3)
    _stroke(window, [(20, 20), (21, 20), (22, 21)])
    _tool(window, "elevation")
    window.brush_size_spin.setValue(1)
    _stroke(window, [(30, 30), (31, 30)])
    _stroke(window, [(30, 30)], Qt.ShiftModifier)
    _tool(window, "draw_rect")
    window.terrain_panel.set_terrain(GRASS)
    window.on_shape_commit([(x, y) for x in range(24, 27) for y in range(24, 26)], span=(24, 24, 26, 25), shift=False)
    window._on_region_gesture((22, 22, 28, 28))
    return window.stop_macro_recording()


def _macro(recording, anchor=macro.ANCHOR_RECORDED):
    return macro.Macro("m", "Test", anchor, recording.game, recording.legacy, recording.map_size, recording.steps)


@pytest.fixture
def recorded():
    window = terrain_edit_window()
    _quiet(window)
    before = _tiles(window)
    recording = _record(window)
    yield window, before, recording
    close_window(window)


def test_replay_matches_the_hand_edits_and_is_one_undo(recorded) -> None:
    window, before, recording = recorded
    assert [s.kind for s in recording.steps] == ["stroke", "stroke", "stroke", "shape", "region"]
    assert recording.steps[2].data["events"][0]["mods"] == ("shift",)
    after = _tiles(window)
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        assert _tiles(replay) == before
        records = len(replay.edit_history.records)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied, outcome.message
        assert _tiles(replay) == after
        assert len(replay.edit_history.records) == records + 1
        assert replay.edit_history.records[-1].label == 'Macro "Test"'
        assert replay._region == (22, 22, 28, 28)
        replay.undo()
        assert _tiles(replay) == before
    finally:
        close_window(replay)


def test_a_cursor_run_lands_the_extent_on_the_anchor(recorded) -> None:
    window, _before, recording = recorded
    mac = _macro(recording, macro.ANCHOR_CURSOR)
    x0, y0, _x1, _y1 = macro.extent(mac)
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        assert replay.run_macro(mac, anchor_tile=(x0 + 40, y0 + 7)).applied
        mm, src = replay.scenario.map_manager, window.scenario.map_manager
        for x, y in [(20, 20), (22, 21), (25, 24), (30, 30)]:
            want = src.terrain[y * src.map_width + x]
            got = mm.terrain[(y + 7) * mm.map_width + x + 40]
            assert (got.terrain_id, got.elevation) == (want.terrain_id, want.elevation)
        assert replay._region == (62, 29, 68, 35)
    finally:
        close_window(replay)


def test_the_last_hovered_tile_is_one_the_pointer_rested_on_not_one_it_crossed() -> None:
    """TASK-726: the way to the menu bar crosses the map, and those tiles must not replace the one the user picked."""
    clock = [0.0]
    memory = HoverMemory(clock=lambda: clock[0])
    for t, tile in [(0.0, (40, 40)), (1.0, (40, 39)), (1.05, (40, 38)), (1.1, None)]:
        clock[0] = t
        memory.move(tile)
    assert memory.last == (40, 40)
    for t, tile in [(2.0, (50, 50)), (3.0, None)]:
        clock[0] = t
        memory.move(tile)
    assert memory.last == (50, 50)


def test_a_cursor_run_with_the_pointer_off_the_map_lands_on_the_last_hovered_tile(recorded) -> None:
    """TASK-726: a menu pick moves the pointer off the map, clearing the hovered tile."""
    _window, _before, recording = recorded
    mac = _macro(recording, macro.ANCHOR_CURSOR)
    x0, y0, _x1, _y1 = macro.extent(mac)
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        replay._region = None
        replay._hover_memory.settle_s = 0
        replay.on_hover((x0 + 40, y0 + 7))
        replay.on_hover(None)
        outcome = replay.run_macro(mac)
        assert outcome.applied, outcome.message
        assert f"last hovered tile {x0 + 40}, {y0 + 7}" in outcome.message
        assert replay._region == (62, 29, 68, 35)
        replay._confirm_discard_changes = lambda: True
        replay.load_scenario(replay.scenario.path)
        assert replay._hover_memory.last is None
    finally:
        close_window(replay)


@pytest.mark.parametrize("mode", ["view", "units", "triggers"])
def test_a_run_from_another_mode_is_not_refused_and_returns_there(recorded, mode) -> None:
    """Another mode hides, so disables, the Terrain tools; the
    row check and dry pass used to refuse every step on that."""
    from descape import settings

    window, _before, recording = recorded
    after = _tiles(window)
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        replay.mode_combo.setCurrentText(settings.MODE_LABELS[mode])
        assert not replay.draw_action.isEnabled()
        assert replay.macro_refusal(_macro(recording)) == ""
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied, outcome.message
        assert _tiles(replay) == after and replay.mode == mode
    finally:
        close_window(replay)


def test_refusals_before_any_step_change_nothing(recorded) -> None:
    _window, before, recording = recorded
    replay = terrain_edit_window()
    try:
        records = len(replay.edit_history.records)
        mm = replay.scenario.map_manager
        outcome = replay.run_macro(_macro(recording, macro.ANCHOR_CURSOR), anchor_tile=(mm.map_width - 2, 0))
        assert outcome.refused and "past the right edge" in outcome.message
        replay._hover_tile = replay._region = None
        assert "no target tile" in replay.run_macro(_macro(recording, macro.ANCHOR_CURSOR)).message
        other = macro.Macro("m", "Test", "recorded", "ror", False, recording.map_size, recording.steps)
        assert "game data" in replay.run_macro(other).message
        unknown = macro.Macro("m", "Test", "recorded", "nonesuch", False, recording.map_size, recording.steps)
        assert "does not know ('nonesuch')" in replay.run_macro(unknown).message
        replay.start_macro_recording()
        assert "stop recording" in replay.run_macro(_macro(recording)).message
        replay.stop_macro_recording()
        assert _tiles(replay) == before and len(replay.edit_history.records) == records
    finally:
        close_window(replay)


def test_a_locked_view_and_an_unshowable_terrain_refuse_before_any_step(recorded, monkeypatch) -> None:
    _window, before, recording = recorded
    replay = terrain_edit_window()
    try:
        records = len(replay.edit_history.records)

        def unchanged():
            return _tiles(replay) == before and len(replay.edit_history.records) == records

        first = recording.steps[0]
        unshowable = macro.MacroStep(first.kind, {**first.data, "picks": {**first.data["picks"], "terrain_id": 250}})
        steps = (*recording.steps[:-1], unshowable)
        outcome = replay.run_macro(macro.Macro("m", "Test", "recorded", recording.game, False, recording.map_size, steps))
        # "refused: Step N", not "refused at step N": the dry pass, before step 1 ran.
        assert outcome.refused and "refused: Step 5 (Draw): terrain id 250 is not one" in outcome.message
        assert unchanged()
        # Past the dry pass, the run's own check names the step once.
        with monkeypatch.context() as patch:
            patch.setattr(type(replay), "_macro_step_refusal", lambda *_a: "")
            outcome = replay.run_macro(macro.Macro("m", "Test", "recorded", recording.game, False, recording.map_size, steps))
        assert "refused at step 5 (Draw): terrain id 250 is not one this game data shows, nothing" in outcome.message
        assert unchanged()
        monkeypatch.setattr(replay, "game_data_lock_reason", lambda family=None: "Shown with the other game's data.")
        replay._update_tool_enabled()
        outcome = replay.run_macro(_macro(recording))
        assert outcome.refused and "refused: Step 1 (Draw): Shown with the other game's data." in outcome.message
        assert unchanged()
    finally:
        close_window(replay)


def test_a_refusal_mid_run_rolls_the_whole_run_back(recorded, monkeypatch) -> None:
    _window, before, recording = recorded
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        runs = []
        original = type(replay)._macro_run_shape

        def refuse(self, ready):
            runs.append(ready)
            raise RuntimeError("forced")

        monkeypatch.setattr(type(replay), "_macro_run_shape", refuse)
        records = len(replay.edit_history.records)
        outcome = replay.run_macro(_macro(recording))
        assert runs and outcome.refused and "step 4 (Draw Rectangle)" in outcome.message
        assert _tiles(replay) == before
        assert len(replay.edit_history.records) == records and not replay.edit_history.can_redo
        monkeypatch.setattr(type(replay), "_macro_run_shape", original)
    finally:
        close_window(replay)


def test_a_refused_run_puts_the_region_back_and_says_the_redo_went(recorded, monkeypatch) -> None:
    """The region step runs first here, so the refusal at Draw Rectangle comes after it."""
    _window, before, recording = recorded
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        _tool(replay, "draw")
        _stroke(replay, [(60, 60)])
        replay.undo()
        replay.on_region_selected((5, 5, 8, 8))

        def refuse(self, ready):
            raise RuntimeError("forced")

        monkeypatch.setattr(type(replay), "_macro_run_shape", refuse)
        steps = (recording.steps[-1], *recording.steps[:-1])
        outcome = replay.run_macro(macro.Macro("m", "Test", "recorded", recording.game, False, recording.map_size, steps))
        assert outcome.refused and outcome.message.endswith("nothing changed (the redo history was cleared)")
        assert replay._region == (5, 5, 8, 8) and _tiles(replay) == before
    finally:
        close_window(replay)


@pytest.mark.parametrize("pushes", [False, True], ids=["quiet", "pushed-then-raised"])
def test_a_step_that_misses_or_raises_after_pushing_rolls_back(recorded, monkeypatch, pushes) -> None:
    """A handler that returns without its hook firing refuses
    quietly; one that pushed its own record before raising is undone with the rest."""
    _window, before, recording = recorded
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        original = type(replay)._macro_run_shape

        def run(self, ready):
            if pushes:
                # The recorded Grass rectangle is a no-op on fresh grass; Water makes it push.
                self.terrain_panel.set_terrain(WATER)
                top = self.edit_history.top_serial
                original(self, ready)
                assert self.edit_history.top_serial != top
                raise RuntimeError("forced after the push")

        monkeypatch.setattr(type(replay), "_macro_run_shape", run)
        records = len(replay.edit_history.records)
        outcome = replay.run_macro(_macro(recording))
        reason = "forced after the push" if pushes else "the tool did not apply it"
        assert outcome.refused and not outcome.applied and reason in outcome.message
        assert _tiles(replay) == before
        assert len(replay.edit_history.records) == records and not replay.edit_history.can_redo
    finally:
        close_window(replay)


def test_a_de_macro_refuses_on_an_older_format_document(recorded) -> None:
    """cross_game_refusal()'s here-legacy branch, reached through the run."""
    from pathlib import Path

    from tests.conftest import blank_window, legacy_loaded

    _window, _before, recording = recorded
    replay = blank_window(load=False)
    try:
        replay.load_scenario(Path("old.scx"), loaded=legacy_loaded())
        replay.mode_combo.setCurrentText("Terrain")
        before = _tiles(replay)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.refused and "on an AoE2:DE file" in outcome.message
        assert _tiles(replay) == before
    finally:
        close_window(replay)


def test_a_failed_rollback_is_reported_not_raised(recorded, monkeypatch) -> None:
    from descape.edit_history import HistoryMoveFailed

    _window, _before, recording = recorded
    replay = terrain_edit_window()
    try:
        _quiet(replay)

        def refuse(self, ready):
            raise RuntimeError("forced")

        def stop(*_a, **_k):
            raise HistoryMoveFailed("record 2 raised", frozenset(), [], 1, 2)

        monkeypatch.setattr(type(replay), "_macro_run_shape", refuse)
        monkeypatch.setattr(type(replay), "_move_history", stop)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.refused and outcome.applied and "stopped part way (record 2 raised)" in outcome.message
    finally:
        close_window(replay)


def test_a_planting_run_on_read_only_units_refuses_once_up_front(monkeypatch) -> None:
    window = terrain_edit_window()
    try:
        window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": True, "paint_eye_candy": False})
        window.start_macro_recording()
        _tool(window, "draw")
        _stroke(window, [(10, 10)])
        _stroke(window, [(20, 20)])
        recording = window.stop_macro_recording()
        window.undo()
        window.undo()
        before = _tiles(window)
        calls = []
        monkeypatch.setattr(type(window), "_ensure_unit_edits", lambda self: calls.append(1))
        outcome = window.run_macro(_macro(recording))
        assert outcome.refused and "units are read-only" in outcome.message
        assert calls == [1] and _tiles(window) == before
    finally:
        close_window(window)


def test_a_clone_step_with_no_clone_field_plants_by_its_boxes(monkeypatch) -> None:
    """A step a file carries without its clone field runs on Copy Terrain's box, so it refuses up front too."""
    window = terrain_edit_window()
    try:
        window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": True, "paint_eye_candy": False})
        window.scenario.map_manager.get_tile(20, 20).terrain_id = 10  # Forest Oak
        window.set_clone_source((20, 20))
        _tool(window, "clone")
        window.reset_tool_options_to({**window.tool_option_values(), "clone_terrain": True})
        window.start_macro_recording()
        _stroke(window, [(60, 60)])
        (step,) = window.stop_macro_recording().steps
        window.undo()
        bare = macro.MacroStep(step.kind, {k: v for k, v in step.data.items() if k != "clone"})
        calls = []
        monkeypatch.setattr(type(window), "_ensure_unit_edits", lambda self: calls.append(1))
        mac = macro.Macro("m", "Test", "recorded", window._file_game_dataset(), False, (120, 120), (bare,))
        outcome = window.run_macro(mac)
        assert outcome.refused and "units are read-only" in outcome.message and calls == [1]
    finally:
        close_window(window)


@pytest.mark.parametrize("case", ["layer", "elevation-clone"])
def test_a_run_whose_steps_cannot_plant_runs_on_read_only_units(monkeypatch, case) -> None:
    """Trees ticked, yet a Layer paint or an elevation-only clone plants nothing, so no up-front refusal."""
    from descape import terrain_target

    window = terrain_edit_window()
    try:
        window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": True, "paint_eye_candy": False})
        if case == "layer":
            _tool(window, "draw")
            window.terrain_target_combo.setCurrentIndex(window.terrain_target_combo.findData(terrain_target.LAYER))
        else:
            window.scenario.map_manager.get_tile(20, 20).elevation = 1
            window.set_clone_source((20, 20))
            _tool(window, "clone")
            window.reset_tool_options_to({**window.tool_option_values(), "clone_terrain": False, "clone_elevation": True})
        window.start_macro_recording()
        _stroke(window, [(60, 60)])
        recording = window.stop_macro_recording()
        assert len(recording.steps) == 1
        window.undo()
        calls = []
        monkeypatch.setattr(type(window), "_ensure_unit_edits", lambda self: calls.append(1))
        outcome = window.run_macro(_macro(recording))
        assert outcome.applied, outcome.message
        assert calls == []
    finally:
        close_window(window)


def test_the_session_comes_back_after_a_run(recorded) -> None:
    from descape import terrain_target

    _window, _before, recording = recorded
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        _tool(replay, "fill")
        replay.terrain_panel.set_terrain(5)
        replay.brush_size_spin.setValue(7)
        replay.terrain_target_combo.setCurrentIndex(replay.terrain_target_combo.findData(terrain_target.CLEAR))
        _tool(replay, "eyedropper")
        options, mode = replay.tool_option_values(), replay.mode
        assert replay.run_macro(_macro(recording)).applied
        assert replay._current_tool == "eyedropper" and replay._eyedropper_return_tool == "fill"
        assert replay.mode == mode and replay.terrain_panel.terrain_id() == 5
        assert replay.terrain_target_combo.currentData() == terrain_target.CLEAR
        assert replay.tool_option_values() == options
    finally:
        close_window(replay)


def test_a_large_fill_replays_without_asking(monkeypatch) -> None:
    window = terrain_edit_window()
    try:
        window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": True})
        window.start_macro_recording()
        _tool(window, "fill")
        window.terrain_panel.set_terrain(WATER)
        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
        window._on_fill(5, 5, Qt.NoModifier)
        recording = window.stop_macro_recording()
        assert [s.kind for s in recording.steps] == ["click"]

        def fail(*_a, **_k):
            raise AssertionError("asked during a replay")

        monkeypatch.setattr(QMessageBox, "question", staticmethod(fail))
        window.undo()
        assert window.run_macro(_macro(recording)).applied
    finally:
        close_window(window)


def test_undo_hides_a_step_and_an_unhooked_push_is_reported() -> None:
    window = terrain_edit_window()
    try:
        _quiet(window)
        window.start_macro_recording()
        _tool(window, "draw")
        _stroke(window, [(10, 10)])
        _stroke(window, [(12, 12)])
        window.undo()
        assert window._macro_recorder.step_count == 1
        window.redo()
        assert window._macro_recorder.step_count == 2
        # A stroke with no step behind it (Draw Line's commit without a span) is counted, not recorded.
        _tool(window, "draw_line")
        window.on_shape_commit([(40, 40), (41, 40)])
        recording = window.stop_macro_recording()
        assert len(recording.steps) == 2
        assert recording.unrecorded_text().startswith("Not recorded: ")
    finally:
        close_window(window)


def test_a_shift_snapped_shape_past_the_low_edge_records_and_replays() -> None:
    """The snapped end of (3, 50) -> (0, 60) is x = -7, which the
    step used to store (a MacroError out of the handler). It stores the raw span now."""
    from descape import shape_tools

    window = terrain_edit_window()
    replay = terrain_edit_window()
    try:
        for w in (window, replay):
            _quiet(w)
        window.start_macro_recording()
        _tool(window, "draw_line")
        window.terrain_panel.set_terrain(WATER)
        mm = window.scenario.map_manager
        raw = (3, 50, 0, 60)
        span = shape_tools.snapped_span("line", raw, True)
        assert span[2] < 0
        tiles = shape_tools.committed_tiles("line", span, mm.map_width, mm.map_height)
        window.on_shape_commit(tiles, span=raw, shift=True)
        recording = window.stop_macro_recording()
        assert [s.data["span"] for s in recording.steps] == [raw]
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied, outcome.message
        assert _tiles(replay) == _tiles(window)
    finally:
        close_window(window)
        close_window(replay)


def test_each_tool_records_the_rows_its_toolbar_shows() -> None:
    """macro_steps.TOOL_OPTIONS against the live row, every
    conditional row switched on (auto beach on water, an outline brush, an
    outlined rectangle, Clone's Terrain box)."""
    from PyQt5.QtWidgets import QApplication

    from descape import brush, macro_steps, settings
    from tests.conftest import shown_terrain_window

    window = shown_terrain_window(3000, 900)
    try:
        window.terrain_panel.set_terrain(WATER)
        on = {"auto_beach": True, "brush_shape": brush.BRUSH_SHAPE_SQUARE_OUTLINE, "rect_filled": False, "clone_terrain": True}
        window.reset_tool_options_to({**window.tool_option_values(), **on})
        modes = {tool.tool_id: tool.modes[0] for tool in settings.TOOLS if tool.modes}
        wrong = {}
        for tool, names in macro_steps.TOOL_OPTIONS.items():
            window.mode_combo.setCurrentText(settings.MODE_LABELS[modes.get(tool, "terrain")])
            _tool(window, tool)
            QApplication.processEvents()
            shown = {n for n, b in window.tool_option_bindings.items() if any(not w.isHidden() for w in b.widgets)}
            if shown != set(names):
                wrong[tool] = (sorted(set(names) - shown), sorted(shown - set(names)))
        assert not wrong, f"tool: (recorded but hidden, shown but not recorded) {wrong}"
    finally:
        close_window(window)


def test_a_clone_run_puts_the_users_source_and_its_marker_back() -> None:
    """The run's clone stroke moves the
    anchor and fixes an offset; the user's anchor, unfixed offset and the
    dashed marker drawn from them come back."""
    window = terrain_edit_window()
    replay = terrain_edit_window()
    try:
        for w in (window, replay):
            _quiet(w)
            _tool(w, "draw")
            w.terrain_panel.set_terrain(WATER)
            _stroke(w, [(10, 10)])
        window.start_macro_recording()
        _tool(window, "clone")
        window.set_clone_source((10, 10))
        _stroke(window, [(40, 40), (41, 40)])
        mac = _macro(window.stop_macro_recording())
        assert [s.data["clone"]["offset"] for s in mac.steps] == [(30, 30)]
        _tool(replay, "clone")
        replay.set_clone_source((5, 5))
        marker = replay.map_view._clone_marker_item
        before = marker.path().boundingRect()
        assert replay.run_macro(mac).applied
        assert (replay._clone.anchor, replay._clone.offset) == ((5, 5), None)
        assert replay._current_tool == "clone"
        assert marker.isVisible() and marker.path().boundingRect() == before
    finally:
        close_window(window)
        close_window(replay)


def test_a_second_start_keeps_the_running_recording() -> None:
    window = terrain_edit_window()
    try:
        _quiet(window)
        assert window.start_macro_recording()
        _tool(window, "elevation")
        _stroke(window, [(30, 30)])
        assert not window.start_macro_recording()
        assert [s.kind for s in window.stop_macro_recording().steps] == ["stroke"]
    finally:
        close_window(window)


def _changed(window, before):
    width = window.scenario.map_manager.map_width
    return {(i % width, i // width) for i, (old, new) in enumerate(zip(before, _tiles(window), strict=True)) if old != new}


def _record_shift_line(window, raw):
    from descape import shape_tools

    _quiet(window)
    window.start_macro_recording()
    _tool(window, "draw_line")
    window.terrain_panel.set_terrain(WATER)
    mm = window.scenario.map_manager
    tiles = shape_tools.committed_tiles("line", shape_tools.snapped_span("line", raw, True), mm.map_width, mm.map_height)
    window.on_shape_commit(tiles, span=raw, shift=True)
    return _macro(window.stop_macro_recording(), macro.ANCHOR_CURSOR), set(tiles)


def test_a_cursor_run_paints_only_what_the_clipped_drag_painted() -> None:
    """The recording clipped the snapped line at x = 0; a run
    elsewhere paints those tiles moved, not the unclipped line past them."""
    window = terrain_edit_window()
    replay = terrain_edit_window()
    try:
        mac, painted = _record_shift_line(window, (3, 50, 0, 60))
        _quiet(replay)
        before = _tiles(replay)
        x0, y0, _x1, _y1 = macro.extent(mac)
        outcome = replay.run_macro(mac, anchor_tile=(50, 50))
        assert outcome.applied, outcome.message
        dx, dy = 50 - x0, 50 - y0
        assert _changed(replay, before) == {(x + dx, y + dy) for x, y in painted}
    finally:
        close_window(window)
        close_window(replay)


def test_a_drag_whose_raw_end_leaves_the_map_still_runs_at_the_corner() -> None:
    """The snap shortens the drag, so its raw end lies outside the extent and
    would go negative at the map's corner; the shape keeps its recorded span,
    so the run paints what the drag painted, moved."""
    window = terrain_edit_window()
    replay = terrain_edit_window()
    try:
        mac, painted = _record_shift_line(window, (20, 20, 11, 17))
        with pytest.raises(macro.MacroError):
            macro.shifted(mac, -macro.extent(mac)[0], -macro.extent(mac)[1])
        _quiet(replay)
        before = _tiles(replay)
        x0, y0, _x1, _y1 = macro.extent(mac)
        outcome = replay.run_macro(mac, anchor_tile=(0, 0))
        assert outcome.applied, outcome.message
        assert _changed(replay, before) == {(x - x0, y - y0) for x, y in painted}
    finally:
        close_window(window)
        close_window(replay)
