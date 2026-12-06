"""Macro replay parity (GH #321) with the recording made through MapView's real
mouse events, so the span capture and each hook's placement are what is tested,
not direct handler calls (tests/test_macro_viewer.py holds those)."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import Qt

from descape import macro
from tests.conftest import close_window, terrain_edit_window
from tests.test_shape_tools_viewer import _move, _press, _release
from tests.test_shape_tools_viewer import _shape_window as _shown_shape_window

import conftest

# Stops a live recording first: its save prompt, like a warning box, would block offscreen.
_close = close_window


def _shape_window(tool):
    return conftest._raise_on_warn(_shown_shape_window(tool))

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

WATER = 1


def _tiles(window):
    return [(t.terrain_id, t.elevation, getattr(t, "layer", None)) for t in window.scenario.map_manager.terrain]


def _quiet(window):
    window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": False, "paint_eye_candy": False})


def _drag(window, tiles, modifiers=Qt.NoModifier):
    view = window.map_view
    _press(view, tiles[0], modifiers=modifiers)
    for tile in tiles[1:]:
        _move(view, tile, modifiers=modifiers)
    _release(view, tiles[-1])


def _record_by_mouse(window):
    """Draw, Elevate twice and Shift-Elevate, Draw Rectangle and a Select region, each a real drag."""
    _quiet(window)
    window.start_macro_recording()
    window._on_tool_selected("draw")
    window.terrain_panel.set_terrain(WATER)
    window.brush_size_spin.setValue(3)
    _drag(window, [(20, 20), (22, 20), (24, 22)])
    window._on_tool_selected("elevation")
    window.brush_size_spin.setValue(1)
    _drag(window, [(40, 40), (41, 40)])
    _drag(window, [(40, 40), (41, 40)])
    _drag(window, [(40, 40)], Qt.ShiftModifier)
    window._on_tool_selected("draw_rect")
    window.terrain_panel.set_terrain(15)
    _drag(window, [(30, 30), (34, 33)])
    window._on_tool_selected("select")
    _drag(window, [(10, 10), (14, 12)])
    return window.stop_macro_recording()


@pytest.fixture
def by_mouse():
    window = _shape_window("draw")
    replay = terrain_edit_window()
    try:
        _quiet(replay)
        before = _tiles(replay)
        recording = _record_by_mouse(window)
        yield window, replay, before, recording
    finally:
        _close(window)
        close_window(replay)


def test_a_mouse_recording_replays_to_the_same_tiles(by_mouse) -> None:
    window, replay, before, recording = by_mouse
    assert [s.kind for s in recording.steps] == ["stroke", "stroke", "stroke", "stroke", "shape", "region"]
    assert _tiles(window) != before
    mac = macro.Macro("m", "Mouse", macro.ANCHOR_RECORDED, recording.game, recording.legacy, recording.map_size, recording.steps)
    outcome = replay.run_macro(mac)
    assert outcome.applied, outcome.message
    assert _tiles(replay) == _tiles(window)
    assert replay._region == window._region


def _mac(recording, anchor=macro.ANCHOR_RECORDED):
    return macro.Macro("m", "Mouse", anchor, recording.game, recording.legacy, recording.map_size, recording.steps)


def _pattern(window, dx=0, dy=0):
    """A water source to clone from, painted by hand before any recording."""
    window._on_tool_selected("draw")
    window.terrain_panel.set_terrain(WATER)
    window.brush_size_spin.setValue(1)
    _drag(window, [(5 + dx, 5 + dy), (7 + dx, 5 + dy), (7 + dx, 6 + dy)])
    # Apart from the rest but inside a size-5 brush, so a global replace and a contiguous one differ.
    _drag(window, [(5 + dx, 7 + dy)])


def test_spray_and_both_replace_floods_replay_exactly(by_mouse, monkeypatch) -> None:
    """11a: Spray with one fixed seed in both windows; Replace Brush global and contiguous."""
    from descape import spray

    _window, replay, _before, _recording = by_mouse
    monkeypatch.setattr(spray, "new_seed", lambda: 1234)
    fresh = _shape_window("draw")
    try:
        for w in (fresh, replay):
            _quiet(w)
            _pattern(w)
        fresh.start_macro_recording()
        fresh._on_tool_selected("spray")
        fresh.terrain_panel.set_terrain(15)
        fresh.brush_size_spin.setValue(5)
        _drag(fresh, [(60, 60), (64, 60), (66, 63)])
        fresh._on_tool_selected("replace_brush")
        for flood, tile in (("global", (6, 5)), ("contiguous", (7, 6))):
            fresh.reset_tool_options_to({**fresh.tool_option_values(), "replace_flood": flood})
            fresh.terrain_panel.set_terrain(2 if flood == "global" else 3)
            _drag(fresh, [tile])
        recording = fresh.stop_macro_recording()
        assert [s.data["tool"] for s in recording.steps] == ["spray", "replace_brush", "replace_brush"]
        mm = fresh.scenario.map_manager
        assert [mm.get_tile(x, y).terrain_id for x, y in ((6, 5), (5, 7))] == [3, 2]
        assert any(mm.get_tile(x, y).terrain_id == 15 for x in range(55, 72) for y in range(55, 69))
        outcome = replay.run_macro(_mac(recording))
        assert outcome.applied, outcome.message
        assert _tiles(replay) == _tiles(fresh)
    finally:
        _close(fresh)


@pytest.mark.parametrize("source_set", ["before", "during"])
def test_a_clone_stroke_replays_and_a_cursor_run_moves_its_source_too(source_set) -> None:
    """11a: the source set before the recording, or by a Ctrl+press inside it
    (the offset fixed by the stroke's first touch); a cursor run shifts the
    target and the source together."""
    window = _shape_window("draw")
    replay = terrain_edit_window()
    moved = terrain_edit_window()
    try:
        for w in (window, replay):
            _quiet(w)
            _pattern(w)
        _quiet(moved)
        _pattern(moved, 20, 10)
        window._on_tool_selected("clone")
        window.reset_tool_options_to({**window.tool_option_values(), "clone_terrain": True, "brush_size": 1})
        if source_set == "before":
            _press(window.map_view, (5, 5), modifiers=Qt.ControlModifier)
        window.start_macro_recording()
        if source_set == "during":
            _press(window.map_view, (5, 5), modifiers=Qt.ControlModifier)
        _drag(window, [(50, 50), (52, 50), (52, 51)])
        recording = window.stop_macro_recording()
        assert [s.data["clone"]["offset"] for s in recording.steps] == [(45, 45)]
        assert replay.run_macro(_mac(recording)).applied
        assert _tiles(replay) == _tiles(window)
        mac = _mac(recording, macro.ANCHOR_CURSOR)
        x0, y0, _x1, _y1 = macro.extent(mac)
        assert moved.run_macro(mac, anchor_tile=(x0 + 20, y0 + 10)).applied
        mm, src = moved.scenario.map_manager, window.scenario.map_manager
        for x, y in [(50, 50), (51, 50), (52, 50), (52, 51)]:
            assert src.terrain[y * src.map_width + x].terrain_id == WATER
            assert mm.terrain[(y + 10) * mm.map_width + x + 20].terrain_id == WATER
    finally:
        _close(window)
        close_window(replay)
        close_window(moved)


def test_a_clone_with_elevation_refuses_on_a_non_square_map() -> None:
    """11a: Elevation ticked needs a square, writable map; the dry pass says so."""
    window = _shape_window("draw")
    replay = terrain_edit_window()
    try:
        _quiet(window)
        _pattern(window)
        window._on_tool_selected("clone")
        window.reset_tool_options_to({**window.tool_option_values(), "clone_terrain": True, "clone_elevation": True})
        window.start_macro_recording()
        _press(window.map_view, (5, 5), modifiers=Qt.ControlModifier)
        _drag(window, [(50, 50)])
        recording = window.stop_macro_recording()
        assert recording.steps[0].data["clone"]["elevation"]
        replay.scenario.map_is_square = False
        replay._update_tool_enabled()
        before = _tiles(replay)
        outcome = replay.run_macro(_mac(recording))
        assert outcome.refused and "clones elevation" in outcome.message
        assert _tiles(replay) == before
    finally:
        _close(window)
        close_window(replay)


def test_a_select_only_run_pushes_nothing_and_says_so() -> None:
    """11a (A6): a run that only selects adds no undo row."""
    window = _shape_window("select")
    replay = terrain_edit_window()
    try:
        window.start_macro_recording()
        _drag(window, [(10, 10), (14, 12)])
        recording = window.stop_macro_recording()
        records = len(replay.edit_history.records)
        outcome = replay.run_macro(_mac(recording))
        assert not outcome.applied and not outcome.refused
        assert outcome.message.endswith("changed only the selection")
        assert len(replay.edit_history.records) == records and replay._region == window._region
    finally:
        _close(window)
        close_window(replay)


def test_a_run_past_a_small_history_cap_stays_one_whole_undo() -> None:
    """T5: the run folds per step, so a cap smaller than its step count evicts no
    part of the run and at most one of the user's own entries, and one undo takes it all back."""
    window = _shape_window("elevation")
    replay = terrain_edit_window()
    try:
        _quiet(window)
        window.start_macro_recording()
        for x in range(20, 26):
            _drag(window, [(x, 30)])
        recording = window.stop_macro_recording()
        _quiet(replay)
        replay._on_tool_selected("draw")
        replay.terrain_panel.set_terrain(WATER)
        replay.brush_size_spin.setValue(1)
        _drag(replay, [(70, 70)])
        _drag(replay, [(72, 72)])
        replay.edit_history.max_records = 3
        own = [record.label for record in replay.edit_history.records]
        before = _tiles(replay)
        outcome = replay.run_macro(_mac(recording))
        assert outcome.applied, outcome.message
        # One push past the cap evicts the oldest own entry before its fold; the newest stays.
        assert [record.label for record in replay.edit_history.records] == [own[-1], 'Macro "Mouse"']
        replay.undo()
        assert _tiles(replay) == before
        replay.undo()
        assert _tiles(replay) != before
    finally:
        _close(window)
        close_window(replay)


def test_a_brushed_line_clipped_at_the_edge_replays_its_whole_brush_elsewhere() -> None:
    """The one-tile line moves with the run; the brush is laid on this map, as a
    Draw stroke's is, so a line the top edge clipped gets its full brush at row 50."""
    from descape import shape_tools

    window = _shape_window("draw_line")
    replay = terrain_edit_window()
    hand = _shape_window("draw_line")
    try:
        for w in (window, hand):
            _quiet(w)
            w.terrain_panel.set_terrain(WATER)
            w.brush_size_spin.setValue(5)
        window.start_macro_recording()
        _drag(window, [(10, 0), (20, 0)])
        mac = _mac(window.stop_macro_recording(), macro.ANCHOR_CURSOR)
        _quiet(replay)
        replay.brush_size_spin.setValue(5)
        before = _tiles(replay)
        x0, y0, _x1, _y1 = macro.extent(mac)
        assert replay.run_macro(mac, anchor_tile=(10, 50)).applied
        _drag(hand, [(10, 50), (20, 50)])
        changed = {i for i, (a, b) in enumerate(zip(before, _tiles(replay), strict=True)) if a != b}
        hand_changed = {i for i, (a, b) in enumerate(zip(before, _tiles(hand), strict=True)) if a != b}
        assert (x0, y0) == (10, 0) and changed == hand_changed
        assert len(changed) == len(shape_tools.brush_union(shape_tools.line_tiles(10, 50, 20, 50, 120, 120), 5, "square", 1, 120, 120))
    finally:
        _close(window)
        _close(hand)
        close_window(replay)


@pytest.mark.test_map
def test_a_line_recorded_on_a_small_map_is_brushed_on_the_larger_one() -> None:
    """The core clips by the recorded map, the brush by this one: at x 200 of a
    240-wide map, a brush laid by the 120-wide recorded map would paint nothing."""
    from descape import shape_tools

    window = _shape_window("draw_line")
    replay = conftest.stepped_window(conftest.TEST_MAP_PATH, show=False)
    try:
        _quiet(window)
        window.terrain_panel.set_terrain(WATER)
        window.brush_size_spin.setValue(5)
        window.start_macro_recording()
        _drag(window, [(100, 10), (119, 10)])
        mac = _mac(window.stop_macro_recording(), macro.ANCHOR_CURSOR)
        replay.mode_combo.setCurrentText("Terrain")
        _quiet(replay)
        replay.brush_size_spin.setValue(5)
        before = _tiles(replay)
        assert replay.run_macro(mac, anchor_tile=(200, 50)).applied
        mm = replay.scenario.map_manager
        want = shape_tools.brush_union(shape_tools.line_tiles(200, 50, 219, 50, 240, 240), 5, "square", 1, 240, 240)
        changed = {(i % mm.map_width, i // mm.map_width) for i, (a, b) in enumerate(zip(before, _tiles(replay), strict=True)) if a != b}
        assert changed <= set(want) and all(mm.get_tile(x, y).terrain_id == WATER for x, y in want)
    finally:
        _close(window)
        _close(replay)


def test_a_run_from_units_mode_leaves_a_closed_editor_panel_closed() -> None:
    from PyQt5.QtWidgets import QApplication

    from descape import settings

    window = _shape_window("elevation")
    replay = _shape_window("draw")
    try:
        window.start_macro_recording()
        _drag(window, [(30, 30)])
        mac = _mac(window.stop_macro_recording())
        replay.mode_combo.setCurrentText(settings.MODE_LABELS["units"])
        replay.panel_dock.close()
        QApplication.processEvents()
        assert replay.panel_dock.isHidden()
        assert replay.run_macro(mac).applied
        QApplication.processEvents()
        assert replay.mode == "units" and replay.panel_dock.isHidden()
    finally:
        _close(window)
        _close(replay)


@pytest.mark.parametrize("arrangement", ["panel tabbed behind the log", "trigger details closed"])
def test_a_run_leaves_tabbed_and_closed_docks_as_they_were(arrangement) -> None:
    from test_trigger_detail_dock import _front_tab, _settle

    from descape import settings

    window = _shape_window("elevation")
    replay = _shape_window("draw")
    try:
        window.start_macro_recording()
        _drag(window, [(30, 30)])
        mac = _mac(window.stop_macro_recording())
        if arrangement == "trigger details closed":
            replay.mode_combo.setCurrentText(settings.MODE_LABELS["triggers"])
            replay.trigger_detail_dock.toggleViewAction().trigger()

            def state():
                return replay.trigger_detail_dock.isHidden()
        else:
            # From another mode, so the run switches modes there and back.
            replay.mode_combo.setCurrentText(settings.MODE_LABELS["units"])
            replay.tabifyDockWidget(replay.log_dock, replay.panel_dock)
            replay.log_dock.raise_()

            def state():
                return _front_tab(replay, replay.log_dock)
        _settle()
        mode, before = replay.mode, state()
        assert before in (True, "Status Log")
        assert replay.run_macro(mac).applied
        _settle()
        assert replay.mode == mode and state() == before
    finally:
        _close(window)
        _close(replay)


FOREST_OAK = 10  # one tree per tile when painted as a base


def _stepped_matches_fresh_render(window, cache) -> bool:
    """Level 0 of the kept cache against a fresh numpy render. Pixels only: the
    run's undo may evict rather than patch, and a re-render reads the same sources."""
    import numpy as np

    from descape import composite_backend, render_iso

    assert window._cache is cache, "the cache was rebuilt"
    w, h = cache.canvas_dims(0)
    stitched = cache.render_rect(0, 0, w, h, mip=0)
    with composite_backend.use_backend("numpy"):
        full = render_iso.render_terrain_iso_with_proj(window.scenario, with_units=True, with_sprites=cache.sprites_enabled)[0]
    return np.array_equal(stitched, full[:h, :w])


def test_undoing_a_folded_run_with_elevation_and_trees_repaints_to_a_fresh_render(monkeypatch) -> None:
    """T3: the folded record's children are an elevation stroke and a Draw with
    Trees (itself a terrain-plus-units composite); the run, then its one undo,
    on a warm Stepped canvas, each leave every pixel as a fresh render draws it."""
    from test_brush_stroke import _warm_styled

    from descape.edit_history import CompositeDiffRecord

    window = _shape_window("elevation")
    try:
        window.reset_tool_options_to({**window.tool_option_values(), "paint_trees": True, "paint_eye_candy": False})
        window.brush_size_spin.setValue(3)
        window.start_macro_recording()
        _drag(window, [(40, 40), (42, 40)])
        window._on_tool_selected("draw")
        window.terrain_panel.set_terrain(FOREST_OAK)
        _drag(window, [(60, 60), (63, 60)])
        mac = _mac(window.stop_macro_recording())
        window.undo()
        window.undo()
        before, units = _tiles(window), len(window.scenario.unit_manager.units[0])
        cache = _warm_styled(window, "Stepped", monkeypatch)[0]
        assert window.run_macro(mac).applied
        record = window.edit_history.records[-1]
        assert isinstance(record, CompositeDiffRecord) and len(window.scenario.unit_manager.units[0]) > units
        assert {"tile", "unit"} <= set(record.kinds())
        assert _stepped_matches_fresh_render(window, cache), "the run left stale pixels"
        handed = []
        real = cache.invalidate_units

        def spy(splices, **kwargs):
            handed.append(splices)
            return real(splices, **kwargs)

        monkeypatch.setattr(cache, "invalidate_units", spy)
        window.undo()
        # The flattened fold leaves its one Trees child where the scoped undo refresh reads it.
        assert handed and handed[0], "the undo repainted the units wholesale"
        assert _tiles(window) == before and len(window.scenario.unit_manager.units[0]) == units
        assert _stepped_matches_fresh_render(window, cache), "the run's undo left stale pixels"
    finally:
        _close(window)


def test_unit_edits_made_while_recording_are_reported_not_recorded() -> None:
    """T7: a Units-mode Cut between two Draw strokes shows in "Not recorded"; the
    Unit Brush stroke before it, a real drag, is a step (Stage 3), and so is a nudge (TASK-732)."""
    from descape import settings
    from tests.unit_edit_viewer_helpers import _select

    window = _shape_window("draw")
    try:
        _quiet(window)
        window.terrain_panel.set_terrain(WATER)
        window.start_macro_recording()
        _drag(window, [(20, 20)])
        window.mode_combo.setCurrentText(settings.MODE_LABELS["units"])
        assert window.units_panel.select_owner(0) and window.units_panel.pick_object(349)
        window.unit_brush_action.setChecked(True)
        _drag(window, [(70, 70), (72, 70)])
        planted = [u.reference_id for u in window.scenario.unit_manager.units[0]][-1:]
        _select(window, *planted)
        assert window.on_unit_nudge(1, 0, Qt.ShiftModifier)
        window.cut_units()
        window.mode_combo.setCurrentText(settings.MODE_LABELS["terrain"])
        window._on_tool_selected("draw")
        _drag(window, [(30, 30)])
        recording = window.stop_macro_recording()
        assert [s.data["tool"] for s in recording.steps] == ["draw", "unit_brush", "select", "draw"]
        assert recording.steps[2].data["op"] == "nudge"
        brush = recording.steps[1].data
        assert brush["button"] == "left" and brush["picks"]["object_id"] == 349 and brush["picks"]["owner"] == 0
        assert dict(recording.unrecorded) == {"Cut unit": 1}
    finally:
        _close(window)


def test_a_clone_whose_moved_source_leaves_the_map_clips_as_by_hand() -> None:
    """11a: a cursor run moves the source off the left edge for part of the
    stroke; those tiles stay as they are, as a hand stroke with that offset leaves them."""
    window, replay, hand = _shape_window("draw"), terrain_edit_window(), _shape_window("draw")
    try:
        for w in (window, replay, hand):
            _quiet(w)
            _pattern(w, -5, 0)
            _pattern(w)
        for w in (window, hand):
            w._on_tool_selected("clone")
            w.reset_tool_options_to({**w.tool_option_values(), "clone_terrain": True, "brush_size": 1})
        _press(window.map_view, (5, 5), modifiers=Qt.ControlModifier)
        window.start_macro_recording()
        _drag(window, [(50, 50), (54, 50)])
        mac = _mac(window.stop_macro_recording(), macro.ANCHOR_CURSOR)
        before = _tiles(replay)
        # Moved by (-8, 0): targets x 42..46, sources x -3..1.
        assert replay.run_macro(mac, anchor_tile=(42, 50)).applied
        _press(hand.map_view, (0, 5), modifiers=Qt.ControlModifier)
        _drag(hand, [(45, 50), (42, 50), (46, 50)])
        changed = {i for i, (a, b) in enumerate(zip(before, _tiles(replay), strict=True)) if a != b}
        hand_changed = {i for i, (a, b) in enumerate(zip(before, _tiles(hand), strict=True)) if a != b}
        width = replay.scenario.map_manager.map_width
        assert changed == hand_changed == {50 * width + x for x in (45, 46)}
    finally:
        _close(window)
        _close(hand)
        close_window(replay)


def _by_hand_with_a_turn(window):
    """A stroke, a Paint Can click, a rectangle and a Select drag of a non-square region turned
    once, each through MapView's mouse events (the turn through its menu entry and Enter)."""
    from descape import region_transform

    _quiet(window)
    window.start_macro_recording()
    window._on_tool_selected("draw")
    window.terrain_panel.set_terrain(WATER)
    window.brush_size_spin.setValue(2)
    _drag(window, [(20, 20), (23, 20), (24, 22)])
    window._on_tool_selected("fill")
    window.terrain_panel.set_terrain(15)
    _drag(window, [(21, 20)])
    window._on_tool_selected("draw_rect")
    window.terrain_panel.set_terrain(WATER)
    _drag(window, [(30, 30), (34, 33)])
    window._on_tool_selected("select")
    _drag(window, [(18, 18), (25, 21)])
    window.on_selection_transform(region_transform.ROTATE_CW)
    assert window._apply_lift_key()
    return window.stop_macro_recording()


def test_edits_saved_from_history_run_like_a_recording_of_them(monkeypatch) -> None:
    """TASK-733: the same gestures made with no recording, every row saved from History, then
    run at another anchor, give the document the recorded macro gives there."""
    from descape import macro_dialogs

    recorder, hand, ran_recorded, ran_saved = (_shape_window("draw") for _ in range(4))
    try:
        recording = _by_hand_with_a_turn(recorder)
        monkeypatch.setattr(hand, "start_macro_recording", lambda: True)
        monkeypatch.setattr(hand, "stop_macro_recording", lambda: None)
        _by_hand_with_a_turn(hand)
        saved = []
        monkeypatch.setattr(macro_dialogs, "prompt_save", lambda window, rec, **kw: saved.append((rec, kw)) or True)
        assert hand._save_history_macro(range(1, len(hand.edit_history.records) + 1))
        (from_history, kw), = saved
        assert kw == {"source": macro_dialogs.HISTORY} and not from_history.unrecorded
        assert [s.kind for s in from_history.steps] == ["stroke", "click", "shape", "region", "transform"]
        for window, rec in ((ran_recorded, recording), (ran_saved, from_history)):
            _quiet(window)
            outcome = window.run_macro(_mac(rec, macro.ANCHOR_CURSOR), anchor_tile=(60, 50))
            assert outcome.applied, outcome.message
        assert _tiles(ran_saved) == _tiles(ran_recorded) != _tiles(hand)
    finally:
        for window in (recorder, hand, ran_recorded, ran_saved):
            _close(window)
