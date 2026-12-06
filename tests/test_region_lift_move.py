"""Move a committed Select region's contents (TASK-448): Ctrl+drag inside it,
or a plain drag once it is lifted, through a real offscreen ViewerWindow and
real MapView press / move / release events. The move composes into the
TASK-256 lift, so a run of moves, flips and turns is one undo record.

Every ViewerWindow() here must call edit_history.mark_saved() before close().
"""

from __future__ import annotations

import math

import pytest
from test_region_rotate import _add, _close, _last_status
from test_region_select import _select_window
from test_selection_transform_viewer import (
    _A,
    _B,
    _C,
    ARCHER,
    GATE,
    HOUSE,
    WALL,
    _copy,
    _key,
    _paint,
    _raise,
    _region_tiles,
    _state,
)

from descape import region_transform, render_units
from descape.mirror_tools import compose, walls_are_radian

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

AROUND = (30, 30, 60, 60)


def _event(kind, map_view, tile, buttons, ctrl: bool):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QMouseEvent

    pos = conftest.polygon_viewport_pos(map_view, *tile)
    button = Qt.NoButton if kind == "move" else Qt.LeftButton
    modifiers = Qt.ControlModifier if ctrl else Qt.NoModifier
    from PyQt5.QtCore import QEvent

    qkind = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove, "release": QEvent.MouseButtonRelease}[kind]
    return QMouseEvent(qkind, pos, button, buttons, modifiers)


def _drag(window, a, b, ctrl: bool = False) -> None:
    from PyQt5.QtCore import Qt

    view = window.map_view
    view.mousePressEvent(_event("press", view, a, Qt.LeftButton, ctrl))
    view.mouseMoveEvent(_event("move", view, b, Qt.LeftButton, ctrl))
    view.mouseReleaseEvent(_event("release", view, b, Qt.NoButton, ctrl))


def _scene(window):
    """A square region with patterned ground, a raised tile, a facing archer
    and a 2x2 house. Returns (rect, archer, house)."""
    rect = (40, 40, 46, 46)
    _paint(window, (36, 36, 56, 56), lambda x, y: _C)
    _paint(window, rect, lambda x, y: (_A, _B, _C)[(x * 7 + y * 3) % 3])
    _raise(window, [(41, 41, 1)])
    archer, house = _add(
        window, [(1, ARCHER, 40.5, 44.5, 1.25, None), (1, HOUSE, *render_units.span_anchor(43, 41, 2, 2), 0.0, None)]
    )
    window.on_region_selected(rect)
    return rect, archer, house


def _shifted(rect, dx, dy):
    return (rect[0] + dx, rect[1] + dy, rect[2] + dx, rect[3] + dy)


def test_ctrl_drag_moves_ground_and_units_in_one_record_keeping_identity_and_the_vacated_tiles():
    window = _select_window()
    try:
        rect, archer, house = _scene(window)
        first = _copy(window, rect)
        refs = (archer.reference_id, house.reference_id)
        archer_rotation = archer.rotation
        before_tiles, before_units = _region_tiles(window, AROUND), _state(window)
        vacated = (40, 40, 46, 43)  # the rows the moved region no longer covers
        vacated_before = _region_tiles(window, vacated)
        depth = len(window.edit_history.records)

        _drag(window, (42, 42), (44, 45), ctrl=True)

        moved = _shifted(rect, 2, 3)
        assert window._region == moved
        assert len(window.edit_history.records) == depth + 1
        assert window.edit_history.peek_undo().label == "Move region"
        assert _last_status(window) == "Moved region to (42, 43) (Enter to apply, Esc to undo)"
        assert (archer.reference_id, house.reference_id) == refs
        assert (archer.x, archer.y, archer.rotation) == (42.5, 47.5, archer_rotation)
        assert (house.x, house.y) == render_units.span_anchor(45, 44, 2, 2)
        got = _copy(window, moved)
        assert (got.terrain_ids, got.elevations) == (first.terrain_ids, first.elevations)
        assert _region_tiles(window, vacated) == vacated_before, "D1: the tiles it leaves keep their ground"

        window.undo()
        assert _region_tiles(window, AROUND) == before_tiles
        assert _state(window) == before_units
    finally:
        _close(window)


def test_flip_move_turn_and_a_plain_drag_are_one_record_and_escape_restores_the_first_state():
    from PyQt5.QtCore import Qt

    window = _select_window()
    try:
        rect, _archer, _house = _scene(window)
        first = _copy(window, rect)
        start_tiles, start_units = _region_tiles(window, AROUND), _state(window)
        depth = len(window.edit_history.records)

        window.flip_horizontal_action.trigger()
        _drag(window, (42, 42), (45, 42), ctrl=True)
        window.rotate_cw_action.trigger()
        assert window.map_view._region_movable, "a lifted region drags without Ctrl"
        _drag(window, (44, 44), (44, 46))

        assert len(window.edit_history.records) == depth + 1
        lift = window._live_lift("region")
        assert lift.offset == (3, 2)
        element = compose(region_transform.ROTATE_CW, region_transform.FLIP_WEST_NORTH)
        assert lift.element == element
        moved = _shifted(rect, 3, 2)
        assert window._region == moved
        expected = region_transform.transform_block(first, element, False).block
        got = _copy(window, moved)
        assert (got.terrain_ids, got.elevations) == (expected.terrain_ids, expected.elevations)

        _key(window, Qt.Key_Escape)
        assert _last_status(window) == "Reverted to before the first flip, turn or move"
        assert _region_tiles(window, AROUND) == start_tiles
        assert _state(window) == start_units
        assert window._region == rect and window._lift is None
    finally:
        _close(window)


def test_four_turns_after_a_move_return_the_moved_region_exactly():
    """A turn after a move pivots on the moved region's own centre."""
    window = _select_window()
    try:
        rect, _archer, _house = _scene(window)
        _drag(window, (42, 42), (46, 44), ctrl=True)
        moved_tiles, moved_units = _region_tiles(window, AROUND), _state(window)
        for _ in range(4):
            window.rotate_cw_action.trigger()
        assert window._region == _shifted(rect, 4, 2)
        assert _region_tiles(window, AROUND) == moved_tiles
        assert _state(window) == moved_units
    finally:
        _close(window)


def test_enter_applies_the_move_and_the_next_plain_drag_inside_starts_a_new_selection():
    from PyQt5.QtCore import Qt

    window = _select_window()
    try:
        _scene(window)
        _drag(window, (42, 42), (43, 42), ctrl=True)
        _key(window, Qt.Key_Return)
        assert _last_status(window) == "Applied move"
        assert window._lift is None and not window.map_view._region_movable
        records = len(window.edit_history.records)
        _drag(window, (43, 43), (44, 44))
        assert window._region == (43, 43, 45, 45)
        assert len(window.edit_history.records) == records
    finally:
        _close(window)


def test_plain_drag_in_an_unlifted_region_and_ctrl_drag_outside_it_select():
    window = _select_window()
    try:
        _rect, _archer, _house = _scene(window)
        assert window.map_view._region_ctrl_movable and not window.map_view._region_movable
        before = _state(window)
        _drag(window, (42, 42), (43, 43))
        assert window._region == (42, 42, 44, 44)
        _drag(window, (50, 50), (52, 52), ctrl=True)
        assert window._region == (50, 50, 53, 53)
        assert _state(window) == before and window._lift is None
    finally:
        _close(window)


def test_a_zero_delta_ctrl_press_release_keeps_the_region_and_writes_nothing():
    window = _select_window()
    try:
        rect, _archer, _house = _scene(window)
        records = len(window.edit_history.records)
        _drag(window, (42, 42), (42, 42), ctrl=True)
        assert window._region == rect and window._lift is None
        assert len(window.edit_history.records) == records
    finally:
        _close(window)


def test_a_move_off_the_map_or_onto_a_unit_is_refused_and_free_placement_lets_the_unit_case_through():
    window = _select_window()
    try:
        _rect, archer, _house = _scene(window)
        _add(window, [(2, ARCHER, 40.5, 50.5, 0.0, None)])  # where the region's archer lands below
        _drag(window, (42, 42), (42, 42 + 2), ctrl=True)  # a harmless move first, so a lift is live
        lift = window._live_lift("region")
        before = (_region_tiles(window, AROUND), _state(window))
        mm = window.scenario.map_manager
        window.on_region_move(mm.map_width, 0)
        assert "would land off the map" in _last_status(window)
        window.on_region_move(0, 4)
        assert "can't go there" in _last_status(window)
        assert (_region_tiles(window, AROUND), _state(window)) == before
        assert window._live_lift("region") is lift, "a refused move keeps the lift"
        window.unrestricted_check.setChecked(True)
        window.on_region_move(0, 4)
        assert (archer.x, archer.y) == (40.5, 50.5)
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


def test_a_garrisoned_occupant_moves_with_its_host():
    window = _select_window()
    try:
        rect = (40, 40, 44, 44)
        _paint(window, rect, lambda x, y: _A)
        house, villager = _add(
            window,
            [(1, HOUSE, *render_units.span_anchor(41, 41, 2, 2), 0.0, None), (1, 83, 70.5, 70.5, 0.0, 0)],
        )
        window.on_region_selected(rect)
        _drag(window, (41, 41), (43, 41), ctrl=True)
        assert (house.x, villager.x) == (render_units.span_anchor(43, 41, 2, 2)[0], 72.5)
        assert villager.garrisoned_in_id == house.reference_id
    finally:
        _close(window)


@pytest.mark.parametrize("gate", ["map_is_square", "terrain_write_supported", "lock"])
def test_a_ctrl_drag_where_the_region_cannot_be_written_logs_why_and_changes_nothing(gate, monkeypatch):
    window = _select_window()
    try:
        rect, _archer, _house = _scene(window)
        before = (_region_tiles(window, AROUND), _state(window))
        if gate == "lock":
            monkeypatch.setattr(window, "game_data_lock_reason", lambda family=None: "Shown with the other game's data.")
        else:
            setattr(window.scenario, gate, False)
        _drag(window, (42, 42), (44, 44), ctrl=True)
        assert _last_status(window).startswith("Move: ")
        assert (_region_tiles(window, AROUND), _state(window)) == before
        assert window._region == rect and window._lift is None
    finally:
        if gate != "lock":
            setattr(window.scenario, gate, True)
        _close(window)


def test_in_triggers_mode_a_ctrl_drag_is_a_plain_select_drag():
    window = _select_window()
    try:
        _scene(window)
        window.mode_combo.setCurrentText("Triggers")
        window._on_tool_selected("select")
        assert not window.map_view._region_ctrl_movable
        before = _state(window)
        _drag(window, (42, 42), (44, 44), ctrl=True)
        assert window._region == (42, 42, 45, 45)
        assert _state(window) == before
    finally:
        _close(window)


# --- walls reshape on a move (D4) ------------------------------------------------


def _wall_row(window, xs, y: int = 30, owners=None):
    """An x run of walls at row `y`: its ends shape 2, its middles 0. {x: wall}."""
    owners = owners or {}
    model = window._ensure_unit_edits()
    players = sorted({1, *owners.values()})
    walls = {}
    with window._unit_edit(model, "Add", players):
        for x in xs:
            shape = 2.0 if x in (xs[0], xs[-1]) else 0.0
            walls[x] = model.add(owners.get(x, 1), WALL, x + 0.5, y + 0.5, rotation=shape)
    return walls


def test_moving_one_end_of_a_wall_run_reshapes_both_halves_in_one_record():
    window = _select_window()
    try:
        # Wall 33 belongs to a player with no member in the region, so a whole-list snapshot would miss it.
        walls = _wall_row(window, list(range(30, 38)), owners={33: 2})
        (beside,) = _add(window, [(2, WALL, 38.5, 35.5, 0.0, None)])  # stale 0, beside the first destination
        window.on_region_selected((34, 28, 38, 32))
        before = _state(window)
        depth = len(window.edit_history.records)

        window.on_region_move(0, 5)

        assert [walls[x].rotation for x in (34, 35, 36, 37)] == [2.0, 0.0, 0.0, 0.0], "37 now runs on into 38"
        assert walls[33].rotation == 2.0, "the staying wall lost its neighbour"
        assert beside.rotation == 2.0, "the staying wall the run now ends against re-derived"
        assert _last_status(window).startswith("Moved region to (34, 33), reshaping 2 adjacent")
        assert len(window.edit_history.records) == depth + 1

        window.on_region_move(0, 2)  # a second move: the first destination's neighbour gets its shape back
        assert beside.rotation == 0.0
        assert walls[33].rotation == 2.0 and walls[34].y == 37.5
        window.undo()
        assert _state(window) == before
    finally:
        _close(window)


def test_two_moves_then_escape_put_every_shape_back():
    from PyQt5.QtCore import Qt

    window = _select_window()
    try:
        _wall_row(window, list(range(30, 38)), owners={33: 2})
        window.on_region_selected((34, 28, 38, 32))
        before = _state(window)
        window.on_region_move(0, 5)
        window.on_region_move(3, 0)
        _key(window, Qt.Key_Escape)
        assert _state(window) == before
    finally:
        _close(window)


def test_a_turn_without_a_move_leaves_the_neighbours_shapes_alone():
    """TASK-256's rule: only a step with a non-zero offset reshapes neighbours."""
    window = _select_window()
    try:
        walls = _wall_row(window, list(range(30, 38)))
        window.on_region_selected((34, 28, 38, 32))
        window.rotate_cw_action.trigger()
        assert walls[33].rotation == 0.0
        assert len({walls[x].x for x in (34, 35, 36, 37)}) == 1, "the carried run turned to a column"
        window.on_region_move(0, 4)  # now a move: the neighbour re-derives
        assert walls[33].rotation == 2.0
    finally:
        _close(window)


def test_a_turned_then_moved_gate_lands_as_its_sibling_through_the_move_plan(monkeypatch):
    window = _select_window()
    try:
        _wall_row(window, [40, 41])
        _wall_row(window, [46, 47])
        (gate,) = _add(window, [(1, GATE, *render_units.span_anchor(42, 30, 4, 1), 7.0, None)])
        window.on_region_selected((40, 26, 48, 34))
        window.rotate_cw_action.trigger()
        turned = gate.unit_const
        assert turned != GATE
        seen = []
        real = window._move_plan
        monkeypatch.setattr(
            window, "_move_plan", lambda model, moves, **kw: (seen.append(kw), real(model, moves, **kw))[1]
        )
        window.on_region_move(5, 0)
        assert gate.unit_const == turned
        assert seen and seen[-1]["gate_walls"] is False
        assert seen[-1]["consts"] == {id(gate): turned}
        shapes = {(int(u.x), int(u.y)): u.rotation for u in window.scenario.unit_manager.units[1] if u.unit_const == WALL}
        # The carried walls at the turned gate's landing ends join it: its new footprint, not the stored one, decides.
        assert (shapes[(48, 27)], shapes[(48, 32)]) == (1.0, 1.0)
    finally:
        _close(window)


def test_a_move_in_a_radian_file_writes_literal_shapes_and_undo_restores_the_radian_verdict(monkeypatch):
    window = _select_window()
    try:
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Add", [1]):
            for x in range(34, 38):
                model.add(1, WALL, x + 0.5, 30.5, rotation=2 * math.pi / 5)
        units = lambda: [u for us in window.scenario.unit_manager.units for u in us]  # noqa: E731
        assert walls_are_radian(units())
        window.on_region_selected((34, 28, 38, 32))
        invalidated = []
        real = window._cache.invalidate_units
        monkeypatch.setattr(window._cache, "invalidate_units", lambda *a, **k: (invalidated.append(1), real(*a, **k))[1])
        window.on_region_move(0, 4)
        assert invalidated, "a flipped radian verdict redraws every wall"
        assert not walls_are_radian(units())
        window.undo()
        assert walls_are_radian(units())
    finally:
        _close(window)


def test_a_plain_drag_whose_lift_lapses_mid_drag_is_cancelled_not_a_new_move():
    from PyQt5.QtCore import Qt

    window = _select_window()
    try:
        _scene(window)
        _drag(window, (42, 42), (43, 42), ctrl=True)
        view = window.map_view
        view.mousePressEvent(_event("press", view, (44, 44), Qt.LeftButton, False))
        window.undo()  # the lift lapses while the button is held
        assert view._move_anchor is None
        records = len(window.edit_history.records)
        view.mouseReleaseEvent(_event("release", view, (44, 46), Qt.NoButton, False))
        assert window._lift is None and window.edit_history.can_redo
        assert len(window.edit_history.records) == records
    finally:
        _close(window)


def test_a_ctrl_drag_inside_an_armed_paste_re_places_the_paste():
    window = _select_window()
    try:
        _paint(window, (0, 0, 3, 3), lambda x, y: _A)
        window.on_region_selected((0, 0, 3, 3))
        window.copy_region()
        window.on_hover((20, 20))
        window.paste_region()
        _drag(window, (21, 21), (24, 21), ctrl=True)
        assert _last_status(window).startswith("Moved pasted region to (23, 20)")
        assert window._lift is None
    finally:
        _close(window)


def test_a_recorded_flip_then_a_move_records_no_step_and_lists_the_move():
    window = _select_window()
    try:
        _scene(window)
        window.start_macro_recording()
        window.flip_horizontal_action.trigger()
        window.on_region_move(1, 0)
        recording = window.stop_macro_recording()
        assert [s.kind for s in recording.steps] == []
        assert dict(recording.unrecorded) == {"Move region": 1}
    finally:
        _close(window)
