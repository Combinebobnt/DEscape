"""Flip and turn a selection in place (TASK-256), through a real offscreen
ViewerWindow: Edit > Flip Selection and Rotate Selection's Rotate Group pair on
a Units-mode selection and on a committed Select region, plus the top-down
Flat flip fix for a pasted region.

Built on tests/test_region_rotate.py's helpers. Every ViewerWindow() here must
call edit_history.mark_saved() before close().
"""

from __future__ import annotations

import pytest
from test_region_rotate import _add, _close, _last_status, _paste, _setup, _tiles
from test_region_select import _select_window

from descape import gate_orientation, region_transform, render_units, unit_model, unit_pick
from descape.mirror_tools import compose, facing_image
from descape.scatter_dialog import units_region

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

ARCHER = 4  # ANGLE, 16 facings
VILLAGER = 83
HOUSE = 70  # 2x2
CASTLE = 82  # 4x4
WALL = 117  # five wall shapes, solid
GATE = 64  # stone gate, (4, 1); its siblings are (4, 4), (1, 4), (4, 4)


def _top_down(window) -> None:
    """Top-down Flat: Flat with Isometric View off (ViewerWindow._render_style "flat")."""
    window.iso_action.setChecked(False)
    assert window._render_style == "flat"


def _units_window():
    window = _select_window()
    window.mode_combo.setCurrentText("Units")
    window._on_tool_selected("select")
    return window


def _select(window, units, player: int = 1) -> None:
    window._selection = [unit_pick.unit_key(player, unit) for unit in units]
    window._refresh_selection_view()


def _group(window):
    """A facing archer, a stone gate in a wall run and a 2x2 house off centre, selected."""
    units = _add(
        window,
        [
            (1, ARCHER, 40.5, 40.5, 1.25, None),
            (1, WALL, 42.5, 44.5, 0.0, None),
            (1, GATE, *render_units.span_anchor(43, 44, 4, 1), 7.0, None),
            (1, WALL, 47.5, 44.5, 0.0, None),
            (1, HOUSE, *render_units.span_anchor(46, 39, 2, 2), 0.0, None),
        ],
    )
    _select(window, units)
    return units


def _state(window) -> list:
    """Every unit's every field, with its reference_id, in list order."""
    return [
        (player, unit.reference_id, unit_model.unit_state(unit))
        for player, units in enumerate(window.scenario.unit_manager.units)
        for unit in units
    ]


def _expected(units, element):
    """plan_in_place() for `units` as they stand now, about their footprint box."""
    firsts = [region_transform.FirstUnit(i, u.unit_const, u.x, u.y, u.rotation) for i, u in enumerate(units)]
    return region_transform.plan_in_place(firsts, element, units_region(units, 120, 120), False)


def _key(window, key) -> None:
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QKeyEvent

    window.map_view.keyPressEvent(QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))


def test_flip_west_north_of_a_paste_in_top_down_flat_mirrors_left_right_on_screen():
    window = _select_window()
    try:
        _top_down(window)
        _setup(window, units=False)
        _paste(window)
        source = window._paste_move.block
        window.flip_horizontal_action.trigger()
        assert _last_status(window) == "Flipped pasted region West ↔ North"
        assert window._paste_move.element == "mx"
        expected = region_transform.transform_block(source, "mx", False).block
        x0, y0 = window._paste_move.anchor
        mm = window.scenario.map_manager
        got = tuple(
            mm.terrain[(y0 + y) * mm.map_width + x0 + x].terrain_id
            for y in range(expected.height)
            for x in range(expected.width)
        )
        assert got == expected.terrain_ids
        # The block's first row is its own first row reversed: left/right on screen.
        assert got[: expected.width] == tuple(reversed(source.terrain_ids[: source.width]))
        window.flip_vertical_action.trigger()
        assert window._paste_move.element == "r2"
    finally:
        _close(window)


def test_a_flip_of_a_non_square_paste_in_stepped_keeps_its_rectangle():
    """TASK-613: a screen mirror swapped the tile axes, so the flipped paste
    landed where a quarter turn puts it."""
    window = _select_window()
    try:
        assert window._render_style != "flat"
        _setup(window, units=False)
        _paste(window)
        plain, region = _tiles(window), window._region
        assert region[2] - region[0] != region[3] - region[1]
        window.flip_horizontal_action.trigger()
        assert window._paste_move.element == region_transform.FLIP_WEST_NORTH
        assert window._region == region
        assert _tiles(window) != plain
    finally:
        _close(window)


# --- a Units-mode selection, flipped and turned as one group --------------------


def test_flip_moves_the_group_about_its_shared_centre_keeping_identity_and_undo_restores_every_field():
    window = _units_window()
    try:
        units = _group(window)
        archer, wall, gate, _wall2, _house = units
        refs = [u.reference_id for u in units]
        plan = _expected(units, region_transform.FLIP_WEST_NORTH)
        before = _state(window)
        depth = len(window.edit_history.records)
        window.flip_horizontal_action.trigger()
        assert _last_status(window) == "Flipped 5 units West ↔ North (Enter to apply, Esc to undo)"
        assert len(window.edit_history.records) == depth + 1
        assert [u.reference_id for u in units] == refs
        assert [(u.unit_const, u.x, u.y) for u in units] == [(i.unit_const, i.x, i.y) for i in plan.images]
        assert gate.unit_const == GATE, "a run along a tile axis keeps its run (TASK-613)"
        assert float(wall.rotation) == 0.0
        assert archer.rotation == facing_image(1.25, region_transform.FLIP_WEST_NORTH, 16)
        # A trigger naming the archer still finds it, at its new tile.
        ref = window._unit_reference_index().get(archer.reference_id)
        assert ref is not None and ref.own_tile == (int(archer.x), int(archer.y))
        window.undo()
        assert _state(window) == before
    finally:
        _close(window)


def test_flip_west_north_sends_a_diagonal_gate_and_wall_to_the_other_diagonal():
    window = _units_window()
    try:
        diagonal = gate_orientation.orientation_siblings(GATE)[1]
        other = gate_orientation.orientation_siblings(GATE)[3]
        units = _add(
            window,
            [
                (1, diagonal, *render_units.span_anchor(43, 40, 4, 4), 0.0, None),
                (1, WALL, 40.5, 40.5, 3.0, None),
                (1, ARCHER, 48.5, 45.5, 0.0, None),
            ],
        )
        gate, wall, _archer = units
        _select(window, units)
        before = _state(window)
        window.flip_horizontal_action.trigger()
        assert gate.unit_const == other
        assert float(wall.rotation) == 4.0
        window.undo()
        assert _state(window) == before
    finally:
        _close(window)


def test_a_run_of_flips_and_turns_is_one_record_whose_undo_restores_the_first_state():
    window = _units_window()
    try:
        _group(window)
        before = _state(window)
        depth = len(window.edit_history.records)
        window.flip_horizontal_action.trigger()
        window.rotate_group_cw_action.trigger()
        window.flip_vertical_action.trigger()
        assert len(window.edit_history.records) == depth + 1
        assert window._live_lift("units").element == compose(
            region_transform.FLIP_WEST_SOUTH, compose(region_transform.ROTATE_CW, region_transform.FLIP_WEST_NORTH)
        )
        assert _last_status(window) == "Flipped 5 units West ↔ South"
        window.undo()
        assert _state(window) == before
        assert window._lift is None
    finally:
        _close(window)


def test_four_group_turns_give_back_the_first_state_exactly_with_the_lift_alive():
    window = _units_window()
    try:
        units = _add(
            window,
            [
                (1, ARCHER, 41.29999923706055, 40.70000076293945, 1.25, None),  # off-grid facing and point
                (1, HOUSE, 44.5, 40.5, 0.0, None),  # off parity
                (1, GATE, *render_units.span_anchor(40, 43, 4, 1), 7.0, None),
                (1, WALL, 46.5, 42.5, 3.0, None),
            ],
        )
        _select(window, units)
        before = _state(window)
        base = window.edit_history.peek_undo()
        for _ in range(4):
            window.rotate_group_cw_action.trigger()
            assert window._live_lift("units") is not None
        assert _state(window) == before
        assert window.edit_history.peek_undo() is base
        assert window._live_lift("units").element == "id"
    finally:
        _close(window)


def test_enter_keeps_the_result_and_the_next_flip_starts_a_new_record():
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        _group(window)
        depth = len(window.edit_history.records)
        window.flip_horizontal_action.trigger()
        flipped = _state(window)
        _key(window, Qt.Key_Return)
        assert _last_status(window) == "Applied flip"
        assert window._lift is None and _state(window) == flipped
        window.flip_horizontal_action.trigger()
        assert len(window.edit_history.records) == depth + 2
        assert _last_status(window).endswith("(Enter to apply, Esc to undo)")
    finally:
        _close(window)


def test_escape_reverts_and_keeps_the_selection_then_a_second_escape_clears_it():
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        _group(window)
        selection = list(window._selection)
        before = _state(window)
        window.flip_horizontal_action.trigger()
        window.rotate_group_ccw_action.trigger()
        _key(window, Qt.Key_Escape)
        assert _last_status(window) == "Reverted to before the first flip, turn or move"
        assert _state(window) == before
        assert window._selection == selection and window._lift is None
        _key(window, Qt.Key_Escape)
        assert window._selection == []
    finally:
        _close(window)


@pytest.mark.parametrize("between", ["reselect", "deselect", "nudge"])
def test_a_selection_change_or_another_edit_between_two_flips_makes_two_records(between):
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        units = _group(window)
        keys = list(window._selection)
        depth = len(window.edit_history.records)
        window.flip_horizontal_action.trigger()
        if between == "reselect":
            window.on_marquee_select(keys, Qt.NoModifier)  # the same keys, by a new gesture
        elif between == "deselect":
            window.deselect_units()
            _select(window, units)
        else:
            assert window.on_unit_nudge(1, 0, Qt.NoModifier)
        window.flip_horizontal_action.trigger()
        assert len(window.edit_history.records) == depth + (3 if between == "nudge" else 2)
    finally:
        _close(window)


def test_a_refused_turn_mid_lift_changes_nothing_and_free_placement_lets_it_through():
    window = _units_window()
    try:
        units = _add(window, [(1, HOUSE, *render_units.span_anchor(40, 40, 2, 2), 0.0, None), (1, ARCHER, 45.5, 40.5, 0.0, None)])
        _house, archer = units
        firsts = [region_transform.FirstUnit(i, u.unit_const, u.x, u.y, u.rotation) for i, u in enumerate(units)]
        rect = units_region(units, 120, 120)
        flip = region_transform.FLIP_WEST_NORTH
        turned = compose(region_transform.ROTATE_CW, flip)
        target = region_transform.plan_in_place(firsts, turned, rect, False).images[1]
        tile = (int(target.x), int(target.y))
        flipped = region_transform.plan_in_place(firsts, flip, rect, False).images
        assert all((int(i.x), int(i.y)) != tile for i in flipped), "the blocker must not block the first flip"
        _add(window, [(2, WALL, tile[0] + 0.5, tile[1] + 0.5, 0.0, None)])
        _select(window, units)
        window.flip_horizontal_action.trigger()
        lift, after_flip = window._lift, _state(window)
        depth, cursor = len(window.edit_history.records), window.edit_history.cursor
        window.rotate_group_cw_action.trigger()
        assert _last_status(window).startswith("Rotate Group: 1 of 2 units can't go there (first: blocked by ")
        assert window._lift is lift and _state(window) == after_flip
        assert (len(window.edit_history.records), window.edit_history.cursor) == (depth, cursor)
        window.unrestricted_check.setChecked(True)
        window.rotate_group_cw_action.trigger()
        assert (int(archer.x), int(archer.y)) == tile
        assert window._live_lift("units").element == turned
        assert len(window.edit_history.records) == depth
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


def test_a_turn_off_the_map_is_refused_even_with_free_placement_and_creates_no_lift():
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        _select(window, _add(window, [(1, ARCHER, 50.5, 0.5, 0.0, None), (1, ARCHER, 59.5, 1.5, 0.0, None)]))
        window.unrestricted_check.setChecked(True)
        before = _state(window)
        depth = len(window.edit_history.records)
        window.rotate_group_cw_action.trigger()
        assert _last_status(window) == "Rotate Group: part of the selection would land off the map, move it inward first"
        assert _state(window) == before and len(window.edit_history.records) == depth
        assert window._lift is None
        _key(window, Qt.Key_Escape)  # no lift to revert: today's Escape clears the selection
        assert window._selection == []
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


def test_a_gate_is_placed_by_its_turned_siblings_footprint():
    """The (4, 1) gate's turn is a (1, 4) sibling whose column reaches tile
    (41, 38), well clear of the old row at y = 40, where a wall stands."""
    window = _units_window()
    try:
        (gate,) = _add(window, [(1, GATE, *render_units.span_anchor(40, 40, 4, 1), 7.0, None)])
        _add(window, [(2, WALL, 41.5, 38.5, 0.0, None)])
        _select(window, [gate])
        before = _state(window)
        window.rotate_group_cw_action.trigger()
        assert _last_status(window).startswith("Rotate Group: 1 of 1 units can't go there (first: blocked by ")
        assert _state(window) == before and window._lift is None
    finally:
        _close(window)


def test_an_occupant_rides_onto_its_hosts_new_point_and_one_stored_away_leaves_the_pivot_alone():
    window = _units_window()
    try:
        castle, archer = _add(
            window, [(1, CASTLE, *render_units.span_anchor(40, 40, 4, 4), 0.0, None), (1, ARCHER, 47.5, 41.5, 0.0, None)]
        )
        (villager,) = _add(window, [(1, VILLAGER, 70.5, 70.5, 0.0, None)])
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Garrison", [1]):
            model.set_garrisoned_in(villager, castle.reference_id)
        _select(window, [castle, archer])
        window.rotate_group_cw_action.trigger()
        assert window._lift.rect == (40, 40, 48, 44), "the pivot is the castle and archer's box alone"
        assert (villager.x, villager.y) == (castle.x, castle.y)
        assert villager.garrisoned_in_id == castle.reference_id
    finally:
        _close(window)


def test_flip_west_north_of_a_unit_group_in_top_down_flat_mirrors_left_right():
    window = _units_window()
    try:
        _top_down(window)
        units = _group(window)
        plan = _expected(units, "mx")
        window.flip_horizontal_action.trigger()
        assert _last_status(window) == "Flipped 5 units West ↔ North (Enter to apply, Esc to undo)"
        assert window._live_lift("units").element == "mx"
        assert [(u.x, u.y) for u in units] == [(i.x, i.y) for i in plan.images]
    finally:
        _close(window)


def test_flip_and_rotate_group_are_disabled_with_nothing_selected_in_triggers_mode_and_under_the_data_lock():
    window = _units_window()
    try:
        group = [*window._flip_actions, *window._rotate_group_actions]
        assert not any(action.isEnabled() for action in group)
        _group(window)
        assert all(action.isEnabled() for action in group)
        # An instance attribute, not monkeypatch.undo(), which would drop the autouse config isolation.
        window.game_data_lock_reason = lambda family=None: "Read-only: locked"
        window._update_rotate_enabled()
        assert not any(action.isEnabled() for action in group)
        del window.game_data_lock_reason
        window._update_rotate_enabled()
        assert all(action.isEnabled() for action in group)
        window.mode_combo.setCurrentText("Triggers")
        assert not any(action.isEnabled() for action in group)
    finally:
        _close(window)


def test_per_unit_rotate_still_turns_each_selected_unit_on_its_own_spot():
    window = _units_window()
    try:
        units = _group(window)
        others = [u for u in units if u.unit_const != GATE]  # a gate re-anchors on its new sibling's span
        points = [(u.x, u.y) for u in others]
        window.rotate_cw_action.trigger()
        assert [(u.x, u.y) for u in others] == points
        assert window._lift is None
    finally:
        _close(window)


def test_while_the_place_preview_shows_flip_and_rotate_group_change_nothing():
    window = _units_window()
    try:
        _group(window)
        before = _state(window)
        window._place_ghost_active = lambda: True  # the hover ghost, which offscreen never shows
        window.flip_horizontal_action.trigger()
        assert _last_status(window) == "Flip: nothing changed while placing (Rotate turns the placement preview)"
        window.rotate_group_cw_action.trigger()
        assert _last_status(window).startswith("Rotate Group: nothing changed while placing")
        assert _state(window) == before and window._lift is None
    finally:
        _close(window)


# --- a committed Select region, flipped and turned in place ---------------------

_A, _B, _C = 2, 15, 1  # Beach, Water 2D (shoreless), Water Shallow: present in every DE version
_GRASS = 0  # Grass 1: land a fish is refused on
PERCH = 53  # a 2x2 deep-water fish: refused on land


def _paint(window, rect, pattern) -> None:
    """Terrain by `pattern(x, y)` over the half-open rect."""
    mm = window.scenario.map_manager
    tx0, ty0, tx1, ty1 = rect
    for y in range(ty0, ty1):
        for x in range(tx0, tx1):
            mm.terrain[y * mm.map_width + x].terrain_id = pattern(x, y)


def _raise(window, targets) -> None:
    from descape.elevation_tools import set_tiles_elevation

    set_tiles_elevation(window.scenario.map_manager, targets)


def _region_tiles(window, rect):
    mm = window.scenario.map_manager
    tx0, ty0, tx1, ty1 = rect
    return [
        (t.terrain_id, t.elevation, t.layer)
        for t in (mm.terrain[y * mm.map_width + x] for y in range(ty0, ty1) for x in range(tx0, tx1))
    ]


def _copy(window, rect):
    from descape import region_clipboard

    return region_clipboard.copy_region(window.scenario.map_manager, window.scenario.unit_manager, *rect)


def test_flip_of_a_square_region_turns_its_tiles_and_units_in_place_as_one_record():
    window = _select_window()
    try:
        rect = (40, 40, 46, 46)
        _paint(window, rect, lambda x, y: (_A, _B, _C)[(x * 7 + y * 3) % 3])
        _raise(window, [(41, 41, 1), (42, 41, 1), (41, 42, 1)])
        archer, house = _add(
            window, [(1, ARCHER, 40.5, 44.5, 1.25, None), (1, HOUSE, *render_units.span_anchor(43, 41, 2, 2), 0.0, None)]
        )
        refs = [archer.reference_id, house.reference_id]
        window.on_region_selected(rect)
        first = _copy(window, rect)
        before_tiles, before_units = _region_tiles(window, (36, 36, 50, 50)), _state(window)
        depth = len(window.edit_history.records)
        window.flip_vertical_action.trigger()
        assert _last_status(window) == "Flipped region West ↔ South (Enter to apply, Esc to undo)"
        assert len(window.edit_history.records) == depth + 1
        assert window._region == rect
        assert [archer.reference_id, house.reference_id] == refs
        turned = region_transform.transform_block(first, region_transform.FLIP_WEST_SOUTH, False).block
        assert _copy(window, rect) == turned, "a copy of the flipped region is the flipped copy"
        window.undo()
        assert _region_tiles(window, (36, 36, 50, 50)) == before_tiles
        assert _state(window) == before_units
    finally:
        _close(window)


def test_a_non_square_region_turns_about_its_centre_and_leaves_the_tiles_it_vacates():
    window = _select_window()
    try:
        rect = (40, 40, 45, 43)  # 5 x 3; its 3 x 5 turn is (41, 39, 44, 44)
        around = (36, 36, 50, 50)
        _paint(window, (38, 37, 47, 46), lambda x, y: _C)
        _paint(window, rect, lambda x, y: (_A, _B)[(x + 2 * y) % 2])
        _raise(window, [(42, 41, 1)])  # the centre tile, which a quarter turn keeps
        (archer,) = _add(window, [(1, ARCHER, 40.5, 40.5, 0.0, None)])
        window.on_region_selected(rect)
        first = _copy(window, rect)
        start = _region_tiles(window, around)
        mm = window.scenario.map_manager

        def vacated() -> dict:
            tiles = {(x, y): mm.terrain[y * mm.map_width + x] for x in (40, 44) for y in range(40, 43)}
            return {xy: (t.terrain_id, t.elevation) for xy, t in tiles.items()}

        left = vacated()
        window.rotate_cw_action.trigger()
        assert _last_status(window) == "Turned region ↻ (Enter to apply, Esc to undo)"
        assert window._region == (41, 39, 44, 44)
        turned = region_transform.transform_block(first, region_transform.ROTATE_CW, False).block
        assert _copy(window, window._region) == turned
        assert vacated() == left, "a tile the turned region no longer covers kept its terrain and elevation"
        assert (int(archer.x), int(archer.y)) == (43, 39)
        for _ in range(3):
            window.rotate_cw_action.trigger()
        assert window._live_lift("region").element == "id"
        assert _region_tiles(window, around) == start
        assert window._region == rect
    finally:
        _close(window)


def test_a_flip_of_a_non_square_region_in_stepped_keeps_its_rectangle():
    """TASK-613: Flip mirrors across the region's own edges in Stepped too."""
    window = _select_window()
    try:
        assert window._render_style != "flat"
        rect = (40, 40, 45, 43)
        _paint(window, rect, lambda x, y: (_A, _B, _C)[(x * 7 + y * 3) % 3])
        (archer,) = _add(window, [(1, ARCHER, 40.5, 40.5, 0.0, None)])
        window.on_region_selected(rect)
        first = _copy(window, rect)
        window.flip_horizontal_action.trigger()
        assert _last_status(window) == "Flipped region West ↔ North (Enter to apply, Esc to undo)"
        assert window._region == rect
        turned = region_transform.transform_block(first, region_transform.FLIP_WEST_NORTH, False).block
        assert _copy(window, rect) == turned
        assert (archer.x, archer.y) == (44.5, 40.5), "mirrored to the region's other x edge"
    finally:
        _close(window)


def test_the_flip_entries_name_the_compass_corners_and_the_flat_reading():
    window = _select_window()
    try:
        labels = [a.text().replace("&", "") for a in window._flip_actions]
        assert labels == ["Flip West ↔ North", "Flip West ↔ South"]
        tips = [a.toolTip() for a in window._flip_actions]
        assert "left/right in Top-down Flat" in tips[0] and "top/bottom in Top-down Flat" in tips[1]
    finally:
        _close(window)


def test_escape_after_a_non_square_turn_restores_the_tiles_and_the_first_rectangle():
    from PyQt5.QtCore import Qt

    window = _select_window()
    try:
        rect = (40, 40, 45, 43)
        _paint(window, rect, lambda x, y: (_A, _B, _C)[(x + y) % 3])
        window.on_region_selected(rect)
        start = _region_tiles(window, (36, 36, 50, 50))
        window.rotate_group_cw_action.trigger()
        assert window._region == (41, 39, 44, 44)
        _key(window, Qt.Key_Escape)
        assert _last_status(window) == "Reverted to before the first flip, turn or move"
        assert _region_tiles(window, (36, 36, 50, 50)) == start
        assert window._region == rect and window._lift is None
        _key(window, Qt.Key_Escape)  # the second Escape clears the region, as it always has
        assert window._region is None
    finally:
        _close(window)


def test_an_elevation_step_at_the_regions_edge_comes_back_through_flips_and_turns():
    window = _select_window()
    try:
        rect = (40, 40, 44, 44)
        _raise(window, [(40, y, 2) for y in range(40, 44)])  # a ridge on the left edge, skirted outward
        window.on_region_selected(rect)
        around = (34, 34, 50, 50)  # the region grown well past the skirt
        start = _region_tiles(window, around)
        mm = window.scenario.map_manager

        def outside() -> dict:
            return {
                (x, y): mm.terrain[y * mm.map_width + x].elevation
                for y in range(around[1], around[3])
                for x in range(around[0], around[2])
                if not (40 <= x < 44 and 40 <= y < 44)
            }

        skirt = outside()
        window.flip_horizontal_action.trigger()
        assert _region_tiles(window, around) != start
        assert outside() != skirt, "the ridge's new skirt reached outside the region"
        window.flip_horizontal_action.trigger()
        assert _region_tiles(window, around) == start
        for _ in range(4):
            window.rotate_group_ccw_action.trigger()
        assert _region_tiles(window, around) == start
        window.rotate_group_ccw_action.trigger()
        window.undo()
        assert _region_tiles(window, around) == start
    finally:
        _close(window)


def test_a_fish_flips_with_its_water_and_is_not_refused_by_the_land_it_leaves_for():
    window = _select_window()
    try:
        rect = (40, 40, 46, 46)
        _paint(window, rect, lambda x, y: _C if x < 42 else _GRASS)  # water in the two left columns
        (fish,) = _add(window, [(0, PERCH, *render_units.span_anchor(40, 42, 2, 2), 0.0, None)])
        window.on_region_selected(rect)
        window.flip_horizontal_action.trigger()
        assert _last_status(window) == "Flipped region West ↔ North (Enter to apply, Esc to undo)"
        mm = window.scenario.map_manager
        tiles = render_units.occupied_tiles_for(PERCH, fish.x, fish.y, mm.map_width, mm.map_height)
        assert tiles and all(mm.terrain[y * mm.map_width + x].terrain_id == _C for x, y in tiles)
        assert (int(fish.x), int(fish.y)) != (41, 43), "the fish moved with its water"
    finally:
        _close(window)


@pytest.mark.parametrize("gate", ["map_is_square", "terrain_write_supported"])
def test_a_region_turn_is_refused_and_disabled_where_its_tiles_cannot_be_written(gate):
    window = _select_window()
    try:
        rect = (40, 40, 44, 44)
        _paint(window, rect, lambda x, y: (_A, _B)[x % 2])
        window.on_region_selected(rect)
        turn = [*window._rotate_actions, *window._flip_actions, *window._rotate_group_actions]
        assert all(action.isEnabled() for action in turn)
        start = _region_tiles(window, rect)
        setattr(window.scenario, gate, False)
        window._update_rotate_enabled()
        assert not any(action.isEnabled() for action in turn)
        window.on_selection_transform(region_transform.FLIP_WEST_NORTH)
        reason = "needs a square map" if gate == "map_is_square" else "terrain cannot be edited"
        assert reason in _last_status(window) and _last_status(window).startswith("Flip: ")
        window.on_unit_rotate(1)
        assert _last_status(window).startswith("Rotate: ")
        assert _region_tiles(window, rect) == start and window._lift is None
    finally:
        setattr(window.scenario, gate, True)
        _close(window)


def test_target_order_a_unit_selection_beats_the_region_and_rotate_alone_turns_the_region():
    window = _select_window()
    try:
        rect = (40, 40, 46, 46)
        _paint(window, rect, lambda x, y: (_A, _B, _C)[(x + 2 * y) % 3])
        units = _add(window, [(1, ARCHER, 60.5, 60.5, 0.0, None), (1, ARCHER, 62.5, 60.5, 0.0, None)])
        window.on_region_selected(rect)
        tiles = _region_tiles(window, rect)
        window.mode_combo.setCurrentText("Units")
        _select(window, units)
        assert window._transform_target() == "units" and not window._region_rotate_target()
        window.flip_horizontal_action.trigger()
        assert window._lift.kind == "units"
        assert _region_tiles(window, rect) == tiles, "Flip acted on the region, not the selection"
        window.deselect_units()
        assert window._transform_target() == "region"
        window.rotate_cw_action.trigger()
        assert window._lift.kind == "region"
        assert _region_tiles(window, rect) != tiles
    finally:
        _close(window)


# --- a setter raising mid-step (TASK-490) ----------------------------------------


class _RaiseOnCall:
    """Delegates to `real` until call number `at`, which raises."""

    def __init__(self, real, at: int):
        self.real = real
        self.at = at
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls == self.at:
            raise ValueError("a setter refused the plan")
        return self.real(*args, **kwargs)


def _history_view(window):
    history = window.edit_history
    return history.cursor, [id(record) for record in history.records]


@pytest.mark.parametrize("first", [True, False], ids=["first_step", "later_step"])
@pytest.mark.parametrize("kind", ["units", "region"])
def test_a_setter_raising_mid_step_leaves_the_document_and_history_as_before_the_step(kind, first, monkeypatch):
    """Every unit write the step made is put back and its quiet undo is
    redone, and on a region no tile is written: a later step leaves the
    lift's record on top and the lift holding, a first step creates neither,
    and nothing is left over on the redo stack."""
    window = _units_window() if kind == "units" else _select_window()
    try:
        area = (36, 36, 52, 52)
        if kind == "units":
            _group(window)
        else:
            rect = (40, 40, 46, 46)
            _paint(window, rect, lambda x, y: (_A, _B, _C)[(x * 7 + y * 3) % 3])
            _add(window, [(1, ARCHER, 40.5, 44.5, 1.25, None), (1, HOUSE, *render_units.span_anchor(43, 41, 2, 2), 0.0, None)])
            window.on_region_selected(rect)
        lift = None
        if not first:
            window.flip_horizontal_action.trigger()
            lift = window._live_lift(kind)
            assert lift is not None and lift.record is window.edit_history.peek_undo()
        before = (_state(window), _region_tiles(window, area), _history_view(window))

        model = window.unit_edits
        setter = _RaiseOnCall(model.set_position, at=2)  # the first member moves, the second raises
        monkeypatch.setattr(model, "set_position", setter)
        with pytest.raises(ValueError, match="refused the plan"):
            window.on_selection_transform(region_transform.ROTATE_CW)
        assert setter.calls == 2
        assert _state(window) == before[0], "a unit write of the failed step stayed"
        assert _region_tiles(window, area) == before[1], "a tile write of the failed step stayed"
        assert _history_view(window) == before[2], "the history moved"
        assert not window.edit_history.can_redo
        assert window._live_lift(kind) is lift, "the lift no longer holds" if lift else "a failed first step made a lift"
    finally:
        _close(window)


def test_a_flipped_or_turned_bridge_takes_its_sibling_keeps_its_reference_id_and_escape_restores():
    """TASK-329, with Free placement on (the flip moves a bridge onto land,
    which placement rules refuse). Flip West <-> North (mx) reverses an `a`
    piece's run, Flip West <-> South (my) keeps its const, and Rotate Group
    gives the axis sibling."""
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        window.unrestricted_check.setChecked(True)
        (bridge,) = _add(window, [(1, 605, *render_units.span_anchor(40, 40, 2, 3), 7.0, None)])
        reference_id = bridge.reference_id
        _select(window, [bridge])
        before = _state(window)
        for action, const in (
            (window.flip_horizontal_action, 607),
            (window.flip_vertical_action, 605),
            (window.rotate_group_cw_action, 610),
        ):
            action.trigger()
            assert (bridge.unit_const, bridge.reference_id, bridge.rotation) == (const, reference_id, 7.0), action.text()
            assert "kept their orientation" not in _last_status(window)
            tiles = render_units.unit_occupied_tiles(bridge, 120, 120)
            assert len(tiles) == 6 and len({x for x, _y in tiles}) == (3 if const == 610 else 2)
            _key(window, Qt.Key_Escape)
            assert _state(window) == before, action.text()
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


def test_a_flipped_or_turned_1x1_wooden_bridge_takes_its_sibling_on_its_own_tile():
    """TASK-706: Flip West <-> North reverses a wooden `a` top (904 -> 906),
    Esc restores it, and Rotate Group then gives the `b` bottom 909 (907
    would mean the Esc left the flip in place)."""
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        window.unrestricted_check.setChecked(True)
        (piece,) = _add(window, [(1, 904, 40.5, 40.5, 0.0, None)])
        reference_id = piece.reference_id
        _select(window, [piece])
        before = _state(window)
        for action, const in ((window.flip_horizontal_action, 906), (window.rotate_group_cw_action, 909)):
            action.trigger()
            assert (piece.unit_const, piece.reference_id, piece.x, piece.y) == (const, reference_id, 40.5, 40.5)
            assert render_units.unit_occupied_tiles(piece, 120, 120) == [(40, 40)]
            assert "kept their orientation" not in _last_status(window)
            _key(window, Qt.Key_Escape)
            assert _state(window) == before, action.text()
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


def test_a_turned_or_flipped_de_bridge_end_takes_its_sibling_and_its_turned_frame(monkeypatch):
    """TASK-705: Rotate Group ↺ (r3) on 1840 frame 0 gives 1841 frame 1 (const
    then frame, through set_unit_const() and set_variant()); Flip West <-> South
    (my) reverses the `b` run in place, 1840 frame 1, the frame only."""
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        window.unrestricted_check.setChecked(True)
        (piece,) = _add(window, [(1, 1840, *render_units.span_anchor(40, 40, 1, 2), 0.0, None)])
        reference_id = piece.reference_id
        _select(window, [piece])
        before = _state(window)
        model = window.unit_edits
        calls = []
        for name in ("set_unit_const", "set_variant"):
            real = getattr(model, name)
            monkeypatch.setattr(model, name, lambda *a, _n=name, _r=real, **k: (calls.append(_n), _r(*a, **k))[1])
        for action, expected, setters in (
            (window.rotate_group_ccw_action, (1841, 1.0), ["set_unit_const", "set_variant"]),
            (window.flip_vertical_action, (1840, 1.0), ["set_variant"]),
        ):
            calls.clear()
            action.trigger()
            assert (piece.unit_const, piece.rotation, piece.reference_id) == (*expected, reference_id), action.text()
            assert calls == setters, action.text()
            assert "kept their orientation" not in _last_status(window)
            _key(window, Qt.Key_Escape)
            assert _state(window) == before, action.text()
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


def test_a_turned_square_de_bridge_piece_changes_only_its_frame(monkeypatch):
    """TASK-722: Rotate Group ↻ (r) on a 1839 end at frame 0 (inward +x) and
    a 1847 rail at frame 0 (edge -y) gives frames 3 (+y) and 3 (+x), through
    set_variant() alone; Esc restores both."""
    from PyQt5.QtCore import Qt

    window = _units_window()
    try:
        window.unrestricted_check.setChecked(True)
        end, rail = _add(window, [(1, 1839, 40.5, 40.5, 0.0, None), (1, 1847, 41.5, 40.5, 0.0, None)])
        ids = (end.reference_id, rail.reference_id)
        _select(window, [end, rail])
        before = _state(window)
        model = window.unit_edits
        calls = []
        for name in ("set_unit_const", "set_variant"):
            real = getattr(model, name)
            monkeypatch.setattr(model, name, lambda *a, _n=name, _r=real, **k: (calls.append(_n), _r(*a, **k))[1])
        window.rotate_group_cw_action.trigger()
        assert (end.unit_const, end.rotation, rail.unit_const, rail.rotation) == (1839, 3.0, 1847, 3.0)
        assert (end.reference_id, rail.reference_id) == ids
        assert calls == ["set_variant", "set_variant"]
        assert "kept their orientation" not in _last_status(window)
        _key(window, Qt.Key_Escape)
        assert _state(window) == before
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


def test_a_turned_mole_is_counted_as_kept_with_the_status_naming_why():
    """The mole has no transposed sibling (TASK-329), so a quarter turn keeps its
    const and the status log counts it."""
    window = _units_window()
    try:
        window.unrestricted_check.setChecked(True)
        (mole,) = _add(window, [(1, 2421, *render_units.span_anchor(40, 40, 3, 1), 0.0, None)])
        _select(window, [mole])
        window.rotate_group_cw_action.trigger()
        assert mole.unit_const == 2421
        assert "; 1 objects kept their orientation (cliffs, and objects with no turned form)" in _last_status(window)
    finally:
        window.unrestricted_check.setChecked(False)
        _close(window)


# --- TASK-532: a gate's corner pieces flip and turn with it -------------------


def _gate_with_pieces(window, gate: int = GATE):
    """A stone gate with its low corner on (40, 40) and its two corner pieces on its end tiles, as real files store them."""
    from descape import placement_rules
    from descape.terrain_palette import tile_span

    x, y = render_units.span_anchor(40, 40, *tile_span(gate, render_units.NON_BUILDING_SPAN))
    corner = gate_orientation.corner_piece(gate)
    ends = placement_rules.end_tiles(gate, x, y)
    return _add(window, [(1, gate, x, y, 0.0, None), *[(1, corner, tx + 0.5, ty + 0.5, 0.0, None) for tx, ty in ends]])


def _pieces_on_the_gates_ends(gate, pieces) -> bool:
    from descape import placement_rules

    return all(p.unit_const == gate_orientation.corner_piece(gate.unit_const) for p in pieces) and {
        (int(p.x), int(p.y)) for p in pieces
    } == set(placement_rules.end_tiles(gate.unit_const, gate.x, gate.y))


def _nudge_carries(window, gate, pieces) -> bool:
    """After Enter, the gate's next Shift+Right nudge still carries its pieces: their match survived."""
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QKeyEvent

    _key(window, Qt.Key_Return)
    window.mode_combo.setCurrentText("Units")
    _select(window, [gate])
    before = [(p.x, p.y) for p in pieces]
    window.map_view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.ShiftModifier))
    return [(p.x, p.y) for p in pieces] == [(x + 1, y) for x, y in before]


@pytest.mark.parametrize(
    ("action", "gate_const", "image_const"),
    [("flip_horizontal_action", 659, 667), ("rotate_group_cw_action", GATE, 88)],
    ids=["flip_diagonal", "rotate_straight"],
)
def test_flip_and_rotate_group_of_a_gate_alone_take_its_pieces_to_its_images_ends(action, gate_const, image_const):
    window = _units_window()
    try:
        gate, *pieces = _gate_with_pieces(window, gate_const)
        _select(window, [gate])
        getattr(window, action).trigger()
        assert gate.unit_const == image_const, _last_status(window)
        assert _pieces_on_the_gates_ends(gate, pieces)
        assert " 1 unit " in _last_status(window), _last_status(window)
        assert _nudge_carries(window, gate, pieces)
    finally:
        _close(window)


def test_a_region_holding_the_gates_anchor_but_not_its_far_piece_still_turns_that_piece():
    window = _select_window()
    try:
        gate, *pieces = _gate_with_pieces(window)
        window.on_region_selected((38, 38, 43, 43))
        assert int(gate.x) == 42 and int(pieces[1].x) == 43, "the anchor tile is in the region, the far piece is not"
        window.rotate_group_cw_action.trigger()
        assert gate.unit_const == 88, _last_status(window)
        assert _pieces_on_the_gates_ends(gate, pieces)
        assert _nudge_carries(window, gate, pieces)
    finally:
        _close(window)
