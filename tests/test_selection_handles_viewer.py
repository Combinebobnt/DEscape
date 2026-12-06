"""Selection handles (TASK-255) through a real shown ViewerWindow: which
selection gets handles, where they sit on the ring, and what a drag on each
does, driven through MapView's own press, move and release.

The claims: a region's edge and corner handles ride its ring in every
terrain style and resize the selection exactly as a Select drag commits; the
knob turns a paste, a region and a unit group through the paths Edit > Rotate
Selection and Rotate Group take (a half turn is one step and one record);
the knob's outline is the rect the real turn selects; a group's box spreads
its units' positions only, all or nothing, in one record.

Built on tests/test_region_rotate.py's helpers. Every ViewerWindow() here must
call edit_history.mark_saved() before close().
"""

from __future__ import annotations

import itertools
import math

import pytest
from test_region_rotate import _add, _close, _last_status, _paste, _set_terrain, _setup, _tiles, _units
from test_region_select import _select_window

from descape import region_transform, render_units, unit_model, unit_pick
from descape.selection_handles import KIND_GROUP, KIND_PASTE, KIND_REGION, ZONE_ROTATE

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

ARCHER = 4
VILLAGER = 83
HOUSE = 70  # 2x2
CASTLE = 82  # 4x4
WALL = 117
LONG_RUIN = 2421  # 3x1 with no orientation sibling: keeps its span under a quarter turn

_HELD = {"value": False}


@pytest.fixture(autouse=True)
def _hold_the_synthetic_button(monkeypatch):
    """MapView.leaveEvent reads QApplication.mouseButtons(), which a synthetic press never sets (TASK-406)."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.LeftButton if _HELD["value"] else Qt.NoButton))
    _HELD["value"] = False
    yield
    _HELD["value"] = False


def _zoom(window, factor: float = 8.0, tile=(45, 45)) -> None:
    """Zoomed in about `tile`: at the fit-to-map zoom a few-tile region is under the handles' size thresholds."""
    from PyQt5.QtWidgets import QApplication

    view = window.map_view
    view.scale(factor, factor)
    view.centerOn(view._tile_polygon(*tile).boundingRect().center())
    view._note_viewport_changed()
    QApplication.processEvents()


def _window(style: str = "Flat"):
    window = _select_window(style)
    _zoom(window)
    return window


def _units_window(style: str = "Flat"):
    window = _window(style)
    window.mode_combo.setCurrentText("Units")
    window._on_tool_selected("select")
    return window


def _select(window, units, player: int = 1) -> None:
    window._selection = [unit_pick.unit_key(player, unit) for unit in units]
    window._refresh_selection_view()


def _point(view, zone):
    from PyQt5.QtCore import QPointF

    if zone == ZONE_ROTATE:
        assert view._handle_knob is not None, "no knob drawn"
        return QPointF(*view._handle_knob)
    assert zone in view._handle_points, f"no {zone} handle drawn: {sorted(view._handle_points)}"
    return _to_viewport(view, view._handle_points[zone])


def _to_viewport(view, scene_point):
    """mapFromScene() without its rounding to whole pixels, which a 12-tile drag multiplies past half a tile."""
    return view.viewportTransform().map(scene_point)


def _press(view, pos, button=None):
    from PyQt5.QtCore import QEvent, Qt

    button = Qt.LeftButton if button is None else button
    _HELD["value"] = button == Qt.LeftButton
    view.mousePressEvent(conftest.mouse_event(QEvent.MouseButtonPress, pos, button, button))


def _move(view, pos):
    from PyQt5.QtCore import QEvent, Qt

    view.mouseMoveEvent(conftest.mouse_event(QEvent.MouseMove, pos, Qt.NoButton, Qt.LeftButton))


def _release(view, pos):
    from PyQt5.QtCore import QEvent, Qt

    view.mouseReleaseEvent(conftest.mouse_event(QEvent.MouseButtonRelease, pos, Qt.LeftButton, Qt.NoButton))
    _HELD["value"] = False


def _drag(view, start, end, release: bool = True):
    _press(view, start)
    _move(view, end)
    if release:
        _release(view, end)


def _offset(pos, dx, dy):
    from PyQt5.QtCore import QPointF

    return QPointF(pos.x() + dx, pos.y() + dy)


def _tile_step(view):
    """Viewport pixels for one tile along +x and +y, at elevation 0."""

    def centre(x, y):
        return _to_viewport(view, view._tile_polygon(x, y).boundingRect().center())

    a, bx, by = centre(50, 50), centre(51, 50), centre(50, 51)
    return (bx.x() - a.x(), bx.y() - a.y()), (by.x() - a.x(), by.y() - a.y())


def _by_tiles(view, pos, tx, ty):
    (ax, ay), (bx, by) = _tile_step(view)
    return _offset(pos, tx * ax + ty * bx, tx * ay + ty * by)


def _knob_turn(view, quarter: int, release: bool = True):
    """A knob drag of `quarter` clockwise quarter turns on screen about the turn centre."""
    from PyQt5.QtCore import QPointF

    start = _point(view, ZONE_ROTATE)
    _press(view, start)
    cx, cy = view._handle_drag.centre
    angle = math.atan2(start.y() - cy, start.x() - cx) + quarter * math.pi / 2
    radius = math.hypot(start.x() - cx, start.y() - cy)
    end = QPointF(cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    # Through the intermediate quarters, as a hand would.
    for step in range(1, 5):
        a = math.atan2(start.y() - cy, start.x() - cx) + quarter * math.pi / 2 * step / 4
        _move(view, QPointF(cx + radius * math.cos(a), cy + radius * math.sin(a)))
    if release:
        _release(view, end)
    return end


def _state(window) -> list:
    return [
        (player, unit.reference_id, unit_model.unit_state(unit))
        for player, units in enumerate(window.scenario.unit_manager.units)
        for unit in units
    ]


def _distance_to_ring(view, rect, point) -> tuple[float, float]:
    """(to the nearest ring vertex, to the nearest ring segment), scene units."""
    best_vertex = best_segment = math.inf
    for polygon in view._rect_ring_path(rect).toSubpathPolygons():
        pts = [(p.x(), p.y()) for p in polygon]
        for (ax, ay), (bx, by) in itertools.pairwise(pts):
            best_vertex = min(best_vertex, math.hypot(point.x() - ax, point.y() - ay))
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((point.x() - ax) * dx + (point.y() - ay) * dy) / length2))
            best_segment = min(best_segment, math.hypot(point.x() - ax - t * dx, point.y() - ay - t * dy))
    return best_vertex, best_segment


# -- which selection gets what ---------------------------------------------


def test_the_spec_follows_the_selection_and_mode():
    window = _window()
    try:
        view = window.map_view
        assert view.selection_handle_spec() is None
        window.on_region_selected((40, 40, 50, 46))
        spec = view.selection_handle_spec()
        assert (spec.kind, spec.rect, spec.resize, spec.rotate) == (KIND_REGION, (40, 40, 50, 46), True, True)
        window.mode_combo.setCurrentText("Triggers")
        spec = view.selection_handle_spec()
        assert (spec.kind, spec.resize, spec.rotate) == (KIND_REGION, True, False)
        window.mode_combo.setCurrentText("Terrain")
        _setup(window)
        _paste(window)
        spec = view.selection_handle_spec()
        assert (spec.kind, spec.resize, spec.rotate) == (KIND_PASTE, False, True)
        assert view._handle_points == {} and view._handle_knob is not None
    finally:
        _close(window)


def test_a_group_gets_a_box_and_a_lone_unit_none():
    window = _units_window()
    try:
        view = window.map_view
        units = _add(window, [(1, ARCHER, 40.5, 40.5, 0.0, None), (1, HOUSE, *render_units.span_anchor(44, 42, 2, 2), 0.0, None)])
        _select(window, units[:1])
        assert view.selection_handle_spec() is None
        _select(window, units)
        spec = view.selection_handle_spec()
        assert (spec.kind, spec.rect, spec.min_size) == (KIND_GROUP, (40, 40, 46, 44), (2, 2))
        assert set(view._handle_points) == {"nw", "ne", "se", "sw", "n", "e", "s", "w"}
        window._on_tool_selected("move")
        assert set(view._handle_points) == {"nw", "ne", "se", "sw", "n", "e", "s", "w"}
        window._on_tool_selected("pan")
        assert view._handle_points == {} and view._handle_knob is None
    finally:
        _close(window)


def test_a_group_hanging_off_the_map_gets_the_knob_but_no_spread():
    """units_region() clips the box at the edge, so a spread of it would push the clipped member inward."""
    window = _units_window()
    try:
        width = window.scenario.map_manager.map_width
        units = _add(
            window,
            [(1, CASTLE, *render_units.span_anchor(width - 3, 40, 4, 4), 0.0, None), (1, ARCHER, width - 1.5, 45.5, 0.0, None)],
        )
        _select(window, units)
        spec = window.map_view.selection_handle_spec()
        assert (spec.kind, spec.resize, spec.rotate) == (KIND_GROUP, False, True)
        assert window.map_view._handle_points == {}
    finally:
        _close(window)


def test_the_group_knob_outline_builds_no_unit_edit_model():
    """A read-only file's model build warns in a modal box, which must not open mid-drag."""
    window = _units_window()
    try:
        units = _add(window, [(1, ARCHER, 40.5, 40.5, 0.0, None), (1, HOUSE, *render_units.span_anchor(44, 42, 2, 2), 0.0, None)])
        _select(window, units)
        window.unit_edits = None
        warned = []
        window._warn = lambda *args: warned.append(args)  # a regression fails here instead of hanging on the modal box
        assert window._turned_handle_rect(1) is not None
        assert window.unit_edits is None and warned == []
    finally:
        _close(window)


def test_a_buttonless_move_or_a_leave_drops_a_live_drag_and_a_stale_hover_shows_no_cursor():
    from PyQt5.QtCore import QEvent, Qt

    window = _window()
    try:
        view = window.map_view
        rect = (40, 40, 46, 44)
        window.on_region_selected(rect)
        start = _point(view, "ne")
        _drag(view, start, _by_tiles(view, start, 2, 0), release=False)
        _HELD["value"] = False
        view.mouseMoveEvent(conftest.mouse_event(QEvent.MouseMove, start, Qt.NoButton, Qt.NoButton))
        assert view._handle_drag is None and window._region == rect
        _drag(view, start, _by_tiles(view, start, 2, 0), release=False)
        _HELD["value"] = False
        view.leaveEvent(QEvent(QEvent.Leave))
        assert view._handle_drag is None and window._region == rect
        view.mouseMoveEvent(conftest.mouse_event(QEvent.MouseMove, start, Qt.NoButton, Qt.NoButton))
        assert view._handle_hover == "ne" and view._handle_cursor() is not None
        window._on_tool_selected("pan")  # no mouse move: the hover stays, its handle is gone
        assert view._handle_cursor() is None
    finally:
        _close(window)


def test_a_knob_on_a_handle_yields_to_the_nearer_target():
    """A knob clamped into the view can overlap a top handle; neither may shadow the other."""
    from PyQt5.QtCore import QPointF

    window = _window()
    try:
        view = window.map_view
        window.on_region_selected((40, 40, 50, 46))
        n = _point(view, "n")
        view._handle_knob = (n.x() + 4, n.y())
        assert view._handle_hit(n) == "n"
        assert view._handle_hit(QPointF(n.x() + 4, n.y())) == ZONE_ROTATE
    finally:
        _close(window)


# -- geometry ---------------------------------------------------------------


@pytest.mark.parametrize("style", ["Flat", "Stepped", "Sloped"])
def test_corners_sit_on_ring_vertices_and_edges_on_the_ring(style):
    window = _window(style)
    try:
        view = window.map_view
        if style != "Flat":
            # An elevation step under the region's middle, so the ring climbs a riser.
            mm = window.scenario.map_manager
            for y in range(38, 52):
                for x in range(45, 60):
                    mm.terrain[y * mm.map_width + x].elevation = 2
            window.refresh_map()
        for rect in [(40, 40, 52, 48), (41, 41, 50, 46)]:  # even and odd sides
            window.on_region_selected(rect)
            assert set(view._handle_points) == {"nw", "ne", "se", "sw", "n", "e", "s", "w"}
            for zone, point in view._handle_points.items():
                vertex, segment = _distance_to_ring(view, rect, point)
                assert (vertex if len(zone) == 2 else segment) <= 0.5, (style, rect, zone)
    finally:
        _close(window)


def test_handles_accept_no_mouse_buttons_and_a_zoom_alone_relays_them():
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    window = _window()
    try:
        view = window.map_view
        window.on_region_selected((40, 40, 46, 44))
        assert view._handle_items and all(item.acceptedMouseButtons() == Qt.NoButton for item in view._handle_items)
        assert len(view._handle_points) == 8
        view.scale(0.1, 0.1)
        view._note_viewport_changed()
        QApplication.processEvents()
        assert len(view._handle_points) < 8
    finally:
        _close(window)


def test_the_knob_stays_reachable_on_a_whole_map_region():
    window = _window()
    try:
        view = window.map_view
        window.select_all()
        knob = view._handle_knob
        viewport = view.viewport().rect()
        assert knob is not None
        assert 0 < knob[0] < viewport.width() and 0 < knob[1] < viewport.height()
    finally:
        _close(window)


# -- region resize ----------------------------------------------------------


def test_a_corner_drag_resizes_the_region_and_writes_nothing():
    window = _window()
    try:
        view = window.map_view
        window.on_region_selected((40, 40, 46, 44))
        before, records = _tiles(window), len(window.edit_history.records)
        start = _point(view, "se")
        _drag(view, start, _by_tiles(view, start, 3, 2))
        assert window._region == (40, 40, 49, 46)
        assert view.selection_handle_spec().rect == (40, 40, 49, 46)
        assert _tiles(window) == before and len(window.edit_history.records) == records
        # The grabbed side may cross the opposite one, as Edit Area allows.
        start = _point(view, "w")
        _drag(view, start, _by_tiles(view, start, 12, 0))
        assert window._region == (48, 40, 53, 46)
    finally:
        _close(window)


def test_a_jittery_click_on_a_handle_changes_nothing_and_cancels_reach_nothing():
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QKeyEvent

    window = _window()
    try:
        view = window.map_view
        rect = (40, 40, 46, 44)
        window.on_region_selected(rect)
        calls = []
        view._on_region_selected = calls.append
        start = _point(view, "ne")
        _drag(view, start, _offset(start, 2, -2))
        assert calls == [] and window._region == rect
        _drag(view, start, _by_tiles(view, start, 2, 0), release=False)
        view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        assert view._handle_drag is None and window._region == rect
        _release(view, start)
        _drag(view, start, _by_tiles(view, start, 2, 0), release=False)
        _press(view, start, Qt.RightButton)
        assert view._handle_drag is None
        _drag(view, start, _by_tiles(view, start, 2, 0), release=False)
        view.set_selection_handles(None)
        assert view._handle_drag is None
        assert calls == []
    finally:
        _close(window)


def test_a_press_inside_the_region_starts_a_new_one_and_on_a_paste_moves_it():
    window = _window()
    try:
        view = window.map_view
        window.on_region_selected((40, 40, 46, 44))
        inside = conftest.polygon_viewport_pos(view, 44, 42)
        _drag(view, inside, conftest.polygon_viewport_pos(view, 47, 45))
        assert window._region == (44, 42, 48, 46)
        _setup(window)
        _paste(window)
        anchor = window._paste_move.anchor
        _drag(view, conftest.polygon_viewport_pos(view, 41, 41), conftest.polygon_viewport_pos(view, 43, 41))
        assert window._paste_move.anchor == (anchor[0] + 2, anchor[1])
    finally:
        _close(window)


# -- the knob ---------------------------------------------------------------


def test_a_knob_quarter_on_a_paste_is_rotate_selection_and_a_half_is_one_r2_step():
    window, other = _window(), _window()
    try:
        for w in (window, other):
            _setup(w)
            _paste(w)
        _knob_turn(window.map_view, 1)
        other.rotate_cw_action.trigger()
        assert _tiles(window) == _tiles(other) and _units(window) == _units(other)
        assert window._paste_move.element == other._paste_move.element == "r"
        assert len(window.edit_history.records) == len(other.edit_history.records)
        records = len(window.edit_history.records)
        _knob_turn(window.map_view, 2)
        assert window._paste_move.element == "r3"
        assert _last_status(window).startswith("Rotated pasted region 180°")
        assert len(window.edit_history.records) == records + 1, "a half turn is one step, one record"
        assert window.edit_history.peek_undo().label == "Rotate Pasted Region 180°"
    finally:
        _close(window)
        _close(other)


def test_a_half_turn_near_the_edge_succeeds_where_its_quarter_would_land_off_the_map():
    window = _window()
    try:
        mm = window.scenario.map_manager
        _setup(window, size=(20, 2), units=False)
        # lands_on_map()'s example: a 20x2 block at (119, 60) on a 120 map turns to (128, 51).
        _paste(window, at=(mm.map_width - 1, 60))
        assert window.map_view.selection_handle_spec().kind == KIND_PASTE
        assert window._turned_handle_rect(1) is None
        assert window._turned_handle_rect(2) == window.map_view.selection_handle_spec().rect
        # The clipped 1x2 paste is under the knob's size threshold, so through the hook the knob calls.
        window.on_rotate_handle(2)
        assert window._paste_move.element == "r2"
    finally:
        _close(window)


def test_the_hook_runs_after_the_drag_is_cleared_and_a_short_turn_does_nothing():
    window = _window()
    try:
        view = window.map_view
        window.on_region_selected((40, 40, 46, 44))
        seen = []
        view._on_handle_rotate = lambda q: seen.append((q, view._handle_drag))
        _knob_turn(view, 1)
        assert seen == [(1, None)]
        start = _point(view, ZONE_ROTATE)
        _drag(view, start, _offset(start, 6, 0))
        assert seen == [(1, None)]
    finally:
        _close(window)


@pytest.mark.parametrize("style", ["Flat", "Flat iso", "Stepped"])
def test_a_clockwise_knob_drag_turns_clockwise_in_every_view(style):
    window = _window("Flat" if style.startswith("Flat") else style)
    try:
        if style == "Flat iso":
            window.iso_action.setChecked(True)
        elif style == "Flat":
            window.iso_action.setChecked(False)
        view = window.map_view
        window.on_region_selected((38, 38, 52, 50))
        seen = []
        view._on_handle_rotate = seen.append
        _knob_turn(view, 1)
        _knob_turn(view, 3)
        assert seen == [1, 3]
    finally:
        _close(window)


def test_a_region_knob_turn_lifts_and_the_next_resize_finalizes_it():
    window = _window()
    try:
        view = window.map_view
        _set_terrain(window, {(40, 40): 2, (41, 40): 2, (46, 43): 1})  # asymmetric, so each turn writes
        window.on_region_selected((40, 40, 47, 44))  # odd w - h
        expected = window._turned_handle_rect(1)
        _knob_turn(view, 1)
        assert window._live_lift("region") is not None
        assert window._region == expected == (41, 38, 45, 45)
        start = _point(view, "e")
        _drag(view, start, _by_tiles(view, start, 2, 0))
        assert window._live_lift("region") is None
        records = len(window.edit_history.records)
        _knob_turn(view, 1)
        assert len(window.edit_history.records) == records + 1
    finally:
        _close(window)


def test_escape_after_a_region_knob_turn_puts_the_region_back():
    """The knob's release leaves no handle state that keeps Escape from the lift's revert."""
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QKeyEvent

    window = _window()
    try:
        view = window.map_view
        _set_terrain(window, {(40, 40): 2, (41, 40): 2, (46, 43): 1})
        window.on_region_selected((40, 40, 47, 44))
        before = _tiles(window)
        _knob_turn(view, 1)
        assert window._live_lift("region") is not None and _tiles(window) != before
        view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        assert window._live_lift("region") is None
        assert _tiles(window) == before and window._region == (40, 40, 47, 44)
    finally:
        _close(window)


def test_a_group_knob_turn_is_rotate_group_and_its_outline_is_the_turned_box():
    window, other = _units_window(), _units_window()
    try:
        placements = [
            (1, ARCHER, 40.5, 40.5, 1.25, None),
            (1, LONG_RUIN, *render_units.span_anchor(44, 42, 3, 1), 0.0, None),
            (1, HOUSE, *render_units.span_anchor(46, 39, 2, 2), 0.0, None),
        ]
        for w in (window, other):
            _select(w, _add(w, placements))
        expected = window._turned_handle_rect(1)
        _knob_turn(window.map_view, 1)
        other.rotate_group_cw_action.trigger()
        assert _state(window) == _state(other)
        assert len(window.edit_history.records) == len(other.edit_history.records)
        assert window.map_view.selection_handle_spec().rect == expected
    finally:
        _close(window)
        _close(other)


# -- spreading a group -------------------------------------------------------


def _spread(window, zone, tx, ty):
    view = window.map_view
    start = _point(view, zone)
    _drag(view, start, _by_tiles(view, start, tx, ty))


def test_a_spread_moves_positions_only_in_one_record_and_undo_restores_everything():
    window = _units_window()
    try:
        units = _add(
            window,
            [
                (1, HOUSE, *render_units.span_anchor(40, 40, 2, 2), 0.0, None),
                (1, ARCHER, 44.5, 41.5, 1.25, None),
                (1, CASTLE, *render_units.span_anchor(46, 40, 4, 4), 0.0, None),
                (1, VILLAGER, *render_units.span_anchor(46, 40, 4, 4), 0.0, 2),
            ],
        )
        _select(window, units[:3])
        before = _state(window)
        records = len(window.edit_history.records)
        assert window.map_view.selection_handle_spec().rect == (40, 40, 50, 44)
        _spread(window, "e", 10, 0)
        assert len(window.edit_history.records) == records + 1
        assert window.map_view.selection_handle_spec().rect == (40, 40, 60, 44)
        after = {ref: state for _p, ref, state in _state(window)}
        for _player, ref, state in before:
            # unit_state(): only x (index 0) may change; y and every other field stay.
            assert after[ref][1:] == state[1:], ref
        castle, villager = units[2], units[3]
        assert (villager.x, villager.y) == (castle.x, castle.y)
        assert _last_status(window) == "Spread 3 units to 20 x 4 tiles"
        window.undo_action.trigger()
        assert _state(window) == before
        assert window.map_view.selection_handle_spec().rect == (40, 40, 50, 44)
    finally:
        _close(window)


def test_a_contraction_that_piles_buildings_is_refused_unless_free_placement():
    window = _units_window()
    try:
        units = _add(
            window,
            [
                (1, HOUSE, *render_units.span_anchor(40, 40, 2, 2), 0.0, None),
                (1, HOUSE, *render_units.span_anchor(44, 40, 2, 2), 0.0, None),
                (1, HOUSE, *render_units.span_anchor(48, 40, 2, 2), 0.0, None),
            ],
        )
        _select(window, units)
        before, records = _state(window), len(window.edit_history.records)
        _spread(window, "se", -6, 0)  # 10 wide to 4: three 2-wide houses cannot fit
        assert _state(window) == before and len(window.edit_history.records) == records
        assert _last_status(window).startswith("Spread: 2 of 2 units can't go there")
        window.unrestricted_check.setChecked(True)
        _spread(window, "se", -6, 0)
        assert len(window.edit_history.records) == records + 1
        assert _last_status(window) == "Contracted 3 units to 4 x 2 tiles"
    finally:
        _close(window)


def test_a_wall_refuses_and_stacked_soldiers_spread():
    window = _units_window()
    try:
        units = _add(window, [(1, ARCHER, 40.5, 40.5, 0.0, None), (1, WALL, 44.5, 40.5, 0.0, None)])
        _select(window, units)
        before = _state(window)
        _spread(window, "se", 4, 0)
        assert _state(window) == before
        assert "walls, gates and cliffs" in _last_status(window)
        stacked = [(1, ARCHER, 50.5, 50.5, 0.0, None)] * 2  # two on one point
        soldiers = _add(window, [*stacked, (1, ARCHER, 53.5, 52.5, 0.0, None)])
        _select(window, soldiers)
        _spread(window, "se", 4, 4)
        assert _last_status(window) == "Spread 3 units to 8 x 7 tiles"
    finally:
        _close(window)


def test_a_spread_dragged_while_recording_is_one_units_step_with_its_boxes():
    window = _units_window()
    try:
        units = _add(window, [(1, ARCHER, 44.5, 41.5, 0.0, None), (1, ARCHER, 46.5, 42.5, 0.0, None)])
        window.start_macro_recording()
        _select(window, units)
        assert window.map_view.selection_handle_spec().rect == (44, 41, 47, 43)
        _spread(window, "se", 4, 2)
        recording = window.stop_macro_recording()
        [step] = recording.steps
        assert (step.kind, step.data["op"]) == ("units", "spread")
        assert [tuple(step.data["args"][k]) for k in ("box", "to")] == [(44, 41, 47, 43), (44, 41, 51, 45)]
        assert not recording.unrecorded
    finally:
        _close(window)


def test_a_refused_spread_while_recording_is_not_a_step_and_a_turn_then_spread_are_two():
    window = _units_window()
    try:
        units = _add(window, [(1, ARCHER, 40.5, 40.5, 0.0, None), (1, WALL, 44.5, 40.5, 0.0, None)])
        window.start_macro_recording()
        _select(window, units)
        _spread(window, "se", 4, 0)
        assert "walls, gates and cliffs" in _last_status(window)
        refused = window.stop_macro_recording()
        assert not refused.steps and not refused.unrecorded
        soldiers = _add(window, [(1, ARCHER, 60.5, 60.5, 0.0, None), (1, ARCHER, 62.5, 61.5, 0.0, None)])
        window.start_macro_recording()
        _select(window, soldiers)
        window.on_selection_transform(region_transform.ROTATE_CW)
        _spread(window, "se", 3, 3)
        recording = window.stop_macro_recording()
        assert [step.data["op"] for step in recording.steps] == ["transform", "spread"]
        assert not recording.unrecorded
    finally:
        _close(window)
