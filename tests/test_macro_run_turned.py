"""A macro run turned or flipped through Tools > Macro Orientation (TASK-729), on an
offscreen viewer: a turned run lands what turning the plain run's result would give,
the measured exceptions are pinned, and every run route reads the session's pick."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from PyQt5.QtCore import QPointF, Qt

from descape import (
    macro,
    macro_menu,
    macro_steps,
    macro_transform,
    mirror_tools,
    region_clipboard,
    region_transform,
    settings,
    unit_pick,
)
from descape.move_turn import MoveTurn
from descape.place_rotation import PlaceRotation

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
GROUP = tuple(mirror_tools.TRANSFORMS)
GAIA, P1 = 0, 1
WATER, DIRT, ICE = 1, 6, 35
ARCHER, HOUSE, BARRACKS, GATE, TREE, WALL = 4, 70, 12, 64, 349, 117
BRIDGE = 605  # 2 x 3, a non-square object
MILL = 68  # 2 x 2, a House's size: a Replace that keeps the span commutes
MARGIN = 3
TARGET = (52, 50)
FIND = {
    "text": "",
    **dict.fromkeys(macro_steps.FIND_FLAGS, False),
    "players": None,
    "categories": None,
    "kinds": None,
    "area": None,
    "action": "replace",
    "picks": {},
}


@pytest.fixture(autouse=True)
def _no_install_env(monkeypatch):
    from descape import asset_source

    monkeypatch.delenv("AOE2DE_INSTALL_PATH", raising=False)
    asset_source.clear_install_caches()


_TRACK: list = []


@pytest.fixture(autouse=True)
def _close_tracked():
    yield
    while _TRACK:
        conftest.close_window(_TRACK.pop())


def _window():
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    window = conftest._raise_on_warn(ViewerWindow())
    _TRACK.append(window)
    window.load_scenario(FIXTURE_PATH)
    assert window.scenario is not None
    window.iso_action.setChecked(False)
    window.terrain_style_combo.setCurrentText("Flat")
    _options(window, paint_trees=False, paint_eye_candy=False, free_placement=True, unit_brush_random=False)
    return window


def _options(window, **values):
    window.reset_tool_options_to({**window.tool_option_values(), **values})


def _mode(window, mode):
    window.mode_combo.setCurrentText(settings.MODE_LABELS[mode])


def _tool(window, tool):
    getattr(window, f"{tool}_action").setChecked(True)
    assert window._current_tool == tool


def _stroke(window, tiles):
    window.on_edit_stroke_start()
    for tile in tiles:
        window.on_edit_stroke_tiles([tile], Qt.NoModifier)
    window.on_edit_stroke_end()


def _shape_drag(window, span):
    from descape import shape_tools

    mm = window.scenario.map_manager
    shape = macro_steps.SHAPE_OF[window._current_tool]
    latch = window._shape_press() if shape in shape_tools.LATCHED_SHAPES else None
    tiles = shape_tools.committed_tiles(shape, span, mm.map_width, mm.map_height, latch=latch, rect_filled=window._rect_filled())
    window.on_shape_commit(tiles, latch=latch, span=span, shift=False)


def _place(window, const, x, y, owner=P1, frac=None):
    assert window.units_panel.select_owner(owner) and window.units_panel.pick_object(const)
    tp = window.map_view._tile_pixels
    fx, fy = frac if frac is not None else (0.5, 0.5)
    window.on_unit_place(QPointF(x * tp + fx * tp, y * tp + fy * tp), Qt.NoModifier)


def _key_at(window, const, x, y):
    """The `const` placed by a click on tile (x, y): the nearest one, within a tile."""
    found = [
        (abs(unit.x - x - 0.5) + abs(unit.y - y - 0.5), unit_pick.unit_key(pid, unit))
        for pid, units in enumerate(window.scenario.unit_manager.units)
        for unit in units
        if unit.unit_const == const
    ]
    distance, key = min(found)
    assert distance <= 1.0, f"no {const} near ({x}, {y})"
    return key


def _select(window, keys):
    _mode(window, "units")
    window.select_action.setChecked(True)
    window._selection = list(keys)
    window._refresh_selection_view()


def _record_stamp(window):
    """Every deterministic kind a stamp is made of, as hand edits around (60..90, 60..86)."""
    window.start_macro_recording()
    _mode(window, "terrain")
    _tool(window, "draw")
    window.terrain_panel.set_terrain(WATER)
    for size, shape, tiles in ((3, "square", [(62, 62), (64, 62)]), (2, "square", [(70, 63)]), (3, "line_x", [(66, 70), (66, 71)])):
        _options(window, brush_size=size, brush_shape=shape)
        _stroke(window, tiles)
    _options(window, brush_size=1, brush_shape="square")
    _tool(window, "draw_rect")
    window.terrain_panel.set_terrain(DIRT)
    _options(window, rect_filled=False)
    _shape_drag(window, (72, 66, 78, 72))
    _tool(window, "fill")
    window.terrain_panel.set_terrain(ICE)
    window._on_fill(75, 69, Qt.NoModifier)
    _tool(window, "draw_line")
    window.terrain_panel.set_terrain(WATER)
    _options(window, brush_size=3)
    _shape_drag(window, (60, 77, 68, 80))
    _options(window, brush_size=2, brush_shape="line_x")
    _shape_drag(window, (70, 80, 76, 82))
    _options(window, brush_size=1, brush_shape="square")
    _mode(window, "units")
    _tool(window, "place_unit")
    window._place_rotation = PlaceRotation(facing=1.2)
    _place(window, ARCHER, 61, 66)
    window._place_rotation = PlaceRotation()
    _place(window, HOUSE, 64, 67)
    _place(window, BARRACKS, 68, 74)
    _place(window, TREE, 63, 73, owner=GAIA)
    _place(window, ARCHER, 70, 67)
    window.off_grid_check.setChecked(True)
    _place(window, ARCHER, 82, 63, frac=(0.2, 0.7))
    window.off_grid_check.setChecked(False)
    _place(window, WALL, 60, 84, owner=GAIA)
    _tool(window, "unit_line")
    assert window.units_panel.select_owner(GAIA) and window.units_panel.pick_object(BRIDGE)
    _shape_drag(window, (84, 70, 84, 78))
    _tool(window, "place_unit")
    assert window.units_panel.pick_object(WALL)
    _shape_drag(window, (61, 84, 66, 84))
    archer, tree, house, other = (
        _key_at(window, c, x, y) for c, x, y in ((ARCHER, 61, 66), (TREE, 63, 73), (HOUSE, 64, 67), (ARCHER, 70, 67))
    )
    _select(window, [archer, tree])
    window.on_unit_rotate(1)
    _select(window, [archer, house])
    window.on_unit_rotate_coarse(-1)
    _select(window, [other])
    window.on_unit_nudge(1, -1, Qt.NoModifier)
    _select(window, [archer, other])
    window.on_selection_transform(region_transform.ROTATE_CW)
    assert window._apply_lift_key()
    _select(window, [other])
    window._drag_turn = MoveTurn(facing=2)
    unit = window.map_view._unit_index.entry_for_key(other).unit
    tp = window.map_view._tile_pixels
    window.on_unit_move(other, QPointF((int(unit.x) + 3.5) * tp, (int(unit.y) + 2.5) * tp), Qt.NoModifier)
    _mode(window, "units")
    _tool(window, "place_unit")
    _place(window, GATE, 78, 82)
    _mode(window, "terrain")
    _tool(window, "draw")
    # A square region over the first stroke's water, so the turn moves something.
    window._on_region_gesture((60, 60, 64, 64))
    window.on_selection_transform(region_transform.ROTATE_CW)
    assert window._apply_lift_key()
    recording = window.stop_macro_recording()
    assert not recording.unrecorded, recording.unrecorded
    find = {**FIND, "area": [63, 66, 67, 70], "picks": {"type_ids": [HOUSE], "replace_id": MILL}}
    return dataclasses.replace(recording, steps=(*recording.steps, macro.MacroStep("find", find)))


def _stamp_macro(recording, anchor=macro.ANCHOR_CURSOR, steps=None):
    return macro.Macro("stamp", "Stamp", anchor, recording.game, recording.legacy, recording.map_size, steps or recording.steps)


def _landing(window, mac, element, anchor_tile):
    """The turned run's offset (macro_transform.land()) and its frame, for the oracle's placement."""
    expanded = window._macro_expand(mac, None)[1]
    prepared = macro.prepare(expanded, macro_steps.option_names_for)[0]
    run = macro_transform.turn_expansion(expanded, prepared, element)
    return macro_transform.land(run, mac.anchor, anchor_tile), expanded.extent()


def _block(window, x0, y0, w, h):
    return region_clipboard.copy_region(window.scenario.map_manager, window.scenario.unit_manager, x0, y0, x0 + w, y0 + h)


def _unit_rows(block):
    rows = []
    for u in block.units:
        row = (u.player, u.unit_const, round(u.dx, 3), round(u.dy, 3))
        rows.append(row if u.unit_const == WALL else (*row, round(u.rotation, 4)))
    return sorted(rows)


def _compare(window, mac, element, anchor_tile):
    """Runs `mac` plain at `anchor_tile`, turns that result's rectangle (MARGIN around its box)
    with transform_block(), undoes, runs `mac` turned and reads the same rectangle's image."""
    before = _block(window, 0, 0, 120, 120)
    plain = window.run_macro(mac, anchor_tile=anchor_tile, element="id")
    assert plain.applied, plain.message
    _offset, (ex0, ey0, ex1, ey1) = _landing(window, mac, element, anchor_tile)
    dx, dy = anchor_tile[0] - ex0, anchor_tile[1] - ey0
    w, h = ex1 - ex0 + 1 + 2 * MARGIN, ey1 - ey0 + 1 + 2 * MARGIN
    expected = region_transform.transform_block(_block(window, ex0 + dx - MARGIN, ey0 + dy - MARGIN, w, h), element, False).block
    window.undo()
    assert _block(window, 0, 0, 120, 120) == before
    turned = window.run_macro(mac, anchor_tile=anchor_tile, element=element)
    assert turned.applied, turned.message
    (ox, oy), _extent = _landing(window, mac, element, anchor_tile)
    got = _block(window, ox - MARGIN, oy - MARGIN, expected.width, expected.height)
    window.undo()
    return expected, got


_STAMP: list = []


@pytest.fixture
def stamp():
    """Recorded once per worker: every test runs it on a fresh window."""
    if not _STAMP:
        _STAMP.append(_record_stamp(_window()))
    return _STAMP[0]


@pytest.mark.parametrize("element", GROUP)
@pytest.mark.quick_keep(element="r")
@pytest.mark.quick_keep(element="a")
def test_a_turned_run_lands_the_image_of_the_plain_run(stamp, element):
    window = _window()
    expected, got = _compare(window, _stamp_macro(stamp), element, TARGET)
    assert got.terrain_ids == expected.terrain_ids
    assert got.elevations == expected.elevations and got.layers == expected.layers
    assert _unit_rows(got) == _unit_rows(expected)

    consts = {row[1] for row in _unit_rows(got)}
    assert {MILL, WALL, mirror_tools.image_const(GATE, element), mirror_tools.image_const(BRIDGE, element)} <= consts


def test_the_stamp_holds_each_kind_the_comparison_covers(stamp):
    kinds = {s.kind for s in stamp.steps}
    assert {"stroke", "shape", "click", "place", "units", "region", "transform", "find"} <= kinds
    assert {s.data["op"] for s in stamp.steps if s.kind == "units"} == {"rotate", "rotate_coarse", "nudge", "transform", "move"}
    assert {s.data["tool"] for s in stamp.steps if s.kind == "shape"} == {"draw_rect", "draw_line", "unit_line", "place_unit"}
    lines = [s.data["options"] for s in stamp.steps if s.kind == "shape" and s.data["tool"] == "draw_line"]
    assert {(o.get("brush_size"), o.get("brush_shape")) for o in lines} >= {(3, "square"), (2, "line_x")}, lines


def _click_step(x, y, terrain=WATER):
    return macro.MacroStep(
        "click",
        {
            "mode": "terrain",
            "tool": "fill",
            "options": {},
            "picks": {"terrain_id": terrain, "target": "terrain"},
            "tile": [x, y],
            "mods": [],
        },
    )


def _stroke_step(tiles, size=1, shape="square", tool="draw"):
    picks = {"terrain_id": WATER, "target": "terrain"} if tool == "draw" else {}
    options = {"brush_size": size, "brush_shape": shape, "brush_thickness": 1}
    return macro.MacroStep(
        "stroke",
        {"mode": "terrain", "tool": tool, "options": options, "picks": picks, "events": [{"tiles": [list(t) for t in tiles], "mods": []}]},
    )


def _mac(*steps, anchor=macro.ANCHOR_CURSOR, title="Stamp"):
    return macro.Macro("t", title, anchor, "aoe2", False, (120, 120), tuple(steps))


def test_a_non_square_macro_can_refuse_turned_where_it_fits_unturned():
    window = _window()
    before = _block(window, 0, 0, 120, 120)
    # A stroke 10 tiles wide and 2 tall, on Water (the fixture's land would make Fill flood).
    mac = _mac(_stroke_step([(10, 10), (19, 11)]))
    assert window.run_macro(mac, anchor_tile=(50, 112), element="id").applied
    window.undo()
    outcome = window.run_macro(mac, anchor_tile=(50, 112), element="r")
    assert outcome.refused and "past the bottom edge" in outcome.message
    assert outcome.message.startswith('Macro "Stamp" (a quarter turn clockwise) refused:')
    assert _block(window, 0, 0, 120, 120) == before


def test_an_even_brush_reaching_past_the_frame_refuses_with_the_overhang_wording():
    window = _window()
    mac = _mac(_stroke_step([(0, 0), (5, 0)], size=2), anchor=macro.ANCHOR_RECORDED)
    outcome = window.run_macro(mac, element="r2")
    assert outcome.refused and "1 tile past the left edge" in outcome.message


def test_a_step_this_build_lacks_refuses_turned_as_it_does_unturned():
    window = _window()
    mac = _mac(_click_step(5, 5), macro.MacroStep("warp", {"to": 3}))
    for element in ("id", "r"):
        outcome = window.run_macro(mac, anchor_tile=(20, 20), element=element)
        assert outcome.refused and "uses a step this program does not have" in outcome.message


def test_a_recorded_macros_quarter_turns_share_one_centre():
    window = _window()
    mac = _mac(_stroke_step([(30, 40), (39, 41)]), anchor=macro.ANCHOR_RECORDED)
    centres = set()
    for element in ("id", "r", "r2", "r3"):
        offset, _extent = _landing(window, mac, element, None)
        expanded = window._macro_expand(mac, None)[1]
        run = macro_transform.turn_expansion(expanded, macro.prepare(expanded, macro_steps.option_names_for)[0], element)
        x0, y0, x1, y1 = macro_transform.landed_box(run, offset)
        centres.add((x0 + x1, y0 + y1))
        assert window.run_macro(mac, element=element).applied
        window.undo()
    assert centres == {(69, 81)}


def test_a_called_macro_turns_with_its_caller_about_the_callers_box():
    callee = macro.Macro(
        "hill",
        "Hill",
        macro.ANCHOR_CURSOR,
        "aoe2",
        False,
        (120, 120),
        (_stroke_step([(0, 0), (2, 0)], size=3), _stroke_step([(0, 4)], size=2)),
    )
    caller = _mac(_stroke_step([(60, 60)], size=1), macro.MacroStep("call", {"macro": "hill", "at": [64, 62]}))
    resolve = {"hill": callee}.get
    for element in ("r", "mx"):
        window = _window()
        before = _block(window, 0, 0, 120, 120)
        plain = window.run_macro(caller, anchor_tile=TARGET, resolve=resolve, element="id")
        assert plain.applied, plain.message
        expanded = window._macro_expand(caller, resolve)[1]
        ex0, ey0, ex1, ey1 = expanded.extent()
        dx, dy = TARGET[0] - ex0, TARGET[1] - ey0
        w, h = ex1 - ex0 + 1 + 2 * MARGIN, ey1 - ey0 + 1 + 2 * MARGIN
        expected = region_transform.transform_block(_block(window, ex0 + dx - MARGIN, ey0 + dy - MARGIN, w, h), element, False).block
        window.undo()
        assert _block(window, 0, 0, 120, 120) == before
        assert window.run_macro(caller, anchor_tile=TARGET, resolve=resolve, element=element).applied
        prepared = macro.prepare(expanded, macro_steps.option_names_for)[0]
        ox, oy = macro_transform.land(macro_transform.turn_expansion(expanded, prepared, element), caller.anchor, TARGET)
        assert _block(window, ox - MARGIN, oy - MARGIN, expected.width, expected.height).terrain_ids == expected.terrain_ids


def _cliff_units(window):
    return sorted(
        (u.unit_const, round(float(u.x), 3), round(float(u.y), 3), round(float(u.rotation), 4))
        for u in window.scenario.unit_manager.units[GAIA]
        if u.x > 30
    )


def test_a_dragged_cliff_lays_its_image_path_with_that_paths_joins():
    """Cliff frames are cliff_chain's for the image path, as a hand drag along it gives."""
    window = _window()
    _mode(window, "terrain")
    _tool(window, "cliff")
    window.start_macro_recording()
    window.map_view._stroke_button = Qt.LeftButton
    _stroke(window, [(60, 60), (63, 60), (66, 60), (66, 63)])
    window.map_view._stroke_button = None
    recording = window.stop_macro_recording()
    mac = _stamp_macro(recording)
    for element in ("r", "my"):
        turned, by_hand = _window(), _window()
        assert turned.run_macro(mac, anchor_tile=TARGET, element=element).applied
        (ox, oy), (ex0, ey0, ex1, ey1) = _landing(turned, mac, element, TARGET)
        turn = macro_transform.Turn(element, ex0, ey0, ex1 - ex0 + 1, ey1 - ey0 + 1)
        path = [(x + ox, y + oy) for x, y in (turn.tile(*t) for t in ((60, 60), (63, 60), (66, 60), (66, 63)))]
        _mode(by_hand, "terrain")
        _tool(by_hand, "cliff")
        assert by_hand.cliff_piece_combo.currentData() == window.cliff_piece_combo.currentData()
        by_hand.map_view._stroke_button = Qt.LeftButton
        _stroke(by_hand, path)
        by_hand.map_view._stroke_button = None
        assert _cliff_units(turned) == _cliff_units(by_hand) and _cliff_units(turned)


def _places_and_rotate(window):
    window.start_macro_recording()
    _mode(window, "terrain")
    _tool(window, "draw")
    window.terrain_panel.set_terrain(WATER)
    _options(window, brush_size=3, brush_shape="square")
    _stroke(window, [(62, 62), (66, 63)])
    _mode(window, "units")
    _tool(window, "place_unit")
    _place(window, ARCHER, 61, 66)
    _place(window, TREE, 64, 70, owner=GAIA)
    _select(window, [_key_at(window, ARCHER, 61, 66), _key_at(window, TREE, 64, 70)])
    window.on_unit_rotate(1)
    return window.stop_macro_recording()


def _history(window):
    from descape.macro_provenance import extract

    history = window.edit_history
    return extract(history.records, range(1, len(history.records) + 1), history.cursor)


def test_a_turned_run_saved_from_history_replays_unturned_to_the_same_result():
    mac = _stamp_macro(_places_and_rotate(_window()))
    run = _window()
    assert run.run_macro(mac, anchor_tile=TARGET, element="r").applied
    got = _history(run)
    assert got.unsaveable == () and [s.kind for s in got.steps] == ["stroke", "place", "place", "units"]
    again = _window()
    saved = macro.Macro("s", "Saved", macro.ANCHOR_RECORDED, got.game, got.legacy, got.map_size, got.steps)
    assert again.run_macro(saved, element="id").applied
    assert _block(again, 0, 0, 120, 120) == _block(run, 0, 0, 120, 120)


def test_a_mirrored_rotate_is_not_saveable_and_the_runs_other_steps_are():
    """D11: its stored count cannot hold the split it ran with (facing reversed, the tree's variant not)."""
    mac = _stamp_macro(_places_and_rotate(_window()))
    run = _window()
    assert run.run_macro(mac, anchor_tile=TARGET, element="mx").applied
    got = _history(run)
    assert [s.kind for s in got.steps] == ["stroke", "place", "place"]
    assert got.unsaveable == (('Macro "Stamp" (flipped West to North)', 1),)
    tree = next(u for u in run.scenario.unit_manager.units[GAIA] if u.unit_const == TREE and u.x > 30)
    assert float(tree.rotation) == 1.0, "the variant stepped forward, not back"


# -- Measured differences (D12) ---------------------------------------------------------


def _differences(expected, got):
    tiles = sum(a != b for a, b in zip(expected.terrain_ids, got.terrain_ids, strict=True))
    tiles += sum(a != b for a, b in zip(expected.elevations, got.elevations, strict=True))
    units = sorted(set(_unit_rows(got)) ^ set(_unit_rows(expected)))
    return tiles, units


def _moved(expected, got):
    """(const, where turning the plain result puts it, where the turned run put it) per differing unit;
    the tests' units are one per const, so a const pairs its two rows."""
    assert _differences(expected, got)[0] == 0
    want, have = set(_unit_rows(expected)), set(_unit_rows(got))
    pairs = []
    for row in sorted(want - have):
        (match,) = [r for r in have - want if r[1] == row[1]]
        pairs.append((row[1], row[2:4], match[2:4]))
    assert len(pairs) == len(have - want)
    return pairs


def _units_macro(record):
    window = _window()
    window.start_macro_recording()
    _mode(window, "units")
    _tool(window, "place_unit")
    record(window)
    return _stamp_macro(window.stop_macro_recording())


def test_measured_a_turned_gate_lands_off_the_image():
    def record(window):
        _place(window, GATE, 64, 64)
        _select(window, [_key_at(window, mirror_tools.image_const(GATE, "id"), 64, 64)])
        window.on_unit_rotate(1)

    gate = 667  # the turned gate: its sibling re-anchors on its low corner, 3 tiles from the image
    assert _moved(*_compare(_window(), _units_macro(record), "r", TARGET)) == [(gate, (2.0, 3.0), (5.0, 3.0))]


def test_measured_a_replace_that_changes_the_span_lands_off_the_image():
    def record(window):
        _place(window, HOUSE, 64, 64)

    mac = _units_macro(record)
    find = {**FIND, "area": [60, 60, 70, 70], "picks": {"type_ids": [HOUSE], "replace_id": BARRACKS}}
    mac = dataclasses.replace(mac, steps=(*mac.steps, macro.MacroStep("find", find)))
    # replaced_position() re-anchors a changed span on its low corner: a tile from the image.
    assert _moved(*_compare(_window(), mac, "r", TARGET)) == [(BARRACKS, (7.5, 8.5), (8.5, 8.5))]


def test_measured_rotate_group_on_an_odd_sided_region_lands_a_tile_off():
    stroke = _stroke_step([(61, 61), (63, 62)], size=1)
    mac = _mac(stroke, macro.MacroStep("region", {"region": [60, 60, 65, 62]}), macro.MacroStep("transform", {"element": "r"}))
    expected, got = _compare(_window(), mac, "r", TARGET)
    width = expected.width
    moved = [(i % width, i // width, a, b) for i, (a, b) in enumerate(zip(expected.terrain_ids, got.terrain_ids, strict=True)) if a != b]
    # region_transform._centred() floors toward the top-left: one Water tile lands a tile left.
    assert moved == [(5, 4, 0, WATER), (6, 4, WATER, 0)]


SPREAD_MOVED = {
    # An archer the spread leaves on a tile line (y 67.0): turning it keeps it in its tile,
    # so under an element that reverses that axis the turned run lands it a tile further on.
    "line": {
        "r": [(ARCHER, (3.0, 10.2), (4.0, 10.2))],
        "r2": [(ARCHER, (3.8, 3.0), (3.8, 4.0))],
        "my": [(ARCHER, (10.2, 3.0), (10.2, 4.0))],
        "a": [(ARCHER, (3.0, 3.8), (4.0, 3.8))],
    },
    # A House whose target is a half tile on both axes: group_spread rounds half up in either frame.
    "half": {
        "r": [(HOUSE, (4.0, 8.0), (5.0, 8.0))],
        "r2": [(HOUSE, (7.0, 4.0), (8.0, 5.0))],
        "r3": [(HOUSE, (5.0, 7.0), (5.0, 8.0))],
        "mx": [(HOUSE, (7.0, 5.0), (8.0, 5.0))],
        "my": [(HOUSE, (8.0, 4.0), (8.0, 5.0))],
        "a": [(HOUSE, (4.0, 7.0), (5.0, 8.0))],
    },
}


@pytest.mark.parametrize("case", ["line", "half"])
def test_measured_spread_of_a_group_with_a_building(case):
    def record(window):
        if case == "line":
            members = [(HOUSE, 64, 64), (ARCHER, 68, 65)]
        else:
            members = [(ARCHER, 60, 65), (HOUSE, 62, 64), (ARCHER, 65, 64)]
        for const, x, y in members:
            _place(window, const, x, y)
        _select(window, [_key_at(window, const, x, y) for const, x, y in members])
        x0, y0, x1, y1 = window.map_view.selection_handle_spec().rect
        window.on_group_spread((x0, y0, x1 + 3, y1 + (2 if case == "line" else 1)))

    mac = _units_macro(record)
    assert [s.data["op"] for s in mac.steps if s.kind == "units"] == ["spread"]
    got = {element: _moved(*_compare(_window(), mac, element, TARGET)) for element in GROUP}
    assert got == {element: SPREAD_MOVED[case].get(element, []) for element in GROUP}


def test_measured_elevate_strokes_commute():
    """D12 named Elevate's stroke-order propagation as a possible difference; measured, it commutes,
    revisits and even brushes included."""
    strokes = (
        [(60, 60), (61, 60), (62, 61), (64, 61)],
        [(60, 60), (60, 60), (61, 60), (61, 61), (60, 61), (60, 60), (63, 60), (63, 60), (63, 60)],
    )
    for size in (2, 3):
        mac = _mac(*(_stroke_step(tiles, size=size, tool="elevation") for tiles in strokes))
        for element in GROUP:
            assert _differences(*_compare(_window(), mac, element, TARGET)) == (0, []), (size, element)


# -- Tools > Macro Orientation (D2) ---------------------------------------------------


@pytest.fixture
def macro_folder(tmp_path, monkeypatch):
    from descape import macro_store

    monkeypatch.setenv(macro_store.ENV_MACRO_PATH, str(tmp_path / "macros"))
    return macro_store


def test_the_orientation_starts_as_recorded_and_names_itself_in_the_title():
    window = _window()
    assert window._macro_element == "id" and window.macro_orient_actions["id"].isChecked()
    assert window.macro_orient_menu.title() == "Macro &Orientation"
    window.macro_orient_actions["r"].trigger()
    assert window._macro_element == "r" and window.macro_orient_actions["r"].isChecked()
    assert not window.macro_orient_actions["id"].isChecked()
    assert window.macro_orient_menu.title() == "Macro &Orientation: Quarter Turn Clockwise"
    window.macro_orient_actions["id"].trigger()
    assert window.macro_orient_menu.title() == "Macro &Orientation"
    assert [a.text() for a in window.macro_orient_menu.actions()] == [macro_menu.orientation_text(e) for e in macro_transform.ELEMENTS]


def test_every_orientation_is_a_keybind_row_apart_from_the_per_macro_rows():
    ids = [aid for aid, _label, _key in settings.REBINDABLE_ACTIONS if aid.startswith("macro_orient_")]
    assert ids == [f"macro_orient_{e}" for e in macro_transform.ELEMENTS]
    assert not any(aid.startswith("macro_run_") for aid in ids)
    assert all(key == "" for aid, _label, key in settings.REBINDABLE_ACTIONS if aid in ids)


def test_every_run_route_reads_the_session_orientation(macro_folder, monkeypatch):
    from descape import macro_dialogs

    window = _window()
    mac = macro.Macro(macro_folder.new_name("Pond"), "Pond", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (_click_step(5, 5),))
    macro_folder.save(mac)
    window.macro_orient_actions["mx"].trigger()
    seen = []
    real = window._macro_prepare

    def spy(m, anchor_tile, resolve=None, element="id"):
        seen.append(element)
        return real(m, anchor_tile, resolve, element)

    monkeypatch.setattr(window, "_macro_prepare", spy)
    window._hover_tile = (40, 40)
    macro_menu.run_current(window)
    macro_menu.refresh_rows(window)
    (row,) = [a for a in window.macros_menu.actions() if a.text() == "Pond"]
    row.trigger()
    macro_menu._run_by_stem(window, mac.name)
    monkeypatch.setattr(macro_dialogs.ManageMacrosDialog, "exec_", lambda dialog: dialog._run(False))
    macro_dialogs.manage(window)
    assert seen == ["mx"] * 4
