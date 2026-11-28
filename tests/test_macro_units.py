"""Macro recording's unit and cliff strokes (GH #321, Stage 3): Unit Brush,
Convert, the Eraser and Cliff (place, and erase on the right button) record
their picks and replay to the same units, and the run puts the user's picks back."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt5.QtCore import Qt

from descape import macro, macro_steps, settings, unit_brush
from descape.place_rotation import PlaceRotation

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
OAK, VILLAGER, HOUSE = 349, 83, 70
GAIA, P1, P2, P3 = 0, 1, 2, 3


@pytest.fixture(autouse=True)
def _no_install_env(monkeypatch):
    from descape import asset_source

    monkeypatch.delenv("AOE2DE_INSTALL_PATH", raising=False)
    asset_source.clear_install_caches()


def _window():
    """The units fixture: GAIA trees and a wall near (5, 5), Player 1's house, archer and
    villager near (11, 10), Player 2's archer and villager near (21, 20)."""
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    window = conftest._raise_on_warn(ViewerWindow())
    window.load_scenario(FIXTURE_PATH)
    assert window.scenario is not None
    window.iso_action.setChecked(False)
    window.terrain_style_combo.setCurrentText("Flat")
    return window


def _mode(window, mode):
    window.mode_combo.setCurrentText(settings.MODE_LABELS[mode])


def _tool(window, tool):
    getattr(window, f"{tool}_action").setChecked(True)
    assert window._current_tool == tool


def _stroke(window, events, button=Qt.LeftButton):
    window.map_view._stroke_button = button
    window.on_edit_stroke_start()
    for tiles in events:
        window.on_edit_stroke_tiles(tiles, Qt.NoModifier)
    window.on_edit_stroke_end()
    window.map_view._stroke_button = None


def _units(window):
    return sorted(
        (pid, u.unit_const, round(float(u.x), 3), round(float(u.y), 3), round(float(u.rotation), 4))
        for pid, units in enumerate(window.scenario.unit_manager.units)
        for u in units
    )


def _hide_player(window, player):
    window.player_actions[player].setChecked(False)
    assert window._unit_filter.players is not None and player not in window._unit_filter.players


def _record(window):
    """Unit Brush (Player 1 villagers at a set facing), Convert with Player 1 hidden
    (so only Player 2's units go to Player 3), the Eraser on trees, a cliff run, and a
    right-button cliff erase at its start."""
    window.start_macro_recording()
    _mode(window, "units")
    _tool(window, "unit_brush")
    assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(VILLAGER)
    window._place_rotation = PlaceRotation(facing=1.2)
    window.reset_tool_options_to({**window.tool_option_values(), "unit_brush_random": False, "brush_size": 3})
    _stroke(window, [[(40, 40)], [(42, 40)]])
    _tool(window, "convert")
    assert window.units_panel.select_owner(P3)
    _hide_player(window, P1)
    _stroke(window, [[(11, 10)], [(21, 20)]])
    _tool(window, "eraser")
    window.reset_tool_options_to({**window.tool_option_values(), "eraser_targets": ["trees"]})
    _stroke(window, [[(5, 5)], [(6, 5)]])
    _mode(window, "terrain")
    _tool(window, "cliff")
    assert window.cliff_piece_combo.currentData() is not None
    _stroke(window, [[(60, 60)], [(63, 60)], [(66, 60)]])
    _stroke(window, [[(66, 60)]], button=Qt.RightButton)
    return window.stop_macro_recording()


def _macro(recording):
    return macro.Macro("m", "Units", macro.ANCHOR_RECORDED, recording.game, recording.legacy, recording.map_size, recording.steps)


@pytest.fixture
def recorded():
    window = _window()
    replay = _window()
    try:
        before = _units(window)
        recording = _record(window)
        yield window, replay, before, recording
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def test_unit_strokes_replay_to_the_same_units_as_one_undo(recorded) -> None:
    window, replay, before, recording = recorded
    data = [step.data for step in recording.steps]
    assert [d["tool"] for d in data] == ["unit_brush", "convert", "eraser", "cliff", "cliff"]
    assert [d.get("button") for d in data] == ["left", None, None, "left", "right"]
    assert data[1]["picks"]["unit_filter"]["players"] == (2, 3, 4, 5, 6, 7, 8)
    after = _units(window)
    assert after != before
    # The hand edits did each thing: villagers placed, only Player 2 converted, trees gone, a cliff run left.
    owners = {(pid, const) for pid, const, *_rest in after}
    assert (P1, VILLAGER) in owners and (P3, VILLAGER) in owners and (P2, VILLAGER) not in owners
    assert not any(const in (OAK, OAK + 1) for _pid, const, *_rest in after)

    _mode(replay, "units")
    # Not a GAIA-only pick: putting it back cannot move Owner by itself.
    assert replay.units_panel.select_owner(P2) and replay.units_panel.pick_object(HOUSE)
    assert _units(replay) == before
    view = replay._unit_filter
    records = len(replay.edit_history.records)
    outcome = replay.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _units(replay) == after
    assert len(replay.edit_history.records) == records + 1
    # The user's own pick, owner, ghost rotation and Filters view come back.
    assert replay.units_panel.pending_pick() == HOUSE and replay.units_panel.owner_id() == P2
    assert replay._place_rotation == PlaceRotation()
    assert replay._unit_filter == view
    assert replay.mode == "units"
    replay.undo()
    assert _units(replay) == before


def test_an_unknown_object_or_owner_refuses_before_any_step(recorded) -> None:
    _, replay, before, recording = recorded
    first = recording.steps[0]

    def bad(**picks):
        step = macro.MacroStep("stroke", {**first.data, "picks": {**first.data["picks"], **picks}})
        return macro.Macro("m", "Bad", macro.ANCHOR_RECORDED, recording.game, recording.legacy, recording.map_size, (step,))

    outcome = replay.run_macro(bad(object_id=987654))
    # The dry pass's refusal, not a mid-run one ("refused at step 1").
    assert outcome.refused and "987654" in outcome.message and "refused at" not in outcome.message, outcome.message
    assert _units(replay) == before and not replay.edit_history.records
    # An owner past Player 8 is not a well-formed step at all.
    with pytest.raises(macro.MacroError):
        bad(owner=9)


def test_a_unit_brush_stroke_that_raised_is_not_a_step(monkeypatch) -> None:
    window = _window()
    try:
        _mode(window, "units")
        _tool(window, "unit_brush")
        assert window.units_panel.select_owner(GAIA) and window.units_panel.pick_object(OAK)
        real = unit_brush.paint_dab
        calls = []

        def dab(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("boom")
            return real(*args, **kwargs)

        monkeypatch.setattr(unit_brush, "paint_dab", dab)
        window.start_macro_recording()
        with pytest.raises(RuntimeError):
            _stroke(window, [[(40, 40)], [(50, 50)]])
        window.on_edit_stroke_end()
        recording = window.stop_macro_recording()
        assert recording.steps == ()
        assert [label for label, _count in recording.unrecorded] == [window.edit_history.records[-1].label]
    finally:
        conftest.close_window(window)


def test_a_cliff_erase_replays_under_its_own_filters_view() -> None:
    """Cliff's right-button erase reaches only what the Filters view shows (cliffs
    are GAIA): a run from a view hiding GAIA still erases, and the view comes back."""
    window, replay = _window(), _window()
    try:
        _mode(window, "terrain")
        _tool(window, "cliff")
        window.start_macro_recording()
        _stroke(window, [[(60, 60)], [(63, 60)], [(66, 60)]])
        _stroke(window, [[(66, 60)]], button=Qt.RightButton)
        recording = window.stop_macro_recording()
        assert recording.steps[1].data["picks"]["unit_filter"]["show_gaia"] is True
        replay.show_gaia_action.setChecked(False)
        view = replay._unit_filter
        assert not view.show_gaia
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied, outcome.message
        assert _units(replay) == _units(window)
        assert replay._unit_filter == view
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


@pytest.mark.parametrize("tool", ["convert", "cliff"])
def test_a_convert_or_cliff_stroke_that_raised_is_not_a_step(monkeypatch, tool) -> None:
    window = _window()
    try:
        _mode(window, "units" if tool == "convert" else "terrain")
        _tool(window, tool)
        name = f"_{tool}_stroke_tile"
        real = getattr(type(window), name)
        calls = []

        def tile(self, x, y):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("boom")
            return real(self, x, y)

        monkeypatch.setattr(type(window), name, tile)
        window.start_macro_recording()
        with pytest.raises(RuntimeError):
            _stroke(window, [[(11, 10)], [(60, 60)]])
        window.on_edit_stroke_end()
        assert window.stop_macro_recording().steps == ()
    finally:
        conftest.close_window(window)


def test_a_stroke_left_open_is_its_own_step_and_the_next_press_records_too() -> None:
    """A press with a Unit Brush stroke still open (no release reached it) commits that
    stroke as its own step, and the new press's stroke is recorded after it."""
    window = _window()
    try:
        _mode(window, "units")
        _tool(window, "unit_brush")
        assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(VILLAGER)
        window.start_macro_recording()
        window.map_view._stroke_button = Qt.LeftButton
        window.on_edit_stroke_start()
        window.on_edit_stroke_tiles([(40, 40)], Qt.NoModifier)
        _tool(window, "convert")
        _stroke(window, [[(11, 10)]])
        recording = window.stop_macro_recording()
        assert [step.data["tool"] for step in recording.steps] == ["unit_brush", "convert"]
        assert recording.unrecorded == ()
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("refused", [False, True], ids=["applied", "refused"])
def test_a_run_puts_the_catalog_view_and_the_inspector_slot_back(recorded, monkeypatch, refused) -> None:
    """A step's pick (villagers) can clear the catalog search, switch the category and take
    the inspector's slot from the selection: a run, applied or refused, puts each back."""
    _, replay, before, recording = recorded
    panel = replay.units_panel
    steps = recording.steps
    mac = _macro(recording)
    _mode(replay, "units")
    assert panel.select_owner(P2) and panel.pick_object(HOUSE)
    replay.select_all_units()
    panel._show_selection_clicked()
    view = panel.catalog_view
    view.filter_edit.setText("house")
    assert not view.show_hidden_checkbox.isChecked()
    state = panel.pick_state()
    assert not state[2], "the selection holds the slot"
    if refused:
        monkeypatch.setattr(replay, "_macro_run_step", _refuse_last(replay, len(steps)))
    outcome = replay.run_macro(mac)
    assert outcome.refused == refused, outcome.message
    assert panel.pick_state() == state
    assert view.filter_edit.text() == "house" and not view.show_hidden_checkbox.isChecked()
    assert panel.pending_pick() == HOUSE and panel.selection_block.isVisibleTo(replay.left_stack)
    if refused:
        assert _units(replay) == before


def _refuse_last(window, count):
    real = window._macro_run_step
    seen = []

    def run_step(ready, where):
        seen.append(1)
        return "refused for the test" if len(seen) == count else real(ready, where)

    return run_step


@pytest.mark.parametrize("tool", ["convert", "cliff"])
def test_a_stroke_that_ends_as_a_no_op_records_and_replays_as_one(tool) -> None:
    """A Convert over no units, or a Cliff press on a cliff (which places nothing), still reaches
    its end: a step, and its replay is not taken for a refusal."""
    window, replay = _window(), _window()
    try:
        for each in (window, replay):
            _mode(each, "units" if tool == "convert" else "terrain")
            _tool(each, tool)
        if tool == "cliff":
            for each in (window, replay):
                _stroke(each, [[(60, 60)]])
        before = _units(replay)
        window.start_macro_recording()
        _stroke(window, [[(80, 80)]] if tool == "convert" else [[(60, 60)]])
        recording = window.stop_macro_recording()
        assert [step.data["tool"] for step in recording.steps] == [tool]
        outcome = replay.run_macro(_macro(recording))
        assert not outcome.refused and not outcome.applied, outcome.message
        assert _units(replay) == before
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def test_a_refused_press_is_not_recorded() -> None:
    """A right press with the Unit Brush, or a press with no object picked, opens no stroke: no step, nothing unrecorded."""
    window = _window()
    try:
        _mode(window, "units")
        _tool(window, "unit_brush")
        assert window.units_panel.pick_object(VILLAGER)
        window.start_macro_recording()
        _stroke(window, [[(40, 40)]], button=Qt.RightButton)
        window.units_panel.clear_pick()
        _stroke(window, [[(40, 40)]])
        recording = window.stop_macro_recording()
        assert recording.steps == () and recording.unrecorded == ()
        assert not window.edit_history.records
    finally:
        conftest.close_window(window)


def test_an_eraser_in_terrain_mode_replays_and_only_a_unit_target_needs_units(recorded, monkeypatch) -> None:
    """The Eraser from Terrain mode records and replays; on read-only units a tree target refuses
    up front ("changes units"), and an Overlay-only one runs."""
    _, replay, before, _recording = recorded
    hand, fresh = _window(), _window()
    try:
        _mode(hand, "terrain")
        _tool(hand, "eraser")
        hand.reset_tool_options_to({**hand.tool_option_values(), "eraser_targets": ["trees"]})
        hand.start_macro_recording()
        _stroke(hand, [[(5, 5)], [(6, 5)]])
        recording = hand.stop_macro_recording()
        (step,) = recording.steps
        assert step.data["mode"] == "terrain" and step.data["tool"] == "eraser"
        assert fresh.run_macro(_macro(recording)).applied
        assert _units(fresh) == _units(hand) != before

        monkeypatch.setattr(type(replay), "_ensure_unit_edits", lambda self: None)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.refused and "changes units" in outcome.message and _units(replay) == before
        overlay = macro.MacroStep("stroke", {**step.data, "options": {**step.data["options"], "eraser_targets": ["overlay"]}})
        mac = macro.Macro("m", "O", macro.ANCHOR_RECORDED, recording.game, recording.legacy, recording.map_size, (overlay,))
        outcome = replay.run_macro(mac)
        assert not outcome.refused, outcome.message
    finally:
        conftest.close_window(hand)
        conftest.close_window(fresh)


def test_a_cliff_only_macro_names_data_ids() -> None:
    """Cliff steps hold no `*_id` pick, only the family and piece options: they still count, so another game's file refuses them."""
    window = _window()
    try:
        _mode(window, "terrain")
        _tool(window, "cliff")
        window.start_macro_recording()
        _stroke(window, [[(60, 60)], [(63, 60)]])
        recording = window.stop_macro_recording()
        assert not any(key.endswith("_id") for key in recording.steps[0].data["picks"])
        assert macro_steps.holds_data_id(recording.steps)
    finally:
        conftest.close_window(window)


def test_a_cursor_run_places_the_unit_strokes_at_the_anchor() -> None:
    window, replay = _window(), _window()
    try:
        _mode(window, "units")
        _tool(window, "unit_brush")
        assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(VILLAGER)
        window.reset_tool_options_to({**window.tool_option_values(), "unit_brush_random": False, "brush_size": 3})
        before = _units(window)
        window.start_macro_recording()
        _stroke(window, [[(40, 40)], [(42, 40)]])
        recording = window.stop_macro_recording()
        added = sorted(set(_units(window)) - set(before))
        assert added
        mac = macro.Macro("m", "C", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps)
        x0, y0, _x1, _y1 = macro.extent(mac)
        assert replay.run_macro(mac, anchor_tile=(x0 + 20, y0 + 10)).applied
        moved = sorted(set(_units(replay)) - set(before))
        assert moved == sorted((pid, const, x + 20, y + 10, rot) for pid, const, x, y, rot in added)
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def _click(window, x, y, modifiers=Qt.NoModifier):
    from PyQt5.QtCore import QPointF

    tp = window.map_view._tile_pixels
    window.on_unit_place(QPointF(x * tp + tp // 2, y * tp + tp // 2), modifiers)


def _place_recording(window, clicks, const=HOUSE, owner=P1):
    _mode(window, "units")
    _tool(window, "place_unit")
    assert window.units_panel.select_owner(owner) and window.units_panel.pick_object(const)
    window.start_macro_recording()
    for x, y in clicks:
        _click(window, x, y)
    return window.stop_macro_recording()


def test_place_unit_clicks_replay_at_their_points_and_a_cursor_run_moves_them() -> None:
    window, replay, moved = _window(), _window(), _window()
    try:
        before = _units(window)
        recording = _place_recording(window, [(40, 40), (50, 44)])
        assert [step.kind for step in recording.steps] == ["place", "place"]
        assert recording.steps[0].data["picks"]["object_id"] == HOUSE
        added = sorted(set(_units(window)) - set(before))
        assert len(added) == 2
        _mode(replay, "terrain")
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied, outcome.message
        assert _units(replay) == _units(window) and replay.mode == "terrain"
        mac = macro.Macro("m", "C", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps)
        x0, y0, _x1, _y1 = macro.extent(mac)
        assert moved.run_macro(mac, anchor_tile=(x0 + 20, y0 + 10)).applied
        assert sorted(set(_units(moved)) - set(before)) == sorted((p, c, x + 20, y + 10, r) for p, c, x, y, r in added)
    finally:
        for each in (window, replay, moved):
            conftest.close_window(each)


def test_a_place_refused_by_the_rules_is_not_recorded_and_one_past_the_edge_refuses(monkeypatch) -> None:
    """Nor does a place step run past the edge or on read-only units."""
    window, replay = _window(), _window()
    try:
        recording = _place_recording(window, [(40, 40), (40, 40)])
        # The second House overlaps the first: refused, so one step.
        assert len(recording.steps) == 1
        mac = macro.Macro("m", "C", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps)
        before = _units(replay)
        # A House centred on a tile corner: anchored at x 0 it would hang a tile past the left edge.
        outcome = replay.run_macro(mac, anchor_tile=(0, 10))
        assert outcome.refused and "edge" in outcome.message and _units(replay) == before, outcome.message
        monkeypatch.setattr(type(replay), "_ensure_unit_edits", lambda self: None)
        outcome = replay.run_macro(mac, anchor_tile=(60, 60))
        assert outcome.refused and "changes units" in outcome.message, outcome.message
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def test_random_facing_rolls_afresh_on_replay_and_the_users_roll_comes_back(monkeypatch) -> None:
    from descape import place_rotation

    window, replay = _window(), _window()
    try:
        for each in (window, replay):
            each.place_random_check.setChecked(True)
        rolls = iter([PlaceRotation(facing=0.5), PlaceRotation(facing=2.5), PlaceRotation(facing=4.0)])
        monkeypatch.setattr(place_rotation, "roll", lambda _rng, _const: next(rolls))
        recording = _place_recording(window, [(40, 40)], const=VILLAGER)
        assert recording.steps[0].data["picks"]["place_rotation"]["facing"] == 0.5
        _mode(replay, "units")
        assert replay.units_panel.pick_object(VILLAGER)
        replay._place_rotation, replay._place_roll_const = PlaceRotation(facing=1.0), VILLAGER
        before = _units(replay)
        assert replay.run_macro(_macro(recording)).applied
        (placed,) = set(_units(replay)) - set(before)
        rolled = round(place_rotation.rotation_for(PlaceRotation(facing=2.5), VILLAGER, P1), 4)
        assert rolled != round(place_rotation.rotation_for(PlaceRotation(facing=0.5), VILLAGER, P1), 4)
        assert placed[4] == rolled, "the run's own roll, not the recorded one"
        assert replay._place_rotation == PlaceRotation(facing=1.0) and replay._place_roll_const == VILLAGER
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


WALL = 117


def _shape_drag(window, span, shift=False):
    """A shape drag's release as MapView makes it: the press query's latch, then committed_tiles()."""
    from descape import shape_tools

    mm = window.scenario.map_manager
    shape = macro_steps.SHAPE_OF[window._current_tool]
    latch = window._shape_press() if shape in shape_tools.LATCHED_SHAPES else None
    snapped = shape_tools.snapped_span(shape, span, shift)
    tiles = shape_tools.committed_tiles(shape, snapped, mm.map_width, mm.map_height, latch=latch, shift=shift)
    window.on_shape_commit(tiles, latch=latch, span=span, shift=shift)


def _fixture_wall(window):
    (wall,) = [u for u in window.scenario.unit_manager.units[GAIA] if u.unit_const == WALL]
    return int(wall.x), int(wall.y)


def test_a_wall_drag_replays_its_run_and_reshapes_the_wall_it_joins() -> None:
    """T12: wall pieces are re-derived from neighbours on replay, never copied. A run beside
    the fixture wall, and a run meeting the middle of a wall drawn before the recording, whose
    T reshapes that wall's piece as the hand drag did. A cursor run moves a free-standing run;
    a drag that placed nothing is not a step."""
    window, replay, moved = _window(), _window(), _window()
    try:
        before = _units(window)
        wx, wy = _fixture_wall(window)
        for each in (window, replay):
            _mode(each, "units")
            _tool(each, "place_unit")
            assert each.units_panel.select_owner(GAIA) and each.units_panel.pick_object(WALL)
            _shape_drag(each, (60, 60, 66, 60))
        base = set(_units(window))
        window.start_macro_recording()
        _shape_drag(window, (wx + 4, wy, wx + 1, wy))
        _shape_drag(window, (wx + 4, wy, wx + 1, wy))
        _shape_drag(window, (63, 56, 63, 59), shift=True)
        _shape_drag(window, (80, 80, 85, 83), shift=True)
        recording = window.stop_macro_recording()
        assert [step.kind for step in recording.steps] == ["shape"] * 3
        assert recording.steps[0].data["picks"]["object_id"] == WALL and recording.steps[0].data["tool"] == "place_unit"
        assert any(x == 63.5 and y == 60.5 for _p, _c, x, y, _r in base - set(_units(window))), "the T reshaped a piece"
        assert replay.run_macro(_macro(recording)).applied
        assert _units(replay) == _units(window)
        far = macro.Macro("m", "C", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps[2:])
        x0, y0, _x1, _y1 = macro.extent(far)
        assert (x0, y0) == (80, 80) and moved.run_macro(far, anchor_tile=(x0 + 20, y0 + 10)).applied
        hand = sorted((p, c, x + 20, y + 10, r) for p, c, x, y, r in set(_units(window)) - set(before) if x >= 80)
        assert sorted(set(_units(moved)) - set(before)) == hand
    finally:
        for each in (window, replay, moved):
            conftest.close_window(each)


def _shape_options(window, **values):
    window.reset_tool_options_to({**window.tool_option_values(), **values})


def test_unit_shape_and_unit_line_replay_their_cells_and_roll_afresh(monkeypatch) -> None:
    """A spaced House rectangle and a Random-facing Villager line: the same cells on replay,
    the line's facings rolled by the run, not copied from the recording."""
    from descape import place_rotation

    window, replay = _window(), _window()
    try:
        before = _units(window)
        _mode(window, "units")
        assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(HOUSE)
        window.start_macro_recording()
        _tool(window, "unit_shape")
        _shape_options(window, unit_shape_kind="rectangle", unit_shape_filled=False, unit_shape_spacing=1, unit_shape_random=False)
        _shape_drag(window, (40, 40, 52, 50))
        _tool(window, "unit_line")
        assert window.units_panel.pick_object(VILLAGER)
        _shape_options(window, unit_shape_spacing=0, unit_shape_random=True)
        _shape_drag(window, (40, 60, 46, 60))
        recording = window.stop_macro_recording()
        assert [(s.kind, s.data["tool"]) for s in recording.steps] == [("shape", "unit_shape"), ("shape", "unit_line")]
        assert recording.steps[0].data["options"]["unit_shape_spacing"] == 1
        added = set(_units(window)) - set(before)
        houses = sorted((x, y) for _p, c, x, y, _r in added if c == HOUSE)
        villagers = sorted((x, y) for _p, c, x, y, _r in added if c == VILLAGER)
        assert len(houses) > 4 and len(villagers) == 7
        rolls = []
        real_roll = place_rotation.roll
        monkeypatch.setattr(place_rotation, "roll", lambda rng, const: rolls.append(const) or real_roll(rng, const))
        assert replay.run_macro(_macro(recording)).applied
        got = set(_units(replay)) - set(before)
        assert sorted((x, y) for _p, c, x, y, _r in got if c == HOUSE) == houses
        assert sorted((x, y) for _p, c, x, y, _r in got if c == VILLAGER) == villagers
        assert rolls.count(VILLAGER) >= 7, "the run rolled each villager's facing itself"
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def test_a_unit_shape_records_the_pick_its_press_latched_through_real_mouse_events() -> None:
    """The pick moves between press and release: the drag places the press's object, and so
    does the step. A shape that placed nothing (all occupied) is not a step."""
    from PyQt5.QtWidgets import QApplication

    from tests.test_shape_tools_viewer import _move, _press, _release

    window, replay = _window(), _window()
    try:
        window.resize(1200, 900)
        window.show()
        QApplication.processEvents()
        before = _units(window)
        _mode(window, "units")
        _tool(window, "unit_line")
        assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(HOUSE)
        _shape_options(window, unit_shape_spacing=0, unit_shape_random=False)
        window.start_macro_recording()
        view = window.map_view
        _press(view, (30, 30))
        _move(view, (37, 30))
        assert window.units_panel.pick_object(VILLAGER)
        _release(view, (37, 30))
        recording = window.stop_macro_recording()
        assert [step.kind for step in recording.steps] == ["shape"]
        assert recording.steps[0].data["picks"]["object_id"] == HOUSE
        assert {c for _p, c, *_rest in set(_units(window)) - set(before)} == {HOUSE}
        assert replay.run_macro(_macro(recording)).applied
        assert _units(replay) == _units(window)
        window.start_macro_recording()
        assert window.units_panel.pick_object(HOUSE)
        _shape_drag(window, (30, 30, 37, 30))
        assert _units(window) == _units(replay) and not window.stop_macro_recording().steps
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def test_a_unit_cell_the_recording_held_whole_refuses_past_this_maps_edge() -> None:
    """Cells a Shift snap adds past the raw span, which is all the extent check sees: a House
    rectangle snapped square grows two rows of cells below its end, and a Stone Wall Unit
    Line snapped diagonal grows below its end too. Anchored with the raw span on the last
    rows, each refuses whole; a clip would place the rows that fit and apply."""
    window, replay = _window(), _window()
    try:
        _mode(window, "units")
        assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(HOUSE)
        _tool(window, "unit_shape")
        _shape_options(window, unit_shape_kind="rectangle", unit_shape_filled=True, unit_shape_spacing=0, unit_shape_random=False)
        window.start_macro_recording()
        _shape_drag(window, (40, 40, 45, 41), shift=True)
        houses = window.stop_macro_recording()
        assert sum(c == HOUSE and y > 42 for _p, c, _x, y, _r in _units(window)) == 6, "two snapped rows below the raw end"
        _tool(window, "unit_line")
        assert window.units_panel.pick_object(WALL)
        window.start_macro_recording()
        _shape_drag(window, (60, 60, 65, 63), shift=True)
        walls = window.stop_macro_recording()
        assert any(c == WALL and int(y) == 65 for _p, c, _x, y, _r in _units(window)), "the snap reached row 65"
        assert replay.run_macro(_macro(walls)).applied and replay.run_macro(_macro(houses)).applied
        assert _units(replay) == _units(window)
        height = replay.scenario.map_manager.map_height
        for recording in (houses, walls):
            mac = macro.Macro("m", "C", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps)
            _x0, y0, _x1, y1 = macro.extent(mac)
            before = _units(replay)
            outcome = replay.run_macro(mac, anchor_tile=(20, height - 1 - (y1 - y0)))
            assert outcome.refused and "edge" in outcome.message and _units(replay) == before, outcome.message
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def test_an_off_grid_place_past_the_edge_replays_where_it_was_recorded() -> None:
    """A hand click off-grid does not clamp, so a footprint hanging past the edge is what the
    click placed; only a shift that pushes a whole footprint off refuses."""
    from PyQt5.QtCore import QPointF

    from descape import place_rotation

    window, replay = _window(), _window()
    try:
        before = _units(window)
        _mode(window, "units")
        _tool(window, "place_unit")
        assert window.units_panel.select_owner(P1) and window.units_panel.pick_object(VILLAGER)
        _shape_options(window, off_grid=True, place_random=False)
        window._place_rotation = PlaceRotation(facing=1.2)
        window.start_macro_recording()
        tp = window.map_view._tile_pixels
        window.on_unit_place(QPointF(0.2 * tp, 40.5 * tp), Qt.NoModifier)
        recording = window.stop_macro_recording()
        assert [step.kind for step in recording.steps] == ["place"] and recording.steps[0].data["point"][0] < 0.5
        assert replay.run_macro(_macro(recording)).applied
        assert _units(replay) == _units(window) != before
        # T12: the ghost's recorded facing, turned into a rotation by the run.
        (placed,) = set(_units(replay)) - set(before)
        assert placed[4] == round(place_rotation.rotation_for(PlaceRotation(facing=1.2), VILLAGER, P1), 4)
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


def test_a_refused_place_run_gives_back_the_selected_units_and_a_random_picks_roll() -> None:
    from descape import place_random, unit_pick

    window, replay = _window(), _window()
    try:
        recording = _place_recording(window, [(40, 40), (50, 44)])
        _mode(replay, "units")
        _tool(replay, "place_unit")
        assert replay.units_panel.pick_object(HOUSE)
        _click(replay, 50, 44)  # by hand, not recorded: the run's second House is refused here
        assert replay.units_panel.pick_object(place_random.RANDOM_VILLAGER)
        index = replay.map_view._unit_index
        replay._selection = [unit_pick.unit_key(e.player_id, e.unit) for e in index.entries if e.player_id == P2]
        replay._refresh_selection_view()
        selection, rolled, units = list(replay._selection), replay.units_panel._rolled_const, _units(replay)
        assert len(selection) == 2 and rolled is not None
        outcome = replay.run_macro(_macro(recording))
        assert outcome.refused and "step 2" in outcome.message and _units(replay) == units, outcome.message
        assert replay._selection == selection
        assert replay.units_panel._rolled_const == rolled
    finally:
        conftest.close_window(window)
        conftest.close_window(replay)


@pytest.mark.parametrize(
    "kind, change, problem",
    [
        ("place", {"tool": "unit_brush"}, "Place Unit click"),
        ("place", {"picks": {"owner": 1}}, "object_id"),
        ("shape", {"picks": {"owner": 1}}, "object_id"),
        ("shape", {"tool": "draw"}, "shape tool"),
    ],
)
def test_a_unit_step_must_name_its_object_and_a_place_step_its_tool(kind, change, problem) -> None:
    data = {"mode": "units", "tool": "place_unit", "options": {}, "picks": {"object_id": HOUSE, "owner": 1}}
    data.update(point=[40.5, 40.5]) if kind == "place" else data.update(span=[40, 40, 44, 40], mods=[])
    assert macro_steps.shape_problem(kind, data) is None
    assert problem in macro_steps.shape_problem(kind, {**data, **change})
