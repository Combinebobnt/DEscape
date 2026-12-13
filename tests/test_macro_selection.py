"""Macro steps for edits to the units selected in Units mode (TASK-732): each op
records the selection as the points of the units it held, and a run finds the
units at those points (moved by the run's offset) and drives the same handler."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import test_unit_brush_viewer as tbrush
from PyQt5.QtCore import Qt
from unit_edit_viewer_helpers import _pos_for_tile, _pos_in_tile

from descape import macro, macro_step_values, macro_steps, macro_unit_steps, region_transform
from descape.mirror_tools import compose
from descape.move_turn import MoveTurn
from testkit.viewer_family import set_viewer_global, viewer_global

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
# The fixture's Player 1 archer and Player 2 villager (Player 1's is garrisoned), and its two GAIA trees.
PAIR = [(1, 201), (2, 301)]
TREES = [(0, 100), (0, 101)]
SHIFT = 30


def _turn_then_flip(window):
    # Without Free placement a House blocks every two-move image of PAIR.
    window.reset_tool_options_to({**window.tool_option_values(), "free_placement": True})
    window.on_selection_transform(region_transform.ROTATE_CW)
    window.on_selection_transform(region_transform.FLIP_WEST_NORTH)


def _drag(keys, dtx, dty, frac=None, turn=None, off_grid=False, grab=0):
    """A Move drag of keys[grab] (the selection `keys`) released `dtx`, `dty` tiles from its own tile."""

    def op(window):
        window.off_grid_check.setChecked(off_grid)
        unit = window.map_view._unit_index.entry_for_key(keys[grab]).unit
        tx, ty = int(unit.x) + dtx, int(unit.y) + dty
        pos = _pos_in_tile(window, tx, ty, *frac) if frac else _pos_for_tile(window, tx, ty)
        if turn:
            window._drag_turn = MoveTurn(**turn)
        window.on_unit_move(keys[grab], pos, Qt.NoModifier)

    return op


def _grown(rect, dx=3, dy=2):
    x0, y0, x1, y1 = rect
    return (x0, y0, x1 + dx, y1 + dy)


def _spread(window):
    # Without Free placement a House may block the pair's spread, as it blocks their flips.
    window.reset_tool_options_to({**window.tool_option_values(), "free_placement": True})
    window.on_group_spread(_grown(window.map_view.selection_handle_spec().rect))


OPS = {
    "rotate": (PAIR, lambda w: w.on_unit_rotate(1)),
    "rotate_coarse": (PAIR, lambda w: w.on_unit_rotate_coarse(-1)),
    "variant": (TREES, lambda w: w.on_unit_variant(steps=2)),
    "nudge": (PAIR, lambda w: w.on_unit_nudge(1, -1, Qt.ShiftModifier)),
    "delete": (PAIR, lambda w: w.on_unit_delete(Qt.NoModifier)),
    "transform": (PAIR, _turn_then_flip),
    "move:single": ([(2, 301)], _drag([(2, 301)], 3, 2)),
    "move:off_grid": ([(2, 301)], _drag([(2, 301)], 3, 1, frac=(0.2, 0.7), off_grid=True)),
    "move:group": (PAIR[::-1], _drag(PAIR[::-1], 2, 3)),
    "move:turn": ([(1, 201)], _drag([(1, 201)], 4, 4, turn={"facing": 2})),
    "spread": (PAIR, _spread),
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


def _window(path=FIXTURE_PATH):
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    window = conftest._raise_on_warn(ViewerWindow())
    _TRACK.append(window)
    window.load_scenario(path)
    assert window.scenario is not None
    window.iso_action.setChecked(False)
    window.terrain_style_combo.setCurrentText("Flat")
    return window


def _units(window):
    return sorted(
        (pid, u.unit_const, round(float(u.x), 3), round(float(u.y), 3), round(float(u.rotation), 4))
        for pid, units in enumerate(window.scenario.unit_manager.units)
        for u in units
    )


def _select(window, keys, tool="select"):
    window.mode_combo.setCurrentText("Units")
    getattr(window, f"{tool}_action").setChecked(True)
    window._selection = list(keys)
    window._refresh_selection_view()


def _record(window, keys, op):
    window.start_macro_recording()
    _select(window, keys)
    op(window)
    return window.stop_macro_recording()


def _macro(recording, anchor=macro.ANCHOR_RECORDED):
    return macro.Macro("m", "Units", anchor, recording.game, recording.legacy, recording.map_size, recording.steps)


def _shifted_copy(tmp_path, keys):
    """The fixture with `keys` moved SHIFT tiles down and right, saved and reloaded (float32 points)."""
    window = _window()
    _select(window, [])
    index = window.map_view._unit_index
    entries = [index.entry_for_key(key) for key in keys]
    window._move_units(window._ensure_unit_edits(), entries, float(SHIFT), float(SHIFT), "Move")
    path = tmp_path / "shifted.aoe2scenario"
    window._write_document(path, backup=False)
    return path


@pytest.mark.parametrize("name", sorted(OPS))
@pytest.mark.quick_keep(name="delete")
@pytest.mark.quick_keep(name="variant")
def test_each_op_is_one_step_and_replays_at_an_offset_as_the_hand_op_does(tmp_path, name) -> None:
    keys, op = OPS[name]
    recording = _record(_window(), keys, op)
    assert [(s.kind, s.data["op"]) for s in recording.steps] == [(macro_steps.UNITS, name.partition(":")[0])]
    assert not recording.unrecorded
    path = _shifted_copy(tmp_path, keys)
    hand, run = _window(path), _window(path)
    before = _units(run)
    _select(hand, keys)
    op(hand)
    mac = _macro(recording, macro.ANCHOR_CURSOR)
    box = run.macro_expansion(mac)[0].extent()
    _select(run, [])
    outcome = run.run_macro(mac, anchor_tile=(box[0] + SHIFT, box[1] + SHIFT))
    assert outcome.applied and not outcome.refused, outcome.message
    assert _units(run) == _units(hand) != before
    # U7: the run leaves the selection its last step's handler left (empty after Delete).
    assert run._selection == hand._selection
    run.undo()
    assert _units(run) == before


def test_a_unit_the_step_names_missing_refuses_and_takes_the_run_back() -> None:
    window = _window()
    window.start_macro_recording()
    _select(window, TREES)
    window.on_unit_nudge(1, 0, Qt.NoModifier)
    _select(window, PAIR)
    window.on_unit_rotate(1)
    recording = window.stop_macro_recording()
    assert len(recording.steps) == 2
    run = _window()
    _select(run, [(2, 301)])
    run.on_unit_delete(Qt.NoModifier)
    _select(run, [(2, 300)])
    before = _units(run)
    outcome = run.run_macro(_macro(recording))
    assert outcome.refused and ": no " in outcome.message and "(Player 2) at (21.5, 20.5)" in outcome.message
    assert _units(run) == before
    assert run._selection == [(2, 300)]


def test_a_clamped_nudge_is_not_recorded_and_refuses_on_replay(monkeypatch) -> None:
    recording = _record(_window(), PAIR, lambda w: w.on_unit_nudge(1, 0, Qt.NoModifier))
    assert len(recording.steps) == 1
    real = viewer_global("clamp_group_delta")
    set_viewer_global(monkeypatch, "clamp_group_delta", lambda *a, **k: (*real(*a, **k)[:2], True))
    clamped = _record(_window(), PAIR, lambda w: w.on_unit_nudge(1, 0, Qt.NoModifier))
    assert not clamped.steps and not clamped.unrecorded
    run = _window()
    before = _units(run)
    outcome = run.run_macro(_macro(recording))
    assert outcome.refused and "did not apply" in outcome.message
    assert _units(run) == before


def test_a_nudge_replays_with_its_recorded_gate_walls_box_and_the_users_comes_back(monkeypatch) -> None:
    window = _window()
    window.reset_tool_options_to({**window.tool_option_values(), "gate_walls": True})
    recording = _record(window, PAIR, lambda w: w.on_unit_nudge(0, 1, Qt.NoModifier))
    assert recording.steps[0].data["options"] == {"gate_walls": True}
    run = _window()
    run.reset_tool_options_to({**run.tool_option_values(), "gate_walls": False})
    seen = []
    real = type(run)._move_units

    def spy(self, *args, **kwargs):
        seen.append(self.tool_option_values()["gate_walls"])
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(run), "_move_units", spy)
    assert run.run_macro(_macro(recording)).applied
    assert seen == [True]
    assert run.tool_option_values()["gate_walls"] is False


def test_the_quarter_turn_and_its_inner_rotate_are_one_step_and_undo_hides_it() -> None:
    window = _window()
    window.start_macro_recording()
    _select(window, PAIR)
    window.on_unit_rotate_coarse(1)
    window.on_unit_rotate(-1)
    assert window._macro_recorder.step_count == 2
    window.undo()
    recording = window.stop_macro_recording()
    assert [s.data["op"] for s in recording.steps] == ["rotate_coarse"]
    assert recording.steps[0].data["args"] == {"direction": 1}


def test_a_place_ghost_turn_is_not_a_step_and_does_not_swallow_a_rotate_step() -> None:
    from PyQt5.QtWidgets import QApplication

    recording = _record(_window(), PAIR, lambda w: w.on_unit_rotate(1))
    hand = _window()
    _select(hand, PAIR)
    hand.on_unit_rotate(1)
    run = _window()
    run.show()
    QApplication.processEvents()
    run.start_macro_recording()
    _select(run, [], tool="place_unit")
    assert run.units_panel.select_owner(1) and run.units_panel.pick_object(83)
    tbrush._hover(run, (40, 40))
    assert run._place_ghost_active()
    ghost = run._place_rotation
    run.on_unit_rotate(1)
    assert run._place_rotation != ghost
    assert not run.stop_macro_recording().steps
    ghost = run._place_rotation
    outcome = run.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _units(run) == _units(hand)
    assert run._place_rotation == ghost and run._current_tool == "place_unit"


def test_an_op_on_a_selection_with_a_hidden_unit_records_its_filters_view() -> None:
    window = _window()
    window.player_actions[2].setChecked(False)
    recording = _record(window, PAIR, lambda w: w.on_unit_delete(Qt.NoModifier))
    assert recording.steps[0].data["picks"]["unit_filter"]["players"] is not None
    assert 2 not in recording.steps[0].data["picks"]["unit_filter"]["players"]
    run = _window()
    outcome = run.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert run._unit_filter.players is None


def test_edit_values_is_offered_for_a_step_with_tool_options_rows_only() -> None:
    nudge = _record(_window(), PAIR, lambda w: w.on_unit_nudge(1, 0, Qt.NoModifier)).steps[0]
    rotate = _record(_window(), PAIR, lambda w: w.on_unit_rotate(1)).steps[0]
    spread = _record(_window(), PAIR, _spread).steps[0]
    assert macro_step_values.editable(0, nudge) and macro_step_values.editable(0, spread)
    assert not macro_step_values.editable(0, rotate)


def test_a_region_turn_with_units_still_selected_is_not_a_units_step() -> None:
    window = _window()
    window.start_macro_recording()
    _select(window, PAIR)
    window.mode_combo.setCurrentText("Terrain")
    window._on_region_gesture((8, 8, 14, 14))
    window.on_unit_rotate(1)
    window.on_unit_rotate_coarse(1)
    recording = window.stop_macro_recording()
    assert recording.steps and macro_steps.UNITS not in {s.kind for s in recording.steps}


def test_a_units_op_this_version_cannot_run_refuses_before_the_run(monkeypatch) -> None:
    from descape.macro_unit_steps import TURN_FIELDS

    monkeypatch.setattr(macro_unit_steps, "RUNNABLE", frozenset(macro_unit_steps.OPS) - {"move"})
    recording = _record(_window(), PAIR, lambda w: w.on_unit_nudge(1, 0, Qt.NoModifier))
    turn = dict.fromkeys(TURN_FIELDS, 0)
    data = {**recording.steps[0].data, "op": "move", "tool": "move", "args": {"by": [1, 0], "grab": 0, "turn": turn}}
    mac = _macro(recording)
    mac = macro.Macro(mac.name, mac.title, mac.anchor, mac.game, mac.legacy, mac.map_size, (macro.MacroStep("units", data),))
    run = _window()
    before = _units(run)
    outcome = run.run_macro(mac)
    assert outcome.refused and "cannot run a selected-units move step" in outcome.message
    assert _units(run) == before
    assert not macro_step_values.editable(0, mac.steps[0])


def test_a_unit_turn_records_one_step_with_its_end_element_and_escape_takes_it_back() -> None:
    recording = _record(_window(), PAIR, _turn_then_flip)
    end = compose(region_transform.FLIP_WEST_NORTH, compose(region_transform.ROTATE_CW, "id"))
    [step] = recording.steps
    assert step.data["op"] == "transform" and step.data["args"] == {"element": end}
    assert step.data["options"] == {"free_placement": True}
    run = _window()
    assert run.run_macro(_macro(recording)).applied
    assert run.tool_option_values()["free_placement"] is False
    window = _window()
    window.start_macro_recording()
    _select(window, PAIR)
    _turn_then_flip(window)
    assert window.on_lift_revert()
    reverted = window.stop_macro_recording()
    assert not reverted.steps and not reverted.unrecorded


@pytest.mark.parametrize("knob", [False, True])
def test_an_unrecorded_push_just_before_a_unit_flip_is_listed_not_recorded(knob) -> None:
    window = _window()
    window.start_macro_recording()
    _select(window, PAIR)
    index = window.map_view._unit_index
    entries = [index.entry_for_key(key) for key in TREES]
    window._move_units(window._ensure_unit_edits(), entries, 1.0, 0.0, "Move")
    window.reset_tool_options_to({**window.tool_option_values(), "free_placement": True})
    if knob:
        window.on_rotate_handle(1)
    else:
        window.on_selection_transform(region_transform.FLIP_WEST_SOUTH)
    recording = window.stop_macro_recording()
    assert [s.data["op"] for s in recording.steps] == ["transform"]
    assert [label for label, _count in recording.unrecorded] == ["Move"]


def test_a_move_records_its_drop_turn_and_rows() -> None:
    window = _window()
    window.reset_tool_options_to({**window.tool_option_values(), "gate_walls": True})
    [step] = _record(window, PAIR, _drag(PAIR, 2, 3, turn={"facing": 2}, grab=1)).steps
    assert step.data["tool"] == "move" and step.data["options"] == {"free_placement": False, "gate_walls": True}
    args = {**step.data["args"], "by": list(step.data["args"]["by"])}
    assert args == {"by": [2, 3], "grab": 1, "turn": {"facing": 2, "gate": 0, "variant": 0, "variant_quarters": 0}}
    assert [u["object_id"] for u in step.data["units"]] == [4, 83]


def test_a_move_this_map_refuses_refuses_the_step() -> None:
    window = _window()
    _select(window, [(1, 200)])
    window.on_unit_delete(Qt.NoModifier)
    house = _record(window, [(2, 301)], _drag([(2, 301)], -11, -10))
    assert len(house.steps) == 1
    run = _window()
    before = _units(run)
    outcome = run.run_macro(_macro(house))
    assert outcome.refused and "did not apply" in outcome.message
    assert _units(run) == before


def test_a_group_move_the_map_edge_would_clamp_refuses(monkeypatch) -> None:
    recording = _record(_window(), PAIR, _drag(PAIR, 1, 0))
    set_viewer_global(monkeypatch, "clamp_group_delta", lambda *a, **k: (0, 0, True))
    run = _window()
    before = _units(run)
    outcome = run.run_macro(_macro(recording))
    assert outcome.refused and "past the map's edge" in outcome.message
    assert _units(run) == before
    assert not run._drag_turn


def test_a_garrison_drop_is_not_a_move_step() -> None:
    import test_unit_edit_viewer_garrison as tgar

    window = tgar._window()
    _TRACK.append(window)
    tower = tgar._place_tower(window)
    window.start_macro_recording()
    tgar._drag_to_tower(window, [(2, tgar._REF_ARCHER_P2)], tower)
    recording = window.stop_macro_recording()
    assert tgar._live(window, tgar._REF_ARCHER_P2).garrisoned_in_id == tower.reference_id
    assert not recording.steps and recording.unrecorded


def test_a_single_drop_the_edge_would_cut_here_refuses(monkeypatch) -> None:
    from testkit.viewer_family import set_viewer_global

    house = [(1, 200)]
    window = _window()
    window.reset_tool_options_to({**window.tool_option_values(), "free_placement": True})
    # Recorded as before GH #163, when Off-grid gave a House its exact point; such macros still replay.
    with monkeypatch.context() as patch:
        set_viewer_global(patch, "grid_bound_axes", lambda const: (False, False))
        recording = _record(window, house, _drag(house, 4, 4, frac=(0.9, 0.5), off_grid=True))
    [step] = recording.steps
    # Shifted so the house's 2-tile footprint lands past x = 120 while its point stays on the map.
    shift = int(119.9 - (step.data["units"][0]["at"][0] + step.data["args"]["by"][0]))
    run = _window()
    _select(run, [])
    run._move_units(run._ensure_unit_edits(), [run.map_view._unit_index.entry_for_key(house[0])], float(shift), 0.0, "Move")
    before = _units(run)
    mac = _macro(recording, macro.ANCHOR_CURSOR)
    box = run.macro_expansion(mac)[0].extent()
    outcome = run.run_macro(mac, anchor_tile=(box[0] + shift, box[1]))
    assert outcome.refused and "past the map's edge" in outcome.message, outcome.message
    assert _units(run) == before


def _with_args(recording, **args):
    [step] = recording.steps
    data = {**step.data, "args": {**step.data["args"], **args}}
    return macro.Macro(
        "m", "Units", macro.ANCHOR_RECORDED, recording.game, recording.legacy, recording.map_size, (macro.MacroStep("units", data),)
    )


def test_a_spread_records_its_start_and_end_boxes_and_one_that_moves_nothing_is_not_a_step() -> None:
    window = _window()
    recording = _record(window, PAIR, _spread)
    [step] = recording.steps
    box = step.data["args"]["box"]
    assert tuple(step.data["args"]["to"]) == _grown(box) and step.data["options"] == {"free_placement": True}
    still = _record(_window(), PAIR, lambda w: w.on_group_spread(w.map_view.selection_handle_spec().rect))
    assert not still.steps and not still.unrecorded


def test_a_spread_refuses_when_the_groups_box_differs_or_hangs_off_the_map(monkeypatch) -> None:
    recording = _record(_window(), PAIR, _spread)
    x0, y0, x1, y1 = recording.steps[0].data["args"]["box"]
    tx0, ty0, tx1, ty1 = recording.steps[0].data["args"]["to"]
    moved = _with_args(recording, box=[x0 + 1, y0, x1 + 1, y1], to=[tx0 + 1, ty0, tx1 + 1, ty1])
    run = _window()
    before = _units(run)
    outcome = run.run_macro(moved)
    assert outcome.refused and "not the recorded" in outcome.message, outcome.message
    assert _units(run) == before
    real = run.map_view.selection_handle_spec
    monkeypatch.setattr(run.map_view, "selection_handle_spec", lambda: real() and dataclasses.replace(real(), resize=False))
    outcome = run.run_macro(_macro(recording))
    assert outcome.refused and "past the map's edge" in outcome.message, outcome.message
    assert _units(run) == before


def test_a_spread_whose_new_box_crosses_the_map_edge_is_refused_up_front() -> None:
    recording = _record(_window(), PAIR, _spread)
    x0, y0, _x1, y1 = recording.steps[0].data["args"]["to"]
    run = _window()
    before = _units(run)
    outcome = run.run_macro(_with_args(recording, to=[x0, y0, 125, y1]))
    assert outcome.refused and not outcome.applied
    # The fixture is 120 tiles wide: `to`'s last column, 124, is 5 past the edge.
    assert "5 tiles past the right edge" in outcome.message, outcome.message
    assert _units(run) == before


def test_a_turn_then_a_spread_replays_as_the_hand_ops_do() -> None:
    def both(window):
        _turn_then_flip(window)
        _spread(window)

    recording = _record(_window(), PAIR, both)
    assert [s.data["op"] for s in recording.steps] == ["transform", "spread"]
    hand, run = _window(), _window()
    before = _units(run)
    _select(hand, PAIR)
    both(hand)
    _select(run, [])
    outcome = run.run_macro(_macro(recording))
    assert outcome.applied and not outcome.refused, outcome.message
    assert _units(run) == _units(hand) != before
