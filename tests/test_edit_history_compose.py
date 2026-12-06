"""edit_history.compose_from_base() (TASK-748): the record from after(a) to
after(b), where a paste `a` and its re-paste `b` were both recorded from the
same document. Qt-free: fake tiles and snapshots, plus one round trip on a
real UnitEditModel over the blank template."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from descape.edit_history import (
    CompositeDiffRecord,
    EditHistory,
    TileDiffRecord,
    TriggerDiffRecord,
    UnitDiffRecord,
    compose_from_base,
    paste_leaves,
    tile_state,
)

BASE = (1, 0, -1)


def _t(terrain: int, elevation: int = 0) -> tuple[int, int, int]:
    return (terrain, elevation, -1)


@dataclass
class _Players:
    """A PlayerListSnapshot stand-in: what drop_unchanged_players() reads."""

    units: tuple = ()
    blobs: tuple = ()
    states: tuple = ()


@dataclass
class _Snap:
    """A whole-list UnitSnapshot stand-in."""

    players: dict = field(default_factory=dict)
    next_unit_id: int = 0
    dirty: bool = False


@dataclass
class _FieldSnap:
    entries: dict = field(default_factory=dict)
    dirty: bool = False


def _tiles(changes: dict[int, tuple]) -> TileDiffRecord:
    return TileDiffRecord("t", [(i, BASE, new) for i, new in sorted(changes.items())])


def _changes(record) -> dict[int, tuple]:
    return {i: (old, new) for i, old, new in record.changes}


# -- tiles ---------------------------------------------------------------------


def test_disjoint_footprints_put_the_old_place_back_and_write_the_new() -> None:
    step = compose_from_base(_tiles({1: _t(5), 2: _t(6)}), _tiles({7: _t(5), 8: _t(6)}), "Move")
    assert isinstance(step, TileDiffRecord) and step.label == "Move"
    assert _changes(step) == {
        1: (_t(5), BASE), 2: (_t(6), BASE), 7: (BASE, _t(5)), 8: (BASE, _t(6)),
    }


def test_overlapping_footprints_go_straight_from_one_to_the_other_and_drop_equal_tiles() -> None:
    step = compose_from_base(_tiles({1: _t(5), 2: _t(6), 3: _t(7)}), _tiles({2: _t(9), 3: _t(7), 4: _t(8)}), "Turn")
    assert _changes(step) == {1: (_t(5), BASE), 2: (_t(6), _t(9)), 4: (BASE, _t(8))}
    assert [i for i, _old, _new in step.changes] == sorted(_changes(step)), "sorted by index"


def test_identical_footprints_compose_to_none() -> None:
    assert compose_from_base(_tiles({1: _t(5, 1)}), _tiles({1: _t(5, 1)}), "Flip") is None
    assert compose_from_base(None, None, "Flip") is None


def test_b_none_is_the_pure_reverse_of_a_and_a_none_is_b_relabelled() -> None:
    a = _tiles({1: _t(5), 2: _t(6)})
    assert _changes(compose_from_base(a, None, "Move")) == {1: (_t(5), BASE), 2: (_t(6), BASE)}
    step = compose_from_base(None, a, "Move")
    assert step is not a and step.label == "Move" and step.changes == a.changes


def test_two_base_states_for_one_tile_raise() -> None:
    a = TileDiffRecord("a", [(1, _t(3), _t(5))])
    b = TileDiffRecord("b", [(1, _t(4), _t(6))])
    with pytest.raises(ValueError, match="base"):
        compose_from_base(a, b, "Turn")


# -- units -----------------------------------------------------------------------

U_BASE, U_A, U_B, U_C = object(), object(), object(), object()


def _units(players_before: dict, players_after: dict, next_ids=(10, 12), dirty=(False, True)) -> UnitDiffRecord:
    return UnitDiffRecord(
        "u", _Snap(players_before, next_ids[0], dirty[0]), _Snap(players_after, next_ids[1], dirty[1])
    )


def _list(*units) -> _Players:
    return _Players(tuple(units), tuple(b"x" for _ in units), tuple((0,) for _ in units))


def test_unit_players_only_in_a_only_in_b_and_in_both() -> None:
    base1, base2, base3 = _list(U_BASE), _list(), _list()
    a = _units({1: base1, 2: base2}, {1: _list(U_BASE, U_A), 2: _list(U_C)})
    b = _units({1: base1, 3: base3}, {1: _list(U_BASE, U_B), 3: _list(U_C)}, next_ids=(10, 14), dirty=(False, True))
    step = compose_from_base(a, b, "Turn")
    assert isinstance(step, UnitDiffRecord)
    assert step.before.players[1].units == (U_BASE, U_A) and step.after.players[1].units == (U_BASE, U_B)
    assert step.before.players[2].units == (U_C,) and step.after.players[2] is base2, "a's player goes back to base"
    assert step.before.players[3] is base3 and step.after.players[3].units == (U_C,), "b's player comes from base"
    assert (step.before.next_unit_id, step.after.next_unit_id) == (12, 14)
    assert (step.before.dirty, step.after.dirty) == (True, True)
    assert type(step.before) is _Snap, "the snapshot type is kept, never named"


def test_a_unit_player_landing_the_same_objects_is_pruned_and_none_when_nothing_differs() -> None:
    base1, same = _list(U_BASE), _list(U_BASE, U_A)
    a = _units({1: base1, 2: _list()}, {1: same, 2: _list(U_C)})
    b = _units({1: base1, 2: _list()}, {1: same, 2: _list(U_B)})
    step = compose_from_base(a, b, "Turn")
    assert set(step.before.players) == {2}, "player 1 kept the same units in the same states"
    assert compose_from_base(a, a, "Turn") is None


def test_unit_b_none_reverses_a_to_its_before_counters() -> None:
    base = _list(U_BASE)
    a = _units({1: base}, {1: _list(U_BASE, U_A)}, next_ids=(10, 11), dirty=(False, True))
    step = compose_from_base(a, None, "Move")
    assert step.after.players[1] is base
    assert (step.before.next_unit_id, step.after.next_unit_id, step.after.dirty) == (11, 10, False)


def test_a_fields_only_unit_record_raises() -> None:
    a = UnitDiffRecord("u", _FieldSnap(), _FieldSnap())
    with pytest.raises(ValueError, match="fields_only"):
        compose_from_base(a, None, "Turn")
    with pytest.raises(ValueError, match="fields_only"):
        paste_leaves(a)


def test_a_record_that_is_not_paste_shaped_raises() -> None:
    two_tiles = CompositeDiffRecord("x", [_tiles({1: _t(5)}), _tiles({2: _t(5)})])
    with pytest.raises(ValueError, match="paste-shaped"):
        paste_leaves(two_tiles)
    with pytest.raises(ValueError, match="paste-shaped"):
        paste_leaves(TriggerDiffRecord("t", None, None))


def test_tiles_and_units_compose_to_a_composite_with_the_tile_leaf_first() -> None:
    a = CompositeDiffRecord("Paste Region", [_tiles({1: _t(5)}), _units({1: _list()}, {1: _list(U_A)})])
    b = CompositeDiffRecord("Paste Region", [_tiles({2: _t(5)}), _units({1: _list()}, {1: _list(U_B)})])
    step = compose_from_base(a, b, "Turn")
    assert isinstance(step, CompositeDiffRecord) and step.label == "Turn"
    assert [type(c) for c in step.children] == [TileDiffRecord, UnitDiffRecord]
    assert all(c.label == "Turn" for c in step.children)


# -- EditHistory.discard_top() ------------------------------------------------------


class _FakeTile:
    def __init__(self) -> None:
        self.terrain_id, self.elevation, self.layer = BASE


def test_discard_top_removes_the_record_unapplied_and_refuses_otherwise() -> None:
    history = EditHistory()
    tiles = [_FakeTile() for _ in range(3)]
    first, second = _tiles({1: _t(5)}), _tiles({2: _t(5)})
    history.push_tile_record(first)
    history.mark_saved()
    with pytest.raises(RuntimeError):
        history.discard_top(first)  # the saved state
    history.push_tile_record(second)
    with pytest.raises(RuntimeError):
        history.discard_top(first)  # not the top
    history.discard_top(second)
    assert history.records == [first] and history.cursor == 1 and not history.is_dirty
    assert tile_state(tiles[2]) == BASE, "nothing was applied"
    history.push_tile_record(second)
    history.undo(tiles)
    with pytest.raises(RuntimeError):
        history.discard_top(first)  # a redo is ahead


# -- a round trip on a real UnitEditModel ---------------------------------------------


def _paste(loaded, model, tiles_at: dict[int, int], units_at: list[tuple[float, float]]) -> CompositeDiffRecord:
    """A paste-shaped record from the document as it stands: tiles, then units."""
    history = EditHistory()
    terrain = loaded.map_manager.terrain
    history.begin_stroke(terrain, indices=list(tiles_at))
    for i, terrain_id in tiles_at.items():
        terrain[i].terrain_id = terrain_id
    tile_record = history.build_stroke_record("Paste Region", terrain)
    model.begin_unit_edit([1])
    for x, y in units_at:
        model.add(player=1, unit_const=83, x=x, y=y, z=0.0, rotation=0.0)
    unit_record = model.commit_unit_edit("Paste Region", history, push=False)
    return CompositeDiffRecord("Paste Region", [tile_record, unit_record])


def _document(loaded, model) -> tuple:
    """Tiles, unit lists by identity and state, and the model's id counter and dirty flag."""
    from descape.unit_model import unit_state

    lists = [tuple(units) for units in loaded.unit_manager.units]
    return (
        [tile_state(t) for t in loaded.map_manager.terrain],
        [tuple(id(u) for u in units) for units in lists],
        [tuple(unit_state(u) for u in units) for units in lists],
        model.next_unit_id,
        model.has_edits,
    )


def test_a_composed_step_replays_between_two_real_pastes() -> None:
    from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
    from descape.unit_model import UnitEditModel

    loaded = load_map_and_units(BLANK_TEMPLATE_PATH)
    model = UnitEditModel(loaded)
    terrain = loaded.map_manager.terrain
    width = loaded.map_manager.map_width
    a = _paste(loaded, model, {10 * width + 10: 2, 10 * width + 11: 15}, [(10.5, 10.5)])
    after_a = _document(loaded, model)
    a.undo(terrain, None, None, model)
    base = _document(loaded, model)
    b = _paste(loaded, model, {10 * width + 11: 4, 12 * width + 12: 2}, [(12.5, 12.5), (13.5, 12.5)])
    after_b = _document(loaded, model)
    assert len({str(after_a), str(base), str(after_b)}) == 3

    step = compose_from_base(a, b, "Rotate Pasted Region ↻")
    step.undo(terrain, None, None, model)
    assert _document(loaded, model) == after_a, "the step's undo is the previous placement"
    step.redo(terrain, None, None, model)
    assert _document(loaded, model) == after_b, "the step's redo equals pasting b from the base"
    b.undo(terrain, None, None, model)
    assert _document(loaded, model) == base
