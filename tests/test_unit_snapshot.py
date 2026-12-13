"""A whole-list restore() rewrites only the window between each list's common
identity prefix and suffix (TASK-031.31): restore_window() and
changed_outside() pick it, and restore() splices _pos and the own-tile index
by the deltas instead of rebuilding them.

The claims: the window helpers bound exactly what differs; every record shape
restores to its snapshot by identity and state with _pos and the index equal to
a fresh build; only units whose state tuple differs are written; a signed zero
outside the window survives; past the cap and on the rollback paths the index
rebuilds instead of raising."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from descape import own_tile_index, render_units, unit_model
from descape.edit_history import EditHistory
from descape.scenario_io import load_map_and_units
from descape.terrain_units import UnitAddSpec
from descape.unit_model import UnitEditModel, changed_outside, restore_window, unit_state

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
ARCHER, KNIGHT, OAK = 4, 38, 349
_REF_TREE_OAK = 100


# -- the window helpers ---------------------------------------------------------


def _objs(n: int) -> list:
    return [object() for _ in range(n)]


def _check_window(live, target) -> tuple[int, int, int]:
    lo, live_hi, target_hi = window = restore_window(live, target)
    assert lo <= live_hi <= len(live) and lo <= target_hi <= len(target)
    assert all(a is b for a, b in zip(live[:lo], target[:lo], strict=True))
    assert all(a is b for a, b in zip(live[live_hi:], target[target_hi:], strict=True))
    return window


def test_restore_window_bounds_what_differs() -> None:
    a, b, c, d, e, x, y = _objs(7)
    assert _check_window([a, b, c], [a, b, c]) == (3, 3, 3)
    assert _check_window([a, b], [a, b, c]) == (2, 2, 3)
    assert _check_window([a, b, c], [a, b]) == (2, 3, 2)
    assert _check_window([b, c], [a, b, c]) == (0, 0, 1)
    assert _check_window([a, b, c], [a, c]) == (1, 2, 1)
    assert _check_window([a, b, c, d, e], [a, x, c, y, e]) == (1, 4, 4)
    assert _check_window([a, b], [c, d, e]) == (0, 2, 3)
    assert _check_window([], [a]) == (0, 0, 1)
    assert _check_window([a], []) == (0, 1, 0)
    assert _check_window([], []) == (0, 0, 0)
    # Prefix and suffix could both claim the middle `a`: the suffix scan stops at lo.
    assert _check_window([a, a], [a, a, a]) == (2, 2, 3)
    assert _check_window([a, a, a], [a]) == (1, 3, 1)


def test_changed_outside_compares_by_identity_with_the_suffix_shifted() -> None:
    s = [(float(k),) for k in range(6)]
    neg = (-0.0,)
    live = [s[0], s[1], s[2], s[3], s[4]]
    # Window (2, 3, 4): live[2] is replaced by two entries, the suffix shifts by one.
    target = [s[0], (1.0,), s[5], s[5], s[3], neg]
    assert changed_outside(live, target, (2, 3, 4)) == [(1, 1), (4, 5)]
    assert changed_outside([(0.0,)], [neg], (1, 1, 1)) == [(0, 0)]
    assert changed_outside(live, live, (5, 5, 5)) == []


# -- restore() against each record shape -----------------------------------------


def _scene():
    loaded = load_map_and_units(FIXTURE_PATH)
    model = UnitEditModel(loaded)
    model.add_many(0, [UnitAddSpec(5.5 + k % 30, 60.5 + k // 30, OAK, 0.0, 0) for k in range(60)])
    for player in (1, 2, 3):
        for k in range(5):
            model.add(player, ARCHER, 30.5 + k, 30.5 + player)
    index = render_units.unit_own_tile_index(loaded)
    assert own_tile_index.check(loaded) is index
    return loaded, model, index


def _units(loaded, player):
    return loaded.unit_manager.units[player]


def _gaia_add_one(loaded, model):
    model.add(0, OAK, 70.5, 70.5)


def _gaia_add_many(loaded, model):
    model.add_many(0, [UnitAddSpec(80.5 + k, 80.5, OAK, 0.0, 0) for k in range(12)])


def _gaia_delete_scattered(loaded, model):
    gaia = _units(loaded, 0)
    model.remove_many([gaia[k] for k in range(3, len(gaia) - 3, len(gaia) // 10)][:10])


def _place(loaded, model):
    model.add(2, KNIGHT, 50.5, 50.5)


def _paste_tail(loaded, model):
    for player in (0, 1, 3):
        model.add_many(player, [UnitAddSpec(90.5 + k, 20.5 + player, ARCHER if player else OAK, 0.0, 0) for k in range(4)])


def _reassign_mid(loaded, model):
    model.reassign(_units(loaded, 1)[2], 5)


def _reassign_last(loaded, model):
    model.reassign(_units(loaded, 1)[-1], 3)


def _swap(loaded, model):
    model.swap_players(1, 2)


def _move_many(loaded, model):
    for k, unit in enumerate(list(_units(loaded, 0))[10:20]):
        model.set_position(unit, 100.5 + k, 100.5, 0.0)


def _mixed(loaded, model):
    units = _units(loaded, 1)
    model.set_position(units[0], 110.5, 110.5, 0.0)
    model.remove(units[3])


def _move_in_window(loaded, model):
    # Removals on both sides of the moved unit, so the window spans it.
    first, moved, last = list(_units(loaded, 1)[1:4])
    model.set_position(moved, 111.5, 111.5, 0.0)
    model.remove(first)
    model.remove(last)


def _move_then_reassign(loaded, model):
    unit = _units(loaded, 1)[1]
    model.set_position(unit, 112.5, 112.5, 0.0)
    model.reassign(unit, 3)


SHAPES = {
    "gaia_add_one": ([0], _gaia_add_one),
    "gaia_add_many": ([0], _gaia_add_many),
    "gaia_delete_scattered": ([0], _gaia_delete_scattered),
    "place": ([2], _place),
    "paste_tail": ([0, 1, 3], _paste_tail),
    "reassign_mid": ([1, 5], _reassign_mid),
    "reassign_last": ([1, 3], _reassign_last),
    "swap_players": ([1, 2], _swap),
    "move_many": ([0], _move_many),
    "mixed": ([1], _mixed),
    # A changed unit inside a window, and one leaving one window to join another.
    "move_in_window": ([1], _move_in_window),
    "move_then_reassign": ([1, 3], _move_then_reassign),
}


def _assert_restored(loaded, model, index, snapshot) -> None:
    flag = model.supports_capture_flag
    for player, pls in snapshot.players.items():
        live = _units(loaded, player)
        assert len(live) == len(pls.units) and all(a is b for a, b in zip(live, pls.units, strict=True))
        assert [unit_state(u, flag) for u in live] == list(pls.states)
    model._check_alignment()
    model._check_states(range(9))
    pos = dict(model._pos)
    model._rebuild_pos()
    assert pos == model._pos
    assert own_tile_index.check(loaded) is index, "the index was rebuilt instead of spliced"


@pytest.mark.parametrize("name", list(SHAPES))
def test_each_record_shape_restores_exactly_and_splices_the_index(name) -> None:
    loaded, model, index = _scene()
    players, edit = SHAPES[name]
    model.begin_unit_edit(players)
    edit(loaded, model)
    record = model.commit_unit_edit(name, EditHistory(), push=False)
    assert own_tile_index.check(loaded) is index
    for _ in range(2):
        model.restore(record.before)
        _assert_restored(loaded, model, index, record.before)
        model.restore(record.after)
        _assert_restored(loaded, model, index, record.after)


def _counting(monkeypatch) -> list:
    calls = []
    real = unit_model._set_unit_state

    def counted(unit, state):
        calls.append(unit)
        real(unit, state)

    monkeypatch.setattr(unit_model, "_set_unit_state", counted)
    return calls


def test_only_units_whose_state_tuple_differs_are_written(monkeypatch) -> None:
    loaded, model, _index = _scene()
    model.begin_unit_edit([0])
    _gaia_add_one(loaded, model)
    add = model.commit_unit_edit("add", EditHistory(), push=False)
    model.begin_unit_edit([0])
    _move_many(loaded, model)
    move = model.commit_unit_edit("move", EditHistory(), push=False)
    calls = _counting(monkeypatch)

    model.restore(move.before)
    assert len(calls) == 10
    calls.clear()
    model.restore(add.before)
    assert calls == [], "an add's undo wrote a unit state"
    model.restore(add.after)
    assert calls == [add.after.players[0].units[-1]]
    model.restore(move.after)
    assert len(calls) == 11


def test_a_signed_zero_outside_the_window_round_trips() -> None:
    loaded, model, index = _scene()
    oak = next(u for u in _units(loaded, 0) if u.reference_id == _REF_TREE_OAK)
    assert math.copysign(1, oak.z) == 1
    model.begin_unit_edit([0])
    model.set_position(oak, oak.x, oak.y, -0.0)
    _gaia_add_one(loaded, model)
    record = model.commit_unit_edit("edit", EditHistory(), push=False)
    lo, _, _ = restore_window(record.after.players[0].units, record.before.players[0].units)
    assert _units(loaded, 0).index(oak) < lo, "the oak must sit outside the window"
    model.restore(record.before)
    assert math.copysign(1, oak.z) == 1
    model.restore(record.after)
    assert math.copysign(1, oak.z) == -1
    _assert_restored(loaded, model, index, record.after)


# -- where the index rebuilds instead ---------------------------------------------


def test_past_the_splice_cap_the_index_rebuilds(monkeypatch) -> None:
    loaded, model, index = _scene()
    model.begin_unit_edit([0])
    model.add(0, OAK, 70.5, 70.5)
    model.add(0, OAK, 71.5, 70.5)
    record = model.commit_unit_edit("add", EditHistory(), push=False)
    monkeypatch.setattr(unit_model, "RESTORE_INDEX_SPLICE_MAX", 1)
    model.restore(record.before)
    assert render_units.live_own_tile_index(loaded) is None
    rebuilt = render_units.unit_own_tile_index(loaded)
    assert rebuilt is not index and own_tile_index.check(loaded) is rebuilt


def _far_write(loaded):
    unit = _units(loaded, 1)[0]
    unit.x, unit.y = 115.5, 115.5


@pytest.mark.parametrize("fields_only", [False, True])
def test_rollback_unit_edit_after_a_direct_write_rebuilds_the_index(fields_only) -> None:
    loaded, model, index = _scene()
    model.begin_unit_edit([1], fields_only=fields_only)
    if fields_only:
        model.set_position(_units(loaded, 1)[1], 60.5, 60.5, 0.0)
    _far_write(loaded)
    model.rollback_unit_edit()
    rebuilt = render_units.unit_own_tile_index(loaded)
    assert rebuilt is not index and own_tile_index.check(loaded) is rebuilt


def test_rollback_to_after_a_direct_write_rebuilds_the_index() -> None:
    loaded, model, index = _scene()
    lists = [list(units) for units in loaded.unit_manager.units]
    model.begin_unit_edit(range(9))
    model.add(2, KNIGHT, 50.5, 50.5)
    _far_write(loaded)
    model.rollback_to(lists)
    rebuilt = render_units.unit_own_tile_index(loaded)
    assert rebuilt is not index and own_tile_index.check(loaded) is rebuilt
