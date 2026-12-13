"""descape.outline_chunks (TASK-031.42): which chunks of a unit-outline overlay
an edit made stale. Qt-free, on fake units with CHUNK_TILES shrunk to 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from descape import outline_chunks, render_units, unit_pick
from descape.outline_chunks import HeightField, OutlineChunks

_MAP = 40
_VILLAGER = 83
_TOWN_CENTRE = 109
_HOUSE = 70


@dataclass
class _Unit:
    x: float
    y: float
    unit_const: int
    reference_id: int
    rotation: float = 0.0


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch) -> None:
    monkeypatch.setattr(outline_chunks, "CHUNK_TILES", 4)


def _index(units) -> unit_pick.UnitIndex:
    """`units`: (player_id, unit) pairs."""
    index = unit_pick.UnitIndex()
    for player_id, unit in units:
        bounds = render_units.unit_tile_bounds(unit, _MAP, _MAP)
        assert bounds is not None, unit
        unit_pick._append_entry(index, player_id, unit, bounds)
    return index


def _units():
    return [
        (1, _Unit(10.0, 10.0, _TOWN_CENTRE, 1)),  # own tile (10, 10): chunk (2, 2), rect 8..11
        (1, _Unit(21.0, 5.0, _HOUSE, 2)),  # chunk (5, 1)
        (2, _Unit(2.5, 30.5, _VILLAGER, 3)),  # chunk (0, 7)
        (0, _Unit(33.5, 33.5, _VILLAGER, 4)),  # chunk (8, 8)
    ]


def _plan(planner, units, context=("ctx",), heights=()):
    index = _index(units)
    return planner.plan(index, None, context, heights)


def _primed(units, **kwargs) -> OutlineChunks:
    planner = OutlineChunks()
    first = _plan(planner, units, **kwargs)
    assert first.full
    return planner


def _dirty(plan) -> set:
    assert not plan.full
    return set(plan.dirty) | plan.emptied


def test_a_first_plan_is_full_and_lists_every_chunk_with_its_members() -> None:
    units = _units()
    plan = _plan(OutlineChunks(), units)
    assert plan.full and not plan.emptied
    assert {chunk: [e.unit.reference_id for e in members] for chunk, members in plan.dirty.items()} == {
        (2, 2): [1],
        (5, 1): [2],
        (0, 7): [3],
        (8, 8): [4],
    }


def test_an_unchanged_second_plan_is_empty() -> None:
    units = _units()
    planner = _primed(units)
    assert _dirty(_plan(planner, units)) == set()


def test_an_add_dirties_only_its_chunk() -> None:
    units = _units()
    planner = _primed(units)
    plan = _plan(planner, [*units, (1, _Unit(17.5, 17.5, _VILLAGER, 9))])
    assert _dirty(plan) == {(4, 4)}
    assert [e.unit.reference_id for e in plan.dirty[(4, 4)]] == [9]


def test_a_dirty_chunks_members_come_in_index_order_as_a_full_plan_lists_them() -> None:
    """Qt's cosmetic stroke changes a few pixels with subpath order at low zoom, so an
    incremental chunk must list its members exactly as a full plan does. Here by_tile's
    row scan meets the second-indexed unit first."""
    units = [(1, _Unit(6.5, 6.5, _VILLAGER, 1)), (1, _Unit(5.5, 5.5, _VILLAGER, 2))]
    planner = OutlineChunks()
    full = _plan(planner, units)
    assert [e.unit.reference_id for e in full.dirty[(1, 1)]] == [1, 2]
    units[0][1].x = 6.25
    plan = _plan(planner, units)
    assert [e.unit.reference_id for e in plan.dirty[(1, 1)]] == [1, 2]


def test_a_remove_dirties_its_chunk_and_reports_it_emptied() -> None:
    units = _units()
    planner = _primed(units)
    plan = _plan(planner, units[:-1])
    assert _dirty(plan) == {(8, 8)}
    assert plan.emptied == {(8, 8)}


def test_a_move_within_a_chunk_dirties_that_chunk_only() -> None:
    units = _units()
    planner = _primed(units)
    units[2][1].x = 3.25
    assert _dirty(_plan(planner, units)) == {(0, 7)}


def test_a_move_across_chunks_dirties_both() -> None:
    units = _units()
    planner = _primed(units)
    units[2][1].x = 5.5
    plan = _plan(planner, units)
    assert _dirty(plan) == {(0, 7), (1, 7)}
    assert plan.emptied == {(0, 7)}


def test_a_const_change_dirties_its_chunk() -> None:
    units = _units()
    planner = _primed(units)
    units[1][1].unit_const = _TOWN_CENTRE
    assert _dirty(_plan(planner, units)) == {(5, 1)}


def test_an_owner_change_dirties_its_chunk() -> None:
    units = _units()
    planner = _primed(units)
    units[2] = (3, units[2][1])
    assert _dirty(_plan(planner, units)) == {(0, 7)}


def test_a_stepped_height_change_dirties_the_units_whose_rect_covers_the_tile() -> None:
    """(8, 11) is a corner of the Town Centre's 4x4 rect, not its own tile, and in no other unit's."""
    units = _units()
    elevations = np.zeros((_MAP, _MAP), dtype=np.int32)
    heights = (HeightField(elevations),)
    planner = _primed(units, heights=heights)
    elevations[11, 8] = 2
    assert _dirty(_plan(planner, units, heights=heights)) == {(2, 2)}
    elevations[20, 20] = 1  # under no unit
    assert _dirty(_plan(planner, units, heights=heights)) == set()
    assert _dirty(_plan(planner, units, heights=heights)) == set(), "the snapshot did not advance"


def test_a_sloped_corner_change_dirties_the_units_on_all_four_tiles_around_it() -> None:
    """Corner (16, 16) is where chunks (3,3), (4,3), (3,4) and (4,4) meet; each
    villager's own tile only touches it. The one at (17, 17) does not."""
    units = [
        (1, _Unit(15.5, 15.5, _VILLAGER, 1)),
        (1, _Unit(16.5, 15.5, _VILLAGER, 2)),
        (1, _Unit(15.5, 16.5, _VILLAGER, 3)),
        (1, _Unit(16.5, 16.5, _VILLAGER, 4)),
        (1, _Unit(17.5, 17.5, _VILLAGER, 5)),
        (1, _Unit(21.5, 21.5, _VILLAGER, 6)),
    ]
    corner_rise = np.zeros((_MAP + 1, _MAP + 1), dtype=np.int32)
    fold = np.zeros((_MAP, _MAP), dtype=bool)
    heights = (HeightField(corner_rise, corners=True), HeightField(fold))
    planner = _primed(units, heights=heights)
    corner_rise[16, 16] = 12
    plan = _plan(planner, units, heights=heights)
    assert _dirty(plan) == {(3, 3), (4, 3), (3, 4), (4, 4)}
    assert [e.unit.reference_id for e in plan.dirty[(4, 4)]] == [4, 5], "a dirty chunk lists every member"
    fold[21, 21] = True
    assert _dirty(_plan(planner, units, heights=heights)) == {(5, 5)}


def test_a_corner_on_the_map_edge_maps_only_to_tiles_on_the_map() -> None:
    units = [(1, _Unit(0.5, 0.5, _VILLAGER, 1))]
    corner_rise = np.zeros((_MAP + 1, _MAP + 1), dtype=np.int32)
    heights = (HeightField(corner_rise, corners=True),)
    planner = _primed(units, heights=heights)
    corner_rise[0, 0] = 5
    corner_rise[_MAP, _MAP] = 5
    assert _dirty(_plan(planner, units, heights=heights)) == {(0, 0)}


def test_a_height_change_under_an_out_of_scope_unit_dirties_nothing() -> None:
    """by_tile holds every indexed unit; only the overlay's own entries count."""
    units = _units()
    index = _index(units)
    elevations = np.zeros((_MAP, _MAP), dtype=np.int32)
    heights = (HeightField(elevations),)
    planner = OutlineChunks()
    def in_scope(entry) -> bool:
        return entry.unit.reference_id != 1

    assert planner.plan(index, in_scope, (), heights).full
    elevations[10, 10] = 3  # the Town Centre's own tile
    plan = planner.plan(index, in_scope, (), heights)
    assert _dirty(plan) == set()


@pytest.mark.parametrize("field", range(7))
def test_each_context_field_changed_alone_dirties_everything(field: int) -> None:
    """MapView's context: style, tile px, map w, map h, projection, drape, dataset generation."""
    units = _units()
    context = ["stepped", 64, _MAP, _MAP, ("proj", 1), False, 3]
    planner = _primed(units, context=tuple(context))
    context[field] = ("changed", context[field])
    plan = _plan(planner, units, context=tuple(context))
    assert plan.full and set(plan.dirty) == {(2, 2), (5, 1), (0, 7), (8, 8)}
    assert _dirty(_plan(planner, units, context=tuple(context))) == set()


def test_a_height_field_changing_shape_or_kind_dirties_everything() -> None:
    units = _units()
    planner = _primed(units, heights=(HeightField(np.zeros((_MAP, _MAP))),))
    assert _plan(planner, units, heights=(HeightField(np.zeros((_MAP + 1, _MAP + 1)), corners=True),)).full
    assert _plan(planner, units, heights=()).full


def test_changing_chunk_tiles_dirties_everything(monkeypatch) -> None:
    units = _units()
    planner = _primed(units)
    monkeypatch.setattr(outline_chunks, "CHUNK_TILES", 8)
    assert _plan(planner, units).full


def test_reset_dirties_everything() -> None:
    units = _units()
    planner = _primed(units)
    planner.reset()
    assert _plan(planner, units).full


def test_a_duplicate_key_at_two_places_draws_both_and_diffs_each_copy() -> None:
    """A corrupt file's player 2 id 3 twice, in chunks (0, 7) and (3, 7)."""
    units = [*_units(), (2, _Unit(13.5, 30.5, _VILLAGER, 3))]
    planner = OutlineChunks()
    plan = _plan(planner, units)
    assert plan.full
    assert [e.unit.x for e in plan.dirty[(0, 7)]] == [2.5]
    assert [e.unit.x for e in plan.dirty[(3, 7)]] == [13.5]
    assert _dirty(_plan(planner, units)) == set()
    units[-1][1].x = 17.5
    plan = _plan(planner, units)
    assert _dirty(plan) == {(3, 7), (4, 7)}
    assert [e.unit.x for e in plan.dirty[(4, 7)]] == [17.5]
    plan = _plan(planner, units[:-1])
    assert _dirty(plan) == {(4, 7)}, "the dropped copy's chunk was not cleared"
    assert plan.emptied == {(4, 7)}


def test_an_exact_duplicate_dirties_its_chunk_every_pass_and_once_after_a_copy_goes() -> None:
    """A set of records cannot count copies, so a chunk holding two equal ones is never trusted."""
    units = [*_units(), (2, _Unit(2.5, 30.5, _VILLAGER, 3))]
    planner = _primed(units)
    plan = _plan(planner, units)
    assert _dirty(plan) == {(0, 7)}
    assert [e.unit.reference_id for e in plan.dirty[(0, 7)]] == [3, 3], "both copies draw"
    assert _dirty(_plan(planner, units)) == {(0, 7)}
    plan = _plan(planner, units[:-1])
    assert _dirty(plan) == {(0, 7)}
    assert [e.unit.x for e in plan.dirty[(0, 7)]] == [2.5]
    assert _dirty(_plan(planner, units[:-1])) == set()


def test_the_in_scope_check_reads_the_same_record_the_diff_does() -> None:
    """plan() spells the record out for speed and _hinted() reads it through
    _RECORD: if the two drift, every hinted unit reads as changed (CROSS_CHECK raises)."""
    units = _units()
    index = _index(units)
    planner = OutlineChunks()
    planner.plan(index, None, ())
    assert set(planner._by_ref.values()) == {outline_chunks._RECORD(e) for e in index.entries}


def test_chunk_of_reads_the_live_chunk_size() -> None:
    assert outline_chunks.chunk_of(9, 3) == (2, 0)


# --- TASK-031.78: the units token, the splice hint and the scope predicate ---


@dataclass
class _Hint:
    """The fields plan() reads off a render_cache_splice.UnitSplice."""

    player_id: int
    unit: _Unit
    old_player_id: int | None = None


def _add(index, player_id: int, unit) -> None:
    unit_pick._append_entry(index, player_id, unit, render_units.unit_tile_bounds(unit, _MAP, _MAP))


def _remove(index, player_id: int, unit) -> None:
    assert unit_pick.patch_index_for_remove(index, player_id, unit)


def _move(index, player_id: int, unit, x: float, y: float, new_player: int | None = None) -> None:
    """An in-place index patch, as Move and Convert make: same index object."""
    _remove(index, player_id, unit)
    unit.x, unit.y = x, y
    _add(index, player_id if new_player is None else new_player, unit)


def _tokened(units):
    """A primed planner over one index kept and patched in place, as MapView keeps it."""
    index = _index(units)
    planner = OutlineChunks()
    assert planner.plan(index, None, ("ctx",), units_token=1).full
    return planner, index


def test_the_same_token_skips_the_record_pass_and_still_diffs_heights() -> None:
    planner, index = _tokened(_units())
    elevations = np.zeros((_MAP, _MAP), dtype=np.int32)
    heights = (HeightField(elevations),)
    planner.reset()
    assert planner.plan(index, None, ("ctx",), heights, units_token=1).full
    plan = planner.plan(index, None, ("ctx",), heights, units_token=1)
    assert plan.mode == "heights" and _dirty(plan) == set()
    elevations[30, 2] = 2  # the player 2 villager's tile
    plan = planner.plan(index, None, ("ctx",), heights, units_token=1)
    assert plan.mode == "heights" and _dirty(plan) == {(0, 7)}


def test_a_unit_changed_without_a_token_bump_goes_unseen(monkeypatch) -> None:
    """Pins the trust contract: the token, not the records, says whether units changed."""
    monkeypatch.setattr(outline_chunks, "CROSS_CHECK", False)
    units = _units()
    planner, index = _tokened(units)
    _move(index, 2, units[2][1], 13.5, 30.5)
    plan = planner.plan(index, None, ("ctx",), units_token=1)
    assert plan.mode == "heights" and _dirty(plan) == set()


def test_cross_check_raises_on_a_unit_changed_without_a_bump(monkeypatch) -> None:
    monkeypatch.setattr(outline_chunks, "CROSS_CHECK", True)
    units = _units()
    planner, index = _tokened(units)
    _move(index, 2, units[2][1], 13.5, 30.5)
    with pytest.raises(AssertionError, match="missed chunks"):
        planner.plan(index, None, ("ctx",), units_token=1)


def test_cross_check_raises_when_a_hint_omits_a_changed_unit(monkeypatch) -> None:
    monkeypatch.setattr(outline_chunks, "CROSS_CHECK", True)
    units = _units()
    planner, index = _tokened(units)
    _move(index, 2, units[2][1], 13.5, 30.5)
    _move(index, 1, units[1][1], 29.0, 5.0)
    with pytest.raises(AssertionError, match="missed chunks"):
        planner.plan(index, None, ("ctx",), units_token=2, touched=[_Hint(2, units[2][1])])


def _hinted(planner, index, token: int, *hints):
    plan = planner.plan(index, None, ("ctx",), units_token=token, touched=list(hints))
    assert plan.mode == "hinted"
    return plan


def test_a_hinted_add_and_remove_dirty_only_their_chunk() -> None:
    units = _units()
    planner, index = _tokened(units)
    new = _Unit(17.5, 17.5, _VILLAGER, 9)
    _add(index, 1, new)
    plan = _hinted(planner, index, 2, _Hint(1, new))
    assert _dirty(plan) == {(4, 4)} and [e.unit.reference_id for e in plan.dirty[(4, 4)]] == [9]
    _remove(index, 1, new)
    plan = _hinted(planner, index, 3, _Hint(1, new))
    assert _dirty(plan) == {(4, 4)} and plan.emptied == {(4, 4)}


def test_a_hinted_move_dirties_its_chunk_or_both_chunks() -> None:
    units = _units()
    planner, index = _tokened(units)
    villager = units[2][1]
    _move(index, 2, villager, 3.25, 30.5)
    assert _dirty(_hinted(planner, index, 2, _Hint(2, villager))) == {(0, 7)}
    _move(index, 2, villager, 13.5, 30.5)
    assert _dirty(_hinted(planner, index, 3, _Hint(2, villager))) == {(0, 7), (3, 7)}


def test_a_hinted_const_change_and_a_reassign_dirty_their_chunk() -> None:
    units = _units()
    planner, index = _tokened(units)
    house = units[1][1]
    house.unit_const = _VILLAGER
    assert _dirty(_hinted(planner, index, 2, _Hint(1, house))) == {(5, 1)}
    _move(index, 1, house, house.x, house.y, new_player=2)
    plan = _hinted(planner, index, 3, _Hint(2, house, old_player_id=1))
    assert _dirty(plan) == {(5, 1)} and [e.player_id for e in plan.dirty[(5, 1)]] == [2]


def test_a_hinted_unit_leaving_or_joining_the_scope_is_a_remove_or_an_add() -> None:
    units = _units()
    index = _index(units)
    planner = OutlineChunks()

    def multi(entry) -> bool:
        return entry.unit.unit_const != _VILLAGER

    assert planner.plan(index, multi, ("ctx",), units_token=1).full
    house = units[1][1]
    house.unit_const = _VILLAGER
    plan = planner.plan(index, multi, ("ctx",), units_token=2, touched=[_Hint(1, house)])
    assert plan.mode == "hinted" and plan.emptied == {(5, 1)}
    house.unit_const = _HOUSE
    plan = planner.plan(index, multi, ("ctx",), units_token=3, touched=[_Hint(1, house)])
    assert plan.mode == "hinted" and set(plan.dirty) == {(5, 1)}


def test_a_hinted_cut_and_paste_of_one_reference_id_is_order_independent() -> None:
    """A same-document paste re-adds a cut unit's reference_id on a new object."""
    units = _units()
    for order in (0, 1):
        planner, index = _tokened(units)
        old = units[3][1]
        new = _Unit(17.5, 17.5, _VILLAGER, old.reference_id)
        _remove(index, 0, old)
        _add(index, 0, new)
        hints = [_Hint(0, old), _Hint(0, new)]
        plan = _hinted(planner, index, 2, *(hints if order == 0 else hints[::-1]))
        assert _dirty(plan) == {(8, 8), (4, 4)} and plan.emptied == {(8, 8)}
        _remove(index, 0, new)
        _add(index, 0, old)


def test_a_token_jump_a_new_index_or_no_hint_takes_the_full_diff() -> None:
    units = _units()
    planner, index = _tokened(units)
    villager = units[2][1]
    _move(index, 2, villager, 13.5, 30.5)
    plan = planner.plan(index, None, ("ctx",), units_token=3, touched=[_Hint(2, villager)])
    assert plan.mode == "diff" and _dirty(plan) == {(0, 7), (3, 7)}
    _move(index, 2, villager, 2.5, 30.5)
    plan = planner.plan(index, None, ("ctx",), units_token=4)
    assert plan.mode == "diff" and _dirty(plan) == {(0, 7), (3, 7)}
    villager.x = 13.5
    plan = planner.plan(_index(units), None, ("ctx",), units_token=5, touched=[_Hint(2, villager)])
    assert plan.mode == "diff" and _dirty(plan) == {(0, 7), (3, 7)}
    assert planner.plan(index, None, ("ctx",)).mode == "diff", "no token at all"


def test_a_repeated_reference_id_plans_dup_and_ignores_hints_and_tokens() -> None:
    """Player 2's villager and a player 1 unit share reference_id 3: both chunks dirty as before."""
    units = [*_units(), (1, _Unit(13.5, 30.5, _VILLAGER, 3))]
    index = _index(units)
    planner = OutlineChunks()
    assert planner.plan(index, None, ("ctx",), units_token=1).full
    assert planner.plan(index, None, ("ctx",), units_token=1).mode == "dup"
    _move(index, 1, units[-1][1], 17.5, 30.5)
    plan = planner.plan(index, None, ("ctx",), units_token=2, touched=[])
    assert plan.mode == "dup" and _dirty(plan) == {(3, 7), (4, 7)}


@pytest.mark.parametrize("scope", unit_pick.FOOTPRINT_SCOPES)
def test_each_scope_predicate_keeps_what_the_scope_lists(scope: str) -> None:
    units = [*_units(), (1, _Unit(30.5, 20.5, 72, 11)), (1, _Unit(25.0, 25.0, 1, 12))]  # a wall, a siege-like const
    index = _index(units)
    in_scope = unit_pick.footprint_scope_predicate(scope)
    kept = list(index.live()) if in_scope is None else [e for e in index.live() if in_scope(e)]
    expected = {
        unit_pick.FOOTPRINT_SCOPE_ALL: {1, 2, 3, 4, 11, 12},
        unit_pick.FOOTPRINT_SCOPE_MULTITILE: {1, 2},
        unit_pick.FOOTPRINT_SCOPE_BUILDINGS: {1, 2, 11},  # 72, a wall, has a building span
        unit_pick.FOOTPRINT_SCOPE_UNITS: {3, 4, 12},
    }[scope]
    assert {e.unit.reference_id for e in kept} == expected
