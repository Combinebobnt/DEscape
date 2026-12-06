"""Batch D's D4: patch_index_for_move()/patch_index_for_add() (unit_pick.py)
update a UnitIndex without a full build_index() walk -- the "order-shifting
rule": a move patches by_tile and the moved entry in place, an add appends,
and a remove or reassign still needs a full build_index() (out of this
file's original scope; TASK-764's tombstones cover a remove, at the end).

Oracle for both: build_index() on the scenario AFTER the edit, called fresh,
must describe the exact same index a patch would have produced starting from
the BEFORE index -- same entries (by value), same by_key, same by_tile
membership per tile (as sets: intra-tile LIST order is not part of either
function's contract, see unit_pick.pick_unit's own per-style key, which
resolves ties through `order`/depth_order rather than raw list position)."""

from __future__ import annotations

import random

from descape import render_units
from descape.render_cache_splice import UnitSplice
from descape.terrain_palette import BUILDING_TILE_SPANS
from descape.unit_filter import UnitFilter
from descape.unit_pick import (
    build_index,
    patch_index_for_add,
    patch_index_for_move,
    patch_index_for_remove,
    patch_index_for_splices,
    unit_key,
)
from testkit.fakes import FakeScenario, SyntheticTile, SyntheticUnit

MAP_W = MAP_H = 20
BUILDING_CONST = next(uid for uid, (sx, sy) in BUILDING_TILE_SPANS.items() if sx == 3 and sy == 3)
PLAIN_CONST = 999999


def _grid() -> list[SyntheticTile]:
    return [SyntheticTile(x, y, elevation=0) for y in range(MAP_H) for x in range(MAP_W)]


def _scenario(units_by_player):
    return FakeScenario(MAP_W, MAP_H, _grid(), units_by_player)


def _by_tile_as_sets(index):
    return {tile: frozenset(orders) for tile, orders in index.by_tile.items()}


def _assert_indexes_equivalent(patched, fresh) -> None:
    assert len(patched.entries) == len(fresh.entries)
    for a, b in zip(patched.entries, fresh.entries, strict=True):
        assert (a.player_id, a.unit, a.own_x, a.own_y, a.order) == (b.player_id, b.unit, b.own_x, b.own_y, b.order)
    assert set(patched.by_key) == set(fresh.by_key)
    for key in fresh.by_key:
        a, b = patched.by_key[key], fresh.by_key[key]
        assert (a.player_id, a.unit, a.own_x, a.own_y, a.order) == (b.player_id, b.unit, b.own_x, b.own_y, b.order)
    assert _by_tile_as_sets(patched) == _by_tile_as_sets(fresh)


def test_patch_index_for_move_matches_a_fresh_build():
    mover = SyntheticUnit(5.0, 5.0, BUILDING_CONST, reference_id=1)
    bystander = SyntheticUnit(2.0, 2.0, PLAIN_CONST, reference_id=2)
    scenario = _scenario([[], [mover, bystander]])
    index = build_index(scenario)

    mm = scenario.map_manager
    old_bounds = render_units.unit_tile_bounds(mover, mm.map_width, mm.map_height)
    mover.x, mover.y = 12.0, 12.0
    patch_index_for_move(scenario, index, 1, mover, old_bounds)

    fresh = build_index(scenario)
    _assert_indexes_equivalent(index, fresh)


def test_patch_index_for_move_takes_back_an_entry_it_left_off_map():
    """TASK-468: the entry of a unit patched off-map has no old bounds, and
    the next move of it raised on unpacking None."""
    mover = SyntheticUnit(18.5, 5.5, PLAIN_CONST, reference_id=1)
    bystander = SyntheticUnit(2.0, 2.0, PLAIN_CONST, reference_id=2)
    scenario = _scenario([[], [mover, bystander]])
    index = build_index(scenario)
    mm = scenario.map_manager

    old_bounds = render_units.unit_tile_bounds(mover, mm.map_width, mm.map_height)
    mover.x = float(MAP_W) + 0.5
    patch_index_for_move(scenario, index, 1, mover, old_bounds)
    off_bounds = render_units.unit_tile_bounds(mover, mm.map_width, mm.map_height)
    assert off_bounds is None
    by_tile_off = _by_tile_as_sets(index)

    mover.x = float(MAP_W) + 1.5
    patch_index_for_move(scenario, index, 1, mover, off_bounds)
    assert _by_tile_as_sets(index) == by_tile_off
    assert index.by_key[unit_key(1, mover)].own_x == MAP_W + 1

    mover.x = 18.5
    patch_index_for_move(scenario, index, 1, mover, None)
    _assert_indexes_equivalent(index, build_index(scenario))


def test_patch_index_for_move_leaves_an_unrelated_neighbour_untouched():
    """A regression this file exists to catch: patch_index_for_move must
    not disturb another unit's by_tile membership or `order`, even one
    sitting right next to the mover's OLD footprint."""
    mover = SyntheticUnit(5.0, 5.0, BUILDING_CONST, reference_id=1)  # 3x3, own tile (5, 5)
    neighbour = SyntheticUnit(6.0, 5.0, PLAIN_CONST, reference_id=2)  # adjacent tile
    scenario = _scenario([[], [mover, neighbour]])
    index = build_index(scenario)
    neighbour_key = unit_key(1, neighbour)
    neighbour_order = index.by_key[neighbour_key].order
    neighbour_tile = (int(neighbour.x), int(neighbour.y))
    assert neighbour_order in index.by_tile[neighbour_tile]

    mm = scenario.map_manager
    old_bounds = render_units.unit_tile_bounds(mover, mm.map_width, mm.map_height)
    mover.x, mover.y = 15.0, 15.0
    patch_index_for_move(scenario, index, 1, mover, old_bounds)

    assert index.by_key[neighbour_key].order == neighbour_order
    assert index.by_tile[neighbour_tile] == [neighbour_order]


def test_patch_index_for_add_matches_a_fresh_build():
    existing = SyntheticUnit(2.0, 2.0, PLAIN_CONST, reference_id=1)
    scenario = _scenario([[], [existing]])
    index = build_index(scenario)

    new_unit = SyntheticUnit(10.0, 10.0, BUILDING_CONST, reference_id=2)
    scenario.unit_manager.units[1].append(new_unit)
    patch_index_for_add(scenario, index, 1, new_unit)

    fresh = build_index(scenario)
    _assert_indexes_equivalent(index, fresh)


def test_patch_index_for_add_is_a_noop_when_the_filter_hides_it():
    scenario = _scenario([[], []])
    hidden = SyntheticUnit(10.0, 10.0, BUILDING_CONST, reference_id=1)
    scenario.unit_manager.units[1].append(hidden)
    index = build_index(scenario, unit_filter=UnitFilter(players=frozenset({2})))

    patch_index_for_add(scenario, index, 1, hidden, unit_filter=UnitFilter(players=frozenset({2})))

    assert index.entries == []
    assert index.by_tile == {}


def test_patch_index_for_move_is_a_noop_for_an_unindexed_unit():
    """A unit the filter already hid has no by_key entry -- patch_index_for_
    move must leave the (empty) index untouched rather than raising, the
    caller's cue to fall back to a full rebuild instead."""
    scenario = _scenario([[], []])
    unit = SyntheticUnit(5.0, 5.0, BUILDING_CONST, reference_id=1)
    scenario.unit_manager.units[1].append(unit)
    index = build_index(scenario, unit_filter=UnitFilter(players=frozenset({2})))
    assert index.entries == []

    mm = scenario.map_manager
    old_bounds = render_units.unit_tile_bounds(unit, mm.map_width, mm.map_height)
    unit.x, unit.y = 12.0, 12.0
    patch_index_for_move(scenario, index, 1, unit, old_bounds)

    assert index.entries == []
    assert index.by_tile == {}


# --- TASK-764: removal, positioned re-add and undo/redo splices ---------------


def _keys_by_tile(index):
    out = {}
    for tile, orders in index.by_tile.items():
        assert len(orders) == len(set(orders)), f"duplicate order on {tile}"
        out[tile] = frozenset(unit_key(index.entries[o].player_id, index.entries[o].unit) for o in orders)
    return out


def _ranked(index):
    return [unit_key(e.player_id, e.unit) for e in sorted(index.live(), key=lambda e: e.rank)]


def assert_rank_equivalent(patched, fresh) -> None:
    """A patched index answers every query a fresh build does: same keys,
    entries, by_tile membership and relative rank. `order` itself may differ
    (tombstones, appends), so it is compared only through rank."""
    assert set(patched.by_key) == set(fresh.by_key)
    for key, b in fresh.by_key.items():
        a = patched.by_key[key]
        assert (a.unit, a.own_x, a.own_y, a.bounds) == (b.unit, b.own_x, b.own_y, b.bounds), key
        assert patched.entries[a.order] is a
    assert _keys_by_tile(patched) == _keys_by_tile(fresh)
    assert _ranked(patched) == _ranked(fresh)
    assert patched.live_count() == sum(1 for _ in patched.live())
    assert patched.tombstones == sum(1 for e in patched.entries if e is None)


def _row(player_count=3, per_player=4):
    units, ref = [[] for _ in range(player_count)], 1
    for p in range(player_count):
        for i in range(per_player):
            units[p].append(SyntheticUnit(1.5 + 3 * i, 1.5 + 3 * p, PLAIN_CONST, reference_id=ref))
            ref += 1
    return _scenario(units)


def test_patch_index_for_remove_matches_a_fresh_build():
    scenario = _row()
    index = build_index(scenario)
    victim = scenario.unit_manager.units[1][1]
    scenario.unit_manager.units[1].remove(victim)
    patch_index_for_remove(index, 1, victim)
    assert_rank_equivalent(index, build_index(scenario))
    assert index.tombstones == 1


def test_patch_index_for_remove_is_a_noop_for_an_unindexed_unit():
    scenario = _row()
    hidden_filter = UnitFilter(players=frozenset({0, 2}))
    index = build_index(scenario, hidden_filter)
    victim = scenario.unit_manager.units[1][1]
    scenario.unit_manager.units[1].remove(victim)
    patch_index_for_remove(index, 1, victim)
    assert index.tombstones == 0
    assert_rank_equivalent(index, build_index(scenario, hidden_filter))


def test_a_re_add_at_the_old_position_reuses_the_slot():
    scenario = _row()
    index = build_index(scenario)
    units = scenario.unit_manager.units[1]
    victim = units[1]
    order = index.by_key[unit_key(1, victim)].order
    units.remove(victim)
    patch_index_for_remove(index, 1, victim)
    units.insert(1, victim)
    assert patch_index_for_add(scenario, index, 1, victim, at=1)
    assert index.by_key[unit_key(1, victim)].order == order
    assert index.tombstones == 0 and not index.freed
    assert_rank_equivalent(index, build_index(scenario))


def test_a_cut_then_paste_of_the_same_key_appends():
    """The paste hands the cut unit's reference_id back at the list's tail,
    where its old slot would rank it too early."""
    scenario = _row()
    index = build_index(scenario)
    units = scenario.unit_manager.units[1]
    victim = units[1]
    units.remove(victim)
    patch_index_for_remove(index, 1, victim)
    pasted = SyntheticUnit(15.5, 15.5, PLAIN_CONST, reference_id=victim.reference_id)
    units.append(pasted)
    assert patch_index_for_add(scenario, index, 1, pasted, at=len(units) - 1)
    assert_rank_equivalent(index, build_index(scenario))
    assert _ranked(index).index(unit_key(1, pasted)) == _ranked(index).index(unit_key(1, units[-2])) + 1


def test_a_mid_list_add_with_no_slot_needs_a_rebuild():
    scenario = _row()
    index = build_index(scenario)
    newcomer = SyntheticUnit(10.5, 10.5, PLAIN_CONST, reference_id=99)
    scenario.unit_manager.units[1].insert(2, newcomer)
    assert not patch_index_for_add(scenario, index, 1, newcomer, at=2)
    assert unit_key(1, newcomer) not in index.by_key


def test_a_positioned_add_refuses_a_wrong_position():
    scenario = _row()
    index = build_index(scenario)
    units = scenario.unit_manager.units[1]
    victim = units[1]
    units.remove(victim)
    patch_index_for_remove(index, 1, victim)
    units.insert(1, victim)
    assert not patch_index_for_add(scenario, index, 1, victim, at=2)


def test_the_neighbour_walk_is_capped():
    """Past the cap of unindexed (here off-map) units, the add rebuilds."""
    from descape import unit_pick

    cap = unit_pick._NEIGHBOUR_WALK_CAP
    first = SyntheticUnit(1.5, 1.5, PLAIN_CONST, reference_id=1)
    off = [SyntheticUnit(MAP_W + 5.5, 1.5, PLAIN_CONST, reference_id=10 + i) for i in range(cap)]
    victim = SyntheticUnit(2.5, 2.5, PLAIN_CONST, reference_id=2)
    last = SyntheticUnit(3.5, 3.5, PLAIN_CONST, reference_id=3)
    scenario = _scenario([[], [first, *off, victim, last]])
    index = build_index(scenario)
    units = scenario.unit_manager.units[1]
    at = units.index(victim)
    units.remove(victim)
    patch_index_for_remove(index, 1, victim)
    units.insert(at, victim)
    assert not patch_index_for_add(scenario, index, 1, victim, at=at)

    off.pop()
    scenario = _scenario([[], [first, *off, victim, last]])
    index = build_index(scenario)
    units = scenario.unit_manager.units[1]
    at = units.index(victim)
    units.remove(victim)
    patch_index_for_remove(index, 1, victim)
    units.insert(at, victim)
    assert patch_index_for_add(scenario, index, 1, victim, at=at)


def test_compaction_threshold():
    index = build_index(_row())
    index.tombstones = 1024
    assert not index.needs_compaction()
    assert index.needs_compaction(extra=1)


def _splice(player_id, at, unit, present):
    own = (int(unit.x), int(unit.y))
    return UnitSplice(player_id, at, unit, own, own if present else None, (), ())


def test_patch_index_for_splices_tracks_a_random_history():
    """Removes, re-adds at the old position, tail adds, moves (on and off the
    map) and garrison flips that the filter hides, each checked against a
    fresh build. A False patch rebuilds, as the viewer does."""
    rng = random.Random(764)
    unit_filter = UnitFilter(show_garrisoned=False)
    scenario = _row(player_count=3, per_player=12)
    lists = scenario.unit_manager.units
    index = build_index(scenario, unit_filter)
    removed: list[tuple[int, int, object]] = []
    next_ref, patched = 1000, 0
    for _step in range(400):
        op = rng.choice(["remove", "readd", "readd", "add", "move", "flip"])
        player = rng.randrange(len(lists))
        units = lists[player]
        if op == "remove" and units:
            at = rng.randrange(len(units))
            unit = units.pop(at)
            removed.append((player, at, unit))
            splices = [_splice(player, at, unit, False)]
        elif op == "readd" and removed:
            player, at, unit = removed.pop()
            at = min(at, len(lists[player]))
            lists[player].insert(at, unit)
            splices = [_splice(player, at, unit, True)]
        elif op == "add":
            unit = SyntheticUnit(rng.uniform(0, MAP_W), rng.uniform(0, MAP_H), PLAIN_CONST, reference_id=next_ref)
            next_ref += 1
            units.append(unit)
            splices = [_splice(player, len(units) - 1, unit, True)]
        elif op in ("move", "flip") and units:
            at = rng.randrange(len(units))
            unit = units[at]
            if op == "move":
                unit.x = rng.choice([rng.uniform(0, MAP_W), MAP_W + 2.5])
                unit.y = rng.uniform(0, MAP_H)
            else:
                unit.garrisoned_in_id = -1 if unit.garrisoned_in_id != -1 else 1
            splices = [_splice(player, at, unit, True)]
        else:
            continue
        if patch_index_for_splices(scenario, index, splices, unit_filter):
            patched += 1
        else:
            index = build_index(scenario, unit_filter)
        assert_rank_equivalent(index, build_index(scenario, unit_filter))
    assert patched > 300, patched


def test_a_duplicated_reference_id_makes_the_patches_refuse():
    """build_index() keeps only the later of two units sharing a key, so a
    patch keyed on it must refuse rather than drop or rank the wrong unit."""
    first = SyntheticUnit(1.5, 1.5, PLAIN_CONST, reference_id=7)
    twin = SyntheticUnit(4.5, 4.5, PLAIN_CONST, reference_id=7)
    after = SyntheticUnit(8.5, 8.5, PLAIN_CONST, reference_id=8)
    scenario = _scenario([[], [first, twin, after]])
    index = build_index(scenario)
    assert index.by_key[unit_key(1, first)].unit is twin

    scenario.unit_manager.units[1].remove(first)
    assert not patch_index_for_remove(index, 1, first)
    assert index.by_key[unit_key(1, twin)].unit is twin and index.tombstones == 0
    assert not patch_index_for_splices(scenario, build_index(scenario), [_splice(1, 0, first, False)])

    scenario = _scenario([[], [first, twin, after]])
    index = build_index(scenario)
    scenario.unit_manager.units[1].remove(after)
    assert patch_index_for_remove(index, 1, after)
    scenario.unit_manager.units[1].insert(2, after)
    # The neighbour's key (7) is held by `twin`, the unit at that position, so the slot is reused.
    assert patch_index_for_add(scenario, index, 1, after, at=2)
    assert index.by_key[unit_key(1, after)].order == 2
