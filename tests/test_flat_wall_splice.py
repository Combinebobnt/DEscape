"""Top-down Flat's row splice for wall and gate edits and for mid-list
insertions (TASK-576): a moved, added or removed connector re-resolves the
icons of the walls it reshapes in place, and undo's restore() is placed by
its next row. Every splicing case walks nothing wholesale and equals a fresh
cache at every resident level."""

from __future__ import annotations

import pytest
from test_invalidate_units_splice import (
    GATE_CONST,
    MILL_CONST,
    RUN_WALL_CONST,
    RUN_WALL_RADIAN,
    WALL_CONST,
    Unit,
    _add_splice,
    _apply_batch,
    _assert_flat_matches_fresh,
    _delete_splice,
    _flat_cache,
    _flat_counts,
    _flat_renders,
    _flat_scenario,
    _move_splice,
    _occupied,
    _own_tile,
    _place,
    _scenario,
    run_wall_install,  # noqa: F401 -- pytest fixture, imported for its name
)
from test_sprite_edit_bbox import sprite_install  # noqa: F401 -- pytest fixture, imported for its name

from descape import render_units, unit_sprites
from descape.render_cache_splice import UnitSplice, _splice_overrides
from descape.unit_filter import UnitFilter

from test_unit_sprites import CONST as SPRITE_CONST

INTEGER = 0.0  # a literal run index: every wall in the file stores it, so the file is integer-encoded
RUN_Y = 40


def _walls(scenario, owners_xs, rotation: float) -> list[Unit]:
    walls = []
    for player_id, x in owners_xs:
        wall = _place(scenario, player_id, RUN_WALL_CONST, x + 0.5, RUN_Y + 0.5)
        wall.rotation = rotation
        walls.append(wall)
    return walls


def _index(scenario, player_id: int, unit) -> int:
    return next(i for i, u in enumerate(scenario.unit_manager.units[player_id]) if u is unit)


def _drawn_shapes(scenario) -> dict[int, int]:
    """Every wall's drawn shape by id(unit): its override, else its stored index."""
    overrides = render_units.wall_variant_rotation_overrides(scenario)
    out = {}
    for player_id, units in enumerate(scenario.unit_manager.units):
        for i, unit in enumerate(units):
            if unit.unit_const == RUN_WALL_CONST:
                out[id(unit)] = unit_sprites.variant_index(overrides.get((player_id, i), unit.rotation), 5)
    return out


def _case(name: str, scenario, rotation: float):
    """(edit, unit_filter): `edit()` mutates the scenario and returns its batch."""
    unit_filter = UnitFilter()
    if name == "move_off_run":
        _w, middle, _e, _f = _walls(scenario, [(1, 39), (1, 40), (1, 41), (1, 42)], rotation)
        return (lambda: [_move_splice(scenario, 1, _index(scenario, 1, middle), middle, 40.5, 44.5)]), unit_filter
    if name == "move_onto_end":
        _walls(scenario, [(1, 39), (1, 40), (1, 41)], rotation)
        (lone,) = _walls(scenario, [(1, 20)], rotation)
        return (lambda: [_move_splice(scenario, 1, _index(scenario, 1, lone), lone, 42.5, RUN_Y + 0.5)]), unit_filter
    if name == "place_beside":
        _walls(scenario, [(1, 39), (1, 40), (1, 41)], rotation)

        def place():
            (added,) = _walls(scenario, [(1, 42)], rotation)
            return [_add_splice(scenario, 1, added)]
        return place, unit_filter
    if name == "remove_middle":
        _w, middle, _e, _f = _walls(scenario, [(1, 39), (1, 40), (1, 41), (1, 42)], rotation)
        return (lambda: [_delete_splice(scenario, 1, _index(scenario, 1, middle), middle)]), unit_filter
    if name == "gate_move":
        gate = _place(scenario, 1, GATE_CONST, 37.0, RUN_Y + 0.5)  # footprint x 35..38
        _walls(scenario, [(1, 39), (1, 40)], rotation)

        def gate_move():
            batch = [_move_splice(scenario, 1, _index(scenario, 1, gate), gate, 37.0, 30.5)]
            assert _splice_overrides(scenario, batch) == {}, "the overrides Decision is not under test"
            return batch
        return gate_move, unit_filter
    if name == "gate_place":
        _walls(scenario, [(1, 39), (1, 40)], rotation)
        return (lambda: [_add_splice(scenario, 1, _place(scenario, 1, GATE_CONST, 37.0, RUN_Y + 0.5))]), unit_filter
    if name == "other_player":
        walls = _walls(scenario, [(2, 39), (1, 40), (2, 41), (2, 42)], rotation)
        middle = walls[1]
        return (lambda: [_move_splice(scenario, 1, _index(scenario, 1, middle), middle, 40.5, 44.5)]), unit_filter
    assert name == "filtered"
    walls = _walls(scenario, [(2, 39), (1, 40), (1, 41), (1, 42)], rotation)
    middle = walls[1]
    unit_filter = UnitFilter(players=frozenset({0, 1}))
    return (lambda: [_move_splice(scenario, 1, _index(scenario, 1, middle), middle, 40.5, 44.5)]), unit_filter


CASES = ["move_off_run", "move_onto_end", "place_beside", "remove_middle", "gate_move", "gate_place",
         "other_player", "filtered"]


@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("rotation", [RUN_WALL_RADIAN, INTEGER], ids=["radian", "integer"])
@pytest.mark.parametrize("name", CASES)
@pytest.mark.quick_keep(name="move_off_run", rotation=RUN_WALL_RADIAN, sprites=False)
@pytest.mark.quick_keep(name="filtered", rotation=INTEGER, sprites=True)
def test_a_flat_wall_or_gate_edit_splices_and_reshapes_its_neighbours(name, rotation, sprites, run_wall_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    edit, unit_filter = _case(name, scenario, rotation)
    cache = _flat_cache(scenario, sprites=sprites, unit_filter=unit_filter)
    before = _drawn_shapes(scenario)
    counts = _flat_counts(monkeypatch)

    batch = edit()
    edited = {id(s.unit) for s in batch}
    after = _drawn_shapes(scenario)
    assert any(before[k] != after[k] for k in before.keys() & after.keys() if k not in edited), (
        "no stationary wall changed shape, so there is nothing to re-resolve"
    )
    assert render_units.walls_file_is_radian(scenario) == (rotation != INTEGER), "the file's encoding is not under test"
    assert cache._flat_splice_eligible(batch), "fixture is not testing the splice path"
    _apply_batch(cache, batch)

    _flat_renders(cache)
    assert counts == {"rows": 0, "icons": 0}, "the splice path rebuilt a whole walk"
    _assert_flat_matches_fresh(cache, scenario, sprites, unit_filter)


def test_a_flat_radian_verdict_flip_stays_wholesale(run_wall_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _walls(scenario, [(1, 39), (1, 40), (1, 41)], INTEGER)
    cache = _flat_cache(scenario, sprites=True)
    counts = _flat_counts(monkeypatch)

    (added,) = _walls(scenario, [(1, 42)], RUN_WALL_RADIAN)
    cache.invalidate_units([_add_splice(scenario, 1, added)])
    cache.invalidate_region((0, 0, *cache.canvas_dims(0)))

    _flat_renders(cache)
    assert counts["rows"] >= 1, "a verdict flip should have rebuilt the rows"
    _assert_flat_matches_fresh(cache, scenario, True)


# --- T2: mid-list insertion -------------------------------------------------


def _restore(scenario, player_id: int, index: int, unit) -> UnitSplice:
    """restore()'s shape: the unit back at `index` in its list."""
    scenario.unit_manager.units[player_id].insert(index, unit)
    scenario.unit_gen += 1
    return UnitSplice(player_id, index, unit, None, _own_tile(unit), (), _occupied(scenario, unit))


def _gaia_row(scenario, const: int, xs) -> list[Unit]:
    return [_place(scenario, 0, const, x + 0.5, 40.5) for x in xs]


def _detach(scenario, player_id: int, *units) -> None:
    lst = scenario.unit_manager.units[player_id]
    for unit in units:
        del lst[_index(scenario, player_id, unit)]
    scenario.unit_gen += 1


def _insertion_case(name: str, scenario, const: int):
    """(cache unit filter, edit) for a cache built after the units are detached.
    GAIA's list is emptied first, so each restore goes back at its original index."""
    scenario.unit_manager.units[0].clear()
    if name == "index_0":
        a, _b = _gaia_row(scenario, const, (20, 24))
        _detach(scenario, 0, a)
        return UnitFilter(), lambda: [_restore(scenario, 0, 0, a)]
    if name == "two_apart":
        a, _b, c, _d = _gaia_row(scenario, const, (14, 18, 22, 26))
        _detach(scenario, 0, a, c)
        return UnitFilter(), lambda: [_restore(scenario, 0, 0, a), _restore(scenario, 0, 2, c)]
    if name == "same_next_row_reversed":
        a, b, _c = _gaia_row(scenario, const, (14, 18, 22))
        _detach(scenario, 0, a, b)

        def edit():
            first, second = _restore(scenario, 0, 0, a), _restore(scenario, 0, 1, b)
            return [second, first]
        return UnitFilter(), edit
    if name == "filtered_between":
        a = _gaia_row(scenario, const, (14,))[0]
        _place(scenario, 0, WALL_CONST, 18.5, 30.5)  # hidden by the filter: no row
        _gaia_row(scenario, const, (26,))
        _detach(scenario, 0, a)
        return UnitFilter(show_walls=False), lambda: [_restore(scenario, 0, 0, a)]
    assert name == "two_players"
    # Player 1's tail and player 2's head share one row position, and player 2's
    # list index is the lower: (position, list index) alone would put it first.
    units = scenario.unit_manager.units
    tail = _place(scenario, 1, const, 14.5, 34.5)
    tail_index = _index(scenario, 1, tail)
    head = units[2][0]
    _detach(scenario, 1, tail)
    _detach(scenario, 2, head)
    return UnitFilter(), lambda: [_restore(scenario, 2, 0, head), _restore(scenario, 1, tail_index, tail)]


@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("name", ["index_0", "two_apart", "same_next_row_reversed", "filtered_between", "two_players"])
@pytest.mark.quick_keep(name="index_0", sprites=False)
@pytest.mark.quick_keep(name="two_players", sprites=True)
def test_a_flat_mid_list_restore_splices(name, sprites, request, monkeypatch):
    if sprites:
        request.getfixturevalue("sprite_install")
    const = SPRITE_CONST if sprites else MILL_CONST
    scenario = _flat_scenario(const)
    unit_filter, edit = _insertion_case(name, scenario, const)
    cache = _flat_cache(scenario, sprites=sprites, unit_filter=unit_filter)
    counts = _flat_counts(monkeypatch)

    batch = edit()
    assert cache._flat_splice_eligible(batch), "fixture is not testing the splice path"
    _apply_batch(cache, batch)

    _flat_renders(cache)
    assert counts == {"rows": 0, "icons": 0}, "the splice path rebuilt a whole walk"
    _assert_flat_matches_fresh(cache, scenario, sprites, unit_filter)


def test_a_stale_index_that_is_not_a_tail_add_is_refused(monkeypatch):
    scenario = _flat_scenario(MILL_CONST)
    a, _b = _gaia_row(scenario, MILL_CONST, (20, 24))
    _detach(scenario, 0, a)
    cache = _flat_cache(scenario)
    counts = _flat_counts(monkeypatch)

    splice = _restore(scenario, 0, 0, a)
    batch = [UnitSplice(0, 1, a, None, splice.new_own_tile, (), splice.new_tiles)]
    assert not cache._flat_splice_eligible(batch)
    _apply_batch(cache, batch)

    _flat_renders(cache)
    assert counts["rows"] >= 1, "a refused insertion should have rebuilt the rows"
    _assert_flat_matches_fresh(cache, scenario, False)


@pytest.mark.parametrize("stale", [-1, 1])
def test_a_wall_tail_add_with_a_stale_index_resolves_its_tail_slot(stale, run_wall_install, monkeypatch):  # noqa: F811
    """-1 would wrap onto the tail without the bounds test; 1 names the run's
    middle wall, which holds no override, so its key would draw the stored
    index where the added end draws the tower. Either way the tail rule places
    it and its override key is its tail slot."""
    scenario = _scenario()
    _walls(scenario, [(1, 39), (1, 40), (1, 41)], INTEGER)
    cache = _flat_cache(scenario, sprites=True)
    counts = _flat_counts(monkeypatch)

    (added,) = _walls(scenario, [(1, 42)], INTEGER)
    real = _add_splice(scenario, 1, added)
    batch = [UnitSplice(1, stale, added, None, real.new_own_tile, (), real.new_tiles)]
    assert cache._flat_splice_eligible(batch)
    _apply_batch(cache, batch)

    _flat_renders(cache)
    assert counts == {"rows": 0, "icons": 0}
    _assert_flat_matches_fresh(cache, scenario, True)


def test_a_wall_move_with_a_stale_index_is_refused(run_wall_install, monkeypatch):  # noqa: F811
    """A moved wall's index is its override key, so one that names another unit can't splice."""
    scenario = _scenario()
    _w, middle, _e, _f = _walls(scenario, [(1, 39), (1, 40), (1, 41), (1, 42)], INTEGER)
    cache = _flat_cache(scenario, sprites=True)
    counts = _flat_counts(monkeypatch)

    real = _move_splice(scenario, 1, _index(scenario, 1, middle), middle, 40.5, 44.5)
    batch = [UnitSplice(1, real.index + 1, middle, real.old_own_tile, real.new_own_tile, real.old_tiles, real.new_tiles)]
    assert not cache._flat_splice_eligible(batch)
    _apply_batch(cache, batch)

    _flat_renders(cache)
    assert counts["rows"] >= 1, "a refused move should have rebuilt the rows"
    _assert_flat_matches_fresh(cache, scenario, True)
