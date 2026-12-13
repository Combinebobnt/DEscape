"""Corpus-tier probe of the Stepped/Sloped membership component splice
(unit-edit component splice plan, Step 1): random Draw-shaped and group-Move
batches through UnitEditModel on real files with real sprites, each spliced,
then compared for exact equality with a fresh cache, the Convert corpus
probe's checks (test_convert_splice_corpus._assert_matches_fresh) plus the
pixels of the batch's neighbourhood.

A Draw round removes the GAIA trees in a brush-5 window seeded on a tile two
units share, and rolls new trees onto window tiles, some of them holding
other units. A Move round shifts one player's units in a window by a small
delta, as _move_units() does. A wall Move round does the same around a wall
with an orthogonal connector neighbour, so the batch holds a moved wall and
its reshaped neighbours join the component (group-move-wall plan, Step 2).
A wall Place round adds one wall beside a player's wall, a wall Delete round
removes one, each with the walls it reshapes as same-tile splices (TASK-031.44).
C2_ElCid_coop_1 is radian-encoded, the only kind of file where a neighbour
re-derives at all; the other three are integer-only. A round may fall back to
the wholesale path only for an over-cap component.

Needs AOE2DE_INSTALL_PATH, since conftest hides the configured install.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from test_convert_splice_corpus import (
    EXAMPLES,
    _assert_matches_fresh,
    _footprint,
    _level_state,
    _make_cache,
    _mips,
    _pack_state,
)

from descape import (
    asset_source,
    composite_backend,
    iso_geometry,
    render_cache_splice,
    render_units,
    terrain_units,
    unit_sprites,
    wall_run,
)
from descape.edit_history import EditHistory
from descape.render_cache_splice import UnitSplice
from descape.scenario_io import load_map_and_units
from descape.unit_filter import UnitFilter
from descape.unit_model import UnitEditModel
from testkit.render_family import set_render_global

FILES = (
    "F7_2_Dos Pilas (648).aoe2scenario",
    "old-allies-final-v2.aoe2scenario",
    "2_Joan_coop_1_v0_13.aoe2scenario",
    "C2_ElCid_coop_1_v0_16.aoe2scenario",
)
ROUNDS = 10
KINDS = ("draw", "move", "wall-move", "wall-place", "wall-delete")
BRUSH = 5
PIXEL_PAD_TILES = 12
PIXEL_PAD_UP = 1024
TREES = sorted(terrain_units.TREE_CONSTS)


def _shared_seed(rng, scenario, units_by_tile):
    """A tile holding two or more visible units, as (x, y)."""
    shared = sorted(t for t, bucket in units_by_tile.items() if len(bucket) > 1)
    return rng.choice(shared)


def _window(scenario, cx: int, cy: int) -> list[tuple[int, int]]:
    mm = scenario.map_manager
    half = BRUSH // 2
    return [
        (x, y)
        for x in range(cx - half, cx + half + 1)
        for y in range(cy - half, cy + half + 1)
        if 0 <= x < mm.map_width and 0 <= y < mm.map_height
    ]


def _draw_round(rng, scenario, model, units_by_tile) -> list[UnitSplice]:
    """_apply_terrain_unit_plan()'s shape: remove_many, then add_many appended."""
    tiles = _window(scenario, *_shared_seed(rng, scenario, units_by_tile))
    window = set(tiles)
    gaia = scenario.unit_manager.units[0]
    removes = [u for u in gaia if u.unit_const in terrain_units.TREE_CONSTS and (int(u.x), int(u.y)) in window]
    position = {id(u): i for i, u in enumerate(gaia)}
    splices = []
    for unit in removes:
        own, occ = _footprint(scenario, unit)
        splices.append(UnitSplice(0, position[id(unit)], unit, own, None, occ or (), ()))
    adds = [
        terrain_units.UnitAddSpec(x + 0.5, y + 0.5, rng.choice(TREES), 0.0, 0)
        for x, y in rng.sample(tiles, min(len(tiles), 8))
    ]
    model.remove_many(removes)
    added = model.add_many(0, adds)
    base = len(gaia) - len(added)
    for offset, unit in enumerate(added):
        own, occ = _footprint(scenario, unit)
        splices.append(UnitSplice(0, base + offset, unit, None, own, (), occ or ()))
    return splices


def _wall_seed(rng, scenario, units_by_tile):
    """A non-GAIA rotation-variant wall with an orthogonal connector
    neighbour, as its (x, y); a shared tile if the file has none."""
    mm = scenario.map_manager
    units = scenario.unit_manager.units
    connectors = unit_sprites.wall_connector_consts()
    tiles = {
        t for per in units for u in per if u.unit_const in connectors
        for t in render_units.unit_occupied_tiles(u, mm.map_width, mm.map_height) or ()
    }
    seeds = sorted(
        (int(u.x), int(u.y)) for per in units[1:] for u in per
        if unit_sprites.rotation_variant_eligible(u.unit_const) and unit_sprites.neighbour_mask(int(u.x), int(u.y), tiles)
    )
    return rng.choice(seeds) if seeds else _shared_seed(rng, scenario, units_by_tile)


def _move_round(rng, scenario, model, units_by_tile, seed=_shared_seed) -> list[UnitSplice]:
    """_move_units()' shape: a player's units in a window, one delta, fields only."""
    units = scenario.unit_manager.units
    cx, cy = seed(rng, scenario, units_by_tile)
    window = set(_window(scenario, cx, cy))
    candidates = [
        (p, i, u) for p in range(1, len(units)) for i, u in enumerate(units[p])
        if (int(u.x), int(u.y)) in window and _footprint(scenario, u)[1]
    ]
    if not candidates:
        return []
    walls = [p for p, _i, u in candidates if seed is _wall_seed and unit_sprites.rotation_variant_eligible(u.unit_const)]
    player = walls[0] if walls else rng.choice(candidates)[0]
    dx, dy = rng.choice([(1, 0), (0, 1), (-1, 1), (2, 2), (-2, 1)])
    mm = scenario.map_manager
    splices = []
    for p, i, unit in candidates:
        if p != player or not (0 <= unit.x + dx < mm.map_width and 0 <= unit.y + dy < mm.map_height):
            continue
        old_own, old_tiles = _footprint(scenario, unit)
        model.set_position(unit, unit.x + dx, unit.y + dy, unit.z)
        new_own, new_tiles = _footprint(scenario, unit)
        splices.append(UnitSplice(p, i, unit, old_own, new_own, old_tiles or (), new_tiles or ()))
    return splices


def _seed_wall(rng, scenario, units_by_tile):
    """The non-GAIA rotation-variant wall _wall_seed() lands on, as (player_id, unit), or None."""
    x, y = _wall_seed(rng, scenario, units_by_tile)
    units = scenario.unit_manager.units
    return next(
        ((p, u) for p in range(1, len(units)) for u in units[p]
         if (int(u.x), int(u.y)) == (x, y) and unit_sprites.rotation_variant_eligible(u.unit_const)),
        None,
    )


def _membership_batch(scenario, removed, added, rewritten) -> list[UnitSplice]:
    """viewer_unit_edit._membership_splices()' shape: removals as built, adds
    in list order per player, then same-tile rewrites, at post-edit indices."""
    own_index = render_units.unit_own_tile_index(scenario)

    def splice(unit, add: bool) -> UnitSplice:
        player_id, index = render_cache_splice._locate(own_index, unit)
        own, occ = _footprint(scenario, unit)
        return UnitSplice(player_id, index, unit, None if add else own, own, () if add else occ or (), occ or ())

    adds = sorted((splice(u, True) for u in added), key=lambda s: (s.player_id, s.index))
    seen = {id(s.unit) for s in [*removed, *adds]}
    return [*removed, *adds, *(splice(u, False) for u in rewritten if id(u) not in seen)]


def _wall_place_round(rng, scenario, model, units_by_tile) -> list[UnitSplice]:
    """_commit_wall_run()'s one-tile click beside a wall: the add plus the walls it reshapes."""
    found = _seed_wall(rng, scenario, units_by_tile)
    if found is None:
        return []
    player, wall = found
    mm = scenario.map_manager
    tiles, walls = wall_run.wall_scene(scenario, mm.map_width, mm.map_height)
    free = [
        (int(wall.x) + dx, int(wall.y) + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        if (int(wall.x) + dx, int(wall.y) + dy) not in tiles
        and 0 <= int(wall.x) + dx < mm.map_width and 0 <= int(wall.y) + dy < mm.map_height
    ]
    if not free:
        return []
    plan = wall_run.plan_wall_run([rng.choice(free)], unit_const=wall.unit_const, existing_tiles=tiles, existing_walls=walls)
    added = wall_run.apply_wall_plan(model, player, plan)
    return _membership_batch(scenario, [], added, [u for _p, u, _v in plan.rewrites])


def _wall_delete_round(rng, scenario, model, units_by_tile) -> list[UnitSplice]:
    """_remove_units()' reshaping Delete of one wall (GH #340)."""
    found = _seed_wall(rng, scenario, units_by_tile)
    if found is None:
        return []
    player, wall = found
    mm = scenario.map_manager
    rewrites = wall_run.scenario_removal_rewrites(scenario, mm.map_width, mm.map_height, [wall])
    own, occ = _footprint(scenario, wall)
    removal = UnitSplice(player, -1, wall, own, None, occ or (), ())
    model.remove_many([wall])
    wall_run.apply_rewrites(model, rewrites)
    return _membership_batch(scenario, [removal], [], [u for _p, u, _v in rewrites])


def _assert_pixels_match(cache, style: str, scenario, unit_filter, splices, tag: str) -> None:
    """mip 0 around the batch against a fresh cache: the tiles' corners at
    elevation 0, padded generously for sprite reach and elevation."""
    tiles = render_cache_splice._splice_tiles(splices)
    corners = [
        iso_geometry.tile_screen_origin(x + dx, y + dy, 0, cache.proj)
        for x, y in tiles
        for dx in (-PIXEL_PAD_TILES, PIXEL_PAD_TILES)
        for dy in (-PIXEL_PAD_TILES, PIXEL_PAD_TILES)
    ]
    w, h = cache.canvas_dims(0)
    px0 = max(0, min(c[0] for c in corners))
    py0 = max(0, min(c[1] for c in corners) - PIXEL_PAD_UP)
    px1 = min(w, max(c[0] for c in corners) + cache.proj.tile_px)
    py1 = min(h, max(c[1] for c in corners) + cache.proj.tile_px)
    fresh = _make_cache(style, scenario, unit_filter)
    got = cache.render_rect(px0, py0, px1, py1, mip=0)
    want = fresh.render_rect(px0, py0, px1, py1, mip=0)
    assert np.array_equal(got, want), f"{tag}: mip 0 pixels around the batch"


@pytest.mark.corpus
@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("name", FILES)
def test_random_draw_and_move_batches_splice_exactly_like_a_fresh_cache(name, style, monkeypatch):
    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH (conftest hides config.yaml)")
    path = EXAMPLES / name
    if not path.exists():
        pytest.skip(f"{name} is not in examples/")
    scenario = load_map_and_units(path)
    rng = random.Random(f"membership-{name}-{style}")
    unit_filter = UnitFilter()
    cache = _make_cache(style, scenario, unit_filter)
    model = UnitEditModel(scenario)
    history = EditHistory()
    wholesale = []
    real_units_by_tile = render_units._units_by_tile
    set_render_global(monkeypatch, "_units_by_tile", lambda *a, **k: (wholesale.append(1), real_units_by_tile(*a, **k))[1])
    stats = {"batch": 0, "component": 0, "wholesale": 0, "wall": 0, "reshaped": 0, "wall-place": 0, "wall-delete": 0}

    for r in range(ROUNDS):
        kind = KINDS[r % len(KINDS)]
        shapes_before = dict(render_units.wall_variant_rotation_overrides(scenario))
        membership = kind in ("draw", "wall-place", "wall-delete")
        model.begin_unit_edit(list(range(len(scenario.unit_manager.units))), fields_only=not membership)
        if kind == "draw":
            splices = _draw_round(rng, scenario, model, cache.units_by_tile)
        elif kind in ("wall-place", "wall-delete"):
            round_ = _wall_place_round if kind == "wall-place" else _wall_delete_round
            splices = round_(rng, scenario, model, cache.units_by_tile)
            stats[kind] += bool(splices)
        else:
            seed = _wall_seed if kind == "wall-move" else _shared_seed
            splices = _move_round(rng, scenario, model, cache.units_by_tile, seed)
        model.commit_unit_edit(f"probe {kind} {r}", history)
        if not splices:
            continue
        tag = f"round {r} {kind}: {len(splices)} splices"

        plan, reason = render_cache_splice._splice_plan_or_refusal(scenario, cache.units_by_tile, unit_filter, splices)
        if plan is None:
            assert reason == "cap" or reason.endswith("/component:cap"), f"{tag}: fell back for {reason}"
        elif any(unit_sprites.rotation_variant_eligible(s.unit.unit_const) for s in splices):
            stats["wall"] += 1
            moved = {(s.player_id, s.index) for s in splices}
            shapes = render_units.wall_variant_rotation_overrides(scenario)
            stats["reshaped"] += any(
                shapes.get(k) != shapes_before.get(k) for k in {*shapes, *shapes_before} if k not in moved
            )
        wholesale.clear()
        cache.invalidate_units(splices)
        cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
        if plan is None:
            stats["wholesale"] += 1
            for mip in _mips(cache):
                cache.render_rect(0, 0, 1024, 1024, mip=mip)
        else:
            assert not wholesale, f"{tag}: the splice path rebuilt units_by_tile wholesale"
            stats["batch" if plan is splices else "component"] += 1
        _assert_matches_fresh(cache, style, scenario, unit_filter, tag)
        if plan is not None and plan is not splices:
            _assert_pixels_match(cache, style, scenario, unit_filter, splices, tag)

    assert stats["component"], f"no round took the component path: {stats}"
    assert stats["wall"], f"no round spliced a moved wall: {stats}"
    has_walls = any(
        unit_sprites.rotation_variant_eligible(u.unit_const) for per in scenario.unit_manager.units[1:] for u in per
    )
    assert not has_walls or (stats["wall-place"] and stats["wall-delete"]), f"no wall Place or Delete round: {stats}"
    if name.startswith("C2_ElCid"):
        assert stats["reshaped"], f"no wall round reshaped a stationary wall in the radian file: {stats}"


# --- Past both caps, the visible level alone (TASK-031.61 c2x) ---------------

C2X_FILE = "old-allies-final-v2.aoe2scenario"
# A brush-9 strip of rows, a tree on every tile: 1,122 splices, a 1,266-unit plan.
C2X_TILES = [(x, y) for x in range(10, 110) for y in range(110, 119)]
C2X_SECOND = {"stepped": 1, "sloped": -1}


def _c2x_draw(rng, scenario, model, history):
    """_draw_round()'s shape over C2X_TILES. Returns (splices, record, removed, added)."""
    window = set(C2X_TILES)
    gaia = scenario.unit_manager.units[0]
    removes = [u for u in gaia if u.unit_const in terrain_units.TREE_CONSTS and (int(u.x), int(u.y)) in window]
    position = {id(u): i for i, u in enumerate(gaia)}
    model.begin_unit_edit(list(range(len(scenario.unit_manager.units))))
    splices = []
    for unit in removes:
        own, occ = _footprint(scenario, unit)
        splices.append(UnitSplice(0, position[id(unit)], unit, own, None, occ or (), ()))
    model.remove_many(removes)
    added = model.add_many(0, [terrain_units.UnitAddSpec(x + 0.5, y + 0.5, rng.choice(TREES), 0.0, 0) for x, y in C2X_TILES])
    base = len(gaia) - len(added)
    for offset, unit in enumerate(added):
        own, occ = _footprint(scenario, unit)
        splices.append(UnitSplice(0, base + offset, unit, None, own, (), occ or ()))
    record = model.commit_unit_edit("c2x draw", history)
    return splices, record, removes, added


def _c2x_undo(scenario, model, record, removed, added) -> list[UnitSplice]:
    """The undo's batch: the added trees leave from the tail, the removed ones
    come back at their old, mid-list indices."""
    gaia = scenario.unit_manager.units[0]
    position = {id(u): i for i, u in enumerate(gaia)}
    splices = []
    for unit in added:
        own, occ = _footprint(scenario, unit)
        splices.append(UnitSplice(0, position[id(unit)], unit, own, None, occ or (), ()))
    model.restore(record.before)
    position = {id(u): i for i, u in enumerate(gaia)}
    for unit in removed:
        own, occ = _footprint(scenario, unit)
        splices.append(UnitSplice(0, position[id(unit)], unit, None, own, (), occ or ()))
    return splices


def _assert_visible_matches_fresh(cache, style: str, scenario, tag: str) -> None:
    """Level 0 read as spliced (it must be current) and the second level read
    through _level(), each against a fresh cache: _assert_matches_fresh()'s
    state, plus level 0's pack."""
    keys: dict = {}
    second = C2X_SECOND[style]
    got = _level_state(cache, 0, True, keys)
    fresh = _make_cache(style, scenario, UnitFilter())
    for tile, bucket in cache.units_by_tile.items():
        want = [(id(u), c) for u, c in fresh.units_by_tile.get(tile, ())]
        assert [(id(u), c) for u, c in bucket] == want, f"{tag}: units_by_tile[{tile}] order"
    assert cache.units_by_tile.keys() == fresh.units_by_tile.keys(), f"{tag}: units_by_tile keys"
    assert got == _level_state(fresh, 0, False, keys), f"{tag}: mip 0"
    assert _level_state(cache, second, False, keys) == _level_state(fresh, second, False, keys), f"{tag}: mip {second}"
    if composite_backend.native is not None:
        pack = cache._unit_pack_of(0, create=False)
        assert pack is not None, f"{tag}: mip 0 lost its unit pack instead of refreshing it"
        assert _pack_state(pack, keys) == _pack_state(fresh._unit_pack_of(0, create=True), keys), f"{tag}: mip 0 pack"


@pytest.mark.corpus
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_draw_past_both_caps_and_its_undo_splice_the_visible_level_like_a_fresh_cache(style, monkeypatch):
    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH (conftest hides config.yaml)")
    path = EXAMPLES / C2X_FILE
    if not path.exists():
        pytest.skip(f"{C2X_FILE} is not in examples/")
    scenario = load_map_and_units(path)
    cache = _make_cache(style, scenario, UnitFilter())
    second = C2X_SECOND[style]
    cache.render_rect(0, 0, 1024, 1024, mip=second)
    model = UnitEditModel(scenario)
    wholesale = []
    real_units_by_tile = render_units._units_by_tile
    set_render_global(monkeypatch, "_units_by_tile", lambda *a, **k: (wholesale.append(1), real_units_by_tile(*a, **k))[1])

    splices, record, removed, added = _c2x_draw(random.Random(f"c2x-{style}"), scenario, model, EditHistory())
    for tag in ("draw", "undo"):
        batch = splices if tag == "draw" else _c2x_undo(scenario, model, record, removed, added)
        assert len(batch) > render_cache_splice.UNIT_SPLICE_MAX_UNITS, f"{tag}: {len(batch)} splices, inside the cap"
        plan, why = render_cache_splice._splice_plan_or_refusal(
            scenario, cache.units_by_tile, cache.unit_filter, batch,
            cap=render_cache_splice.VISIBLE_SPLICE_MAX_UNITS, component_cap=render_cache_splice.VISIBLE_SPLICE_MAX_UNITS,
        )
        assert plan is not None, f"{tag}: the wide plan refused it: {why}"
        wholesale.clear()
        cache.invalidate_units(batch, cap_levels=(0,))
        cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
        assert not wholesale, f"{tag}: rebuilt units_by_tile wholesale"
        assert cache._levels[0].gen == cache._source_gen, f"{tag}: level 0 did not take the visible splice"
        assert cache._levels[second].gen != cache._source_gen, f"{tag}: the second level was spliced too"
        _assert_visible_matches_fresh(cache, style, scenario, f"{tag} ({len(plan)}-unit plan)")
