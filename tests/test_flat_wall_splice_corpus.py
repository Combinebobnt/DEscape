"""Corpus-tier probe of top-down Flat's row splice for wall and gate edits
and for undo's mid-list restore (TASK-576), modelled on
test_membership_splice_corpus.py: on real files with real sprites, three
levels resident, each round's edit goes through UnitEditModel and is spliced,
then every level's draws and icon keys and the edit's neighbourhood pixels are
compared with a fresh cache.

Rounds: a wall Move, a wall Place beside a wall, a wall Delete with its GH #340
rewrites, a gate Move where the file has one, a GAIA Delete's restore, and an
Eraser-shaped removal of a wall run inside a mutate-now window (a level built
from the live lists before the splice). A round may fall back only for a wall
radian verdict flip. C2_ElCid_coop_1 is radian-encoded, where every neighbour
re-derives, and must reshape one.

Needs AOE2DE_INSTALL_PATH, since conftest hides the configured install.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from test_convert_splice_corpus import EXAMPLES, _footprint

from descape import asset_source, render_cache_splice, render_flat, render_units, unit_sprites, wall_run
from descape.edit_history import EditHistory
from descape.render_cache import FlatChunkCache
from descape.render_cache_splice import UnitSplice
from descape.render_paint import tile_pixels_for_map
from descape.scenario_io import load_map_and_units
from descape.unit_model import UnitEditModel
from testkit.render_family import set_render_global

FILES = (
    "F7_2_Dos Pilas (648).aoe2scenario",
    "old-allies-final-v2.aoe2scenario",
    "2_Joan_coop_1_v0_13.aoe2scenario",
    "C2_ElCid_coop_1_v0_16.aoe2scenario",
)
KINDS = ("wall-move", "wall-place", "wall-delete", "gate-move", "gaia-restore", "eraser")
ROUNDS = 2 * len(KINDS)
LEVELS = (-1, 0, 1)
VIEW_PX = 1024
PIXEL_PAD = 3  # tiles around the edit: a reshaped neighbour sits one tile out


def _cache(scenario) -> FlatChunkCache:
    mm = scenario.map_manager
    cache = FlatChunkCache(scenario, tile_pixels_for_map(mm.map_width, mm.map_height), sprites=True)
    for mip in LEVELS:
        cache.render_rect(0, 0, VIEW_PX, VIEW_PX, mip=mip)
    return cache


def _drawn(scenario) -> dict[int, int]:
    """Every rotation-variant wall's drawn shape by id(unit)."""
    overrides = render_units.wall_variant_rotation_overrides(scenario)
    return {
        id(u): unit_sprites.variant_index(overrides.get((p, i), u.rotation), 5)
        for p, units in enumerate(scenario.unit_manager.units)
        for i, u in enumerate(units)
        if unit_sprites.rotation_variant_eligible(u.unit_const)
    }


def _connector_tiles(scenario) -> set[tuple[int, int]]:
    mm = scenario.map_manager
    connectors = unit_sprites.wall_connector_consts()
    return {
        t for per in scenario.unit_manager.units for u in per if u.unit_const in connectors
        for t in render_units.unit_occupied_tiles(u, mm.map_width, mm.map_height) or ()
    }


def _walls_with_neighbours(scenario) -> list[tuple[int, int, object]]:
    tiles = _connector_tiles(scenario)
    return [
        (p, i, u) for p, per in enumerate(scenario.unit_manager.units) for i, u in enumerate(per)
        if unit_sprites.rotation_variant_eligible(u.unit_const)
        and unit_sprites.neighbour_mask(int(u.x), int(u.y), tiles)
    ]


def _move(scenario, model, p, i, unit, dx, dy) -> list[UnitSplice]:
    old_own, old_tiles = _footprint(scenario, unit)
    model.set_position(unit, unit.x + dx, unit.y + dy, unit.z)
    new_own, new_tiles = _footprint(scenario, unit)
    return [UnitSplice(p, i, unit, old_own, new_own, old_tiles or (), new_tiles or ())]


def _removal(scenario, p, i, unit) -> UnitSplice:
    own, tiles = _footprint(scenario, unit)
    return UnitSplice(p, i, unit, own, None, tiles or (), ())


def _wall_delete(scenario, model, p, i, unit) -> list[UnitSplice]:
    """_remove_units()' single Delete with its GH #340 rewrites."""
    mm = scenario.map_manager
    rewrites = wall_run.scenario_removal_rewrites(scenario, mm.map_width, mm.map_height, [unit])
    splices = [_removal(scenario, p, i, unit)]
    model.remove(unit)
    wall_run.apply_rewrites(model, rewrites)
    own_index = render_units.unit_own_tile_index(scenario)
    for _p, wall, _v in rewrites:
        own, tiles = _footprint(scenario, wall)
        wp, wi = render_cache_splice._locate(own_index, wall)
        splices.append(UnitSplice(wp, wi, wall, own, own, tiles or (), tiles or ()))
    return splices


def _assert_matches_fresh(cache, scenario, splices, tag: str) -> None:
    fresh = _cache(scenario)
    assert np.array_equal(cache._row_uid, fresh._row_uid), f"{tag}: row order"
    tiles = {t for s in splices for t in (*s.old_tiles, *s.new_tiles)}
    xs, ys = [x for x, _ in tiles], [y for _, y in tiles]
    mm = scenario.map_manager
    x0, y0 = max(0, min(xs) - PIXEL_PAD), max(0, min(ys) - PIXEL_PAD)
    x1, y1 = min(mm.map_width, max(xs) + PIXEL_PAD + 1), min(mm.map_height, max(ys) + PIXEL_PAD + 1)
    for mip in LEVELS:
        got_draws, want_draws = cache._level_unit_draws(mip), fresh._level_unit_draws(mip)
        assert all(np.array_equal(a, b) for a, b in zip(got_draws, want_draws, strict=True)), f"{tag}: mip {mip} draws"
        assert sorted(cache._level_icon_layers[mip]) == sorted(fresh._level_icon_layers[mip]), f"{tag}: mip {mip} icon keys"
        tp = cache.mip_tile_px(mip)
        rect = (x0 * tp, y0 * tp, x1 * tp, y1 * tp)
        assert np.array_equal(cache.render_rect(*rect, mip=mip), fresh.render_rect(*rect, mip=mip)), (
            f"{tag}: mip {mip} pixels around the edit"
        )


@pytest.mark.corpus
@pytest.mark.parametrize("name", FILES)
def test_flat_wall_gate_and_restore_rounds_splice_exactly_like_a_fresh_cache(name, monkeypatch):
    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH (conftest hides config.yaml)")
    path = EXAMPLES / name
    if not path.exists():
        pytest.skip(f"{name} is not in examples/")
    scenario = load_map_and_units(path)
    rng = random.Random(f"flat-wall-{name}")
    cache = _cache(scenario)
    model = UnitEditModel(scenario)
    history = EditHistory()
    walks = []
    real_rows = render_flat._flat_unit_base_rows
    set_render_global(monkeypatch, "_flat_unit_base_rows", lambda *a, **k: (walks.append(1), real_rows(*a, **k))[1])
    stats = dict.fromkeys(KINDS, 0) | {"flip": 0, "reshaped": 0}
    players = list(range(len(scenario.unit_manager.units)))
    gates = set(unit_sprites.wall_connector_consts()) - {
        u.unit_const for per in scenario.unit_manager.units for u in per if unit_sprites.rotation_variant_eligible(u.unit_const)
    }

    for r in range(ROUNDS):
        kind = KINDS[r % len(KINDS)]
        walls = _walls_with_neighbours(scenario)
        assert walls, f"{name} has no wall with a neighbour"
        p, i, wall = rng.choice(walls)
        radian_before = render_units.walls_file_is_radian(scenario)
        drawn_before = _drawn(scenario)
        model.begin_unit_edit(players, fields_only=kind in ("wall-move", "gate-move"))
        if kind == "wall-move":
            splices = _move(scenario, model, p, i, wall, *rng.choice([(1, 0), (0, 1), (2, 2), (-1, 1)]))
        elif kind == "wall-place":
            added = model.add(p, wall.unit_const, wall.x + rng.choice((-1, 1)), wall.y + rng.choice((-1, 1)),
                              wall.z, rotation=wall.rotation)
            own, tiles = _footprint(scenario, added)
            splices = [UnitSplice(p, len(scenario.unit_manager.units[p]) - 1, added, None, own, (), tiles or ())]
        elif kind == "wall-delete":
            splices = _wall_delete(scenario, model, p, i, wall)
        elif kind == "gate-move":
            found = [(gp, gi, u) for gp, per in enumerate(scenario.unit_manager.units)
                     for gi, u in enumerate(per) if u.unit_const in gates]
            splices = _move(scenario, model, *rng.choice(found), *rng.choice([(1, 0), (0, 1)])) if found else []
        elif kind == "gaia-restore":
            gaia = scenario.unit_manager.units[0]
            gi = rng.randrange(len(gaia) - 1)
            unit = gaia[gi]
            removal = [_removal(scenario, 0, gi, unit)]
            model.remove(unit)
            record = model.commit_unit_edit(f"probe delete {r}", history)
            cache.invalidate_units(removal)
            model.restore(record.before)
            own, tiles = _footprint(scenario, unit)
            assert gaia[gi] is unit
            splices = [UnitSplice(0, gi, unit, None, own, (), tiles or ())]
        else:
            # The Eraser's window: a level built from the live lists before the splice.
            cache._level_draws.pop(1, None)
            cache._level_icon_layers.pop(1, None)
            tiles = {(int(wall.x) + dx, int(wall.y) + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
            run = [(rp, ri, u) for rp, per in enumerate(scenario.unit_manager.units) for ri, u in enumerate(per)
                   if u.unit_const in unit_sprites.wall_connector_consts() and (int(u.x), int(u.y)) in tiles]
            splices = [_removal(scenario, rp, ri, u) for rp, ri, u in run]
            model.remove_many([u for _rp, _ri, u in run])
            cache.render_rect(0, 0, VIEW_PX, VIEW_PX, mip=1)
            assert ("icons", 1) in cache._window_built, f"round {r}: level 1 was not built inside the window"
        if kind != "gaia-restore":
            model.commit_unit_edit(f"probe {kind} {r}", history)
        if not splices:
            continue
        tag = f"round {r} {kind}: {len(splices)} splices"
        flips = render_units.walls_file_is_radian(scenario) != radian_before
        drawn_after = _drawn(scenario)
        edited = {id(s.unit) for s in splices}
        stats["reshaped"] += any(
            drawn_before[k] != drawn_after[k] for k in drawn_before.keys() & drawn_after.keys() if k not in edited
        )
        walks.clear()
        cache.invalidate_units(splices)
        cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
        if walks:
            assert flips, f"{tag}: fell back without a verdict flip"
            stats["flip"] += 1
            for mip in LEVELS:
                cache.render_rect(0, 0, VIEW_PX, VIEW_PX, mip=mip)
        else:
            stats[kind] += 1
        if kind == "eraser":
            assert 1 not in cache._level_icon_layers, f"{tag}: the window-built level survived the splice"
            cache.render_rect(0, 0, VIEW_PX, VIEW_PX, mip=1)  # it rebuilds lazily from the spliced lists
        _assert_matches_fresh(cache, scenario, splices, tag)

    print(f"{name}: {stats}")
    for kind in ("wall-move", "wall-place", "wall-delete", "gaia-restore", "eraser"):
        assert stats[kind], f"no {kind} round spliced: {stats}"
    if name.startswith("C2_ElCid"):
        assert stats["reshaped"], f"no round reshaped a stationary wall in the radian file: {stats}"
