"""Incremental level warm -- the sliced walks and the QTimer driver behind
them (maintainer plan 2026-09-04).

**The regression risk this file exists for is Step 1, not the driver.**
`sprite_draws_by_anchor` and `_flat_icon_layer` were each split into a
resumable generator plus a thin drain, so that a warm can advance a few
milliseconds at a time. A split that changes iteration ORDER (rather than
output) is invisible to every existing test and silently wrong in exactly one
place: `farm_by_tile`'s documented "later unit wins on overlap" semantics.
Hence the equality checks below compare the sliced walk against the whole one
on a fixture that deliberately contains overlapping farms.

Comparison is STRUCTURAL, never `==` on the layer itself: `SpriteLayer` is a
plain dataclass whose `by_anchor` holds `SpriteDraw`s wrapping numpy arrays,
so `==` either raises "truth value of an array is ambiguous" or passes only
by LRU object identity -- i.e. it would go green for the wrong reason.

Synthetic bytes and a tmp install for the default tier, matching the suite's
standing posture; the corpus-marked checks re-run the same equality on real
files, where the unit mix is one nobody wrote a fixture for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from test_native_composite import native_kernel  # noqa: F401 -- a fixture

from descape import (
    asset_source,
    composite_backend,
    level_warm,
    render_bbox,
    render_flat,
    render_iso,
    render_paint,
    render_sloped,
    render_sprites,
    unit_sprites,
)
from descape.scenario_io import load_map_and_units
from descape.terrain_palette import PLAYER_COLORS
from testkit.render_family import render_cache_global, render_global, set_render_cache_global, set_render_global

from test_unit_sprites import CONST, FILE_NAME, build_sld

MAP_W = MAP_H = 12
# A farm-family const with a real foundation_terrain_id and no sprite, so it
# takes sprite_draws_by_anchor's farm branch rather than its sprite branch --
# see tests/test_farm_terrain.py, which pins this same table.
FARM_CONST = 50


@dataclass
class Tile:
    x: int
    y: int
    elevation: int
    terrain_id: int = 0
    layer: int = -1


@dataclass
class Unit:
    x: float
    y: float
    unit_const: int
    rotation: float = 0.0


class _MapManager:
    def __init__(self, tiles):
        self.map_width, self.map_height = MAP_W, MAP_H
        self.terrain = tiles
        self._by_xy = {(t.x, t.y): t for t in tiles}

    def get_tile(self, x, y):
        return self._by_xy[(x, y)]


class _UnitManager:
    def __init__(self, units_by_player):
        self.units = units_by_player


class _Scenario:
    """tests/test_sprite_chunks.py's duck-type, kept as its own copy for the
    reason that module already records."""

    def __init__(self, tiles, units_by_player):
        self.map_manager = _MapManager(tiles)
        self.unit_manager = _UnitManager(units_by_player)
        self.player_colors = tuple(PLAYER_COLORS)
        self.team_indices = tuple(range(len(PLAYER_COLORS)))


def _scenario(units_by_player):
    tiles = [Tile(x, y, 0) for y in range(MAP_H) for x in range(MAP_W)]
    return _Scenario(tiles, units_by_player)


@pytest.fixture
def sprite_install(tmp_path, monkeypatch):
    """tests/test_sprite_chunks.py's fixture -- one synthetic sprite big
    enough to reach past its own tile."""
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(4, canvas=4 * unit_sprites.NATIVE_TILE_W))
    monkeypatch.setattr(
        unit_sprites, "graphic_map",
        lambda: {CONST: {"graphic_id": 1, "file_name": FILE_NAME, "angle_count": 4,
                         "mirroring_mode": 6, "frame_count": 1}},
    )
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


@pytest.fixture
def mixed_scenario():
    """Sprites, overlapping farms, an off-map unit and two players -- one of
    each branch the per-unit body can take, so a slice boundary landing on any
    of them is covered.

    The two farms at (2,2) and (3,3) OVERLAP (3x3 footprints), which is what
    makes farm_by_tile's later-wins rule observable at all: on a
    non-overlapping fixture an order-reversing split still produces an
    identical dict."""
    return _scenario([
        [Unit(2.5, 2.5, FARM_CONST), Unit(3.5, 3.5, FARM_CONST)],       # GAIA
        [Unit(6.5, 6.5, CONST), Unit(8.5, 4.5, CONST, rotation=1.5)],   # player 1
        [Unit(-40.0, -40.0, CONST), Unit(9.5, 9.5, CONST)],             # player 2
    ])


def _elevations_and_proj(scn):
    """render_terrain_iso_with_proj's own two outputs -- the same pair the
    live IsoChunkCache feeds sprite_draws_by_anchor, rather than a
    hand-built projection that could drift from it."""
    _img, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    return elevations, proj


def _draw_key(draw):
    """A SpriteDraw as comparable plain data -- pixels included, so this can't
    pass by object identity out of unit_sprites' own LRU."""
    return (draw.rgba.shape, draw.rgba.tobytes(), draw.hotspot_x, draw.hotspot_y)


def _layer_key(layer):
    return (
        {
            anchor: [(_draw_key(render_sprites.unpack(draw)), px, py, rise, order) for draw, px, py, rise, order in slot]
            for anchor, slot in layer.by_anchor.items()
        },
        layer.bboxes,
        layer.skip_ids,
        layer.farm_by_tile,
    )


def _icons_key(icons_and_rows):
    icons, rows = icons_and_rows
    return ({row: _draw_key(draw) for row, draw in icons.items()}, rows)


def _step_all(gen):
    """Drives a sliced walk one yield at a time, the way LevelWarmer's budget
    loop does, and returns (payload, yields)."""
    yields = 0
    while True:
        try:
            next(gen)
        except StopIteration as done:
            return done.value, yields
        yields += 1


# --- Step 1: the sliced walks must equal the whole ones --------------------


def test_sliced_sprite_walk_equals_the_whole_one(sprite_install, mixed_scenario) -> None:
    elevations, proj = _elevations_and_proj(mixed_scenario)
    whole = render_sprites.sprite_draws_by_anchor(mixed_scenario, proj, elevations)
    sliced, _ = _step_all(render_sprites.sprite_draws_by_anchor_sliced(mixed_scenario, proj, elevations))

    assert whole.by_anchor, "vacuous: the fixture resolved no sprites at all"
    assert whole.farm_by_tile, "vacuous: the fixture resolved no farm overrides"
    assert _layer_key(sliced) == _layer_key(whole)


def _freeze_steps(layer) -> int:
    """The walk's freeze-phase yields for `layer` (TASK-031.106): one per ANCHOR_FREEZE_SLICE keys."""
    return -(-len(layer.by_anchor) // render_global("ANCHOR_FREEZE_SLICE"))


def test_the_sprite_walk_yields_once_per_unit(sprite_install, mixed_scenario) -> None:
    """Granularity, not output: a yield placed after the filter/bounds
    `continue`s would still produce the right layer while letting a run of
    skipped units blow straight past the tick budget. The freeze phase adds
    one yield per ANCHOR_FREEZE_SLICE keys after the last unit."""
    elevations, proj = _elevations_and_proj(mixed_scenario)
    layer, yields = _step_all(render_sprites.sprite_draws_by_anchor_sliced(mixed_scenario, proj, elevations))
    assert layer.by_anchor, "vacuous: the fixture resolved no sprites"
    assert yields == sum(len(units) for units in mixed_scenario.unit_manager.units) + _freeze_steps(layer)


def test_the_sprite_walk_freezes_its_anchors_a_slice_per_step(sprite_install, mixed_scenario, monkeypatch) -> None:
    """TASK-031.106: with ANCHOR_FREEZE_SLICE = 1 every key is its own step,
    each after a FREEZE_STEP yield and after every unit's, and the layer
    comes back with every by_anchor value a tuple equal to the unsliced walk's."""
    elevations, proj = _elevations_and_proj(mixed_scenario)
    whole = render_sprites.sprite_draws_by_anchor(mixed_scenario, proj, elevations)
    set_render_global(monkeypatch, "ANCHOR_FREEZE_SLICE", 1)
    gen = render_sprites.sprite_draws_by_anchor_sliced(mixed_scenario, proj, elevations)
    values = []
    while True:
        try:
            values.append(next(gen))
        except StopIteration as done:
            layer = done.value
            break
    units = sum(len(units) for units in mixed_scenario.unit_manager.units)
    assert len(layer.by_anchor) > 1, "vacuous: one key cannot show a sliced freeze"
    assert len(values) == units + len(layer.by_anchor)
    assert all(v is render_sprites.FREEZE_STEP for v in values[units:])
    assert not any(v is render_sprites.FREEZE_STEP for v in values[:units])
    assert all(type(v) is tuple for v in layer.by_anchor.values())
    assert _layer_key(layer) == _layer_key(whole)


def test_a_slice_sentinel_names_its_step_and_never_reads_as_a_unit() -> None:
    """TASK-838 D5: a non-None yield that is not a sentinel is read as a unit
    (`unit.x`), so a sentinel Perf Trace can't name would raise there."""
    assert level_warm._step_name("view 0", None, render_sprites.CLOSURE_STEP) == "view 0 closure"
    assert level_warm._step_name("walk 1", None, render_sprites.FREEZE_STEP) == "walk 1 freeze"


def test_sliced_flat_icon_walk_equals_the_whole_one(sprite_install, mixed_scenario) -> None:
    whole = render_flat._flat_icon_layer(mixed_scenario, 32)
    sliced, yields = _step_all(render_flat._flat_icon_layer_sliced(mixed_scenario, 32))

    assert whole[0], "vacuous: the fixture resolved no icons at all"
    assert _icons_key(sliced) == _icons_key(whole)
    # The ROW COUNT is half the payload -- FlatChunkCache._level_icons asserts
    # on it, so a sliced walk that returned only the dict would disarm that
    # guard on the warm path alone.
    assert sliced[1] == whole[1]
    assert yields == sum(len(units) for units in mixed_scenario.unit_manager.units)


def test_a_partial_sprite_walk_yields_no_layer(sprite_install, mixed_scenario) -> None:
    """The payload rides StopIteration, never a yield, so there is no way for
    a caller to observe (and install) a half-built layer. Each yield is the
    unit about to be resolved (Perf Trace's `max step`), in walk order."""
    elevations, proj = _elevations_and_proj(mixed_scenario)
    gen = render_sprites.sprite_draws_by_anchor_sliced(mixed_scenario, proj, elevations)
    units = [u for player_units in mixed_scenario.unit_manager.units for u in player_units]
    assert next(gen) is units[0]
    assert next(gen) is units[1]


# Stays corpus: needs an install, which the default tier hides.
@pytest.mark.corpus
def test_sliced_walks_equal_the_whole_ones_on_real_files(scenario_path) -> None:
    """The default-tier fixture above is three hand-written units; a real file
    is ~14k with a unit mix nobody designed for this test."""
    if asset_source.get_install_path() is None:
        pytest.skip(
            "no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH to one. The configured "
            "config.yaml install is deliberately hidden by conftest._isolated_settings."
        )
    scenario = load_map_and_units(scenario_path)
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    _img, elevations, proj = render_iso.render_terrain_iso_with_proj(scenario, with_sprites=True)

    whole = render_sprites.sprite_draws_by_anchor(scenario, proj, elevations)
    sliced, yields = _step_all(render_sprites.sprite_draws_by_anchor_sliced(scenario, proj, elevations))
    assert yields == sum(len(units) for units in scenario.unit_manager.units) + _freeze_steps(sliced)
    assert _layer_key(sliced) == _layer_key(whole)

    whole_icons = render_flat._flat_icon_layer(scenario, tile_px)
    sliced_icons, _ = _step_all(render_flat._flat_icon_layer_sliced(scenario, tile_px))
    assert _icons_key(sliced_icons) == _icons_key(whole_icons)


# --- Step 2: the driver installs, revalidates and cancels ------------------


def _iso_cache(scn):
    from descape.render_cache import IsoChunkCache

    tile_px = render_paint.tile_pixels_for_map(MAP_W, MAP_H)
    elevations, proj = render_iso.elevations_and_proj(scn)
    return IsoChunkCache(scn, elevations, proj, tile_px, sprites=True)


def _flat_cache(scn):
    from descape.render_cache import FlatChunkCache

    return FlatChunkCache(scn, render_paint.tile_pixels_for_map(MAP_W, MAP_H), sprites=True)


def _warm(cache, mips):
    """start() + run_to_completion(): the whole warm, synchronously, with no
    QApplication and no timer -- LevelWarmer._schedule() no-ops without one,
    which is what keeps these checks in the suite's usual shape."""
    warmer = level_warm.LevelWarmer()
    warmer.start(cache, mips)
    return warmer


def test_a_warm_installs_a_stepped_level(sprite_install, mixed_scenario) -> None:
    cache = _iso_cache(mixed_scenario)
    assert cache._levels[1].gen != cache._source_gen, "level 1 was already built -- vacuous"

    _warm(cache, [1]).run_to_completion()

    assert cache._levels[1].gen == cache._source_gen
    assert cache._levels[1].sprites is not None
    assert cache._levels[1].sprites.by_anchor, "installed an empty layer -- vacuous"
    assert cache._levels[1].building_bboxes is not None


def test_a_warm_installs_a_flat_icon_layer(sprite_install, mixed_scenario) -> None:
    cache = _flat_cache(mixed_scenario)
    assert 1 not in cache._level_icon_layers, "level 1 was already built -- vacuous"

    _warm(cache, [1]).run_to_completion()

    warmed = cache._level_icon_layers[1]
    assert warmed, "installed an empty icon layer -- vacuous"
    # The warm walk must take the cache's Farm Overlay value, as _level_icons() does (GH #150).
    assert cache.layers.farm_overlay and any(draw is render_flat.FLAT_DRAPED for draw in warmed.values())
    fresh = _flat_cache(mixed_scenario)._level_icons(1)
    assert {row: _draw_key(d) for row, d in warmed.items()} == {row: _draw_key(d) for row, d in fresh.items()}


def _leveled_cache(style: str, scn, sprites: bool):
    from descape.render_cache import IsoChunkCache, SlopedChunkCache

    tile_px = render_paint.tile_pixels_for_map(MAP_W, MAP_H)
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scn)
        return IsoChunkCache(scn, elevations, proj, tile_px, sprites=sprites)
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scn)
    return SlopedChunkCache(scn, elevations, corner_rise, proj, tile_px, sprites=sprites)


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_sprites_off_warm_installs_the_level_a_paint_would_build(style, mixed_scenario) -> None:
    """With sprites off a level is still its building bboxes and bystander
    grid. The early-out this replaces assumed that cost 3.9 ms
    (_building_bboxes_iso alone, measured on June in 2026-09); the TASK-031.26
    zoom pass measured the whole assembly at 13.5-31.2 ms dev on old-allies and
    11.5-37.3 on June, built inside the first paint at that level. The warm
    builds it instead, and notifies, so _queue_load_warm then warms the
    level's chunks too."""
    from test_bystander_grid_patch import grid_state

    cache = _leveled_cache(style, mixed_scenario, sprites=False)
    assert not cache.is_level_resident(1), "level 1 already resident -- vacuous"

    warmer = level_warm.LevelWarmer()
    assert warmer.start(cache, [1]) == {1}
    assert warmer.is_active
    warmer.run_to_completion()

    assert cache.is_level_resident(1)
    assert cache._levels[1].sprites is None
    assert cache.level_warm_job(1) is None
    fresh = _leveled_cache(style, mixed_scenario, sprites=False)
    fresh._level(1)
    assert cache._levels[1].building_bboxes, "no bboxes assembled -- vacuous"
    assert cache._levels[1].building_bboxes == fresh._levels[1].building_bboxes
    assert grid_state(fresh._levels[1].bystander_grid), "empty bystander grid -- vacuous"
    assert grid_state(cache._levels[1].bystander_grid) == grid_state(fresh._levels[1].bystander_grid)


def test_top_down_flat_queues_nothing_with_sprites_off(mixed_scenario) -> None:
    """Top-down Flat's warm is its icon walk alone, so with sprites off
    level_warm_job() says so and is_active stays False rather than a timer
    being scheduled to do nothing."""
    from descape.render_cache import FlatChunkCache

    flat = FlatChunkCache(mixed_scenario, render_paint.tile_pixels_for_map(MAP_W, MAP_H), sprites=False)

    assert flat.level_warm_job(1) is None
    assert not _warm(flat, [1]).is_active


def _sloped_cache(scn, headroom: bool = True):
    from descape import iso_geometry
    from descape.render_cache import SlopedChunkCache

    tile_px = render_paint.tile_pixels_for_map(MAP_W, MAP_H)
    if headroom:
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scn)
    else:
        elevations, proj = render_iso.elevations_and_proj(scn)
        corner_rise = iso_geometry.corner_rise_px(elevations, proj)
    return SlopedChunkCache(scn, elevations, corner_rise, proj, tile_px, sprites=True)


def test_a_warm_installs_a_sloped_finer_level(sprite_install, mixed_scenario) -> None:
    """test_a_warm_installs_a_stepped_level's Sloped twin: level 1 is on
    Sloped's ladder since TASK-146, recomputes its own corner_rise, and a warm
    installs it."""
    cache = _sloped_cache(mixed_scenario)
    assert cache._levels[1].gen != cache._source_gen, "level 1 was already built -- vacuous"

    _warm(cache, [1]).run_to_completion()

    lvl = cache._levels[1]
    assert lvl.gen == cache._source_gen and cache.level_warm_job(1) is None
    assert lvl.sprites is not None and lvl.sprites.by_anchor, "installed an empty layer -- vacuous"
    assert lvl.building_bboxes is not None
    assert lvl.heights is lvl.corner_rise is not cache.corner_rise


@pytest.mark.usefixtures("one_elev_step")
def test_sloped_warms_a_level_the_visible_one_left_unbuilt(sprite_install, mixed_scenario) -> None:
    """Sloped's ladder is Stepped's (TASK-031.60 coarser, TASK-146 finer), so
    a non-visible level has a warm job until it is built, and a warm installs
    it. Built from a headroom-0 Stepped proj, which must construct too: the
    ladder derives its corner headroom from proj rather than assuming one step."""
    cache = _sloped_cache(mixed_scenario, headroom=False)
    assert cache.proj.corner_headroom_px == 0
    assert cache.mip_levels() == _iso_cache(mixed_scenario).mip_levels()
    assert -1 in cache.mip_levels()
    assert cache.level_warm_job(0) is not None
    cache.render_rect(0, 0, 64, 64, mip=0)
    assert cache.level_warm_job(0) is None
    assert not cache.is_level_resident(-1)
    assert cache.level_warm_job(-1) is not None

    _warm(cache, [-1]).run_to_completion()

    lvl = cache._levels[-1]
    assert cache.is_level_resident(-1) and cache.level_warm_job(-1) is None
    assert lvl.sprites is not None and lvl.sprites.by_anchor, "installed an empty layer -- vacuous"
    assert lvl.heights is lvl.corner_rise is not cache.corner_rise


@pytest.fixture
def one_step_ticks(monkeypatch):
    """A tick makes exactly one step at BUDGET_MS 0. At 12ms a fast sprite
    decode can finish this fixture's whole level in the first tick, leaving
    nothing mid-warm to test."""
    monkeypatch.setattr(level_warm, "BUDGET_MS", 0)


def _first_step(warmer) -> None:
    assert warmer.tick(), "the warm finished in one step -- vacuous"


def test_a_unit_edit_mid_warm_drops_the_stepped_result(sprite_install, mixed_scenario, one_step_ticks) -> None:
    """The revalidation half of the design: even with every cancel call site
    removed, a layer built across a mutation is never installed."""
    cache = _iso_cache(mixed_scenario)
    warmer = _warm(cache, [1])
    _first_step(warmer)

    cache.invalidate_units()
    warmer.run_to_completion()

    assert cache._levels[1].sprites is None
    assert cache._levels[1].gen != cache._source_gen


def test_a_unit_edit_mid_warm_drops_the_flat_result(sprite_install, mixed_scenario, one_step_ticks) -> None:
    """Flat's own predicate, and the one that needed _unit_gen: after
    invalidate_units() the target mip is absent from _level_icon_layers
    exactly as it was before the warm started, so "still absent" cannot tell
    the two apart on its own."""
    cache = _flat_cache(mixed_scenario)
    warmer = _warm(cache, [1])
    _first_step(warmer)

    cache.invalidate_units()
    warmer.run_to_completion()

    assert 1 not in cache._level_icon_layers


@pytest.mark.parametrize("style", ["stepped", "flat"])
def test_a_model_only_unit_mutation_mid_warm_installs_nothing(style, sprite_install, mixed_scenario, one_step_ticks) -> None:
    """TASK-326 C: the Eraser and Convert mutate the model and reach the cache
    only at their flush. No cache counter moves in that window, so the install
    predicate has to see scenario.unit_gen, which every model mutator bumps."""
    mixed_scenario.unit_gen = 0
    cache = _iso_cache(mixed_scenario) if style == "stepped" else _flat_cache(mixed_scenario)
    warmer = _warm(cache, [1])
    _first_step(warmer)

    del mixed_scenario.unit_manager.units[1][0]
    mixed_scenario.unit_gen += 1
    warmer.run_to_completion()

    if style == "stepped":
        assert cache._levels[1].sprites is None
        assert cache._levels[1].gen != cache._source_gen
    else:
        assert 1 not in cache._level_icon_layers


def test_cancel_drops_the_queue_without_installing(sprite_install, mixed_scenario, one_step_ticks) -> None:
    cache = _iso_cache(mixed_scenario)
    warmer = _warm(cache, [-1, 1])
    _first_step(warmer)

    warmer.cancel()
    warmer.run_to_completion()

    assert not warmer.is_active
    assert cache._levels[1].sprites is None
    assert cache._levels[-1].sprites is None


def test_a_paint_that_wins_the_race_keeps_its_own_layer(sprite_install, mixed_scenario, one_step_ticks) -> None:
    """The non-obvious third predicate: the warm's result is EQUIVALENT to
    what the paint built, so installing it would be harmless-looking and
    still wrong -- it replaces a layer already wired into composited chunks
    with a fresh copy of the same thing."""
    cache = _iso_cache(mixed_scenario)
    warmer = _warm(cache, [1])
    _first_step(warmer)

    painted = cache._level(1).sprites
    assert painted is not None, "the paint built no layer -- vacuous"
    warmer.run_to_completion()

    assert cache._levels[1].sprites is painted


def test_neighbour_mips_excludes_the_opening_level(sprite_install, mixed_scenario) -> None:
    cache = _iso_cache(mixed_scenario)
    levels = cache.mip_levels()
    assert len(levels) > 1, "single-level ladder -- vacuous"
    opening = cache.mip_for_scale(1.0)

    mips = level_warm.neighbour_mips(cache, 1.0)

    assert opening not in mips
    assert set(mips) <= {opening - 1, opening + 1}
    assert all(levels[0] <= mip <= levels[-1] for mip in mips)


def test_neighbour_mips_of_clamps_at_both_ladder_ends(sprite_install, mixed_scenario) -> None:
    cache = _iso_cache(mixed_scenario)
    levels = cache.mip_levels()
    assert len(levels) >= 3, "no interior level on this ladder -- vacuous"

    assert level_warm.neighbour_mips_of(cache, levels[0]) == [levels[0] + 1]
    assert level_warm.neighbour_mips_of(cache, levels[-1]) == [levels[-1] - 1]
    assert level_warm.neighbour_mips_of(cache, levels[1]) == [levels[0], levels[2]]
    for scale in (0.1, 0.5, 1.0, 2.0, 8.0):
        assert level_warm.neighbour_mips(cache, scale) == level_warm.neighbour_mips_of(
            cache, cache.mip_for_scale(scale)
        )


def test_on_job_done_fires_once_per_queued_mip_in_order(sprite_install, mixed_scenario) -> None:
    """2026-09-07 plan's load-time margin warm, Step 2: on_job_done is the
    hook the load-time chunk warm chains off of. Jobs run strictly one at a
    time (_start_next_job pops the queue), so the callback must fire in the
    same order the mips were queued, once each."""
    cache = _iso_cache(mixed_scenario)
    warmer = level_warm.LevelWarmer()
    done = []
    warmer.start(cache, [-1, 1], on_job_done=done.append)
    warmer.run_to_completion()
    assert done == [-1, 1]


def test_on_job_done_does_not_fire_for_a_mip_with_nothing_to_warm(mixed_scenario) -> None:
    """With sprites off, top-down Flat's level_warm_job() returns None for
    every mip -- no job is ever queued for it, so on_job_done must never fire
    either. A caller that also needs those mips covered checks
    is_level_resident() itself; see _queue_load_warm's own docstring."""
    cache = _flat_cache(mixed_scenario)
    cache.set_sprites_enabled(False)
    warmer = level_warm.LevelWarmer()
    done = []
    warmer.start(cache, [1], on_job_done=done.append)
    assert not warmer.is_active
    warmer.run_to_completion()
    assert done == []


def test_on_job_done_does_not_fire_for_a_cancelled_job(sprite_install, mixed_scenario, one_step_ticks) -> None:
    cache = _iso_cache(mixed_scenario)
    warmer = level_warm.LevelWarmer()
    done = []
    warmer.start(cache, [1], on_job_done=done.append)
    _first_step(warmer)
    warmer.cancel()
    warmer.run_to_completion()
    assert done == []


def test_on_drained_fires_once_on_a_drain_never_on_cancel_or_an_empty_start(sprite_install, mixed_scenario) -> None:
    """TASK-031.11 D8: the reach pumps off it, after the last job (often a
    pack derive that notifies nobody); a cancel or an empty start never
    fires it, and the callback is taken before it runs, so a re-entrant
    start() it makes keeps its own."""
    cache = _iso_cache(mixed_scenario)
    warmer = level_warm.LevelWarmer()
    drained = []
    warmer.start(cache, [-1, 1], on_job_done=lambda m: drained.append(("job", m)), on_drained=lambda: drained.append("drained"))
    warmer.run_to_completion()
    warmer.run_to_completion()
    assert drained == [("job", -1), ("job", 1), "drained"]

    drained.clear()
    warmer.start(_iso_cache(mixed_scenario), [1], on_drained=lambda: drained.append("drained"))
    assert warmer.is_active
    warmer.cancel()
    warmer.run_to_completion()
    flat = _flat_cache(mixed_scenario)
    flat.set_sprites_enabled(False)
    warmer.start(flat, [1], on_drained=lambda: drained.append("drained"))
    assert not warmer.is_active
    warmer.run_to_completion()
    assert drained == []

    again = []

    def restart() -> None:
        again.append("first")
        warmer.start(_iso_cache(mixed_scenario), [1], on_drained=lambda: again.append("second"))

    warmer.start(_iso_cache(mixed_scenario), [-1], on_drained=restart)
    warmer.run_to_completion()
    warmer.run_to_completion()
    assert again == ["first", "second"]


def _hold_mouse(monkeypatch) -> dict:
    """QApplication.mouseButtons() reads LeftButton while held["value"]."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    held = {"value": True}
    monkeypatch.setattr(
        QApplication, "mouseButtons", staticmethod(lambda: Qt.LeftButton if held["value"] else Qt.NoButton)
    )
    return held


def test_the_level_warmer_pauses_while_a_mouse_button_is_held(sprite_install, mixed_scenario, monkeypatch) -> None:
    """MarginWarmer's item-23 backoff, shared (2026-09-29 warm-tick plan): a
    held tick advances nothing and backs the timer off; release drains."""
    held = _hold_mouse(monkeypatch)
    cache = _iso_cache(mixed_scenario)
    warmer = _warm(cache, [1])
    intervals: list = []
    monkeypatch.setattr(warmer, "_set_interval", intervals.append)

    for _ in range(3):
        assert warmer.tick() is True
    assert cache._levels[1].gen != cache._source_gen, "warmed while held"
    assert warmer.is_active and warmer._job is None, "a job started while held"
    assert intervals and set(intervals) == {level_warm.LevelWarmer.HELD_INTERVAL_MS}

    held["value"] = False
    warmer.run_to_completion()
    assert intervals[-1] == 0
    assert cache._levels[1].gen == cache._source_gen


@pytest.mark.gui
def test_the_level_warmer_backs_off_the_timer_interval_while_held(sprite_install, mixed_scenario, monkeypatch) -> None:
    """The real QTimer's interval, as margin_warm's gui counterpart checks it."""
    import conftest

    conftest.ensure_qapp()
    held = _hold_mouse(monkeypatch)
    cache = _iso_cache(mixed_scenario)
    warmer = _warm(cache, [1])
    try:
        warmer.tick()
        assert warmer._timer.interval() == level_warm.LevelWarmer.HELD_INTERVAL_MS
        held["value"] = False
        warmer.tick()
        assert warmer._timer.interval() == 0
    finally:
        warmer.cancel()


# --- Step 3/5: the viewer hook and the setting that gates it ---------------


def _shown_window():
    """A real window, SHOWN BEFORE the load. Order matters: the warm's target
    levels come from MapView._fit_baseline_scale(), which returns None for a
    zero-size viewport -- so loading into a never-shown window (every other
    gui test's shape) correctly warms nothing, and would make the checks
    below pass vacuously. Caller must mark_saved() + close()."""
    from PyQt5.QtWidgets import QApplication

    import conftest
    conftest.ensure_qapp()
    from descape.scenario_io import BLANK_TEMPLATE_PATH
    from descape.viewer import ViewerWindow

    window = ViewerWindow()
    window.resize(800, 600)
    window.show()
    QApplication.processEvents()
    window.load_scenario(BLANK_TEMPLATE_PATH)
    return window


def _close(window) -> None:
    window.edit_history.mark_saved()
    window.close()


@pytest.mark.gui
def test_a_load_queues_a_warm_and_it_installs(monkeypatch) -> None:
    from descape import settings

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    window = _shown_window()
    try:
        assert window._level_warmer.is_active, "the load queued nothing -- vacuous"
        cache = window._cache
        fit = window.map_view._fit_baseline_scale() * window.map_view.devicePixelRatioF()
        targets = level_warm.neighbour_mips(cache, fit)
        assert targets, "the fit level has no neighbours on this ladder -- vacuous"
        assert any(cache._levels[mip].gen != cache._source_gen for mip in targets)

        window._level_warmer.run_to_completion()

        assert not window._level_warmer.is_active
        assert all(cache._levels[mip].gen == cache._source_gen for mip in targets)
    finally:
        _close(window)


@pytest.mark.gui
def test_switching_to_sloped_re_arms_a_warm_of_its_coarser_neighbour(monkeypatch) -> None:
    """Sloped's ladder has neighbours since TASK-031.60: the first viewport
    fire on the new cache warms the fit level's, through the real
    level_warm_job, and leaves level 0 unbuilt."""
    import time

    from PyQt5.QtWidgets import QApplication

    from descape import settings

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    window = _shown_window()
    try:
        window.terrain_style_combo.setCurrentText("Sloped")
        cache = window._cache
        assert cache.style == "sloped"
        deadline = time.perf_counter() + 5
        while not window._level_warmer.is_active and time.perf_counter() < deadline:
            QApplication.processEvents()
        assert window._level_warmer.is_active, "no viewport fire re-armed the warm"
        visible = window.map_view.viewport_chunk_target()[0]
        targets = level_warm.neighbour_mips_of(cache, visible)
        assert visible < 0 and targets, f"visible {visible}, neighbours {targets} -- vacuous"
        assert any(cache._levels[mip].gen != cache._source_gen for mip in targets)

        window._level_warmer.run_to_completion()

        assert all(cache.is_level_resident(mip) for mip in targets)
        if 0 not in targets:
            assert cache._levels[0].gen == -1, "the warm built level 0"
    finally:
        _close(window)


@pytest.mark.gui
def test_no_warm_is_scheduled_with_the_setting_off(monkeypatch) -> None:
    from descape import settings

    monkeypatch.setattr(settings, "_preload_zoom_levels", False)
    window = _shown_window()
    try:
        assert not window._level_warmer.is_active
    finally:
        _close(window)


def _in_flight_jobs(warmer) -> list:
    """The LevelWarmJob objects a warmer is currently holding, queued or
    running. Returns the objects themselves, not their ids: the caller
    compares them by identity across a cancel, and an id of a dropped job can
    legitimately be reused by the job that replaces it."""
    jobs = [job for _, job, _notify, *_ in warmer._queue]
    if warmer._job is not None:
        jobs.append(warmer._job)
    return jobs


@pytest.mark.gui
def test_an_edit_drops_the_in_flight_warm_and_re_arms(monkeypatch) -> None:
    """The cancel side of Step 4, through a real viewer path rather than by
    calling the driver directly: _after_unit_mutation is one of the mutating
    call sites, and every job in flight when it starts must be gone before it
    returns.

    The assertion is job IDENTITY, not `not is_active`, because Batch B step
    B1 re-arms a fresh warm at that method's tail. Identity is the invariant
    the cancel actually carries: a job built before the edit walks the
    pre-edit unit list, and one built after the invalidation cannot. Both
    halves are pinned here, so neither the cancel nor the re-arm can go
    missing without a failure.
    """
    from descape import settings

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    window = _shown_window()
    try:
        assert window._level_warmer.is_active, "the load queued nothing -- vacuous"
        stale = _in_flight_jobs(window._level_warmer)
        assert stale, "vacuous: nothing was in flight"

        window._after_unit_mutation()

        live = _in_flight_jobs(window._level_warmer)
        assert not [job for job in live if any(job is old for old in stale)], (
            "a job that started before the edit is still in flight after it"
        )
        assert window._level_warmer.is_active, "B1's tail re-arm queued nothing"
    finally:
        _close(window)


@pytest.mark.gui
def test_a_terrain_edit_re_arms_the_level_warm(monkeypatch) -> None:
    """B1's other half. _apply_dirty() cancels the warms at its top, and
    before B1 nothing started them again, so the first stroke, paste or undo
    of a session left every neighbour mip cold until the next file open and
    the next zoom paid the whole level build inside paint()."""
    from descape import settings

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    window = _shown_window()
    try:
        assert window._level_warmer.is_active, "vacuous: the load queued nothing"
        stale = _in_flight_jobs(window._level_warmer)
        assert stale, "vacuous: nothing was in flight"

        window._apply_dirty([0])

        live = _in_flight_jobs(window._level_warmer)
        assert not [job for job in live if any(job is old for old in stale)]
        assert window._level_warmer.is_active, "B1's tail re-arm queued nothing"
    finally:
        _close(window)


# --- unit-pack pre-derive chaining (maintainer plan 2026-09-27) -------------

UNITS_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"


def _pack_pending(cache, mip: int) -> int | None:
    """None while the level has no current pack, else its pending tile count."""
    pack = cache._unit_pack_of(mip, create=False)
    return None if pack is None else int(pack.pending().size)


def test_on_job_done_fires_after_each_neighbours_pack_derive(native_kernel, sprite_install, mixed_scenario) -> None:  # noqa: F811
    """Each neighbour's pack derive runs right after its level warm, then its
    native priming (TASK-031.85), which carries the notify; a pack_only mip
    is derived and (resident, unprimed: TASK-031.82 D6) primed last, and never notifies."""
    with composite_backend.use_backend("native"):
        cache = _iso_cache(mixed_scenario)
        cache._level(0)
        warmer = level_warm.LevelWarmer()
        seen = []
        notifying = warmer.start(
            cache, [-1, 1], pack_only=[0], on_job_done=lambda m: seen.append((m, _pack_pending(cache, m))),
        )
        assert notifying == {-1, 1}
        assert [(m, job.kind, notify) for m, job, notify, *_ in warmer._queue] == [
            (-1, "walk", False), (-1, "pack", False), (-1, "native", True),
            (1, "walk", False), (1, "pack", False), (1, "native", True), (0, "pack", False), (0, "native", False),
        ]
        warmer.run_to_completion()
    assert seen == [(-1, 0), (1, 0)]
    assert _pack_pending(cache, 0) == 0


class _ChainCache:
    """Every job kind present: a level job of `level_kind`, a pack derive and a prime, one step each."""

    def __init__(self, level_kind: str = "walk") -> None:
        self.level_kind = level_kind
        self.ran: list[tuple[int, str]] = []

    def _job(self, mip, kind):
        from descape.render_cache_common import LevelWarmJob

        def gen():
            self.ran.append((mip, kind))
            yield

        return LevelWarmJob(gen=gen(), install=lambda _payload: True, kind=kind)

    def level_warm_job(self, mip):
        return self._job(mip, self.level_kind)

    def pack_warm_job(self, mip, after_level_warm=False, slice_tiles=None):
        return self._job(mip, "pack")

    def native_prime_job(self, mip, after_level_warm=False, before_level=False):
        return self._job(mip, "native")


@pytest.mark.parametrize("level_kind", ["walk", "flush"])
def test_a_pack_skip_mip_chains_no_pack_and_notifies_once_after_its_prime(level_kind) -> None:
    """TASK-031.91 A1: the pending level's chain is [level job, prime]; a mip outside pack_skip keeps all three.
    A level with pending_elev has a flush job in the walk's place, kept the same way."""
    cache = _ChainCache(level_kind)
    warmer = level_warm.LevelWarmer()
    done = []
    notifying = warmer.start(cache, [2, 1], pack_skip=(2,), on_job_done=lambda m: done.append((m, list(cache.ran))))
    assert notifying == {2, 1}
    assert [(m, job.kind, notify) for m, job, notify, *_ in warmer._queue] == [
        (2, level_kind, False), (2, "native", True), (1, level_kind, False), (1, "pack", False), (1, "native", True),
    ]
    warmer.run_to_completion()
    assert done == [(2, [(2, level_kind), (2, "native")]), (1, cache.ran)]
    assert (2, "pack") not in cache.ran


def test_a_cancelled_pack_skip_chain_notifies_nothing() -> None:
    cache = _ChainCache()
    warmer = level_warm.LevelWarmer()
    done = []
    warmer.start(cache, [2], pack_skip=(2,), on_job_done=done.append)
    warmer.tick()
    assert cache.ran == [(2, "walk")], "vacuous: the walk did not run before the cancel"
    warmer.cancel()
    warmer.run_to_completion()
    assert done == []


def test_on_job_done_does_not_fire_for_a_cancelled_pack_derive(
    native_kernel, sprite_install, mixed_scenario, monkeypatch,  # noqa: F811
) -> None:

    set_render_cache_global(monkeypatch, "PACK_WARM_TILES", 1)
    monkeypatch.setattr(level_warm, "BUDGET_MS", 0)
    with composite_backend.use_backend("native"):
        cache = _iso_cache(mixed_scenario)
        warmer = level_warm.LevelWarmer()
        done = []
        warmer.start(cache, [1], on_job_done=done.append)

        def mid_derive() -> bool:
            pack = cache._unit_pack_of(1, create=False)
            return pack is not None and pack.ready[pack.has].any() and pack.pending().size > 0

        while not mid_derive():
            assert warmer.tick(), "the derive finished without a mid-walk point -- vacuous"
        warmer.cancel()
        warmer.run_to_completion()
    assert done == []


# --- input-sized pack slices (TASK-031.98 F1) ---------------------------------


def _record_pack_slices(monkeypatch, warmer=None) -> list[int]:
    """Each UnitPack.ensure()'s tile count, only inside a warmer's pack job when `warmer` is given."""
    from descape import native_composite

    sizes: list[int] = []
    real = native_composite.UnitPack.ensure

    def ensure(pack, idx):
        if warmer is None or (warmer._job is not None and warmer._job.kind == "pack"):
            sizes.append(int(idx.size))
        return real(pack, idx)

    monkeypatch.setattr(native_composite.UnitPack, "ensure", ensure)
    return sizes


@pytest.fixture
def small_pack_slices(monkeypatch):
    """Slice sizes small enough that the mixed scenario's pack takes several of each."""
    set_render_cache_global(monkeypatch, "PACK_WARM_TILES", 4)
    monkeypatch.setattr(level_warm, "INPUT_PACK_TILES", 1)
    monkeypatch.setattr(level_warm, "_now", _StepClock())


@pytest.mark.parametrize("stamped", [True, False])
def test_a_pack_step_derives_input_sized_slices_only_while_input_is_live(
    native_kernel, sprite_install, mixed_scenario, small_pack_slices, monkeypatch, stamped,  # noqa: F811
) -> None:
    if stamped:
        level_warm.note_input()
    with composite_backend.use_backend("native"):
        cache = _iso_cache(mixed_scenario)
        warmer = level_warm.LevelWarmer()
        sizes = _record_pack_slices(monkeypatch, warmer)
        warmer.start(cache, [1])
        while warmer.tick():
            pass
    assert len(sizes) > 2, f"vacuous: {sizes}"
    want = level_warm.INPUT_PACK_TILES if stamped else render_cache_global("PACK_WARM_TILES")
    assert max(sizes) == want, sizes


def test_a_pack_walk_switches_to_input_slices_at_its_next_slice(
    native_kernel, sprite_install, mixed_scenario, small_pack_slices, one_step_ticks, monkeypatch,  # noqa: F811
) -> None:
    monkeypatch.setattr(level_warm, "INPUT_BUDGET_MS", 0)
    with composite_backend.use_backend("native"):
        cache = _iso_cache(mixed_scenario)
        warmer = level_warm.LevelWarmer()
        sizes = _record_pack_slices(monkeypatch, warmer)
        warmer.start(cache, [1])
        while not sizes:
            assert warmer.tick(), "the warm drained before its pack derive -- vacuous"
        level_warm.note_input()
        while warmer.tick():
            pass
    idle = render_cache_global("PACK_WARM_TILES")
    assert sizes[0] == idle and len(sizes) > 2, sizes
    assert set(sizes[1:]) == {level_warm.INPUT_PACK_TILES}, sizes


def test_a_drain_and_a_bare_pack_job_keep_the_idle_slice_with_input_live(
    native_kernel, sprite_install, mixed_scenario, small_pack_slices, monkeypatch,  # noqa: F811
) -> None:
    """run_to_completion() never reads the stamp; pack_warm_job() without slice_tiles is the bench and test path."""
    level_warm.note_input()
    idle = render_cache_global("PACK_WARM_TILES")
    with composite_backend.use_backend("native"):
        cache = _iso_cache(mixed_scenario)
        warmer = level_warm.LevelWarmer()
        sizes = _record_pack_slices(monkeypatch, warmer)
        warmer.start(cache, [1])
        warmer.run_to_completion()
        assert len(sizes) > 2 and max(sizes) == idle, sizes

        bare = _iso_cache(mixed_scenario)
        bare._level(1)
        sizes = _record_pack_slices(monkeypatch)
        job = bare.pack_warm_job(1)
        assert job is not None, "vacuous: nothing pending"
        for _ in job.gen:
            pass
    assert len(sizes) > 2 and max(sizes) == idle, sizes


@pytest.mark.gui
def test_a_neighbours_load_warm_starts_only_after_its_pack_derive(native_kernel, monkeypatch) -> None:  # noqa: F811
    """Resident neighbours whose packs were dropped have only a derive left:
    their load warm must wait for it, and be queued once."""
    from descape import settings

    import conftest

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    with composite_backend.use_backend("native"):
        window = conftest.stepped_window(UNITS_FIXTURE)
        try:
            cache = window._cache
            window._level_warmer.run_to_completion()
            fit = window.map_view._fit_baseline_scale() * window.map_view.devicePixelRatioF()
            mips = level_warm.neighbour_mips(cache, fit)
            assert mips, "the fit level has no neighbours on this ladder -- vacuous"
            for m in mips:
                cache._level(m)
                cache._levels[m].unit_pack = None
            calls = []
            real = window._queue_load_warm

            def spy(mip):
                calls.append((mip, _pack_pending(cache, mip)))
                real(mip)

            monkeypatch.setattr(window, "_queue_load_warm", spy)
            window._start_level_warm()
            window._level_warmer.run_to_completion()
            assert sorted(calls) == sorted((m, 0) for m in mips)
        finally:
            conftest.close_window(window)


@pytest.mark.gui
@pytest.mark.parametrize("chain_pack", [False, True])
def test_the_pending_anchors_load_warm_waits_on_no_pack_and_refines_re_arm_derives_it(
    native_kernel, monkeypatch, chain_pack,  # noqa: F811
) -> None:
    """TASK-031.91 A1: the placeholder's level warms [walk, prime] and its load warm is queued with no pack derived;
    the re-arm after refine queues the pack. viewer_render.PENDING_CHAIN_PACK (the bench's A arm) keeps the old chain.
    The provisional layer off: its chain is TASK-031.108's (tests/test_pending_view.py)."""
    from descape import render_cache_leveled, settings
    from testkit.render_family import set_render_cache_global
    from testkit.viewer_family import set_viewer_global

    import conftest

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    set_render_cache_global(monkeypatch, "PROVISIONAL_VIEW_LAYER", False)
    set_viewer_global(monkeypatch, "PENDING_CHAIN_PACK", chain_pack)
    with composite_backend.use_backend("native"):
        window = conftest.stepped_window(UNITS_FIXTURE)
        try:
            cache = window._cache
            window._level_warmer.run_to_completion()
            cold = [
                m for m in cache.mip_levels()
                if not cache.is_level_resident(m) and cache._levels[m].tile_px <= render_cache_leveled.NATIVE_PRIME_MAX_TILE_PX
            ]
            assert cold, "every primeable level is resident -- vacuous"
            anchor = cold[-1]
            target = (anchor, 0, 0, 0, 0)
            pending = [anchor]
            monkeypatch.setattr(window.map_view, "viewport_chunk_target", lambda: target)
            monkeypatch.setattr(window, "_pending_level", lambda: pending[0])
            calls = []
            monkeypatch.setattr(window, "_queue_load_warm", lambda mip: calls.append((mip, _pack_pending(cache, mip))))

            window._start_level_warm()
            kinds = [job.kind for m, job, _notify, *_ in window._level_warmer._queue if m == anchor]
            assert kinds == (["walk", "pack", "native"] if chain_pack else ["walk", "native"])
            window._level_warmer.run_to_completion()
            assert [m for m, _pending in calls] == [anchor]
            assert (calls[0][1] == 0) is chain_pack, "the load warm's pack state does not follow the arm"

            # Refine: the level is no longer pending, and the re-arm derives what the chain skipped.
            pending[0] = None
            window._start_level_warm()
            window._level_warmer.run_to_completion()
            assert _pack_pending(cache, anchor) == 0
        finally:
            conftest.close_window(window)


@pytest.mark.gui
def test_the_viewport_mip_is_pre_derived_and_an_idle_re_arm_queues_nothing(native_kernel, monkeypatch) -> None:  # noqa: F811
    """A resident viewport level whose pack was dropped (a splice onto a stale
    pack does that) gets a pack-only derive; once nothing is pending anywhere,
    the per-stroke-step re-arm leaves the LevelWarmer idle."""
    from PyQt5.QtWidgets import QApplication

    from descape import settings

    import conftest

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    with composite_backend.use_backend("native"):
        window = conftest.stepped_window(UNITS_FIXTURE)
        try:
            cache = window._cache
            QApplication.processEvents()
            window._level_warmer.run_to_completion()
            target = window.map_view.viewport_chunk_target()
            assert target is not None
            mip = target[0]
            assert cache.is_level_resident(mip), "the first paint never built the viewport's level -- vacuous"
            cache._levels[mip].unit_pack = None

            window._start_level_warm()
            assert (mip, False) in [(m, notify) for m, _job, notify, *_ in window._level_warmer._queue]
            window._level_warmer.run_to_completion()
            assert _pack_pending(cache, mip) == 0

            window._apply_dirty([0])
            assert not window._level_warmer.is_active, "a re-arm with nothing pending started a timer"
        finally:
            conftest.close_window(window)


# --- 2026-09-29 warm-tick plan, C: sliced assembly and the fresh-tick rule ----


def _assembly_key(built):
    from test_bystander_grid_patch import grid_state

    bboxes, grid = built
    return dict(bboxes), grid_state(grid)


def _assembled(cache, mip: int, monkeypatch, slice_units: int):
    """(bboxes, grid) and the yield count of cache._assemble_level() at
    render_paint.ASSEMBLY_SLICE = slice_units, over the level's own sprite layer."""
    lvl = cache._levels[mip]
    sprites, _memo = render_paint._drain(cache._sprite_walk(lvl))
    set_render_global(monkeypatch, "ASSEMBLY_SLICE", slice_units)
    built, yields = _step_all(cache._assemble_level(lvl, sprites))
    return built, yields, sprites


def test_the_sliced_assembly_equals_the_whole_one(sprite_install, mixed_scenario, monkeypatch) -> None:
    """Slice 1 puts a boundary between every unit and key; the whole side is
    the pre-split composition of the three public functions."""
    cache = _iso_cache(mixed_scenario)
    sliced, yields, sprites = _assembled(cache, 1, monkeypatch, 1)
    set_render_global(monkeypatch, "ASSEMBLY_SLICE", 10**9)
    mm, lvl = mixed_scenario.map_manager, cache._levels[1]
    whole_bboxes = render_sprites.merge_sprite_bboxes(
        render_bbox._building_bboxes_iso(mixed_scenario, mm.map_width, mm.map_height, lvl.proj, cache.elevations), sprites
    )
    whole = (whole_bboxes, render_bbox.build_bystander_grid(whole_bboxes, cache.chunk_px))

    assert sprites.bboxes and whole_bboxes, "vacuous: nothing to assemble"
    assert _assembly_key(sliced) == _assembly_key(whole)
    units = sum(len(u) for u in mixed_scenario.unit_manager.units)
    assert yields >= units + len(sprites.bboxes), f"assembly barely sliced: {yields} yields"


# Stays corpus: needs an install, which the default tier hides.
@pytest.mark.corpus
def test_the_sliced_assembly_equals_the_whole_one_on_real_files(scenario_path, monkeypatch) -> None:
    if asset_source.get_install_path() is None:
        pytest.skip(
            "no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH to one. The configured "
            "config.yaml install is deliberately hidden by conftest._isolated_settings."
        )
    from descape.render_cache import IsoChunkCache

    scenario = load_map_and_units(scenario_path)
    mm = scenario.map_manager
    elevations, proj = render_iso.elevations_and_proj(scenario)
    cache = IsoChunkCache(scenario, elevations, proj, render_paint.tile_pixels_for_map(mm.map_width, mm.map_height), sprites=True)
    mip = cache.mip_levels()[0]
    sliced, yields, _sprites = _assembled(cache, mip, monkeypatch, 7)
    whole, _, _ = _assembled(cache, mip, monkeypatch, 10**9)
    assert _assembly_key(sliced) == _assembly_key(whole)
    assert yields > sum(len(u) for u in scenario.unit_manager.units) // 7


def test_a_warm_assembles_a_level_a_slice_per_step(sprite_install, mixed_scenario, monkeypatch) -> None:
    """Granularity in the driver, not just in the generator: at one step per
    tick no tick does more than one unit's bbox or one key's grid cells."""
    monkeypatch.setattr(level_warm, "BUDGET_MS", 0)
    set_render_global(monkeypatch, "ASSEMBLY_SLICE", 1)
    per_tick = {"_building_bbox_for": 0, "_bbox_cells": 0}
    peaks = dict(per_tick)
    totals = dict(per_tick)
    for name in per_tick:
        real = render_global(name)

        def counted(*args, _real=real, _name=name, **kwargs):
            per_tick[_name] += 1
            totals[_name] += 1
            return _real(*args, **kwargs)

        set_render_global(monkeypatch, name, counted)
    cache = _iso_cache(mixed_scenario)
    warmer = _warm(cache, [1])
    while True:
        more = warmer.tick()
        for name, n in per_tick.items():
            peaks[name] = max(peaks[name], n)
            per_tick[name] = 0
        if not more:
            break
    assert cache._levels[1].gen == cache._source_gen, "the warm installed nothing"
    assert totals["_building_bbox_for"] == sum(len(u) for u in mixed_scenario.unit_manager.units)
    assert totals["_bbox_cells"] >= len(cache._levels[1].building_bboxes) > 1
    assert peaks == {"_building_bbox_for": 1, "_bbox_cells": 1}, f"a tick assembled unsliced: {peaks}"


def _mid_assembly(cache, monkeypatch):
    """A one-step-per-tick warm of level 1, stopped once its assembly has begun."""
    monkeypatch.setattr(level_warm, "BUDGET_MS", 0)
    set_render_global(monkeypatch, "ASSEMBLY_SLICE", 1)
    seen = []
    real = render_bbox._building_bbox_for
    set_render_global(monkeypatch, "_building_bbox_for", lambda *a, **k: seen.append(1) or real(*a, **k))
    warmer = _warm(cache, [1])
    while not seen:
        assert warmer.tick(), "the warm finished before its assembly began -- vacuous"
    assert cache._levels[1].gen != cache._source_gen, "the assembly finished in the step it began -- vacuous"
    return warmer


@pytest.mark.parametrize("action", ["unit-edit", "cancel"])
def test_an_edit_or_cancel_mid_assembly_installs_nothing(action, sprite_install, mixed_scenario, monkeypatch) -> None:
    cache = _iso_cache(mixed_scenario)
    warmer = _mid_assembly(cache, monkeypatch)
    if action == "unit-edit":
        cache.invalidate_units()
    else:
        warmer.cancel()
    warmer.run_to_completion()
    assert cache._levels[1].sprites is None
    assert cache._levels[1].gen != cache._source_gen


def test_a_paint_that_wins_mid_assembly_keeps_its_own_layer(sprite_install, mixed_scenario, monkeypatch) -> None:
    cache = _iso_cache(mixed_scenario)
    warmer = _mid_assembly(cache, monkeypatch)
    painted = cache._level(1)
    layer, grid = painted.sprites, painted.bystander_grid
    assert layer is not None, "the paint built no layer -- vacuous"
    warmer.run_to_completion()
    assert cache._levels[1].sprites is layer and cache._levels[1].bystander_grid is grid


class _StepClock:
    """level_warm._now's stand-in: time moves only when a fake job steps."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class _FakeJobsCache:
    """level_warm_job(mip): a job of `steps` steps of `step_ms` (1ms) logging (mip, step, tick)."""

    def __init__(self, clock, steps: int, step_ms: float = 1.0) -> None:
        self.clock, self.steps, self.tick = clock, steps, 0
        self.step_s = step_ms / 1000.0
        self.log: list[tuple[int, int, int]] = []

    def level_warm_job(self, mip: int):
        from descape.render_cache_common import LevelWarmJob

        def gen():
            for step in range(self.steps):
                self.log.append((mip, step, self.tick))
                self.clock.t += self.step_s
                yield

        return LevelWarmJob(gen=gen(), install=lambda _payload: True)

    def pack_warm_job(self, mip: int, after_level_warm: bool = False, slice_tiles=None):
        return None

    def native_prime_job(self, mip: int, after_level_warm: bool = False, before_level: bool = False):
        return None


def test_cancel_reports_only_time_spent_stepping_the_discarded_job(one_step_ticks, monkeypatch) -> None:
    from descape import perf_trace

    clock = _StepClock()
    monkeypatch.setattr(level_warm, "_now", clock)
    monkeypatch.setattr(perf_trace, "_enabled", False)
    drops = []
    monkeypatch.setattr(perf_trace, "level_event", lambda *args, **kwargs: drops.append((args, kwargs)))
    cache = _FakeJobsCache(clock, steps=3, step_ms=7)
    warmer = _warm(cache, [3, 2])
    _first_step(warmer)
    clock.t += 0.5  # Time between event-loop turns is not discarded work.
    _first_step(warmer)
    warmer.cancel()
    warmer.cancel()  # Neither the queued mip nor a second cancel emits a drop.

    assert drops == [(("drop-walk", 3, 0.0), {"split": {"spent": pytest.approx(14.0)}})]


def test_a_job_starts_only_on_a_fresh_tick(monkeypatch) -> None:
    """The first job ends 3ms into a 12ms budget; the second, whose first step
    is unsliced setup in the real jobs, still waits for the next tick. The
    finished job's on_job_done also ends that tick."""
    clock = _StepClock()
    monkeypatch.setattr(level_warm, "_now", clock)
    cache = _FakeJobsCache(clock, steps=3)
    warmer = level_warm.LevelWarmer()
    done = []
    warmer.start(cache, [1, 2], on_job_done=lambda mip: done.append((mip, cache.tick)))
    ticks = 0
    while True:
        cache.tick = ticks
        more = warmer.tick()
        ticks += 1
        if not more:
            break
    assert [(mip, step) for mip, step, _tick in cache.log] == [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    assert {mip: tick for mip, step, tick in cache.log if step == 0} == {1: 0, 2: 1}, cache.log
    assert done == [(1, 0), (2, 1)]
    assert ticks == 2


def test_a_traced_tick_reports_its_steps_by_job_and_its_gc(monkeypatch) -> None:
    """Perf Trace's worst-tick attribution: each tick hands level_warm_tick()
    its ms per step label (a job's first step apart, as `setup`) and the gc
    ms that landed inside it."""
    from descape import perf_trace

    clock = _StepClock()
    monkeypatch.setattr(level_warm, "_now", clock)
    monkeypatch.setattr(perf_trace, "_enabled", True)
    for name, value in perf_trace._fresh_state().items():
        monkeypatch.setattr(perf_trace, name, value)
    monkeypatch.setattr(perf_trace, "time", type("T", (), {"perf_counter": staticmethod(clock)}))
    ticks = []
    monkeypatch.setattr(
        perf_trace, "level_warm_tick",
        lambda ms, installs, split, gc_ms, max_step=None, budget_ms=None: ticks.append((dict(split), gc_ms)),
    )
    cache = _FakeJobsCache(clock, steps=3)
    real_job = cache.level_warm_job

    def job_with_a_collection(mip):
        job = real_job(mip)
        inner = job.gen

        def gen():
            yield next(inner)
            perf_trace._on_gc("start", {"generation": 2})
            clock.t += 0.025
            perf_trace._on_gc("stop", {"generation": 2})
            yield from inner

        if mip == 2:
            job.kind = "flush"
        else:
            job.gen = gen()
        return job

    cache.level_warm_job = job_with_a_collection
    warmer = level_warm.LevelWarmer()
    warmer.start(cache, [1, 2], on_job_done=lambda mip: None)
    # Real collections meanwhile cost 0 ms on the fake clock.
    perf_trace.set_gc_hook(True)
    try:
        while warmer.tick():
            pass
    finally:
        perf_trace.set_gc_hook(False)
    # The collection spends the 12 ms budget, so job 1 finishes on the next tick.
    assert ticks[0] == (pytest.approx({"walk 1 setup": 1.0, "walk 1": 26.0}), pytest.approx(25.0))
    assert set(ticks[1][0]) == {"walk 1", "install", "done"}
    assert ticks[2] == (pytest.approx({"flush 2 setup": 1.0, "flush 2": 2.0, "install": 0.0, "done": 0.0}), 0.0)
    assert len(ticks) == 3


@dataclass
class _StandIn:
    x: float
    y: float
    unit_const: int


def test_a_traced_tick_names_its_longest_step_by_the_unit_it_resolved(monkeypatch) -> None:
    """2026-09-30 level-warm replan, B: the walk yields each unit at the TOP
    of its body, so the step that ends with yielding unit k spent its time
    resolving unit k-1. The tick's max step names that previous unit."""
    from types import SimpleNamespace

    from descape import perf_trace
    from descape.render_cache_common import LevelWarmJob

    clock = _StepClock()
    monkeypatch.setattr(level_warm, "_now", clock)
    monkeypatch.setattr(perf_trace, "_enabled", True)
    for name, value in perf_trace._fresh_state().items():
        monkeypatch.setattr(perf_trace, name, value)
    monkeypatch.setattr(perf_trace, "time", type("T", (), {"perf_counter": staticmethod(clock)}))
    steps = []
    monkeypatch.setattr(
        perf_trace, "level_warm_tick",
        lambda ms, installs, split, gc_ms, max_step=None, budget_ms=None: steps.append(
            None if max_step is None else (max_step[0], max_step[1]())
        ),
    )
    p0 = [_StandIn(3.5, 4.5, 101), _StandIn(9.5, 2.5, 1776)]
    p1 = [_StandIn(3.5, 4.5, 102), _StandIn(20.5, 20.5, 103)]
    slow = p0[1]

    class Cache:
        scenario = SimpleNamespace(unit_manager=SimpleNamespace(units=[p0, p1]))

        def level_warm_job(self, mip):
            def walk():
                for unit in (*p0, *p1):
                    yield unit
                    clock.t += 0.020 if unit is slow else 0.001

            return LevelWarmJob(gen=walk(), install=lambda _payload: True)

        def pack_warm_job(self, mip, after_level_warm=False, slice_tiles=None):
            return None

        def native_prime_job(self, mip, after_level_warm=False, before_level=False):
            return None

    warmer = level_warm.LevelWarmer()
    warmer.start(Cache(), [1])
    while warmer.tick():
        pass
    worst = max((s for s in steps if s is not None), key=lambda s: s[0])
    assert worst == (pytest.approx(20.0), "walk 1 p0 #1 const 1776")


# --- the input budget (TASK-031.80) ------------------------------------------------


def _first_tick_steps(monkeypatch, stamp_ago_ms: float | None, step_ms: float = 1.0) -> tuple[int, float]:
    """(steps the first tick made, the budget it picked) for a long job of
    `step_ms` steps, with the canvas's input stamped `stamp_ago_ms` before it."""
    clock = _StepClock()
    monkeypatch.setattr(level_warm, "_now", clock)
    if stamp_ago_ms is not None:
        clock.t -= stamp_ago_ms / 1000.0
        level_warm.note_input()
        clock.t += stamp_ago_ms / 1000.0
    cache = _FakeJobsCache(clock, steps=100, step_ms=step_ms)
    warmer = level_warm.LevelWarmer()
    warmer.start(cache, [1])
    try:
        assert warmer.tick() is True
        return len(cache.log), warmer._tick_budget_ms
    finally:
        warmer.cancel()


@pytest.mark.parametrize(
    ("stamp_ago_ms", "budget"),
    [(None, level_warm.BUDGET_MS), (100.0, level_warm.INPUT_BUDGET_MS), (200.0, level_warm.BUDGET_MS)],
)
def test_a_tick_picks_its_budget_from_input_recency(monkeypatch, stamp_ago_ms, budget) -> None:
    """No stamp or one older than INPUT_QUIET_MS: the 12 ms idle budget; a
    recent one: the 3 ms input budget. 1 ms steps, so steps == budget."""
    steps, picked = _first_tick_steps(monkeypatch, stamp_ago_ms)
    assert picked == budget
    assert steps == budget


def test_a_tick_on_the_input_budget_still_makes_one_step(monkeypatch) -> None:
    steps, picked = _first_tick_steps(monkeypatch, 10.0, step_ms=level_warm.INPUT_BUDGET_MS * 2)
    assert picked == level_warm.INPUT_BUDGET_MS
    assert steps == 1


def test_run_to_completion_never_reads_the_input_stamp(monkeypatch) -> None:
    clock = _StepClock()
    monkeypatch.setattr(level_warm, "_now", clock)
    level_warm.note_input()
    reads = []
    monkeypatch.setattr(level_warm, "tick_budget_ms", lambda: reads.append(1) or level_warm.INPUT_BUDGET_MS)
    cache = _FakeJobsCache(clock, steps=30)
    warmer = level_warm.LevelWarmer()
    warmer.start(cache, [1])
    warmer.run_to_completion()
    assert len(cache.log) == 30, "vacuous: the warm did not run"
    assert reads == [], "a headless drain read the input stamp"
    assert warmer._tick_budget_ms == level_warm.BUDGET_MS


def test_a_traced_tick_hands_perf_trace_its_budget(monkeypatch) -> None:
    from descape import perf_trace

    clock = _StepClock()
    monkeypatch.setattr(level_warm, "_now", clock)
    monkeypatch.setattr(perf_trace, "_enabled", True)
    for name, value in perf_trace._fresh_state().items():
        monkeypatch.setattr(perf_trace, name, value)
    budgets = []
    monkeypatch.setattr(
        perf_trace, "level_warm_tick",
        lambda ms, installs, split, gc_ms, max_step=None, budget_ms=None: budgets.append(budget_ms),
    )
    warmer = level_warm.LevelWarmer()
    warmer.start(_FakeJobsCache(clock, steps=100), [1])
    try:
        warmer.tick()
        level_warm.note_input()
        warmer.tick()
    finally:
        warmer.cancel()
    assert budgets == [level_warm.BUDGET_MS, level_warm.INPUT_BUDGET_MS]


# --- the warm set follows the view (zoom plan 2026-09-29, Step 2) ----------


def _spy_level_warm_starts(window, monkeypatch) -> list:
    """Each LevelWarmer.start()'s mips, in call order; forwards to the real one."""
    starts = []
    real = window._level_warmer.start

    def spy(cache, mips, **kwargs):
        starts.append(list(mips))
        return real(cache, mips, **kwargs)

    monkeypatch.setattr(window._level_warmer, "start", spy)
    return starts


def _fake_viewport_mip(window, monkeypatch) -> dict:
    """viewport_chunk_target() reads fake["mip"], with that level's real chunk
    range for the current scene rect, so the margin warm still gets a valid ring."""
    view = window.map_view
    fake = {}
    monkeypatch.setattr(view, "viewport_chunk_target", lambda: (fake["mip"], *view.viewport_chunk_target_at(fake["mip"])))
    return fake


def _stale_residents(cache, visible: int) -> set[int]:
    return {m for m in cache.resident_levels() if m != visible and not cache.is_level_resident(m)}


@pytest.mark.gui
@pytest.mark.parametrize("style", ["Stepped", "Sloped"])
def test_a_viewport_mip_change_re_anchors_the_level_warm(monkeypatch, style) -> None:
    """Zooming used to leave the warm set on the fit level's neighbours. A
    viewport fire at a new mip re-arms it on that mip's neighbours (plus any
    stale residents); a fire at the same mip does not. Sloped's level 0 has a
    finer neighbour too since TASK-146."""
    from descape import settings

    import conftest

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    window = conftest.stepped_window(UNITS_FIXTURE)
    try:
        if style == "Sloped":
            window.terrain_style_combo.setCurrentText("Sloped")
        cache = window._cache
        assert cache.style == style.lower()
        assert {-2, -1, 0, 1} <= set(cache.mip_levels()), "ladder too short -- vacuous"
        fake = _fake_viewport_mip(window, monkeypatch)
        starts = _spy_level_warm_starts(window, monkeypatch)
        window._last_viewport_chunk_target = (-1, *window.map_view.viewport_chunk_target_at(-1))

        fake["mip"] = 0
        window._on_viewport_changed()
        assert len(starts) == 1, "a mip change did not re-arm the level warm"
        assert {-1, 1} <= set(starts[0])
        assert set(starts[0]) - {-1, 1} <= _stale_residents(cache, 0)

        window._on_viewport_changed()
        assert len(starts) == 1, "a same-mip viewport change re-armed the level warm"
    finally:
        conftest.close_window(window)


@pytest.mark.gui
def test_a_style_switch_with_a_poll_pending_leaves_no_warm_on_the_old_cache(native_kernel, monkeypatch) -> None:  # noqa: F811
    """_render_current cancels the warms, then runs processEvents() BEFORE it
    swaps self._cache. A viewport poll firing there must not re-arm the level
    warm on the outgoing cache: its job would finish against the new one and
    ask _queue_load_warm for a mip the new ladder does not have."""
    from descape import settings

    import conftest

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    with composite_backend.use_backend("native"):
        window = conftest.stepped_window(UNITS_FIXTURE)
        try:
            old = window._cache
            # Zoomed in to mip 0, so a re-arm there has a cold neighbour (1) to queue.
            fake = _fake_viewport_mip(window, monkeypatch)
            fake["mip"] = 0
            assert not old.is_level_resident(1), "mip 1 is already warm -- vacuous"
            fires = []
            real_fire = window._on_viewport_changed

            def spy() -> None:
                fires.append(window._cache is old)
                real_fire()

            view = window.map_view
            view.on_viewport_changed = spy
            real_cancel = window._cancel_warms

            def cancel_with_a_poll_pending() -> None:
                # The load-dependent case made certain: a 0 ms poll that the
                # next processEvents() fires, and a target it has not seen.
                real_cancel()
                view._last_viewport_target = None
                view._viewport_poll_timer.setInterval(0)
                view._viewport_poll_timer.start()

            monkeypatch.setattr(window, "_cancel_warms", cancel_with_a_poll_pending)
            window.terrain_style_combo.setCurrentText("Sloped")
            view._viewport_poll_timer.setInterval(view.VIEWPORT_POLL_MS)
            assert window._cache is not old
            assert True in fires, "no poll fired before the cache swap -- vacuous"

            assert window._level_warmer._cache is None or window._level_warmer._cache is window._cache
            window._level_warmer.run_to_completion()
        finally:
            # closeEvent() calls _cancel_warms(): the patched one would re-arm a poll, and a warm, on the closing window.
            vars(window).pop("_cancel_warms", None)
            conftest.close_window(window)


@pytest.mark.gui
def test_a_post_edit_re_arm_anchors_on_the_viewport_mip(monkeypatch) -> None:
    """B1's tail re-arm while zoomed in warms around the level in view, not
    the fit level: that is the level the next zoom leaves from."""
    from descape import settings

    import conftest

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    window = conftest.stepped_window(UNITS_FIXTURE)
    try:
        cache = window._cache
        view = window.map_view
        fit_mip = cache.mip_for_scale(view._fit_baseline_scale() * view.devicePixelRatioF())
        fit_set = level_warm.neighbour_mips_of(cache, fit_mip)
        anchor = next(
            (m for m in reversed(cache.mip_levels()) if level_warm.neighbour_mips_of(cache, m) != fit_set), None,
        )
        assert anchor is not None, "every level has the fit level's neighbours -- vacuous"
        fake = _fake_viewport_mip(window, monkeypatch)
        fake["mip"] = anchor
        starts = _spy_level_warm_starts(window, monkeypatch)

        window._apply_dirty([0])

        assert starts, "B1's tail re-arm never started the level warm"
        want = level_warm.neighbour_mips_of(cache, anchor)
        assert starts[-1][:len(want)] == want
    finally:
        conftest.close_window(window)


@pytest.mark.gui
def test_a_mip_change_queues_no_load_warm_for_an_already_warm_level(native_kernel, monkeypatch) -> None:  # noqa: F811
    """The plan's check on re-arming at every mip change. _queue_load_warm's
    residency check lets a resident level through; what keeps it from
    re-queueing is load_warm_chunks dropping chunks already cached."""
    from PyQt5.QtWidgets import QApplication

    from descape import settings

    import conftest

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    with composite_backend.use_backend("native"):
        window = conftest.stepped_window(UNITS_FIXTURE)
        try:
            cache = window._cache
            QApplication.processEvents()
            real_target = window.map_view.viewport_chunk_target()
            assert real_target is not None
            fit_mip = real_target[0]
            window._level_warmer.run_to_completion()
            while window._load_warmer.is_active or window._load_warm_queue:
                window._pump_load_warm()
                window._load_warmer.run_to_completion()
            neighbours = level_warm.neighbour_mips_of(cache, fit_mip)
            assert neighbours and all(cache.is_level_resident(m) for m in neighbours), "vacuous"
            assert cache.is_level_resident(fit_mip), "the first paint never built the fit level -- vacuous"

            calls = []
            real_queue = window._queue_load_warm

            def spy(mip: int) -> None:
                calls.append(mip)
                real_queue(mip)

            monkeypatch.setattr(window, "_queue_load_warm", spy)
            fake = _fake_viewport_mip(window, monkeypatch)
            fake["mip"] = neighbours[0]
            window._last_viewport_chunk_target = real_target
            window._on_viewport_changed()
            # The paint-built fit level was never primed: its re-queued prime notifies it (TASK-031.82 D6).
            # The drain also warms the new anchor's other, unvisited neighbour, whose load warm is legit.
            window._level_warmer.run_to_completion()

            assert fit_mip in calls, "the resident fit level never reached _queue_load_warm -- vacuous"
            queued = [m for m, _chunks in window._load_warm_queue]
            if window._load_warmer.is_active:
                queued.append(window._load_warmer.mip)
            assert fit_mip not in queued
        finally:
            conftest.close_window(window)
