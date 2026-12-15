"""The native composite kernel against the numpy path it replaces, byte for
byte. Batch F's oracle: numpy is never re-baselined, so any difference here
is a kernel bug.

Both backends run in one process via composite_backend.use_backend(), over
the same cache's _composite_rect(), which is the exact call every chunk and
patch goes through. Skips when the extension isn't built, unless
DESCAPE_REQUIRE_NATIVE=1 (CI), where a missing or stale build fails instead.

Terrain textures are synthetic 512x512 arrays with distinct per-pixel
content per terrain id: CI has no AoE2 install, so without them only the
flat-colour branch would run, and a solid colour can't expose a wrong uv crop.
"""

from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pytest
from test_clipped_sprites import INK_H, INK_W, MARK_CONST, UX, UY, chunk_cache, ink_sprite, scenario_map  # noqa: F401
from test_farm_terrain import FAKE_FARM_CONST, fake_farm  # noqa: F401 -- fake_farm is a fixture
from test_sprite_chunks import CHUNK, MAP_H, MAP_W
from test_sprite_columns import DIAGONAL_GATE, art  # noqa: F401 -- art is a fixture
from test_sprite_edit_bbox import CONST, EDIT_X, EDIT_Y, Unit, _fixture_scenario, sprite_install  # noqa: F401

from descape import (
    asset_source,
    composite_backend,
    grid_overlay,
    iso_geometry,
    native_composite,
    render_bbox,
    render_cache_common,
    render_iso,
    render_paint,
    render_sloped,
    render_sprites,
    render_units,
    settings,
)
from descape.grid_overlay import grid_bake
from descape.render_cache import FlatChunkCache, IsoChunkCache, SlopedChunkCache
from descape.render_cache_splice import UnitSplice
from descape.scenario_io import load_map_and_units
from descape.view_layers import DEFAULT_LAYERS, LayerState
from testkit.render_family import set_render_cache_global, set_render_global

import conftest

TEXTURE_SIZE = 512
# A spread of real ids, so the textures-off branch gets distinct flat colours too.
TERRAIN_IDS = (0, 1, 2, 3, 6, 9, 10, 13)
FARM_X, FARM_Y = 40, 80
PLAIN_UNIT_CONST = 4  # no sprite in sprite_install's graphic map, so it draws a mark
RISES = range(1, iso_geometry.MAX_ELEVATION + 1)
TILE_PX_LADDER = (16, 32, 64, 96, 128, 192)  # 96 and 192: the native tiers (TASK-599, TASK-601), padded stand-in crops


@pytest.fixture
def native_kernel():
    if composite_backend.available():
        return
    if os.environ.get("DESCAPE_REQUIRE_NATIVE") == "1":
        pytest.fail(f"DESCAPE_REQUIRE_NATIVE=1 but {composite_backend.unavailable_reason}")
    pytest.skip(composite_backend.unavailable_reason)


@pytest.fixture
def native_backend(native_kernel):
    """native_kernel, then the test runs on the native backend even under
    DESCAPE_COMPOSITE=numpy: pooling and pack warms exist only there."""
    with composite_backend.use_backend("native"):
        yield


def _texture(terrain_id: int) -> np.ndarray:
    y, x = np.mgrid[0:TEXTURE_SIZE, 0:TEXTURE_SIZE]
    t = terrain_id + 1
    return np.stack(
        [(x * 7 + y * 13 + t * 31) % 256, (x * y + t * 17) % 256, (x ^ (y * t)) % 256], axis=-1
    ).astype(np.uint8)


@pytest.fixture
def synthetic_textures(monkeypatch):
    conftest.hide_install(monkeypatch)
    cache: dict[int, np.ndarray] = {}

    def fake(terrain_id: int) -> np.ndarray:
        if terrain_id not in cache:
            cache[terrain_id] = _texture(terrain_id)
        return cache[terrain_id]

    # set_install_path_override() calls this on the real lru_cache.
    fake.cache_clear = lambda: None
    monkeypatch.setattr(asset_source, "get_terrain_texture_array", fake)


def _assert_backends_agree(composite, rects) -> None:
    for rect in rects:
        with composite_backend.use_backend("numpy"):
            expected = composite(*rect)
        with composite_backend.use_backend("native"):
            got = composite(*rect)
        assert expected.any(), f"rect {rect} composited to all-black -- proves nothing"
        assert got.shape == expected.shape, rect
        if not np.array_equal(got, expected):
            ys, xs = np.nonzero(np.any(got != expected, axis=-1))
            pytest.fail(
                f"rect {rect}: {ys.size} px differ, first at (y={ys[0]}, x={xs[0]}): "
                f"native {got[ys[0], xs[0]]} vs numpy {expected[ys[0], xs[0]]}"
            )


def _rects(cache, mip: int, anchors) -> list[tuple[int, int, int, int]]:
    """The chunk holding the canvas centre, one straddling chunk edges, and
    one around each anchor (a canvas-absolute tile origin at this mip). Pass
    the map's corner tiles as anchors to get rects hanging off canvas edges."""
    w, h = cache.canvas_dims(mip)
    c = cache.chunk_px
    cx, cy = (w // 2) // c * c, (h // 2) // c * c
    rects = [
        (cx, cy, cx + c, cy + c),
        (w // 2 - c // 2 - 7, h // 2 - c // 3, w // 2 + c // 2 + 5, h // 2 + c // 3 + 9),
    ]
    for ax, ay in anchors:
        rects.append((ax - c // 2 - 5, ay - c // 2 + 3, ax + c // 2 + 11, ay + c // 3))
    return rects


def _corner_tiles(mm) -> list[tuple[int, int]]:
    w, h = mm.map_width, mm.map_height
    return [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]


def _cliff_scenario():
    """sprite_install's template map with every tile at a random height, a
    terrain patchwork, the sprite unit, a plain unit mark and a farm. Random
    heights on 120x120 hit every rise 1..15 on every neighbour side; the
    coverage is asserted, not assumed."""
    scenario = _fixture_scenario()
    mm = scenario.map_manager
    rng = np.random.default_rng(20260924)
    heights = rng.integers(0, iso_geometry.MAX_ELEVATION + 1, size=(mm.map_height, mm.map_width))
    for tile in mm.terrain:
        tile.elevation = int(heights[tile.y, tile.x])
        tile.terrain_id = TERRAIN_IDS[(tile.x // 3 + tile.y // 5) % len(TERRAIN_IDS)]
    scenario.unit_manager.units[1].append(Unit(float(EDIT_X - 8), float(EDIT_Y + 5), PLAIN_UNIT_CONST))
    scenario.unit_manager.units[2].append(Unit(FARM_X + 0.5, FARM_Y + 0.5, FAKE_FARM_CONST))
    for dy, dx in ((0, 1), (1, 0), (-1, 0), (0, -1), (-1, 1)):
        diffs = heights - np.roll(heights, (dy, dx), axis=(0, 1))
        assert set(RISES) <= set(np.unique(diffs).tolist()), f"fixture misses a rise on side {(dy, dx)}"
    return scenario


def _anchor_origins(proj, elevations, tiles):
    return [iso_geometry.tile_screen_origin(x, y, int(elevations[y, x]), proj) for x, y in tiles]


@pytest.mark.parametrize(
    ("sprites", "grid", "textures", "farms"),
    [
        (True, False, True, True), (False, True, True, True), (True, True, False, True), (False, False, False, True),
        (True, True, True, False), (True, False, False, False),
    ],
    ids=["sprites", "grid", "sprites-grid-flat", "flat", "sprites-grid-nofarms", "sprites-flat-nofarms"],
)
def test_stepped_every_mip(native_kernel, sprite_install, fake_farm, synthetic_textures, sprites, grid, textures, farms):  # noqa: F811
    """Pass conditions:
    - the ladder holds every tile_px on TILE_PX_LADDER
    - at every mip, each rect composites equal on both backends and not all-black
    - a nofarms row composites with the farm undraped (Farm Overlay off, sprites on)"""
    scenario = _cliff_scenario()
    mm = scenario.map_manager
    elevations, proj = render_iso.elevations_and_proj(scenario)
    cache = IsoChunkCache(
        scenario, elevations, proj, render_paint.tile_pixels_for_map(mm.map_width, mm.map_height),
        sprites=sprites, layers=LayerState(terrain_textures=textures, farm_overlay=farms),
    )
    assert cache.farms_draped() == (sprites and farms)
    if grid:
        cache.set_grid(grid_bake(True, 60, 2))
    assert {cache.mip_tile_px(m) for m in cache.mip_levels()} == set(TILE_PX_LADDER)
    for mip in cache.mip_levels():
        lvl_proj = cache._level(mip).proj
        anchors = _anchor_origins(lvl_proj, elevations, [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y), *_corner_tiles(mm)])
        _assert_backends_agree(lambda *r, m=mip: cache._composite_rect(m, *r), _rects(cache, mip, anchors))


@pytest.mark.parametrize("pct", [settings.ELEV_STEP_PCT_MIN, settings.ELEV_STEP_PCT_MAX])
def test_stepped_elevation_step_extremes(native_kernel, sprite_install, fake_farm, synthetic_textures, monkeypatch, pct):  # noqa: F811
    """pct 200 empties every contact-shadow band; 25 makes the shallowest cliffs."""
    monkeypatch.setattr(settings, "get_elev_step_pct", lambda: pct)
    scenario = _cliff_scenario()
    mm = scenario.map_manager
    elevations, proj = render_iso.elevations_and_proj(scenario)
    cache = IsoChunkCache(scenario, elevations, proj, render_paint.tile_pixels_for_map(mm.map_width, mm.map_height))
    anchors = _anchor_origins(proj, elevations, [(EDIT_X, EDIT_Y), *_corner_tiles(mm)])
    _assert_backends_agree(lambda *r: cache._composite_rect(0, *r), _rects(cache, 0, anchors))


@pytest.mark.parametrize("sprites", [True, False], ids=["sprites", "marks"])
@pytest.mark.parametrize(("grid", "textures"), [(True, True), (False, False)], ids=["grid", "flat"])
def test_flat_every_mip(native_kernel, sprite_install, fake_farm, synthetic_textures, sprites, grid, textures):  # noqa: F811
    """Flat shares the rgba blit (icons) and the grid lerp with the iso paths."""
    scenario = _cliff_scenario()
    mm = scenario.map_manager
    cache = FlatChunkCache(
        scenario, render_paint.tile_pixels_for_map(mm.map_width, mm.map_height),
        sprites=sprites, layers=LayerState(terrain_textures=textures),
    )
    if grid:
        cache.set_grid(grid_bake(True, 60, 2))
    for mip in cache.mip_levels():
        px = cache.mip_tile_px(mip)
        anchors = [(x * px, y * px) for x, y in [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y), *_corner_tiles(mm)]]
        _assert_backends_agree(lambda *r, m=mip: cache._composite_rect(m, *r), _rects(cache, mip, anchors))


class _CountingKernel:
    """Counts calls per kernel entry point, passing each through."""

    def __init__(self, module):
        self._module = module
        self.calls: dict[str, int] = {}

    def __getattr__(self, name):
        fn = getattr(self._module, name)

        def counted(*args):
            self.calls[name] = self.calls.get(name, 0) + 1
            return fn(*args)

        return counted


def _count_native_calls(composite, dims) -> dict[str, int]:
    w, h = dims
    with composite_backend.use_backend("native"):
        counter = _CountingKernel(composite_backend.native)
        composite_backend.native = counter  # use_backend restores it on exit
        for x, y in ((w // 4, h // 4), (w // 2, h // 2), (3 * w // 4, 3 * h // 4)):
            composite(x - 512, y - 512, x + 512, y + 512)
    return counter.calls


def _per_tile_iso(cache, mip: int = 0):
    """composite_rect_iso over the cache's own level state but with no unit
    pack: the per-tile native path every non-cache caller takes, and the N2
    fallback."""
    lvl = cache._level(mip)
    return lambda *r: render_iso.composite_rect_iso(
        cache.scenario, *r, cache.elevations, lvl.proj, lvl.tile_px, cache.units_by_tile, lvl.building_bboxes,
        cache.with_units, sprites=lvl.sprites, bystander_grid=lvl.bystander_grid, layers=cache.layers, grid=cache.grid,
    )


def _per_tile_sloped(cache):
    return lambda *r: render_sloped.composite_rect_sloped(
        cache.scenario, *r, cache.corner_rise, cache.proj, cache.tile_px, cache.units_by_tile, cache.building_bboxes,
        cache.with_units, sprites=cache.sprites, bystander_grid=cache.bystander_grid, layers=cache.layers, grid=cache.grid,
        fold=cache.fold,
    )


def _all_on_caches(tile_px: int):
    scenario = _cliff_scenario()
    elevations, proj = render_iso.elevations_and_proj(scenario)
    stepped = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)
    stepped.set_grid(grid_bake(True, 60, 2))
    s_scenario = _sloped_scenario()
    s_elevations, corner_rise, s_proj = render_sloped.sloped_elevations_and_proj(s_scenario)
    sloped = SlopedChunkCache(s_scenario, s_elevations, corner_rise, s_proj, tile_px, sprites=True)
    sloped.set_grid(grid_bake(True, 60, 2))
    # Both levels built up front, so a counted composite never pays a level build's .sld walk.
    stepped._level(0)
    sloped._level(0)
    return scenario, stepped, sloped


def test_native_path_is_actually_taken(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """Guards the oracle itself: equal output means nothing if the render modules
    never reaches the kernel. A cache composite is exactly one whole-rect
    call, never the per-tile fallback; a pack-less composite takes every
    per-tile entry point."""
    mm = _cliff_scenario().map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    scenario, stepped, sloped = _all_on_caches(tile_px)

    calls = _count_native_calls(lambda *r: stepped._composite_rect(0, *r), stepped.canvas_dims())
    assert calls.keys() == {"composite_iso"}, calls
    calls = _count_native_calls(_per_tile_iso(stepped), stepped.canvas_dims())
    assert {"render_tile_iso", "paint_solid", "lerp", "blit_rgba"} <= calls.keys(), calls

    calls = _count_native_calls(lambda *r: sloped._composite_rect(0, *r), sloped.canvas_dims())
    assert calls.keys() == {"composite_sloped"}, calls
    calls = _count_native_calls(_per_tile_sloped(sloped), sloped.canvas_dims())
    assert {"paint_sloped", "paint_solid", "lerp", "blit_rgba"} <= calls.keys(), calls

    flat = FlatChunkCache(scenario, tile_px, sprites=True)
    flat.set_grid(grid_bake(True, 60, 2))
    calls = _count_native_calls(lambda *r: flat._composite_rect(0, *r), flat.canvas_dims())
    assert {"lerp", "blit_rgba"} <= calls.keys(), calls


@pytest.mark.parametrize("mip", [-1, -2])
def test_native_path_is_actually_taken_at_coarse_mips(native_kernel, sprite_install, fake_farm, synthetic_textures, mip):  # noqa: F811
    """test_native_path_is_actually_taken's whole-rect half at a coarse level,
    where zoomed-out panning composites. Pass conditions, Stepped and Sloped:
    - the level is on the cache's ladder
    - each of _count_native_calls()' three composites at that level is exactly one whole-rect kernel
      call, never the per-tile fallback: three calls of that one entry point, nothing else"""
    mm = _cliff_scenario().map_manager
    _scenario, stepped, sloped = _all_on_caches(render_paint.tile_pixels_for_map(mm.map_width, mm.map_height))
    for cache, entry in ((stepped, "composite_iso"), (sloped, "composite_sloped")):
        assert mip in cache.mip_levels(), (cache.style, cache.mip_levels())
        cache._level(mip)
        calls = _count_native_calls(lambda *r, c=cache: c._composite_rect(mip, *r), cache.canvas_dims(mip))
        assert calls == {entry: 3}, (cache.style, calls)


class _UnpaddingKernel:
    """Hands composite_iso/_sloped each texture cut back to its 512 period,
    the unpadded shape a 96 crop would read past."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        fn = getattr(self._module, name)
        if name not in ("composite_iso", "composite_sloped"):
            return fn

        def unpadded(*args):
            args = list(args)
            (i,) = [i for i, a in enumerate(args) if isinstance(a, tuple) and len(a) == 3 and isinstance(a[0], list)]
            arrays, flat, sizes = args[i]
            cut = [None if a is None else np.ascontiguousarray(a[: int(s), : int(s)]) for a, s in zip(arrays, sizes, strict=False)]
            assert any(c is not None and c.shape != a.shape for c, a in zip(cut, arrays, strict=True)), "nothing padded -- vacuous"
            args[i] = (cut, flat, sizes)
            return fn(*args)

        return unpadded


def test_the_kernel_refuses_an_unpadded_texture_at_the_native_tier(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """A crop at 96 on an unpadded 512 texture would read past it under
    nogil; the kernel raises instead (TASK-599)."""
    mm = _cliff_scenario().map_manager
    _scenario, stepped, sloped = _all_on_caches(render_paint.tile_pixels_for_map(mm.map_width, mm.map_height))
    for cache in (stepped, sloped):
        (mip,) = [m for m in cache.mip_levels() if cache.mip_tile_px(m) == 96]
        cache._level(mip)
        w, h = cache.canvas_dims(mip)
        with composite_backend.use_backend("native"):
            composite_backend.native = _UnpaddingKernel(composite_backend.native)  # use_backend restores it on exit
            with pytest.raises(ValueError, match="crop pad"):
                cache._composite_rect(mip, w // 2 - 256, h // 2 - 256, w // 2 + 256, h // 2 + 256)


def test_per_tile_path_backends_agree(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """N1's per-tile kernel stays covered: it is every pack-less caller's path
    and the whole-rect path's fallback."""
    mm = _cliff_scenario().map_manager
    _scenario, stepped, sloped = _all_on_caches(render_paint.tile_pixels_for_map(mm.map_width, mm.map_height))
    for mip in stepped.mip_levels():
        anchors = _anchor_origins(stepped._level(mip).proj, stepped.elevations, [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y)])
        _assert_backends_agree(_per_tile_iso(stepped, mip), _rects(stepped, mip, anchors))
    anchors = _anchor_origins(sloped.proj, sloped.elevations, [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y)])
    _assert_backends_agree(_per_tile_sloped(sloped), _rects(sloped, 0, anchors))


def test_a_rise_past_the_tables_falls_back_per_tile(native_kernel, sprite_install, fake_farm, synthetic_textures, monkeypatch):  # noqa: F811
    """The kernel refuses a rise its tables don't hold, painting nothing, and
    the rect is composited per tile instead: same pixels, both paths called."""
    monkeypatch.setattr(native_composite, "MAX_RISE", 1)
    native_composite.stepped_tables.cache_clear()
    try:
        mm = _cliff_scenario().map_manager
        _scenario, stepped, _sloped = _all_on_caches(render_paint.tile_pixels_for_map(mm.map_width, mm.map_height))
        composite = lambda *r: stepped._composite_rect(0, *r)  # noqa: E731
        calls = _count_native_calls(composite, stepped.canvas_dims())
        assert {"composite_iso", "render_tile_iso"} <= calls.keys(), calls
        anchors = _anchor_origins(stepped.proj, stepped.elevations, [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y)])
        _assert_backends_agree(composite, _rects(stepped, 0, anchors))
    finally:
        native_composite.stepped_tables.cache_clear()


# The hill's summit, four tiles in front of the sprite unit: the tiles there
# stand above its base and cover the lower part of its ink (GH #107's rule).
# With the summit under the unit its opaque black square hid every centre rect.
SUMMIT_X, SUMMIT_Y = EDIT_X - 4, EDIT_Y + 4


def _sloped_scenario():
    """A +-1 hill on the template (Sloped's legal shape), with the same
    terrain patchwork and units as the Stepped fixture."""
    scenario = _fixture_scenario()
    mm = scenario.map_manager
    for tile in mm.terrain:
        d = max(abs(tile.x - SUMMIT_X), abs(tile.y - SUMMIT_Y))
        tile.elevation = max(0, iso_geometry.MAX_ELEVATION - d // 2)
        tile.terrain_id = TERRAIN_IDS[(tile.x // 3 + tile.y // 5) % len(TERRAIN_IDS)]
    scenario.unit_manager.units[1].append(Unit(float(EDIT_X - 8), float(EDIT_Y + 5), PLAIN_UNIT_CONST))
    scenario.unit_manager.units[2].append(Unit(FARM_X + 0.5, FARM_Y + 0.5, FAKE_FARM_CONST))
    return scenario


@pytest.mark.parametrize("tile_px", TILE_PX_LADDER)
@pytest.mark.parametrize(
    ("sprites", "grid", "textures", "farms"),
    [(True, True, True, True), (False, False, False, True), (True, True, True, False)],
    ids=["all-on", "flat", "nofarms"],
)
def test_sloped_every_tile_px(
    native_kernel, sprite_install, fake_farm, synthetic_textures, monkeypatch, tile_px, sprites, grid, textures, farms,  # noqa: F811
):
    """Each tile_px on the Stepped ladder gets its own cache, checked at its
    level 0, so every tile_px is covered whatever a cache's own ladder holds.
    Pass conditions:
    - each rect composites equal on both backends and not all-black
    - the nofarms row composites with the farm undraped (Farm Overlay off, sprites on)"""
    set_render_global(monkeypatch, "tile_pixels_for_map", lambda w, h: tile_px)
    scenario = _sloped_scenario()
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
    cache = SlopedChunkCache(
        scenario, elevations, corner_rise, proj, tile_px, sprites=sprites,
        layers=LayerState(terrain_textures=textures, farm_overlay=farms),
    )
    assert cache.farms_draped() == (sprites and farms)
    if grid:
        cache.set_grid(grid_bake(True, 60, 2))
    anchors = _anchor_origins(proj, elevations, [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y), *_corner_tiles(scenario.map_manager)])
    _assert_backends_agree(lambda *r: cache._composite_rect(0, *r), _rects(cache, 0, anchors))


@pytest.mark.parametrize(("sprites", "grid", "textures"), [(True, True, True), (False, False, False)], ids=["all-on", "flat"])
def test_sloped_every_mip(native_kernel, sprite_install, fake_farm, synthetic_textures, sprites, grid, textures):  # noqa: F811
    """One Sloped cache's own ladder, coarse levels included (TASK-031.60) and +1 (TASK-146).
    Pass conditions:
    - the ladder reaches mips -1, -2 and +1
    - at every mip, each rect composites equal on both backends and not all-black"""
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
    cache = SlopedChunkCache(
        scenario, elevations, corner_rise, proj, render_paint.tile_pixels_for_map(mm.map_width, mm.map_height),
        sprites=sprites, layers=LayerState(terrain_textures=textures),
    )
    if grid:
        cache.set_grid(grid_bake(True, 60, 2))
    assert {-1, -2, FINE} <= set(cache.mip_levels()), cache.mip_levels()
    for mip in cache.mip_levels():
        lvl_proj = cache._level(mip).proj
        anchors = _anchor_origins(lvl_proj, elevations, [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y), *_corner_tiles(mm)])
        _assert_backends_agree(lambda *r, m=mip: cache._composite_rect(m, *r), _rects(cache, mip, anchors))


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_removed_farms_outline_only_drape_agrees_on_both_backends(native_kernel, sprite_install, fake_farm, synthetic_textures, style):  # noqa: F811
    """TASK-704: a ghosted farm's tiles carry no farm terrain (farm_tid -1) but keep their outline."""
    scenario = _cliff_scenario() if style == "stepped" else _sloped_scenario()
    mm = scenario.map_manager
    scenario.unit_manager.units[2][-1].status = 7  # Unit State "Remove"
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scenario)
        cache = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)
    else:
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
        cache = SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=True)
    anchors = _anchor_origins(proj, elevations, [(FARM_X, FARM_Y), (FARM_X + 1, FARM_Y + 1)])
    _assert_backends_agree(lambda *r: cache._composite_rect(0, *r), _rects(cache, 0, anchors))
    farm = cache._level(0).sprites.farm_by_tile.get((FARM_X, FARM_Y))
    assert farm is not None and farm[0] is None, "the Removed farm kept its farm terrain, so nothing new is tested"


@pytest.fixture
def file_textures(tmp_path, monkeypatch):
    """Each terrain's _texture() saved as a PNG behind get_terrain_texture_path, so
    every level crops its own terrain_texture_size() array resized from the file (GH #326)."""
    import functools

    from PIL import Image

    def path_for(terrain_id: int):
        path = tmp_path / f"t{terrain_id}.png"
        if not path.exists():
            Image.fromarray(_texture(terrain_id)).save(path)
        return path

    monkeypatch.setattr(asset_source, "get_terrain_texture_path", functools.cache(path_for))
    asset_source.clear_install_caches()
    yield
    asset_source.clear_install_caches()


def _style_cache(style: str, scenario):
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "flat":
        return FlatChunkCache(scenario, tile_px), None
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scenario)
        return IsoChunkCache(scenario, elevations, proj, tile_px), elevations
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
    return SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px), elevations


@pytest.mark.parametrize("style", ["flat", "stepped", "sloped"])
def test_file_backed_textures_agree_on_both_backends_at_every_level(native_kernel, sprite_install, fake_farm, file_textures, style):  # noqa: F811
    """GH #326: real-size textures, one size per level, every level of each style's ladder."""
    scenario = _sloped_scenario() if style == "sloped" else _cliff_scenario()
    mm = scenario.map_manager
    cache, elevations = _style_cache(style, scenario)
    assert len(cache.mip_levels()) > 2, cache.mip_levels()
    for mip in cache.mip_levels():
        px = cache.mip_tile_px(mip)
        tiles = [(EDIT_X, EDIT_Y), (FARM_X, FARM_Y), *_corner_tiles(mm)]
        if style == "flat":
            anchors = [(x * px, y * px) for x, y in tiles]
        else:
            anchors = _anchor_origins(cache._level(mip).proj, elevations, tiles)
        _assert_backends_agree(lambda *r, m=mip: cache._composite_rect(m, *r), _rects(cache, mip, anchors))


def test_a_tiles_crop_repeats_every_span_tiles_at_every_level(tmp_path, monkeypatch):
    """GH #326: the ground pattern covers TERRAIN_TEXTURE_SPAN tiles at every zoom.
    A random texture: _texture()'s own pattern repeats at half its side."""
    import functools
    from types import SimpleNamespace

    from PIL import Image

    path = tmp_path / "noise.png"
    Image.fromarray(np.random.default_rng(326).integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(path)
    monkeypatch.setattr(asset_source, "get_terrain_texture_path", functools.cache(lambda _tid: path))
    asset_source.clear_install_caches()
    span = asset_source.TERRAIN_TEXTURE_SPAN
    for px in (16, 32, 48, 64, 96, 128, 192):
        def block(x, y, px=px):
            return render_paint._top_block(SimpleNamespace(x=x, y=y, terrain_id=3), px)

        assert block(2, 5).shape == (px, px, 3)
        assert np.array_equal(block(2, 5), block(2 + span, 5 + span)), px
        assert not np.array_equal(block(2, 5), block(3, 5)), px
        assert not np.array_equal(block(2, 5), block(2 + span // 2, 5)), px


# --- two-pass compositing, sprites on (GH #107) ------------------------------
#
# tests/test_clipped_sprites.py holds each backend to an independent expected
# image. These hold the kernel to the numpy path rect by rect, on that
# module's map and soft-edged sprite, whose ink crosses several chunk seams.

_STEP = {(x, y): 2 for x in range(MAP_W) for y in range(MAP_H) if y - x >= 2}
_RAMP = {(x, y): min(3, max(0, y - x)) for x in range(MAP_W) for y in range(MAP_H)}
# name -> (heights, base level, the styles in which some tile covers some ink)
TWO_PASS_CASES = {
    "step": (_STEP, 0, ("stepped", "sloped")),
    "ramp": (_RAMP, 0, ("stepped", "sloped")),
    # Sloped draws a pit at its neighbours' level, sprite included: nothing stands above it.
    "pit": ({(UX, UY): 0}, 1, ("stepped",)),
    "flat": ({}, 2, ()),
}


def _count_restored(monkeypatch) -> list[int]:
    """Ink pixels each render_paint._restore_under call gave back to the terrain,
    one entry per call: empty when the pre-scan skipped the occlusion pass."""
    restored: list[int] = []
    real = render_paint._restore_under

    def counted(img, terrain, ink, *args, **kwargs):
        before = int((ink != render_paint.INK_NONE).sum())
        real(img, terrain, ink, *args, **kwargs)
        restored.append(before - int((ink != render_paint.INK_NONE).sum()))

    set_render_global(monkeypatch, "_restore_under", counted)
    return restored


@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("case", list(TWO_PASS_CASES))
def test_two_pass_backends_agree(native_kernel, ink_sprite, synthetic_textures, monkeypatch, style, case):  # noqa: F811
    """Stepped step, ramp, pit and flat ground, in both styles: every chunk
    the sprite's ink touches, and one rect across all their seams."""
    heights, base, occluding = TWO_PASS_CASES[case]
    cache = chunk_cache(style, scenario_map(heights, base=base, marks=((UX - 2, UY + 1), (UX + 2, UY - 2))))
    ((draw, ax, ay, _rise, _order),) = render_sprites.unpacked(cache._level(0).sprites.by_anchor[(UX, UY)])
    x0, y0 = ax - draw.hotspot_x, ay - draw.hotspot_y
    x1, y1 = x0 + INK_W, y0 + INK_H
    rects = [
        (cx, cy, cx + CHUNK, cy + CHUNK)
        for cy in range(y0 // CHUNK * CHUNK, y1, CHUNK) for cx in range(x0 // CHUNK * CHUNK, x1, CHUNK)
    ]
    assert len(rects) >= 4, "the ink sits inside one chunk -- no seam crossed"
    rects.append((x0 - 5, y0 + 3, x1 + 11, y1 - 7))

    restored = _count_restored(monkeypatch)
    _assert_backends_agree(lambda *r: cache._composite_rect(0, *r), rects)
    if style in occluding:
        assert sum(restored) > 0, "no tile covered any ink -- the occlusion step ran over nothing"
    else:
        assert not restored, "the pre-scan did not skip the occlusion pass"

    with composite_backend.use_backend("native"):
        counter = _CountingKernel(composite_backend.native)
        composite_backend.native = counter  # use_backend restores it on exit
        for rect in rects:
            cache._composite_rect(0, *rect)
    assert counter.calls.keys() == {"composite_iso" if style == "stepped" else "composite_sloped"}, counter.calls


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_unit_pack_rows_carry_each_units_base_rise(ink_sprite, style):  # noqa: F811
    """The fifth row column is the rise the numpy path records in its ink
    plane: a sprite's own, a mark's, and for a Sloped mark conforming to its
    tile that tile's lowest corner."""
    centred, off_centre = (UX - 1, UY + 1), (UX - 2, UY)  # both on the ramp's slope
    scn = scenario_map(_RAMP, marks=(centred,))
    off_unit = Unit(off_centre[0] + 0.25, off_centre[1] + 0.75, MARK_CONST)
    scn.unit_manager.units[1].append(off_unit)
    cache = chunk_cache(style, scn)
    lvl = cache._level(0)
    heights = cache.corner_rise if style == "sloped" else cache.elevations
    pack = native_composite.UnitPack(style == "sloped", MAP_W, MAP_H, lvl.proj, cache.units_by_tile, lvl.sprites, 0, heights)
    pack.ensure(np.arange(MAP_W * MAP_H))
    assert pack.rows.shape[1] == native_composite.ROW_W == 5
    rows = {(t % MAP_W, t // MAP_W): r for t, r in _pack_rows(pack).items()}

    ((_draw, _ax, _ay, sprite_rise, _order),) = lvl.sprites.by_anchor[(UX, UY)]
    ((kind, *_rest, rise),) = rows[(UX, UY)]
    assert (kind, rise) == (native_composite.ROW_SPRITE, sprite_rise)
    if style == "stepped":
        step = lvl.proj.elev_step
        want = {
            tile: (native_composite.ROW_MARK, int(cache.elevations[tile[1], tile[0]]) * step)
            for tile in (centred, off_centre)
        }
    else:
        floor = render_sloped._sloped_tile_floor(cache.corner_rise, *off_centre)
        want = {
            centred: (native_composite.ROW_CONFORM, render_sloped._sloped_tile_floor(cache.corner_rise, *centred)),
            off_centre: (native_composite.ROW_MARK, render_sloped._sloped_mark_rise(off_unit, cache.corner_rise)),
        }
        assert want[off_centre][1] != floor, "the off-centre mark sits on its tile's floor -- pick a steeper tile"
    for tile, (want_kind, want_rise) in want.items():
        ((kind, *_rest, rise),) = rows[tile]
        assert (kind, rise) == (want_kind, want_rise), tile
    assert len({r[-1] for tile_rows in rows.values() for r in tile_rows}) > 1, "every row has one rise -- vacuous"


# --- N2 invalidation: edits through the real funnels ------------------------

NEW_TERRAIN_ID = 17  # not in TERRAIN_IDS, so a paint adds a texture the map never had


def _edit_cache(style: str, scenario, sprites: bool, layers: LayerState = DEFAULT_LAYERS, grid=None):
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scenario)
        cache = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=sprites, layers=layers)
    else:
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
        cache = SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=sprites, layers=layers)
    cache.set_grid(grid_bake(True, 60, 2) if grid is None else grid)
    return cache


def _patch_tiles(cache, style: str, scenario, tiles, sprites: bool) -> None:
    """The viewer's edit funnel: dirty bbox (which syncs cache.elevations and
    reports the tiles whose elevation moved), then patch()."""
    w = scenario.map_manager.map_width
    dirty = [y * w + x for x, y in tiles]
    changed: set = set()
    bbox_fn = render_bbox.dirty_screen_bbox_iso if style == "stepped" else render_bbox.dirty_screen_bbox_sloped
    bbox = bbox_fn(
        scenario, dirty, cache.elevations, cache.proj, with_units=True, with_sprites=sprites,
        elevation_changed=changed,
    )
    assert bbox is not None
    cache.patch(bbox, elevation_changed=changed)


FINE = 1  # the template's finer level (128 px), on both styles' ladder since TASK-146
# The tiles the edit checks below paint, raise or move a unit to or from, so a +1 rect over them sees each edit.
FINE_TILES = (
    (EDIT_X - 1, EDIT_Y - 1), (EDIT_X + 1, EDIT_Y + 1), (EDIT_X - 3, EDIT_Y + 2), (EDIT_X - 2, EDIT_Y - 4),
    (EDIT_X - 8, EDIT_Y + 5), (EDIT_X - 7, EDIT_Y + 4), (EDIT_X - 13, EDIT_Y + 7),
    (FARM_X - 1, FARM_Y), (FARM_X + 1, FARM_Y + 1), (FARM_X + 4, FARM_Y - 4),
)


def _fine_rect(cache) -> tuple[int, int, int, int]:
    """The +1 rect the edit checks compare: FINE_TILES' swept level-0 bounds,
    converted to +1. A whole +1 level of the 120x120 template is 118M px."""
    assert FINE in cache.mip_levels(), cache.mip_levels()
    boxes = np.array([iso_geometry.tile_screen_bounds_swept(x, y, cache.proj) for x, y in FINE_TILES])
    lo, hi = boxes.min(axis=0), boxes.max(axis=0)
    x0, y0, x1, y1 = cache._bbox_to_level(FINE, (int(lo[0]), int(lo[1]), int(hi[2]), int(hi[3])))
    w, h = cache.canvas_dims(FINE)
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def _compare_rect(cache, mip: int) -> tuple[int, int, int, int]:
    """The whole canvas at mip <= 0, the _fine_rect() at FINE."""
    return _fine_rect(cache) if mip == FINE else (0, 0, *cache.canvas_dims(mip))


def _warm_levels(cache) -> None:
    """Every level _assert_matches_fresh() compares, resident: a chunk evicted
    and recomposited fresh would hide a stale one."""
    cache.max_bytes *= 8
    for m in (0, -1, FINE):
        cache.render_rect(*_compare_rect(cache, m), mip=m)


def _assert_matches_fresh(cache, style: str, scenario, sprites: bool, what: str) -> None:
    mips = [m for m in cache.mip_levels() if m in (0, -1, FINE)]
    assert FINE in mips, mips
    with composite_backend.use_backend("numpy"):
        fresh = _edit_cache(style, scenario, sprites)
        want = {m: fresh.render_rect(*_compare_rect(cache, m), mip=m) for m in mips}
    with composite_backend.use_backend("native"):
        for m in mips:
            got = cache.render_rect(*_compare_rect(cache, m), mip=m)
            if not np.array_equal(got, want[m]):
                ys, xs = np.nonzero(np.any(got != want[m], axis=-1))
                pytest.fail(f"{style} mip {m} after {what}: {ys.size} px differ, first at (y={ys[0]}, x={xs[0]})")


def _pack_of(cache, style: str):
    # Read off the level, not through Sloped's _unit_pack alias, which would build a stale level first.
    return cache._levels[0].unit_pack


@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("sprites", [False, True], ids=["marks", "sprites"])
def test_edits_through_the_real_funnels_match_a_fresh_render(
    native_kernel, sprite_install, fake_farm, synthetic_textures, style, sprites,  # noqa: F811
):
    """One live native cache, warm at every compared level, taken through a
    terrain paint of an id the map never had, elevation edits beside a grid
    edge and under a mark, a sprite and a farm, and unit moves. After each,
    the whole canvas must equal a fresh numpy render of the edited scenario.
    The unit pack must survive the elevation and move edits as a refresh
    (same object), so the splice-tile path is what these compare.
    Then a single Delete of the moved mark and an Elevate under the sprite unit:
    - the delete goes through the splice path (can_splice)
    - after each, the whole canvas at mips 0 and -1, and the _fine_rect() at +1, equal a fresh numpy render
    - after each, the unit pack is the same object (refreshed, not rebuilt)"""
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    mark = scenario.unit_manager.units[1][-1]
    farm = scenario.unit_manager.units[2][-1]
    assert mark.unit_const == PLAIN_UNIT_CONST and farm.unit_const == FAKE_FARM_CONST
    with composite_backend.use_backend("native"):
        cache = _edit_cache(style, scenario, sprites)
        _warm_levels(cache)
    assert _pack_of(cache, style) is not None
    refreshed = []

    def elevate(x, y, what):
        tile = mm.terrain[y * mm.map_width + x]
        tile.elevation += 1 if tile.elevation < iso_geometry.MAX_ELEVATION else -1
        pack = _pack_of(cache, style)
        with composite_backend.use_backend("native"):
            _patch_tiles(cache, style, scenario, [(x, y)], sprites)
        _assert_matches_fresh(cache, style, scenario, sprites, what)
        # A Sloped headroom change rebuilds only the bboxes, so it keeps the pack too.
        assert _pack_of(cache, style) is pack, f"{what} rebuilt the unit pack instead of refreshing it"
        refreshed.append(what)

    painted = [(EDIT_X + dx, EDIT_Y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    painted += [(int(mark.x), int(mark.y)), (FARM_X - 1, FARM_Y)]
    for x, y in painted:
        mm.terrain[y * mm.map_width + x].terrain_id = NEW_TERRAIN_ID
    with composite_backend.use_backend("native"):
        _patch_tiles(cache, style, scenario, painted, sprites)
    _assert_matches_fresh(cache, style, scenario, sprites, "a paint of a new terrain id")

    # (x-1, y) owns its x_high grid edge only while the two heights differ.
    elevate(EDIT_X - 3, EDIT_Y + 2, "an elevation edit flipping a -x neighbour's grid edge")
    elevate(EDIT_X - 2, EDIT_Y - 4, "an elevation edit flipping a -y neighbour's grid edge")
    elevate(int(mark.x), int(mark.y), "an elevation edit under a mark")
    elevate(EDIT_X, EDIT_Y, "an elevation edit under the sprite unit")
    elevate(FARM_X, FARM_Y, "an elevation edit under a farm")
    if style == "sloped":
        elevate(int(mark.x) + 1, int(mark.y) - 1, "an elevation edit moving a mark's corner")
    assert len(refreshed) >= 4, refreshed
    pack = _pack_of(cache, style)

    for unit, player_id, (nx, ny), what in (
        (mark, 1, (EDIT_X - 12.25, EDIT_Y + 7.75), "an off-centre mark move"),
        (farm, 2, (FARM_X + 4.5, FARM_Y - 3.5), "a farm move"),
    ):
        index = scenario.unit_manager.units[player_id].index(unit)
        old_own = (int(unit.x), int(unit.y))
        old_tiles = tuple(render_units.unit_occupied_tiles(unit, mm.map_width, mm.map_height))
        unit.x, unit.y = nx, ny
        scenario.unit_gen += 1
        splice = UnitSplice(
            player_id, index, unit, old_own, (int(nx), int(ny)), old_tiles,
            tuple(render_units.unit_occupied_tiles(unit, mm.map_width, mm.map_height)),
        )
        with composite_backend.use_backend("native"):
            assert cache.can_splice([splice])
            cache.invalidate_units([splice])
            cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
        _assert_matches_fresh(cache, style, scenario, sprites, what)
    assert _pack_of(cache, style) is pack, "a unit splice rebuilt the unit pack instead of refreshing it"

    # The viewer's single Delete: a removal splice, new tiles empty.
    index = scenario.unit_manager.units[1].index(mark)
    old_tiles = tuple(render_units.unit_occupied_tiles(mark, mm.map_width, mm.map_height))
    scenario.unit_manager.units[1].remove(mark)
    scenario.unit_gen += 1
    splice = UnitSplice(1, index, mark, (int(mark.x), int(mark.y)), None, old_tiles, ())
    with composite_backend.use_backend("native"):
        assert cache.can_splice([splice])
        cache.invalidate_units([splice])
        cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
    _assert_matches_fresh(cache, style, scenario, sprites, "a mark delete")
    assert _pack_of(cache, style) is pack, "a delete splice rebuilt the unit pack instead of refreshing it"
    elevate(EDIT_X, EDIT_Y, "an elevation edit under the sprite unit after a delete")


TOGGLE_MIPS = (0, -1, FINE)


def _canvas_vs_fresh(cache, style: str, scenario, what: str) -> dict[int, np.ndarray]:
    """Fails unless the live cache's canvas at TOGGLE_MIPS (_compare_rect(): +1
    over its _fine_rect()), composited natively, equals a fresh numpy cache
    built in its sprite, layer and grid state. Returns the fresh canvases."""
    with composite_backend.use_backend("numpy"):
        fresh = _edit_cache(style, scenario, cache.sprites_enabled, cache.layers, cache.grid)
        want = {m: fresh.render_rect(*_compare_rect(cache, m), mip=m) for m in TOGGLE_MIPS}
    with composite_backend.use_backend("native"):
        for m in TOGGLE_MIPS:
            got = cache.render_rect(*_compare_rect(cache, m), mip=m)
            if not np.array_equal(got, want[m]):
                ys, xs = np.nonzero(np.any(got != want[m], axis=-1))
                pytest.fail(f"{style} mip {m} after {what}: {ys.size} px differ, first at (y={ys[0]}, x={xs[0]})")
    return want


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_live_toggles_match_a_fresh_render(native_kernel, sprite_install, fake_farm, synthetic_textures, style):  # noqa: F811
    """View toggles on one live native cache, warm at mips 0, -1 and +1 (its
    _fine_rect()), applied through the cache methods the viewer calls
    (set_sprites_enabled, set_layers, and set_grid with MapView.grid_spec()'s
    off value). Pass conditions:
    - the ladder holds TOGGLE_MIPS, and the farm starts draped
    - before any toggle and after each, each mip's compared canvas equals a fresh numpy cache in that state
    - each toggle changed some compared canvas (not vacuous)"""
    scenario = _sloped_scenario()
    with composite_backend.use_backend("native"):
        cache = _edit_cache(style, scenario, sprites=True)
        cache.max_bytes *= 8  # every compared level stays resident
    assert set(TOGGLE_MIPS) <= set(cache.mip_levels()) and cache.farms_draped()
    prev = _canvas_vs_fresh(cache, style, scenario, "the initial warm")
    toggles = (
        ("sprites off", lambda: cache.set_sprites_enabled(False)),
        ("sprites on", lambda: cache.set_sprites_enabled(True)),
        ("farms off", lambda: cache.set_layers(dataclasses.replace(cache.layers, farm_overlay=False))),
        ("grid off", lambda: cache.set_grid(grid_overlay.DEFAULT_GRID)),
        ("textures off", lambda: cache.set_layers(dataclasses.replace(cache.layers, terrain_textures=False))),
        ("textures on", lambda: cache.set_layers(dataclasses.replace(cache.layers, terrain_textures=True))),
    )
    for what, toggle in toggles:
        with composite_backend.use_backend("native"):
            toggle()
        now = _canvas_vs_fresh(cache, style, scenario, what)
        assert any(not np.array_equal(now[m], prev[m]) for m in TOGGLE_MIPS), f"{what} changed nothing -- vacuous"
        prev = now


def _pack_rows(pack) -> dict[int, list[tuple]]:
    idx = pack.index.reshape(-1, 2)
    return {
        t: [tuple(r) for r in pack.rows[s : s + n].tolist()]
        for t, (s, n) in enumerate(idx.tolist()) if n
    }


def _assert_packs_equal(bulk, tilewise):
    for name in ("index", "farm_tid", "farm_mask", "farm_rgb", "ready"):
        assert np.array_equal(getattr(bulk, name), getattr(tilewise, name)), name
    assert np.array_equal(bulk.rows[: bulk.n], tilewise.rows[: tilewise.n]), "rows (including slot ids)"
    assert (bulk.n, bulk.garbage, bulk.has_farms) == (tilewise.n, tilewise.garbage, tilewise.has_farms)
    assert len(bulk._rgbas) == len(tilewise._rgbas)
    for got, want in zip(bulk._rgbas, tilewise._rgbas, strict=True):
        assert got[0] is want[0], "slot source identity/order"
        assert np.array_equal(got[1], want[1]), "contiguous slot pixels"


def _test_map_packs(style, sprites):
    scenario = load_map_and_units(conftest.TEST_MAP_PATH)
    cache = _edit_cache(style, scenario, sprites)
    lvl = cache._level(0)
    mm = scenario.map_manager
    packs = [
        native_composite.UnitPack(
            style == "sloped", mm.map_width, mm.map_height, lvl.proj, cache.units_by_tile, lvl.sprites,
            0, cache._level_heights(lvl), cache._level_fold(),
        ) for _ in range(2)
    ]
    return cache, packs[0], packs[1]


@pytest.mark.test_map
@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("sprites", [False, True], ids=["marks", "sprites"])
def test_bulk_pending_matches_tilewise_on_the_test_map(native_backend, art, style, sprites):  # noqa: F811
    _cache, bulk, tilewise = _test_map_packs(style, sprites)
    ubt = dict(reversed(list(bulk._ubt.items())))
    unit_color = next(entries[0] for entries in ubt.values() if entries)
    t = int(bulk.pending()[0])
    x, y = t % bulk.w, t // bulk.w
    # Each off-map coordinate aliases a pending flat index if the bounds check is lost.
    offmap = [(x - bulk.w, y + 1), (x + bulk.w, y - 1), (t + bulk.w, -1), (t - bulk.w * bulk.h, bulk.h)]
    ubt.update({key: [unit_color] for key in offmap})
    layer = bulk._sprites
    if sprites:
        assert layer.by_anchor and layer.farm_by_tile, "no sprite/farm source -- vacuous"
        anchors = dict(reversed(list(layer.by_anchor.items())))
        draws = next(iter(anchors.values()))
        anchors.update(dict.fromkeys(offmap, draws))
        farms = dict(layer.farm_by_tile)
        farms.update(dict.fromkeys(offmap, next(iter(farms.values()))))
        layer = dataclasses.replace(layer, by_anchor=anchors, farm_by_tile=farms)
    for pack in (bulk, tilewise):
        pack.refresh([], ubt, layer, 1, pack._heights, pack._fold)
    tilewise.ensure(tilewise.pending())
    bulk.derive_pending()
    _assert_packs_equal(bulk, tilewise)
    kinds = set(bulk.rows[: bulk.n, 0])
    assert native_composite.ROW_MARK in kinds
    if style == "sloped":
        assert native_composite.ROW_CONFORM in kinds, "no conforming marks -- vacuous"
    if sprites:
        assert native_composite.ROW_SPRITE in kinds and bulk.has_farms
        assert len(bulk._rgbas) > 1, "slot order was not exercised"
    else:
        assert not bulk._rgbas and not bulk.has_farms
    shared = bulk.kernel_units(share=True)
    frozen = [a.copy() for a in shared]
    bulk.derive_pending()
    assert bulk._shared, "nothing pending still unshared the pack"
    for held, now, was in zip(shared, bulk.kernel_units(), frozen, strict=True):
        assert np.shares_memory(held, now) and np.array_equal(now, was), "nothing pending wrote an array"
    _assert_packs_equal(bulk, tilewise)


@pytest.mark.test_map
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_bulk_pending_refresh_keeps_derived_tiles_and_shared_inputs(native_backend, art, monkeypatch, style):  # noqa: F811
    cache, bulk, tilewise = _test_map_packs(style, True)
    bulk.derive_pending()
    tilewise.ensure(tilewise.pending())
    _assert_packs_equal(bulk, tilewise)
    building = next(u for units in cache.scenario.unit_manager.units for u in units if u.unit_const == DIAGONAL_GATE)
    tiles = set(render_units.unit_occupied_tiles(building, bulk.w, bulk.h))
    layer = bulk._sprites
    sprite_tiles = tiles & layer.by_anchor.keys()
    assert len(sprite_tiles) > 1, "no multi-tile sprite -- vacuous"
    farms = dict(layer.farm_by_tile)
    farm_tiles = list(farms)[:2]
    assert len(farm_tiles) == 2
    farms.pop(farm_tiles[0])
    farms[farm_tiles[1]] = (17, (23, 45, 67), render_sprites.EDGE_LEFT)
    tiles.update(farm_tiles)
    anchors = dict(layer.by_anchor)
    for key in sprite_tiles:
        anchors[key] = [
            ((draw[0].copy(), *draw[1:]), ax + 7, ay - 3, rise, order)
            for draw, ax, ay, rise, order in anchors[key]
        ]
    cleared = next(iter(sprite_tiles))
    anchors.pop(cleared)
    farms.pop(cleared, None)
    ubt = dict(bulk._ubt)
    ubt[cleared] = []
    layer = dataclasses.replace(layer, by_anchor=anchors, farm_by_tile=farms)
    source_tiles = len(ubt) + len(anchors) + len(farms)
    occupied = np.flatnonzero(bulk.has)
    tiles.update((int(t % bulk.w), int(t // bulk.w)) for t in occupied[: (source_tiles + 3) // 4])
    before_index, before_rows = bulk.index.copy(), bulk.rows[: bulk.n].copy()
    old_slots = len(bulk._rgbas)
    shared = bulk.kernel_units(share=True)
    frozen = [a.copy() for a in shared]
    for pack in (bulk, tilewise):
        pack.refresh(tiles, ubt, layer, 1, pack._heights, pack._fold)
    pending = bulk.pending()
    assert pending.size == len(tiles) and bulk.ready.any(), "not a partial refresh"
    assert 4 * pending.size >= source_tiles, "not dense enough to exercise the source-wise refresh"
    tilewise.ensure(tilewise.pending())
    monkeypatch.setattr(bulk, "ensure", lambda _idx: pytest.fail("a dense refresh fell back to tile lookups"))
    bulk.derive_pending()
    _assert_packs_equal(bulk, tilewise)
    assert bulk.garbage > 0 and bulk.n > len(before_rows), "no orphaned/appended rows"
    keep = np.ones(bulk.w * bulk.h, dtype=bool)
    keep[pending] = False
    assert np.array_equal(bulk.index.reshape(-1, 2)[keep], before_index.reshape(-1, 2)[keep])
    assert np.array_equal(bulk.rows[: len(before_rows)], before_rows)
    t = cleared[1] * bulk.w + cleared[0]
    assert (bulk.index[2 * t : 2 * t + 2] == 0).all(), "cleared tile kept a row index"
    t = farm_tiles[0][1] * bulk.w + farm_tiles[0][0]
    assert bulk.farm_tid[t] == -1 and bulk.farm_mask[t] == 0 and not bulk.farm_rgb[3 * t : 3 * t + 3].any()
    for i, (held, was) in enumerate(zip(shared, frozen, strict=True)):
        limit = old_slots if i == 2 else 2 * old_slots if i == 3 else held.size
        assert np.array_equal(held[:limit], was[:limit]), "bulk derive wrote a shared kernel input"
    assert bulk.index is not shared[0] and bulk.farm_mask is not shared[4] and bulk.farm_rgb is not shared[5]


@pytest.mark.test_map
@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("sprites", [False, True], ids=["marks", "sprites"])
def test_a_sparse_pending_refresh_never_scans_whole_level_sources(native_backend, art, style, sprites):  # noqa: F811
    class TileLookupsOnly(dict):
        def items(self):
            pytest.fail("a sparse refresh scanned a whole source")

    _cache, bulk, tilewise = _test_map_packs(style, sprites)
    bulk.derive_pending()
    tilewise.ensure(tilewise.pending())
    ubt = TileLookupsOnly(bulk._ubt)
    layer = bulk._sprites
    if sprites:
        farms = TileLookupsOnly(layer.farm_by_tile)
        key = next(iter(farms))
        farms[key] = (17, (23, 45, 67), render_sprites.EDGE_LEFT)
        layer = dataclasses.replace(layer, by_anchor=TileLookupsOnly(layer.by_anchor), farm_by_tile=farms)
    else:
        key = next(key for key, units in bulk._ubt.items() if units)
        ubt[key] = [(unit, (23, 45, 67)) for unit, _color in ubt[key]]
    for pack in (bulk, tilewise):
        pack.refresh([key], ubt, layer, 1, pack._heights, pack._fold)
    assert bulk.pending().size == 1 and len(ubt) > 100, "not a sparse refresh of a large source"
    before = bulk.rows[: bulk.n].copy()
    tilewise.ensure(tilewise.pending())
    bulk.derive_pending()
    _assert_packs_equal(bulk, tilewise)
    if sprites:
        t = key[1] * bulk.w + key[0]
        assert bulk.farm_tid[t] == 17 and bulk.farm_mask[t] == render_sprites.EDGE_LEFT
        assert bulk.farm_rgb[3 * t : 3 * t + 3].tolist() == [23, 45, 67]
    else:
        assert bulk.garbage > 0 and bulk.n > len(before), "refresh did not rewrite occupied rows"


@pytest.mark.parametrize("bulk", [False, True], ids=["tilewise", "bulk"])
def test_unit_pack_compaction_keeps_every_tiles_rows(sprite_install, fake_farm, bulk):  # noqa: F811
    """refresh() orphans a rewritten tile's old rows; _compact() must drop
    exactly those, keeping every live tile's rows in order."""
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    elevations, proj = render_iso.elevations_and_proj(scenario)
    cache = IsoChunkCache(scenario, elevations, proj, render_paint.tile_pixels_for_map(mm.map_width, mm.map_height), sprites=True)
    lvl = cache._level(0)
    pack = native_composite.UnitPack(
        False, mm.map_width, mm.map_height, lvl.proj, cache.units_by_tile, lvl.sprites, 0, cache.elevations,
    )
    everything = np.arange(mm.map_width * mm.map_height)
    derive = pack.derive_pending if bulk else lambda: pack.ensure(everything)
    derive()
    before = _pack_rows(pack)
    assert before, "fixture has no unit rows"
    tiles = {(t % mm.map_width, t // mm.map_width) for t in before}
    for _ in range(3):
        pack.refresh(tiles, cache.units_by_tile, lvl.sprites, 0, cache.elevations)
        assert not pack.ready[list(before)].any()
        derive()
    assert pack.garbage > 0
    assert _pack_rows(pack) == before
    pack._compact()
    assert pack.garbage == 0 and pack.n == sum(len(v) for v in before.values())
    assert _pack_rows(pack) == before


def test_unit_pack_has_mask_matches_the_tuple_array_build(sprite_install, fake_farm):  # noqa: F811
    """The fromiter build of `has` marks exactly the tiles np.array(list of
    keys) did, an off-map key dropped; the old construction is the oracle."""
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    w, h = mm.map_width, mm.map_height
    elevations, proj = render_iso.elevations_and_proj(scenario)
    cache = IsoChunkCache(scenario, elevations, proj, render_paint.tile_pixels_for_map(w, h), sprites=True)
    lvl = cache._level(0)
    units_by_tile = dict(cache.units_by_tile)
    units_by_tile[(w + 3, -2)] = []
    pack = native_composite.UnitPack(False, w, h, lvl.proj, units_by_tile, lvl.sprites, 0, cache.elevations)
    keys = list(units_by_tile) + list(lvl.sprites.by_anchor) + list(lvl.sprites.farm_by_tile)
    xy = np.array(keys, dtype=np.int64).reshape(-1, 2)
    on_map = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    expected = np.zeros(h * w, dtype=bool)
    expected[xy[on_map, 1] * w + xy[on_map, 0]] = True
    assert lvl.sprites.by_anchor and expected.any()
    assert np.array_equal(pack.has, expected)
    shared = native_composite.tile_index([units_by_tile], w, h)
    split = native_composite.UnitPack(
        False, w, h, lvl.proj, units_by_tile, lvl.sprites, 0, cache.elevations, unit_tiles=shared,
    )
    assert np.array_equal(split.has, expected)
    bare = native_composite.UnitPack(False, w, h, lvl.proj, {}, None, 0, cache.elevations)
    assert not bare.has.any()


def test_a_caches_levels_share_one_unit_tile_index_until_units_change(sprite_install, fake_farm):  # noqa: F811
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    elevations, proj = render_iso.elevations_and_proj(scenario)
    cache = IsoChunkCache(scenario, elevations, proj, render_paint.tile_pixels_for_map(mm.map_width, mm.map_height), sprites=True)
    first = cache._unit_tile_index(mm.map_width, mm.map_height)
    assert cache._unit_tile_index(mm.map_width, mm.map_height) is first
    cache._units_version += 1
    assert cache._unit_tile_index(mm.map_width, mm.map_height) is not first, "an in-place units edit must re-index"


@pytest.mark.parametrize("bulk", [False, True], ids=["tilewise", "bulk"])
def test_unit_pack_automatically_compacts_when_all_rows_become_garbage(bulk):
    cache = _edit_cache("stepped", _sloped_scenario(), False)
    unit = Unit(1.25, 1.75, PLAIN_UNIT_CONST)
    pack = native_composite.UnitPack(
        False, cache.scenario.map_manager.map_width, cache.scenario.map_manager.map_height, cache.proj,
        {(1, 1): [(unit, (12, 34, 56))] * 65537}, None, 0, cache.elevations,
    )
    derive = pack.derive_pending if bulk else lambda: pack.ensure(pack.pending())
    derive()
    assert pack.n == 65537 and pack.garbage == 0
    pack.refresh([(1, 1)], {}, None, 1, cache.elevations)
    derive()
    assert pack.n == pack.garbage == 0 and not pack.index.any()
    assert pack.ready[pack.w + 1] and not pack.pending().size


# --- worker-thread chunk jobs (Batch F T2) ----------------------------------


def _chunk_of_tile(cache, x: int, y: int) -> tuple[int, int, int]:
    ox, oy = iso_geometry.tile_screen_origin(x, y, int(cache.elevations[y, x]), cache.proj)
    return 0, ox // cache.chunk_px, oy // cache.chunk_px


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_worker_threads_warm_every_chunk_byte_identical(
    native_kernel, sprite_install, fake_farm, synthetic_textures, style,  # noqa: F811
):
    """A whole grid (+1: its _fine_rect()'s chunks) warmed through
    MarginWarmer on the real pool equals a synchronous get_chunk(), chunk for
    chunk, and the pooled path was taken."""
    import time

    from PyQt5.QtWidgets import QApplication

    from descape import margin_warm

    import conftest

    conftest.ensure_qapp()
    scenario = _cliff_scenario() if style == "stepped" else _sloped_scenario()
    with composite_backend.use_backend("native"):
        warm = _edit_cache(style, scenario, sprites=True)
        sync = _edit_cache(style, scenario, sprites=True)
        installed = []
        real_install = warm.install_chunk

        def install(job, painted):
            landed = real_install(job, painted)
            if landed:
                installed.append(job.key)
            return landed

        warm.install_chunk = install
        warm.max_bytes *= 8
        for mip in [m for m in warm.mip_levels() if m in (0, -1, FINE)]:
            warm._level(mip)
            # The whole grid, except +1's _fine_rect() chunks: a whole +1 template level is 118M px.
            cx0, cy0, cx1, cy1 = warm.chunk_index_range(mip, *_compare_rect(warm, mip))
            keys = [(mip, cx, cy) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)]
            warmer = margin_warm.MarginWarmer()
            warmer.start(warm, mip, [key[1:] for key in keys])
            deadline = time.monotonic() + 60
            while warmer.is_active:
                assert time.monotonic() < deadline, "the pooled warm never drained"
                QApplication.processEvents()
                time.sleep(0.001)
            assert any(key[0] == mip for key in installed), f"mip {mip}: no chunk came from a worker -- vacuous"
            for key in keys:
                assert warm.has_chunk(*key), f"{key} was never warmed"
                if not np.array_equal(warm._cache[key], sync.get_chunk(*key)):
                    pytest.fail(f"{style} chunk {key} from a worker differs from a synchronous composite")


def test_a_job_reads_the_elevations_it_was_prepared_with(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """Prepared, then an elevation edit, then run: the pixels are the
    pre-edit chunk (the job's snapshot), and install refuses them."""
    scenario = _cliff_scenario()
    with composite_backend.use_backend("native"):
        cache = _edit_cache("stepped", scenario, sprites=True)
        key = _chunk_of_tile(cache, EDIT_X, EDIT_Y)
        before = _edit_cache("stepped", scenario, sprites=True).get_chunk(*key).copy()
        job = cache.prepare_chunk_job(*key)
        assert job is not None

        mm = scenario.map_manager
        for x, y in ((EDIT_X, EDIT_Y), (EDIT_X + 1, EDIT_Y)):
            tile = mm.terrain[y * mm.map_width + x]
            tile.elevation = (tile.elevation + 7) % (iso_geometry.MAX_ELEVATION + 1)
        _patch_tiles(cache, "stepped", scenario, [(EDIT_X, EDIT_Y), (EDIT_X + 1, EDIT_Y)], True)
        after = _edit_cache("stepped", scenario, sprites=True).get_chunk(*key)
        assert not np.array_equal(before, after), "the edit didn't change this chunk -- vacuous"

        assert job.run()
        assert np.array_equal(job.scratch, before), "the job read the live elevations, not its snapshot"
        assert not cache.install_chunk(job, True), "a job prepared before a patch() was installed"
        assert not cache.has_chunk(*key)

        fresh = cache.prepare_chunk_job(*key)
        assert fresh.run() and cache.install_chunk(fresh, True)
        assert np.array_equal(cache.get_chunk(*key), after)


def test_a_mutation_entry_point_rejects_a_prepared_job(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """Every funnel that can change chunk pixels bumps the epoch."""
    scenario = _cliff_scenario()
    with composite_backend.use_backend("native"):
        cache = _edit_cache("stepped", scenario, sprites=True)
        key = _chunk_of_tile(cache, EDIT_X, EDIT_Y)
        mutations = {
            "invalidate_region": lambda: cache.invalidate_region((0, 0, 1, 1)),
            "invalidate_units": cache.invalidate_units,
            "set_grid": lambda: cache.set_grid(grid_bake(False, 60, 2)),
            "set_layers": lambda: cache.set_layers(LayerState(terrain_textures=not cache.layers.terrain_textures)),
            "set_sprites_enabled": lambda: cache.set_sprites_enabled(not cache.sprites_enabled),
            "patch": lambda: cache.patch((0, 0, 1, 1), elevation_changed=set()),
        }
        for name, mutate in mutations.items():
            job = cache.prepare_chunk_job(*key)
            assert job is not None and job.run()
            mutate()
            assert not cache.install_chunk(job, True), f"{name} did not reject an in-flight job"
        job = cache.prepare_chunk_job(*key)
        assert job.run() and cache.install_chunk(job, True), "control: an unmutated job must install"
        assert not cache.install_chunk(job, True), "an already-cached chunk was replaced"


def test_a_shared_unit_pack_is_copied_before_it_is_written(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """A later chunk's lazy derivation must not rewrite the index a worker
    may still be reading: a torn read there indexes past its rows."""
    scenario = _cliff_scenario()
    with composite_backend.use_backend("native"):
        cache = _edit_cache("stepped", scenario, sprites=True)
        first = cache.prepare_chunk_job(*_chunk_of_tile(cache, EDIT_X, EDIT_Y))
        second_key = _chunk_of_tile(cache, FARM_X, FARM_Y)
        assert second_key != first.key, "both units share a chunk -- vacuous"
        shared = first.args[-3]  # the kernel's units tuple; blend and two_pass follow it
        index, mask, rgb = shared[0], shared[4], shared[5]
        frozen = [a.copy() for a in (index, mask, rgb)]

        cache.prepare_chunk_job(*second_key)
        pack = cache._levels[0].unit_pack
        assert pack.farm_mask.any() and not frozen[1].any(), "the farm wasn't derived by the second chunk -- vacuous"
        for name, held, was in zip(("index", "farm_mask", "farm_rgb"), (index, mask, rgb), frozen, strict=True):
            assert np.array_equal(held, was), f"{name} was written in place while shared"
        assert first.run()


def test_a_job_keeps_its_unit_pack_alive_after_the_cache_drops_it(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """The kernel blits sprites by raw address into memory only the pack
    owns, and the GUI thread drops packs (a rebuild, a level install) while
    a worker may still be running."""
    import gc
    import weakref

    scenario = _cliff_scenario()
    with composite_backend.use_backend("native"):
        cache = _edit_cache("stepped", scenario, sprites=True)
        key = _chunk_of_tile(cache, EDIT_X, EDIT_Y)
        want = _edit_cache("stepped", scenario, sprites=True).get_chunk(*key).copy()
        job = cache.prepare_chunk_job(*key)
        lvl = cache._levels[0]
        pack = weakref.ref(lvl.unit_pack)
        assert pack()._rgbas, "no sprite in this chunk's pack -- vacuous"
        lvl.unit_pack = lvl.sprites = None
        del cache, lvl
        gc.collect()

        assert pack() is not None, "the job let its pack be freed under the kernel"
        assert job.run() and np.array_equal(job.scratch, want)
        del job
        gc.collect()
        assert pack() is None, "control: nothing else should hold the pack"


# --- unit-pack pre-derive (maintainer plan 2026-09-27) ----------------------


def _warm_mips(style: str, cache) -> list[int]:
    """Stepped's coarser levels and, on both styles, +1 (TASK-146)."""
    return [m for m in cache.mip_levels() if m in ((0, -1, -2, FINE) if style == "stepped" else (0, FINE))]


def _drain_pack_warm(cache, mip: int, slice_tiles=None) -> None:
    job = cache.pack_warm_job(mip, slice_tiles=slice_tiles)
    assert job is not None, f"mip {mip}: nothing to pre-derive -- vacuous"
    for _ in job.gen:
        pass


def _switching_slices():
    """LevelWarmer._pack_slice's stand-in as input comes and goes: 3, 1, 1, 3, 1, 1, ..."""
    calls = iter(range(10**9))
    return lambda: 3 if next(calls) % 3 == 0 else 1


@pytest.mark.parametrize("slices", ["idle", "switching"])
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_pack_warm_composites_byte_identical(
    native_kernel, sprite_install, fake_farm, synthetic_textures, monkeypatch, style, slices,  # noqa: F811
):
    """A completed pack warm, then the whole canvas (+1: its _fine_rect())
    natively, equals a fresh numpy render and a lazy native one, using the
    pack the warm derived into. Small slices so slice boundaries land mid-map;
    `switching` changes size between slices, as input-sized ones do (TASK-031.98)."""

    set_render_cache_global(monkeypatch, "PACK_WARM_TILES", 3)
    scenario = _sloped_scenario()
    with composite_backend.use_backend("native"):
        cache = _edit_cache(style, scenario, sprites=True)
        lazy = _edit_cache(style, scenario, sprites=True)
        for m in _warm_mips(style, cache):
            cache._level(m)
            assert cache.pack_warm_job(m, after_level_warm=False) is not None
            _drain_pack_warm(cache, m, _switching_slices() if slices == "switching" else None)
            pack = cache._unit_pack_of(m, create=False)
            assert pack is not None and pack.ready[pack.has].all(), f"mip {m}: tiles left pending"
            rect = _compare_rect(cache, m)
            got = cache.render_rect(*rect, mip=m)
            assert cache._unit_pack_of(m, create=False) is pack, f"mip {m}: the composite rebuilt the warmed pack"
            want_lazy = lazy.render_rect(*rect, mip=m)
            with composite_backend.use_backend("numpy"):
                fresh = _edit_cache(style, scenario, sprites=True)
                want = fresh.render_rect(*rect, mip=m)
            assert np.array_equal(want_lazy, want), f"control: lazy native differs from numpy at mip {m}"
            if not np.array_equal(got, want):
                ys, xs = np.nonzero(np.any(got != want, axis=-1))
                pytest.fail(f"{style} mip {m} after a pack warm: {ys.size} px differ, first at (y={ys[0]}, x={xs[0]})")
            assert pack.n > 0, f"mip {m}: no rows derived -- vacuous"


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_pack_warm_then_splices_matches_a_fresh_render(
    native_kernel, sprite_install, fake_farm, synthetic_textures, style,  # noqa: F811
):
    """Pre-derived, then an Elevate under a mark and a unit move through the
    real funnels: the refreshed pack still composites like a fresh render."""
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    mark = scenario.unit_manager.units[1][-1]
    assert mark.unit_const == PLAIN_UNIT_CONST
    with composite_backend.use_backend("native"):
        cache = _edit_cache(style, scenario, sprites=True)
        cache.max_bytes *= 8  # every compared level stays resident
        for m in (0, -1, FINE) if style == "stepped" else (0, FINE):
            cache._level(m)
            _drain_pack_warm(cache, m)
            cache.render_rect(*_compare_rect(cache, m), mip=m)
        pack = _pack_of(cache, style)

        tile = mm.terrain[int(mark.y) * mm.map_width + int(mark.x)]
        tile.elevation += 1 if tile.elevation < iso_geometry.MAX_ELEVATION else -1
        _patch_tiles(cache, style, scenario, [(int(mark.x), int(mark.y))], True)
    _assert_matches_fresh(cache, style, scenario, True, "an elevation edit under a mark after a pack warm")

    index = scenario.unit_manager.units[1].index(mark)
    old_own = (int(mark.x), int(mark.y))
    old_tiles = tuple(render_units.unit_occupied_tiles(mark, mm.map_width, mm.map_height))
    mark.x, mark.y = EDIT_X - 12.25, EDIT_Y + 7.75
    scenario.unit_gen += 1
    splice = UnitSplice(
        1, index, mark, old_own, (int(mark.x), int(mark.y)), old_tiles,
        tuple(render_units.unit_occupied_tiles(mark, mm.map_width, mm.map_height)),
    )
    with composite_backend.use_backend("native"):
        assert cache.can_splice([splice])
        cache.invalidate_units([splice])
        cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
    _assert_matches_fresh(cache, style, scenario, True, "a mark move after a pack warm")
    assert _pack_of(cache, style) is pack, "a splice rebuilt the warmed pack instead of refreshing it"


def _started_pack_warm(cache, mip: int):
    """A pack warm past its first step (pack fetched, pending snapshotted)."""
    job = cache.pack_warm_job(mip)
    assert job is not None
    next(job.gen)
    pack = cache._unit_pack_of(mip, create=False)
    assert pack is not None and pack.pending().size, "nothing pending -- vacuous"
    return job, pack


@pytest.mark.parametrize(
    "case", ["stepped-wholesale", "stepped-rebuilt-level", "sloped-wholesale"],
)
def test_a_pack_warm_stops_when_its_pack_is_replaced(native_kernel, sprite_install, fake_farm, synthetic_textures, case):  # noqa: F811
    """No _cancel_warms() (the second line of defence): a wholesale mutation
    between steps stops the walk without deriving into the stale pack. The
    rebuilt-level case is resident again by the next step, so only the pack
    identity check can stop it."""
    style = case.split("-")[0]
    scenario = _sloped_scenario()
    with composite_backend.use_backend("native"):
        cache = _edit_cache(style, scenario, sprites=True)
        cache._level(0)
        job, pack = _started_pack_warm(cache, 0)
        ready = pack.ready.copy()

        cache.invalidate_units()
        if case == "stepped-rebuilt-level":
            cache._level(0)
            assert cache.is_level_resident(0)

        with pytest.raises(StopIteration):
            next(job.gen)
        assert np.array_equal(pack.ready, ready), "the walk derived into a pack its level no longer uses"
        replacement = cache._unit_pack_of(0, create=False)
        assert replacement is None or not replacement.ready.any(), "the walk wrote into the replacement pack"


def test_pack_warm_has_nothing_to_do(native_kernel, sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    elevations, proj = render_iso.elevations_and_proj(scenario)
    with composite_backend.use_backend("native"):
        stepped = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)
        stepped._level(0)
        assert stepped.pack_warm_job(0) is not None, "control: a resident level with pending tiles"
        assert stepped.pack_warm_job(-1) is None, "a standalone warm of a not-resident level"
        assert stepped.pack_warm_job(-1, after_level_warm=True) is not None
        _drain_pack_warm(stepped, 0)
        assert stepped.pack_warm_job(0) is None, "a fully derived level"
        no_units = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True, with_units=False)
        no_units._level(0)
        assert no_units.pack_warm_job(0) is None
        assert FlatChunkCache(scenario, tile_px, sprites=True).pack_warm_job(0) is None
        s_elev, corner_rise, s_proj = render_sloped.sloped_elevations_and_proj(scenario)
        sloped = SlopedChunkCache(scenario, s_elev, corner_rise, s_proj, tile_px, sprites=True)
        assert sloped.pack_warm_job(0) is None, "a standalone warm of a not-yet-built Sloped level"
        sloped._level(0)
        _drain_pack_warm(sloped, 0)
        assert sloped.pack_warm_job(0) is None, "a fully derived Sloped level"
    with composite_backend.use_backend("numpy"):
        assert IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True).pack_warm_job(0, True) is None
        assert SlopedChunkCache(scenario, s_elev, corner_rise, s_proj, tile_px, sprites=True).pack_warm_job(0) is None


# --- terrain-id mirror and dense unique (maintainer plan 2026-09-27) --------

# A horizontal run of tiles on screen, wide enough to cross several chunks.
MIRROR_TILES = [(EDIT_X + k, EDIT_Y + k) for k in range(-12, 13)]


def _mirror_cache(style: str, scenario, chunk_px: int = 512):
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scenario)
        cache = IsoChunkCache(scenario, elevations, proj, tile_px, chunk_px=chunk_px, sprites=False)
    else:
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
        cache = SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, chunk_px=chunk_px, sprites=False)
    cache.set_grid(grid_bake(True, 60, 2))
    return cache


def _mirror_bbox(cache, style: str, scenario) -> tuple[int, int, int, int]:
    """The viewer's dirty bbox over MIRROR_TILES, for a terrain-only paint."""
    w = scenario.map_manager.map_width
    changed: set = set()
    bbox_fn = render_bbox.dirty_screen_bbox_iso if style == "stepped" else render_bbox.dirty_screen_bbox_sloped
    bbox = bbox_fn(
        scenario, [y * w + x for x, y in MIRROR_TILES], cache.elevations, cache.proj, with_units=True,
        with_sprites=False, elevation_changed=changed,
    )
    assert bbox is not None and not changed, "a terrain-only paint moved an elevation"
    return bbox


def _paint_mirror_tiles(cache, style: str, scenario) -> tuple[int, int, int, int]:
    """Paints MIRROR_TILES a new id, then takes the viewer's dirty bbox."""
    w = scenario.map_manager.map_width
    for x, y in MIRROR_TILES:
        scenario.map_manager.terrain[y * w + x].terrain_id = NEW_TERRAIN_ID
    return _mirror_bbox(cache, style, scenario)


def _chunks_over(cache, mip: int, bbox) -> list[tuple[int, int, int]]:
    canvas_w, canvas_h = cache.canvas_dims(mip)
    lx0, ly0, lx1, ly1 = cache._bbox_to_level(mip, bbox)
    cx0, cy0, cx1, cy1 = cache.chunk_index_range(mip, max(0, lx0), max(0, ly0), min(canvas_w, lx1), min(canvas_h, ly1))
    return [(mip, cx, cy) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)]


def _chunk_from(cache, key, how: str) -> np.ndarray:
    if how == "get_chunk":
        return cache.get_chunk(*key)
    assert not cache.has_chunk(*key), f"{key} is cached, so prepare_chunk_job would decline"
    job = cache.prepare_chunk_job(*key)
    assert job is not None, f"{key}: no worker-safe path -- vacuous"
    assert job.run(), f"{key}: the kernel declined"
    return job.scratch


def _assert_mirror_checks(style: str, checks, before: dict, after: dict) -> None:
    """checks: (what, key, got). Every `what` must hold a chunk the edit changed."""
    changed: dict[str, int] = {}
    for what, key, got in checks:
        changed[what] = changed.get(what, 0) + (not np.array_equal(before[key], after[key]))
        if not np.array_equal(got, after[key]):
            ys, _xs = np.nonzero(np.any(got != after[key], axis=-1))
            pytest.fail(f"{style} {what} chunk {key}: {ys.size} px differ from a fresh cache after the paint")
    vacuous = [what for what, n in changed.items() if not n]
    assert not vacuous, f"{style}: the paint changed no {vacuous} chunk -- vacuous"


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_the_terrain_id_mirror_is_refreshed_by_patch(
    native_kernel, sprite_install, fake_farm, synthetic_textures, style,  # noqa: F811
):
    """A paint patched into a live native cache reaches a patched cached
    chunk, a worker job and a get_chunk() at uncached chunks, all equal to a
    fresh cache built after the paint (whose mirror is read from the tiles)."""
    scenario = _sloped_scenario()
    chunk_px = 512 if style == "stepped" else 128
    with composite_backend.use_backend("native"):
        cache = _mirror_cache(style, scenario, chunk_px)
        bbox = _mirror_bbox(cache, style, scenario)
        if style == "stepped":
            cache.render_rect(0, 0, *cache.canvas_dims(-2), mip=-2)
            plan = [("patched", k) for k in _chunks_over(cache, -2, bbox)]
            plan += [("worker job", k) for k in _chunks_over(cache, -1, bbox)]
            plan += [("get_chunk", k) for k in _chunks_over(cache, 0, bbox)]
        else:
            over = _chunks_over(cache, 0, bbox)
            for key in over[0::3]:
                cache.get_chunk(*key)
            hows = ("patched", "worker job", "get_chunk")
            plan = [(hows[i % 3], k) for i, k in enumerate(over)]
        probe = _mirror_cache(style, scenario, chunk_px)
        before = {k: probe.get_chunk(*k).copy() for _what, k in plan}

        assert _paint_mirror_tiles(cache, style, scenario) == bbox
        cache.patch(bbox, elevation_changed=set())
        fresh = _mirror_cache(style, scenario, chunk_px)
        after = {k: fresh.get_chunk(*k) for _what, k in plan}
        checks = []
        for what, key in plan:
            if what == "patched":
                assert cache.has_chunk(*key), f"{key} was not cached before the patch"
                checks.append((what, key, cache._cache[key]))
            else:
                checks.append((what, key, _chunk_from(cache, key, "get_chunk" if what == "get_chunk" else "job")))
    _assert_mirror_checks(style, checks, before, after)


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_the_terrain_id_mirror_is_refreshed_by_invalidate_region(
    native_kernel, sprite_install, fake_farm, synthetic_textures, style,  # noqa: F811
):
    """Same paint, through invalidate_region(bbox): the evicted chunks come
    back equal to a fresh cache, by get_chunk() and by worker job."""
    scenario = _sloped_scenario()
    mip, chunk_px = (-2, 512) if style == "stepped" else (0, 128)
    with composite_backend.use_backend("native"):
        cache = _mirror_cache(style, scenario, chunk_px)
        bbox = _mirror_bbox(cache, style, scenario)
        over = _chunks_over(cache, mip, bbox)
        before = {k: cache.get_chunk(*k).copy() for k in over}

        assert _paint_mirror_tiles(cache, style, scenario) == bbox
        cache.invalidate_region(bbox)
        assert not any(cache.has_chunk(*k) for k in over), "invalidate_region left a chunk over the bbox"
        fresh = _mirror_cache(style, scenario, chunk_px)
        after = {k: fresh.get_chunk(*k) for k in over}
        checks = []
        for i, key in enumerate(over):
            how = "get_chunk" if i % 2 == 0 else "worker job"
            checks.append((how, key, _chunk_from(cache, key, "get_chunk" if how == "get_chunk" else "job")))
    _assert_mirror_checks(style, checks, before, after)


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_whole_canvas_bbox_rereads_every_tile(native_kernel, monkeypatch, style):
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    with composite_backend.use_backend("native"):
        cache = _mirror_cache(style, scenario)
    for tile in mm.terrain[::7]:
        tile.terrain_id = NEW_TERRAIN_ID
    want = native_composite._terrain_ids(scenario, np.arange(mm.map_width * mm.map_height))
    assert not np.array_equal(cache._terrain_ids, want), "the mirror already matched -- vacuous"

    def enumerate_rect(*_args):
        raise AssertionError("a whole-canvas refresh enumerated the rect instead of reading every tile")

    monkeypatch.setattr(iso_geometry, "tiles_in_screen_rect", enumerate_rect)
    cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
    assert cache._terrain_ids.dtype == np.int64
    assert np.array_equal(cache._terrain_ids, want)


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
def test_dense_unique_matches_np_unique(monkeypatch, dtype):
    rng = np.random.default_rng(20260927)
    bound = 111
    cases = {
        "random": rng.integers(0, bound, size=5000).astype(dtype),
        "sparse": rng.choice(np.array([0, 3, 17, 110], dtype=dtype), size=300),
        "one value": np.full(40, 17, dtype=dtype),
        "empty": np.zeros(0, dtype=dtype),
        "negative": np.array([5, -1, 5, 2], dtype=dtype),
        "at the bound": np.array([5, bound, 0], dtype=dtype),
    }
    for name, values in cases.items():
        want_uniq, want_inv = np.unique(values, return_inverse=True)
        uniq, inv = native_composite._dense_unique(values, bound)
        assert uniq.dtype == values.dtype and np.array_equal(uniq, want_uniq), name
        assert inv.ndim == 1 and np.array_equal(inv, want_inv.reshape(-1)), name
        assert np.array_equal(uniq[inv], values), name

    def no_unique(*_args, **_kwargs):
        raise AssertionError("bounded values fell back to np.unique")

    monkeypatch.setattr(np, "unique", no_unique)
    uniq, inv = native_composite._dense_unique(cases["random"], bound)
    assert np.array_equal(uniq[inv], cases["random"])


def test_the_numpy_composite_reads_live_terrain_ids_not_the_mirror(sprite_install, fake_farm, synthetic_textures):  # noqa: F811
    """Every cache keeps the terrain-id and layer mirrors on both backends
    (Flat too: terrain blending reads them), but with blending off the
    numpy composite takes its terrain ids from the live tiles even when a
    cache holds a wrong mirror, so it stays an independent oracle for the
    native path. Blend keys do read the mirror; chunk vs fresh full render
    is what checks that."""
    scenario = _sloped_scenario()
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    with composite_backend.use_backend("numpy"):
        caches = {style: _mirror_cache(style, scenario) for style in ("stepped", "sloped")}
        flat = FlatChunkCache(scenario, tile_px)
        assert flat._terrain_ids is not None and flat._layer_ids is not None
        for style, cache in caches.items():
            assert cache._terrain_ids is not None and cache._layer_ids is not None, style
            key = _chunk_of_tile(cache, EDIT_X, EDIT_Y)
            want = cache.get_chunk(*key).copy()
            cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
            cache._terrain_ids = np.full(mm.map_width * mm.map_height, NEW_TERRAIN_ID, dtype=np.int64)
            assert np.array_equal(cache.get_chunk(*key), want), f"{style}: the numpy path read the mirror"


# --- index-producer destination uniqueness --------------------------------
#
# A numpy fancy-index read-modify-write reads each destination once; a C loop
# writing in place would darken or lerp a repeated destination twice. So no
# single producer call may repeat a destination pixel.


def _elev_steps(tile_px: int) -> set[int]:
    _half_w, half_h = iso_geometry.half_dims(tile_px)
    return {max(1, round(half_h * pct / 100)) for pct in settings.ELEV_STEP_PCT_STOPS}


def _assert_unique(dst_y, dst_x, what: str) -> None:
    if dst_y.size == 0:
        return
    key = (dst_y.astype(np.int64) - int(dst_y.min())) * (int(dst_x.max()) - int(dst_x.min()) + 1) + (
        dst_x.astype(np.int64) - int(dst_x.min())
    )
    assert np.unique(key).size == key.size, f"{what} repeats a destination pixel"


def _stepped_producer_calls(tile_px: int):
    yield "diamond_indices", iso_geometry.diamond_indices(tile_px)
    yield "seam_apex_indices", iso_geometry.seam_apex_indices(tile_px)
    for side in ("up_left", "up_right"):
        yield f"seam_edge_indices {side}", iso_geometry.seam_edge_indices(tile_px, side)
    for side in ("left", "right", "up_left", "up_right"):
        yield f"tile_edge_indices {side}", iso_geometry.tile_edge_indices(tile_px, side)
    for elev_step in sorted(_elev_steps(tile_px)):
        for rise in RISES:
            px = rise * elev_step
            for side in ("left", "right"):
                yield f"skirt_quad_indices {px} {side}", iso_geometry.skirt_quad_indices(tile_px, px, side)
            for side in ("up_left", "up_right"):
                yield f"shadow_quad_indices {px} {side}", iso_geometry.shadow_quad_indices(tile_px, px, side)
            yield f"shadow_apex_indices {px}", iso_geometry.shadow_apex_indices(tile_px, px)


@pytest.mark.parametrize("tile_px", TILE_PX_LADDER)
def test_stepped_index_producers_never_repeat_a_destination(tile_px):
    for what, arrays in _stepped_producer_calls(tile_px):
        _assert_unique(arrays[0], arrays[1], f"{what} at tile_px {tile_px}")


@pytest.mark.parametrize("tile_px", TILE_PX_LADDER)
def test_sloped_index_producers_never_repeat_a_destination(tile_px):
    """sloped_quad_indices' key space is open (corner rises are averages), so
    this sweeps a bounded sample: each corner at 0, one or two elevation
    steps, at the smallest and largest elev_step."""
    steps = sorted(_elev_steps(tile_px))
    for elev_step in (steps[0], steps[-1]):
        levels = (0, elev_step, 2 * elev_step)
        for d_nw in levels:
            for d_ne in levels:
                for d_sw in levels:
                    for d_se in levels:
                        corners = (d_nw, d_ne, d_sw, d_se)
                        arrays = iso_geometry.sloped_quad_indices(tile_px, *corners)
                        _assert_unique(arrays[0], arrays[1], f"sloped_quad_indices {corners}")
                        for side in ("left", "right", "up_left", "up_right"):
                            ey, ex = iso_geometry.sloped_tile_edge_indices(tile_px, side, *corners)
                            _assert_unique(ey, ex, f"sloped_tile_edge_indices {side} {corners}")


# --- blend sample lists (TASK-031.66) ---------------------------------------
#
# The kernel composes a blended tile's block only at blend_samples; a paint
# that reads a texel outside it reads the zeroed block. So the list must cover
# every (sy, sx) each Src-reading paint reads, taken here from the producers
# themselves rather than from the tables the list was built from.


def _sample_set(samples) -> set[tuple[int, int]]:
    sy, sx = samples
    assert sy.dtype == np.int32 and sx.dtype == np.int32 and sy.shape == sx.shape
    return set(zip(sy.tolist(), sx.tolist(), strict=True))


def _missing(samples: set, sy, sx) -> set:
    return set(zip(np.asarray(sy).tolist(), np.asarray(sx).tolist(), strict=True)) - samples


@pytest.mark.parametrize("tile_px", TILE_PX_LADDER)
def test_stepped_blend_samples_cover_every_scatter(tile_px):
    steps = sorted(_elev_steps(tile_px))
    for elev_step in (steps[0], steps[-1]):
        samples = _sample_set(native_composite.SteppedTables(tile_px, elev_step).blend_samples)
        _dy, _dx, sy, sx = iso_geometry.diamond_indices(tile_px)
        assert not _missing(samples, sy, sx), f"diamond at tile_px {tile_px}"
        for rise in RISES:
            for side in ("left", "right"):
                _dy, _dx, sy, sx = iso_geometry.skirt_quad_indices(tile_px, rise * elev_step, side)
                assert sy.size, f"{side} skirt of rise {rise} reads nothing -- vacuous"
                assert not _missing(samples, sy, sx), f"{side} skirt, rise {rise}, elev_step {elev_step}, tile_px {tile_px}"


@pytest.mark.parametrize("tile_px", TILE_PX_LADDER)
def test_stepped_blend_samples_are_a_quarter_of_the_block(tile_px):
    """The union is the diamond's lattice today. A geometry change that widens
    it stays correct but costs the win; this names it."""
    for elev_step in sorted(_elev_steps(tile_px)):
        sy, sx = native_composite.SteppedTables(tile_px, elev_step).blend_samples
        flat = sy.astype(np.int64) * tile_px + sx
        assert sy.size == tile_px**2 // 4, (tile_px, elev_step, sy.size)
        assert (np.diff(flat) > 0).all(), "not sorted row-major and distinct"
        assert sy.flags.c_contiguous and sx.flags.c_contiguous


@pytest.mark.parametrize("tile_px", TILE_PX_LADDER)
def test_sloped_blend_samples_cover_every_quad_including_later_ones(tile_px):
    s = max(_elev_steps(tile_px))
    registry = native_composite.SlopedShapes(tile_px)
    shapes = {
        "flat": (0, 0, 0, 0), "one corner": (s, 0, 0, 0), "two corners": (s, s, 0, 0),
        "ridge": (s, 0, 0, s), "diagonal": (0, s, s, 2 * s),
    }
    # Both folds (TASK-008): a NW-SE quad resamples different texels.
    keys = {(name, nwse): (*corners, nwse) for name, corners in shapes.items() for nwse in (False, True)}
    registry.shape_ids(list(keys.values()))
    before = registry.blend_samples
    samples = _sample_set(before)
    for name, key in keys.items():
        _dy, _dx, sy, sx, _uv = iso_geometry.sloped_quad_indices(tile_px, *key[:4], nwse=key[4])
        assert sy.size, f"{name} reads nothing -- vacuous"
        assert not _missing(samples, sy, sx), f"{name} {key} at tile_px {tile_px}"
    late = (0, 2 * s, 0, s, True)
    registry.shape_ids([late])
    after = registry.blend_samples
    assert after is not before, "a new shape did not rebuild the samples"
    _dy, _dx, sy, sx, _uv = iso_geometry.sloped_quad_indices(tile_px, *late[:4], nwse=True)
    assert not _missing(_sample_set(after), sy, sx), f"a shape registered later, {late}"
    assert registry.packed()[2] is after


def _hand_built_iso_call(blend_tail: tuple):
    """composite_iso on one blended tile with hand-built inputs; blend_tail
    replaces the blend tuple's (samp_y, samp_x)."""
    tile_px, elev_step = 16, 4
    tables = native_composite.stepped_tables(tile_px, elev_step)
    half_w, half_h = iso_geometry.half_dims(tile_px)
    tex = _texture(TERRAIN_IDS[0])
    textures = ([tex], np.zeros((1, 3), dtype=np.uint8), np.array([TEXTURE_SIZE], dtype=np.int64))
    mask = np.full((tile_px, tile_px), 64, dtype=np.uint8)
    blend = (
        np.zeros(1, dtype=np.int32), np.array([0, 1], dtype=np.int64),
        np.array([native_composite.BLEND_NEIGHBOUR, 0, 0], dtype=np.int32), [mask], *blend_tail,
    )
    one = np.zeros(1, dtype=np.int64)
    return composite_backend._module.composite_iso(
        np.zeros((tile_px, tile_px, 3), dtype=np.uint8), 0, 0, one, one, np.zeros(1, dtype=np.int32),
        np.full(1, -1, dtype=np.int32), np.zeros((1, 1), dtype=np.int64),
        (0, 0, half_w, half_h, elev_step, tile_px, native_composite.MAX_RISE), tables.kernel_tables(), textures,
        None, None, blend, False,
    )


def test_blend_init_rejects_bad_samples(native_kernel):
    good = native_composite.stepped_tables(16, 4).blend_samples
    assert _hand_built_iso_call(good) is True
    i32 = lambda *v: np.array(v, dtype=np.int32)  # noqa: E731
    for what, tail in {
        "unequal lengths": (i32(0, 1), i32(0)),
        "sy past the block": (i32(16), i32(0)),
        "sx past the block": (i32(0), i32(16)),
        "negative sy": (i32(-1), i32(0)),
        "negative sx": (i32(0), i32(-1)),
        "no samples at all": (),
    }.items():
        with pytest.raises(ValueError):
            _hand_built_iso_call(tail)
            pytest.fail(f"{what} was accepted")


# --- corpus -----------------------------------------------------------------


def test_corpus_scenario_backends_agree(native_kernel, scenario_path):
    """Real maps, real textures when an install is configured. Stepped at every
    mip plus Sloped, sprites on, a handful of rects each."""
    scenario = load_map_and_units(str(scenario_path))
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    centre = [(mm.map_width // 2, mm.map_height // 2), (mm.map_width // 4, mm.map_height * 3 // 4)]

    elevations, proj = render_iso.elevations_and_proj(scenario)
    cache = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)
    for mip in cache.mip_levels():
        anchors = _anchor_origins(cache._level(mip).proj, elevations, centre + _corner_tiles(mm))
        _assert_backends_agree(lambda *r, m=mip: cache._composite_rect(m, *r), _rects(cache, mip, anchors))

    s_elevations, corner_rise, s_proj = render_sloped.sloped_elevations_and_proj(scenario)
    s_cache = SlopedChunkCache(scenario, s_elevations, corner_rise, s_proj, tile_px, sprites=True)
    anchors = _anchor_origins(s_proj, s_elevations, centre + _corner_tiles(mm))
    _assert_backends_agree(lambda *r: s_cache._composite_rect(0, *r), _rects(s_cache, 0, anchors))


@pytest.mark.parametrize("shape", [(64, 48), (65, 48), (64, 49), (1, 1), (1, 7), (513, 257)])
def test_box_reduce2_backends_agree(native_kernel, shape):
    rng = np.random.default_rng(31070)
    src = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    src[0, 0] = 255  # the extremes, so the + 2 rounding and the uint16 sum are both reached
    src[-1, -1] = 0
    with composite_backend.use_backend("numpy"):
        want = render_cache_common.box_reduce2(src)
    with composite_backend.use_backend("native"):
        got = render_cache_common.box_reduce2(src)
    assert got.shape == want.shape == ((shape[0] + 1) // 2, (shape[1] + 1) // 2, 3)
    np.testing.assert_array_equal(got, want)


# --- Return of Rome's shrunk textures on zoomed-out levels (GH #67, #248) ----


def _ramp_mask(size: int) -> np.ndarray:
    return (np.add.outer(np.arange(size), np.arange(size)) * 3 * 512 // size % 256).astype(np.uint8)


@pytest.fixture
def ror_texture_files(tmp_path, monkeypatch):
    """Return of Rome active, _texture() per terrain behind
    get_terrain_texture_path(), so terrain_texture_at() shrinks a real load
    (synthetic_textures fakes the full-size array only), a ramp layer mask at
    every size and random blendomatic alphas: blending on with no install."""
    import functools

    from PIL import Image

    from descape import game_dataset

    game_dataset.set_active(game_dataset.ROR)
    paths = {}
    for tid in TERRAIN_IDS:
        paths[tid] = tmp_path / f"terrain_{tid}.png"
        Image.fromarray(_texture(tid)).save(paths[tid])
    alphas = np.random.default_rng(248).integers(0, 129, size=(9, 31, asset_source.BLENDOMATIC_TILE_SIZE), dtype=np.uint8)

    def fake(fn):
        fn.cache_clear = lambda: None
        return fn

    monkeypatch.setattr(asset_source, "get_terrain_texture_path", functools.cache(paths.get))
    monkeypatch.setattr(asset_source, "get_blendomatic", fake(lambda: alphas))
    monkeypatch.setattr(asset_source, "get_terrain_mask_array", fake(lambda _name: _ramp_mask(TEXTURE_SIZE)))
    monkeypatch.setattr(asset_source, "_sized_terrain_mask", fake(lambda _name, size: _ramp_mask(size)))
    asset_source.clear_install_caches()


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_ror_zoomed_out_texture_crops_agree_on_both_backends(native_kernel, ror_texture_files, style):
    """#248: under RoR a level finer than 64 px crops textures and layer masks
    shrunk to its scale. Flat has no native kernel. Pass conditions:
    - the ladder has such levels, and their crops differ from full-size ones
    - at each of them, every rect composites equal on both backends, blended
      (blending changes pixels there), the native ones through the
      whole-rect kernel, not its per-tile fallback"""
    scenario = _sloped_scenario() if style == "sloped" else _cliff_scenario()
    for tile in scenario.map_manager.terrain:
        if (tile.x * 5 + tile.y * 3) % 7 == 0:
            tile.layer = TERRAIN_IDS[(tile.x + 2 * tile.y) % len(TERRAIN_IDS)]
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scenario)

        def make(layers=DEFAULT_LAYERS):
            return IsoChunkCache(scenario, elevations, proj, tile_px, sprites=False, layers=layers)
    else:
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)

        def make(layers=DEFAULT_LAYERS):
            return SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=False, layers=layers)
    cache, unblended = make(), make(LayerState(terrain_blend=False))
    assert render_paint.blend_effective(cache.layers)
    shrunk = [m for m in cache.mip_levels() if asset_source.terrain_texture_size(cache.mip_tile_px(m)) < TEXTURE_SIZE]
    assert shrunk, cache.mip_levels()
    for mip in shrunk:
        lvl_proj = cache._level(mip).proj
        rects = _rects(cache, mip, _anchor_origins(lvl_proj, elevations, [(EDIT_X, EDIT_Y), *_corner_tiles(mm)]))
        _assert_backends_agree(lambda *r, m=mip: cache._composite_rect(m, *r), rects)
        calls = _count_native_calls(lambda *r, m=mip: cache._composite_rect(m, *r), cache.canvas_dims(mip))
        assert calls.keys() == {f"composite_{'iso' if style == 'stepped' else 'sloped'}"}, (mip, calls)
        with composite_backend.use_backend("native"):
            blended = cache._composite_rect(mip, *rects[0])
            assert not np.array_equal(blended, unblended._composite_rect(mip, *rects[0])), f"mip {mip}: blending changed nothing"
        with composite_backend.use_backend("numpy"), pytest.MonkeyPatch.context() as full_size:
            shrunk_px = cache._composite_rect(mip, *rects[0])
            full_size.setattr(asset_source, "terrain_texture_size", lambda _px: TEXTURE_SIZE)
            assert not np.array_equal(cache._composite_rect(mip, *rects[0]), shrunk_px), f"mip {mip}: crops did not shrink"


# --- the backend switch itself (no native build needed) ---------------------


def test_use_backend_restores_the_previous_backend():
    before = composite_backend.native
    with composite_backend.use_backend("numpy"):
        assert composite_backend.active_backend() == "numpy"
    assert composite_backend.native is before


def test_use_backend_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="unknown composite backend"), composite_backend.use_backend("cuda"):
        pass


def test_a_stale_kernel_abi_falls_back_to_numpy(monkeypatch):
    stale = type(composite_backend)("descape._composite_native")
    stale.KERNEL_ABI = composite_backend.EXPECTED_KERNEL_ABI - 1
    monkeypatch.setitem(sys.modules, "descape._composite_native", stale)
    import descape

    monkeypatch.setattr(descape, "_composite_native", stale, raising=False)
    module, reason = composite_backend._load()
    assert module is None
    assert "stale" in reason
