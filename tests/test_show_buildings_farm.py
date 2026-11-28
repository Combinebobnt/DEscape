"""GH #120: a farm hidden by Show Buildings also loses its Farm Terrain
Overlay drape, in every view mode.

The iso paths run UnitFilter.matches() before the farm override
(render_sprites._resolve_unit_sprite), but nothing pinned it. Top-down Flat drapes
through render_sprites.flat_farm_tiles() since GH #150, which runs the same filter.

The real FARM const (50) is used, not a synthetic one: the gate is a
building_consts() membership test, and FARM resolves no .sld but does carry a
foundation terrain, so the drape path runs with no install.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from descape import asset_source, render_iso, render_sloped, render_sprites, render_units, unit_kind
from descape.render_cache import FlatChunkCache, IsoChunkCache, SlopedChunkCache
from descape.render_paint import tile_pixels_for_map
from descape.unit_filter import UnitFilter
from testkit.fakes import FakeScenario, SyntheticTile
from testkit.render_family import set_render_global

import conftest

MAP_W = MAP_H = 16
BACKGROUND_TERRAIN = 1
FARM_CONST = 50
TEXTURE_SIZE = 256
REMOVE = 7  # Unit State "Remove"


@dataclass
class PlacedUnit:
    """SyntheticUnit carries no `rotation`, which the sprite resolver reads."""

    x: float
    y: float
    unit_const: int
    rotation: float = 0.0
    reference_id: int = 1
    status: int = 2


def _scenario(*, with_farm: bool) -> FakeScenario:
    tiles = [
        SyntheticTile(x=x, y=y, elevation=(x + y) % 3, terrain_id=BACKGROUND_TERRAIN)
        for y in range(MAP_H)
        for x in range(MAP_W)
    ]
    units_by_player = [[] for _ in range(9)]
    if with_farm:
        units_by_player[1] = [PlacedUnit(x=5.0, y=5.0, unit_const=FARM_CONST)]
    return FakeScenario(MAP_W, MAP_H, tiles, units_by_player)


@pytest.fixture
def textures(monkeypatch):
    """Solid colours, so a leftover drape would show as the farm terrain's own colour."""
    conftest.hide_install(monkeypatch)
    farm_terrain = render_sprites._terrain_overlay_for(FARM_CONST)
    assert farm_terrain is not None, "FARM lost its foundation terrain -- this file would prove nothing"
    colours = {BACKGROUND_TERRAIN: (10, 20, 30), farm_terrain: (200, 150, 40)}
    arrays = {tid: np.full((TEXTURE_SIZE, TEXTURE_SIZE, 3), c, dtype=np.uint8) for tid, c in colours.items()}
    monkeypatch.setattr(asset_source, "get_terrain_texture_array", arrays.get)


def _iso_cache(scn, **kwargs) -> IsoChunkCache:
    elevations, proj = render_iso.elevations_and_proj(scn)
    return IsoChunkCache(scn, elevations, proj, tile_pixels_for_map(MAP_W, MAP_H), chunk_px=128, **kwargs)


def _sloped_cache(scn, **kwargs) -> SlopedChunkCache:
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scn)
    return SlopedChunkCache(
        scn, elevations, corner_rise, proj, tile_pixels_for_map(MAP_W, MAP_H), chunk_px=128, **kwargs
    )


def _flat_cache(scn, **kwargs) -> FlatChunkCache:
    return FlatChunkCache(scn, tile_pixels_for_map(MAP_W, MAP_H), chunk_px=128, **kwargs)


def _whole_canvas(cache) -> np.ndarray:
    w, h = cache.canvas_dims(0)
    return cache.render_rect(0, 0, w, h)


def _sprites(cache):
    if isinstance(cache, IsoChunkCache):
        return cache._level(0).sprites
    return cache.sprites


def test_farm_is_a_building_const() -> None:
    assert FARM_CONST in unit_kind.building_consts()


@pytest.mark.parametrize("builder", [_iso_cache, _sloped_cache])
def test_a_hidden_farm_loses_its_drape_in_stepped_and_sloped(builder, textures) -> None:
    shown = builder(_scenario(with_farm=True), sprites=True)
    shown_canvas = _whole_canvas(shown).copy()
    assert _sprites(shown).farm_by_tile, "the default filter built no drape -- test would be vacuous"

    hidden = builder(_scenario(with_farm=True), sprites=True, unit_filter=UnitFilter(show_buildings=False))
    hidden_canvas = _whole_canvas(hidden)
    assert not _sprites(hidden).farm_by_tile
    assert not _sprites(hidden).skip_ids

    empty = _whole_canvas(builder(_scenario(with_farm=False), sprites=True))
    assert not np.array_equal(shown_canvas, empty)
    assert np.array_equal(hidden_canvas, empty)


@pytest.mark.parametrize("builder", [_iso_cache, _sloped_cache])
def test_toggling_show_buildings_on_a_live_cache_drops_and_restores_the_drape(builder, textures) -> None:
    cache = builder(_scenario(with_farm=True), sprites=True)
    before = _whole_canvas(cache).copy()
    cache.set_unit_filter(UnitFilter(show_buildings=False))
    _whole_canvas(cache)
    assert not _sprites(cache).farm_by_tile
    cache.set_unit_filter(UnitFilter())
    assert np.array_equal(before, _whole_canvas(cache))


def test_a_hidden_farm_loses_its_flat_drape_too(textures) -> None:
    """GH #150 gave top-down Flat a drape, so the filter must drop it there too."""
    shown = _flat_cache(_scenario(with_farm=True), sprites=True)
    shown_canvas = _whole_canvas(shown).copy()
    assert shown._farm_tiles, "the default filter built no Flat drape -- test would be vacuous"
    hidden = _flat_cache(_scenario(with_farm=True), sprites=True, unit_filter=UnitFilter(show_buildings=False))
    hidden_canvas = _whole_canvas(hidden)
    assert not hidden._farm_tiles
    empty = _whole_canvas(_flat_cache(_scenario(with_farm=False), sprites=True))
    assert not np.array_equal(shown_canvas, empty), "the farm drew nothing in Flat -- test would be vacuous"
    assert np.array_equal(hidden_canvas, empty)


def test_toggling_show_buildings_on_a_live_flat_cache_drops_and_restores_the_drape(textures) -> None:
    cache = _flat_cache(_scenario(with_farm=True), sprites=True)
    before = _whole_canvas(cache).copy()
    cache.set_unit_filter(UnitFilter(show_buildings=False))
    _whole_canvas(cache)
    assert not cache._farm_tiles
    cache.set_unit_filter(UnitFilter())
    assert np.array_equal(before, _whole_canvas(cache))


def _farm_tiles(cache):
    return cache._farm_tiles if isinstance(cache, FlatChunkCache) else _sprites(cache).farm_by_tile


@pytest.mark.parametrize("builder", [_iso_cache, _sloped_cache, _flat_cache], ids=["stepped", "sloped", "flat"])
def test_a_removed_farm_shows_only_its_greyed_outline(builder, textures, monkeypatch) -> None:
    """TASK-704: a non-Alive farm keeps its drape's tiles (no mark draws) but
    not its farm terrain: the map equals the farmless one except where the
    Alive farm strokes its outline, which carries the ghosted colour."""
    empty = _whole_canvas(builder(_scenario(with_farm=False), sprites=True)).copy()
    alive_scn = _scenario(with_farm=True)
    farm = alive_scn.unit_manager.units[1][0]
    alive = _whole_canvas(builder(alive_scn, sprites=True)).copy()
    outline = np.all(alive == np.array(render_units._unit_color(farm, alive_scn.player_colors[1])), axis=2)
    assert outline.any(), "the Alive farm stroked no outline, so the test would be vacuous"

    removed_scn = _scenario(with_farm=True)
    removed_farm = removed_scn.unit_manager.units[1][0]
    removed_farm.status = REMOVE
    cache = builder(removed_scn, sprites=True)
    removed = _whole_canvas(cache).copy()
    tiles = _farm_tiles(cache)
    assert tiles and all(terrain_id is None for terrain_id, _c, _m in tiles.values())
    changed = np.any(removed != empty, axis=2)
    assert np.array_equal(changed, outline)
    ghost = np.array(render_units._unit_color(removed_farm, removed_scn.player_colors[1]), dtype=np.uint8)
    assert not np.array_equal(ghost, alive[outline][0]), "the outline is not greyed"
    assert np.all(removed[changed] == ghost)

    set_render_global(monkeypatch, "GHOST_FARM_OUTLINE_ONLY", False)
    full = _whole_canvas(builder(removed_scn, sprites=True))
    assert np.count_nonzero(np.any(full != empty, axis=2)) > outline.sum(), "the revert switch did not drape"
