"""Byte-identity harness for the provisional view layer (TASK-031.108, plan B2):
a cache that composites a non-resident level's range through its provisional
state must give the full level's bytes, and the state must equal the full
level's on every tile a range chunk reads. Shared by tests/test_provisional_layer.py."""

from __future__ import annotations

import numpy as np

from descape import iso_geometry, render_bbox, render_sprites

VIEW_W, VIEW_H = 1558, 819


def view_chunks(cache, mip: int, centre_px, residual: float, ring: int = 1) -> tuple[int, int, int, int]:
    """The inclusive chunk range of a VIEW_W x VIEW_H device view centred at
    `centre_px` (level px), 1/residual level px per device px, plus its ring."""
    cw, ch = cache.canvas_dims(mip)
    vw, vh = VIEW_W / residual, VIEW_H / residual
    cx, cy = centre_px
    x0, y0 = max(0, int(cx - vw / 2)), max(0, int(cy - vh / 2))
    x1, y1 = min(cw, int(cx + vw / 2) + 1), min(ch, int(cy + vh / 2) + 1)
    c0x, c0y, c1x, c1y = cache.chunk_index_range(mip, x0, y0, x1, y1)
    max_cx, max_cy = (cw - 1) // cache.chunk_px, (ch - 1) // cache.chunk_px
    return max(c0x - ring, 0), max(c0y - ring, 0), min(c1x + ring, max_cx), min(c1y + ring, max_cy)


def map_point_px(cache, mip: int, point) -> tuple[float, float]:
    return iso_geometry.map_point_to_screen(point[0], point[1], 0, cache._levels[mip].proj)


def densest_point(scenario, win: int = 16) -> tuple[float, float]:
    """Map point at the centre of the win x win tile window holding the most units."""
    mm = scenario.map_manager
    grid = np.zeros((mm.map_height + 1, mm.map_width + 1), dtype=np.int64)
    for units in scenario.unit_manager.units:
        for u in units:
            x, y = int(u.x), int(u.y)
            if 0 <= x < mm.map_width and 0 <= y < mm.map_height:
                grid[y + 1, x + 1] += 1
    s = grid.cumsum(0).cumsum(1)
    win = min(win, mm.map_width, mm.map_height)
    sums = s[win:, win:] - s[:-win, win:] - s[win:, :-win] + s[:-win, :-win]
    y, x = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return x + win / 2, y + win / 2


def _draw_key(keys: dict, draw: tuple) -> tuple:
    # An entry's draw is a packed tuple (render_sprites.RGBA..MOVED_KEY), a moved slice's with a key.
    rgba = draw[render_sprites.RGBA]
    k = keys.get(id(rgba))
    if k is None:
        k = keys[id(rgba)] = (rgba.shape, hash(rgba.tobytes()))
    return (*k, *draw[render_sprites.HOTSPOT_X:])


def _entries(keys: dict, entries) -> list:
    return [(_draw_key(keys, e[0]), *e[1:]) for e in entries]


def range_tiles(cache, mip: int, state, chunks) -> dict:
    """Per range chunk: its rect's ordered candidates under `state`."""
    c0x, c0y, c1x, c1y = chunks
    out = {}
    for cy in range(c0y, c1y + 1):
        for cx in range(c0x, c1x + 1):
            x0, y0, x1, y1 = cache._chunk_rect(mip, cx, cy)
            out[(cx, cy)] = render_bbox._rect_candidates(
                cache.scenario, x0, y0, x1, y1, state.proj, cache.with_units, state.building_bboxes,
                state.bystander_grid,
            )
    return out


def mismatches(cache, mip: int, view, full, chunks) -> list[str]:
    """Every per-tile difference between `view` and `full` over the range's
    candidate tiles (B2), as messages; empty when they agree."""
    out: list[str] = []
    got, want = range_tiles(cache, mip, view, chunks), range_tiles(cache, mip, full, chunks)
    tiles: set = set()
    for chunk, cand in want.items():
        if not np.array_equal(got[chunk], cand):
            out.append(f"chunk {chunk}: candidates differ ({len(got[chunk])} vs {len(cand)})")
        tiles.update(map(tuple, cand.tolist()))
    keys: dict = {}
    vs, fs = view.sprites, full.sprites
    for tile in sorted(tiles):
        if _entries(keys, vs.by_anchor.get(tile, ())) != _entries(keys, fs.by_anchor.get(tile, ())):
            out.append(f"tile {tile}: by_anchor")
        if vs.bboxes.get(tile) != fs.bboxes.get(tile):
            out.append(f"tile {tile}: sprite bbox {vs.bboxes.get(tile)} vs {fs.bboxes.get(tile)}")
        if view.building_bboxes.get(tile) != full.building_bboxes.get(tile):
            out.append(f"tile {tile}: building bbox {view.building_bboxes.get(tile)} vs {full.building_bboxes.get(tile)}")
        if vs.farm_by_tile.get(tile) != fs.farm_by_tile.get(tile):
            out.append(f"tile {tile}: farm_by_tile")
        for unit, _colour in cache.units_by_tile.get(tile, ()):
            if (id(unit) in vs.skip_ids) != (id(unit) in fs.skip_ids):
                out.append(f"tile {tile}: skip_ids for {unit.unit_const} at ({unit.x}, {unit.y})")
    return out


def chunk_bytes(cache, mip: int, chunks) -> dict:
    c0x, c0y, c1x, c1y = chunks
    return {
        (cx, cy): cache.get_chunk(mip, cx, cy).tobytes()
        for cy in range(c0y, c1y + 1)
        for cx in range(c0x, c1x + 1)
    }
