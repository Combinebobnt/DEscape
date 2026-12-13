"""Stepped's scattered terrain-only patch by per-chunk rects instead of its
union bbox (TASK-031.33, ViewerWindow._patch_terrain_rects()).

The oracle is test_terrain_units_viewer's: every oracle level re-rendered
right before a step, then compared with a fresh cache's pixels, with terrain
blending and sprites on. The view is pinned to the whole mip-0 canvas, so the
four corner clusters' union bbox is all of it and their rects a small part.
"""

from __future__ import annotations

import numpy as np
import pytest

# Fixtures, requested by name or autouse (blend_keys_match_the_mirrors), as test_terrain_units_viewer imports them.
from test_terrain_blend_render import (  # noqa: F401
    NEW_TERRAIN_ID,
    blend_install,
    blend_keys_match_the_mirrors,
    fake_farm,
    synthetic_textures,
)
from test_terrain_units_viewer import (  # noqa: F401
    FOREST_OAK,
    _check_against_fresh,
    _draw,
    _fresh_cache,
    _oracle_levels,
    _over_cap_window,
    _render_levels,
    blended_trees,
    sprite_install,
    tree_sprites,
)

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def _window(style: str, monkeypatch):
    """_over_cap_window() (sprites on, mip 0's whole canvas in view, every
    oracle level fits the LRU) with Trees off, so a Draw stroke is terrain only."""
    from descape import render_paint

    window = _over_cap_window(style, monkeypatch)
    window.paint_trees_check.setChecked(False)
    assert render_paint.blend_effective(window._cache.layers), "blending is off, so the case would prove nothing"
    return window


def _corners(window, inset: int = 6, side: int = 3) -> list[tuple[int, int]]:
    """A side x side cluster `inset` tiles in from each map corner."""
    mm = window.scenario.map_manager
    w, h = mm.map_width, mm.map_height
    tiles = []
    for ox, oy in ((inset, inset), (w - inset - side, inset), (inset, h - inset - side), (w - inset - side, h - inset - side)):
        tiles.extend((ox + dx, oy + dy) for dy in range(side) for dx in range(side))
    return tiles


def _trees_beside(window) -> None:
    """Oak forest, trees planted, on the row and column just in front of the
    first corner cluster, so their sprites stand over its tiles; Trees off after."""
    units = window.scenario.unit_manager.units
    before = sum(len(player) for player in units)
    first = _corners(window)[:9]
    xs, ys = {x for x, _y in first}, {y for _x, y in first}
    front = [(max(xs) + 1, y) for y in sorted(ys)] + [(x, max(ys) + 1) for x in sorted(xs)]
    window.paint_trees_check.setChecked(True)
    _draw(window, FOREST_OAK, front)
    window.paint_trees_check.setChecked(False)
    assert sum(len(player) for player in units) > before, "no tree was planted beside the cluster"


def _spy(window, monkeypatch) -> dict:
    """Counts cache.patch(), cache.patch_terrain_rects() (its rects kept) and pooled patches."""
    cache = window._cache
    seen: dict = {"patch": 0, "rects": [], "pooled": 0}
    real_patch, real_rects, real_pool = cache.patch, cache.patch_terrain_rects, cache._pooled_patch

    def pool(*args, **kwargs):
        seen["pooled"] += 1
        return real_pool(*args, **kwargs)

    def patch(*args, **kwargs):
        seen["patch"] += 1
        return real_patch(*args, **kwargs)

    def rects(rects, *args, **kwargs):
        seen["rects"].append(list(rects))
        return real_rects(rects, *args, **kwargs)

    monkeypatch.setattr(cache, "patch", patch)
    monkeypatch.setattr(cache, "patch_terrain_rects", rects)
    monkeypatch.setattr(cache, "_pooled_patch", pool)
    return seen


def _steps(window):
    tiles = _corners(window)
    return (("stroke", lambda: _draw(window, NEW_TERRAIN_ID, tiles)), ("undo", window.undo), ("redo", window.redo))


@pytest.mark.parametrize("style", ["Stepped", "FlatIso"])
@pytest.mark.quick_keep(style="Stepped")
def test_a_scattered_terrain_undo_and_redo_patch_rects_and_match_a_fresh_render(
    style, blended_trees, monkeypatch  # noqa: F811 (the imported fixture)
) -> None:
    """The stroke patches per cursor event as before. Its undo and redo patch
    by rects on the window's chunk pool, never the union, and every oracle
    level (the visible mip 0 and the resident ones the rects evict under)
    equals a fresh build after each step, with trees standing over one
    cluster and blending changing pixels. Flat+Iso sizes the rects over its
    flattened elevations."""
    from dataclasses import replace

    from descape import composite_backend

    window = _window(style, monkeypatch)
    try:
        assert len(_oracle_levels(window)) > 1
        assert window._cache._chunk_executor is not None, "the window has no chunk pool"
        _trees_beside(window)
        seen = _spy(window, monkeypatch)
        for step, act in _steps(window):
            _render_levels(window)
            seen.update(patch=0, rects=[], pooled=0)
            act()
            if step != "stroke":
                assert seen["patch"] == 0 and len(seen["rects"]) == 1, f"{step}: {seen}"
                # The pool needs the native kernel (_pools_patch()).
                assert seen["pooled"] or composite_backend.native is None, f"{step}: not pooled"
            _check_against_fresh(window, step)
        cache = window._cache
        unblended = _fresh_cache(window, layers=replace(window._layers, terrain_blend=False))
        w, h = cache.canvas_dims(0)
        assert not np.array_equal(cache.render_rect(0, 0, w, h, mip=0), unblended.render_rect(0, 0, w, h, mip=0)), (
            "blending changed no pixel, so the checks above proved nothing about it"
        )
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_another_resident_level_drops_only_the_chunks_under_the_rects(blended_trees, monkeypatch) -> None:  # noqa: F811
    """The scattered undo evicts the other levels per rect, not under the
    union: a chunk at the map centre, under the union and no rect, stays."""
    window = _window("Stepped", monkeypatch)
    try:
        _draw(window, NEW_TERRAIN_ID, _corners(window))
        _render_levels(window)
        cache = window._cache
        other = next(mip for mip in _oracle_levels(window) if mip != 0)
        w, h = cache.canvas_dims(other)
        centre = (other, *cache.chunk_index_range(other, w // 2, h // 2, w // 2 + 1, h // 2 + 1)[:2])
        seen = _spy(window, monkeypatch)
        window.undo()
        (rects,) = seen["rects"]
        under = {
            (other, cx, cy)
            for rect in rects
            if (rng := cache.chunk_range_under(rect, other)) is not None
            for cy in range(rng[1], rng[3] + 1)
            for cx in range(rng[0], rng[2] + 1)
        }
        assert centre not in under, "the centre chunk is under a rect, so the case proves nothing"
        assert centre in cache._cache, "the centre chunk was evicted under the union"
        assert not under & set(cache._cache), "a chunk under a rect stayed resident at the other level"
    finally:
        window.edit_history.mark_saved()
        window.close()


@pytest.mark.parametrize("case", ["compact", "elevation", "no-target", "trees"])
@pytest.mark.quick_keep(case="compact")
@pytest.mark.quick_keep(case="trees")
def test_other_terrain_patches_keep_the_union_patch(case, blended_trees, monkeypatch) -> None:  # noqa: F811
    """A compact stroke's undo (under the min ratio), an edit that moves an
    elevation, an undo with no viewport target, and a
    history move whose unit step composites the terrain (a Trees-on undo,
    `deferred`) each leave the rect path alone, and still match a fresh build."""
    from descape.elevation_tools import set_tile_elevation

    window = _window("Stepped", monkeypatch)
    try:
        if case == "no-target":
            monkeypatch.setattr(window.map_view, "viewport_chunk_target", lambda: None)
        if case == "trees":
            window.paint_trees_check.setChecked(True)
        tiles = _corners(window)
        if case == "compact":
            tiles = tiles[:9]
        _draw(window, NEW_TERRAIN_ID, tiles)
        _render_levels(window)
        seen = _spy(window, monkeypatch)
        if case == "elevation":
            mm = window.scenario.map_manager
            dirty = set()
            for x, y in tiles:
                dirty |= set_tile_elevation(mm, x, y, 1)
            window._apply_dirty(dirty)
        else:
            window.undo()
        assert seen["rects"] == [], f"{case}: the rect path ran"
        if case != "trees":  # a Trees-on undo composites in its unit step
            assert seen["patch"] == 1, f"{case}: {seen}"
        _check_against_fresh(window, case)
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_a_rect_one_tile_short_fails_the_oracle(blended_trees, monkeypatch) -> None:  # noqa: F811
    """Control: the undo's rects with one narrowed by a tile on its right
    leave stale pixels, and the oracle names the step."""
    window = _window("Stepped", monkeypatch)
    try:
        cache = window._cache
        real = cache.patch_terrain_rects
        tile_w = 2 * window._iso_proj.half_w

        def narrowed(rects, *args, **kwargs):
            x0, y0, x1, y1 = rects[0]
            return real([(x0, y0, max(x0, x1 - tile_w), y1), *rects[1:]], *args, **kwargs)

        _draw(window, NEW_TERRAIN_ID, _corners(window))
        _render_levels(window)
        monkeypatch.setattr(cache, "patch_terrain_rects", narrowed)
        window.undo()
        with pytest.raises(AssertionError, match="undo: mip 0 differs"):
            _check_against_fresh(window, "undo")
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_rects_that_skip_the_mirror_re_read_fail_the_oracle(blended_trees, monkeypatch) -> None:  # noqa: F811
    """Control: the undo's rects composited at their full size but with no
    terrain mirror re-read (terrain_current=True) leave stale pixels."""
    window = _window("Stepped", monkeypatch)
    try:
        cache = window._cache
        real = cache.patch_composite_rects

        def no_reread(rects, levels=None, rebuild_levels=None, terrain_current=False, pool_min_tiles=None):
            return real(rects, levels, rebuild_levels, terrain_current=True, pool_min_tiles=pool_min_tiles)

        _draw(window, NEW_TERRAIN_ID, _corners(window))
        _render_levels(window)
        monkeypatch.setattr(cache, "patch_composite_rects", no_reread)
        window.undo()
        with pytest.raises(AssertionError, match="undo: mip 0 differs"):
            _check_against_fresh(window, "undo")
    finally:
        window.edit_history.mark_saved()
        window.close()
