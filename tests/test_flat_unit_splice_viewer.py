"""Flat's unit row splice (FlatChunkCache.invalidate_units(changed)) driven by
the real viewer edits, sprites on: Convert, Place Unit, a Move (V) drag and a
single Delete. tests/test_invalidate_units_splice.py pins the splice at the
cache level; this checks that what the viewer hands it, and its own repaint
(patch_rects), leave no level stale.

A level index grows finer (render_cache_mip._init_mip_levels), so a zoom out one
level from level 0 lands on level -1. Each check renders level -1, then 0,
then 1 over the tiles the edits touch (the chunks a zoom out one level and
back, then one in, would ask for) and compares each with a fresh
FlatChunkCache built from the window's live scenario, filter, layers and grid.
All three are made resident before every edit, so a level the edit should
have repaired but left alone shows as a pixel mismatch rather than
recompositing fresh.

The synthetic install is tests/test_unit_edit_sprite_bbox.py's `art` fixture:
a Hero with a full team-colour mask (so Convert changes its pixels) and a
Villager.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_invalidate_units_splice import (
    RUN_WALL_CONST,
    RUN_WALL_RADIAN,
    UNITS_FIXTURE_PATH,
    _oracle,
    run_wall_install,  # noqa: F401 -- pytest fixture, imported for its name
)
from test_unit_edit_sprite_bbox import art  # noqa: F401 -- pytest fixture, imported for its name

from descape import render_flat, render_paint, render_units, viewer_history
from descape.render_cache import FlatChunkCache
from testkit.render_family import set_render_global

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

HERO = 160
VILLAGER = 83
LEVELS = (-1, 0, 1)  # zoomed out one level, back, and one level in
VIEW_TILES = (14, 14, 46, 30)  # x0, y0, x1, y1: every unit below and every edit stays inside
# P1 heroes, a P1 villager, a P2 hero: distinct tiles, every block with neighbours.
_SETUP = [(1, HERO, 20.5, 20.5), (1, HERO, 24.5, 20.5), (1, VILLAGER, 28.5, 20.5), (1, HERO, 32.5, 20.5),
          (2, HERO, 36.5, 20.5)]


def _window():
    """The blank template, Flat with Isometric View off, Units mode, sprites on."""
    window = conftest.blank_window()
    window.iso_action.setChecked(False)
    window.terrain_style_combo.setCurrentText("Flat")
    window.mode_combo.setCurrentText("Units")
    assert isinstance(window._cache, FlatChunkCache)
    assert window._cache.sprites_enabled
    return window


def _setup_units(window) -> list:
    model = window._ensure_unit_edits()
    assert model is not None
    units = []
    for player, const, x, y in _SETUP:
        with window._unit_edit(model, "Setup", [player]):
            units.append(model.add(player, const, x, y))
    return units


def _rect(cache, mip: int) -> tuple[int, int, int, int]:
    tp = cache.mip_tile_px(mip)
    x0, y0, x1, y1 = VIEW_TILES
    return x0 * tp, y0 * tp, x1 * tp, y1 * tp


def _level(window, mip: int) -> np.ndarray:
    cache = window._cache
    return cache.render_rect(*_rect(cache, mip), mip=mip).copy()


def _fresh(window, mip: int) -> np.ndarray:
    cache = window._cache
    fresh = FlatChunkCache(
        window.scenario, cache.tile_px, sprites=cache.sprites_enabled, unit_filter=cache.unit_filter,
        layers=cache.layers,
    )
    fresh.set_grid(cache.grid)
    return fresh.render_rect(*_rect(fresh, mip), mip=mip)


def _shown(window) -> dict[int, np.ndarray]:
    """The view's chunks resident at every checked level."""
    return {mip: _level(window, mip) for mip in LEVELS}


def _warm(window) -> dict[int, np.ndarray]:
    """The view's chunks resident at every checked level, plus their draws and icon layers."""
    shown = _shown(window)
    cache = window._cache
    if cache.sprites_enabled:
        assert all(cache._level_icon_layers.get(mip) for mip in LEVELS), "icons are not resolving at every level"
    return shown


def _check(window, what: str, before: dict[int, np.ndarray]) -> None:
    """Every checked level equals a fresh cache and changed; a mismatch names
    each level's stale px count and x/y range, relative to VIEW_TILES' corner."""
    stale = []
    for mip in LEVELS:
        now = _level(window, mip)
        fresh = _fresh(window, mip)
        if not np.array_equal(now, fresh):
            ys, xs = np.nonzero((now != fresh).any(axis=2))
            stale.append(f"{len(xs)} stale px at level {mip}, x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()}")
            continue
        assert not np.array_equal(now, before[mip]), f"{what} changed nothing at level {mip}, so this proves nothing"
    if stale:
        pytest.fail(f"{what}: " + "; ".join(stale))


def _count_paths(window, monkeypatch) -> dict[str, int]:
    """Row splices taken, and wholesale level-0 row walks. A wholesale
    invalidate_units() re-walks the rows at once; LevelWarmer's icon walk for a
    level nobody has shown yet is not a fallback, so icons are not counted."""
    cache = window._cache
    counts = {"splices": 0, "rows": 0}
    real_rows, real_splice = render_flat._flat_unit_base_rows, cache._splice_rows

    def rows(*args, **kwargs):
        counts["rows"] += 1
        return real_rows(*args, **kwargs)

    def splice(changed):
        counts["splices"] += 1
        return real_splice(changed)

    set_render_global(monkeypatch, "_flat_unit_base_rows", rows)
    monkeypatch.setattr(cache, "_splice_rows", splice)
    return counts


def _gesture(window, from_tile, to_tile=None, *, tool: str) -> None:
    """A real press(-move)-release through MapView under `tool`."""
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QMouseEvent

    getattr(window, f"{tool}_action").setChecked(True)
    view = window.map_view
    press = conftest.viewport_pos(view, *from_tile)
    end = press if to_tile is None else conftest.viewport_pos(view, *to_tile)
    view.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, press, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    if end != press:
        view.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    view.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))


def _select(window, player: int, unit) -> None:
    window._selection = [(player, unit.reference_id)]
    window._refresh_selection_view()


def test_flat_viewer_edits_splice_and_leave_every_level_like_a_fresh_cache(art, monkeypatch) -> None:  # noqa: F811
    """TASK-031.02 step 1. Pass conditions, for each of Convert (a stroke on
    a P1 hero's tile, to Player 2), Place Unit (a hero on an empty tile), a
    Move tool drag of one hero by two tiles, and a single Delete:
    - the edit took the row splice, and no wholesale row walk ran;
    - levels -1, 0 and 1, each rendered from the live cache over the edited
      tiles, equal a fresh cache's render of the same rect, byte for byte;
    - each level changed, so the comparison is not vacuous."""
    from PyQt5.QtCore import QPointF, Qt

    window = _window()
    try:
        units = _setup_units(window)
        tp = window.map_view._tile_pixels
        # Zoomed in, so a two-tile drag clears UNIT_DRAG_THRESHOLD_PX.
        window.map_view.scale(4.0, 4.0)
        window.map_view.centerOn(QPointF(28 * tp, 22 * tp))
        counts = _count_paths(window, monkeypatch)

        def edit(what: str, run) -> None:
            before = _warm(window)
            counts.update(splices=0, rows=0)
            run()
            assert counts["splices"] >= 1 and counts["rows"] == 0, f"{what} did not splice: {counts}"
            _check(window, what, before)

        def convert() -> None:
            window.units_panel.select_owner(2)
            window.brush_size_spin.setValue(1)
            _gesture(window, (24, 20), tool="convert")
            assert units[1] in window.scenario.unit_manager.units[2]

        def place() -> None:
            window.units_panel.select_object(HERO)
            window.units_panel.select_owner(1)
            window.place_unit_action.setChecked(True)
            window.on_unit_place(QPointF(30.5 * tp, 24.5 * tp), Qt.NoModifier)
            assert window.scenario.unit_manager.units[1][-1].unit_const == HERO

        def move() -> None:
            _select(window, 1, units[0])
            _gesture(window, (20, 20), (22, 22), tool="move")
            assert (int(units[0].x), int(units[0].y)) == (22, 22)

        def delete() -> None:
            _select(window, 1, units[3])
            window.on_unit_delete(Qt.NoModifier)
            assert units[3] not in window.scenario.unit_manager.units[1]

        for what, run in (("Convert", convert), ("Place", place), ("Move drag", move), ("Delete", delete)):
            edit(what, run)
    finally:
        conftest.close_window(window)


# --- Visible-level patch and the batch evict rule (TASK-442) ---

FOREST_OAK = 10  # density 1000: one tree per tile
FAR_TILES = (80, 80, 100, 100)  # a rect no edit below reaches, at every level
STROKE_A = [(18 + i, 26) for i in range(8)]
STROKE_B = [(18 + i, 28) for i in range(8)]


def _pin_view(window, monkeypatch, mip=0) -> None:
    """viewport_chunk_target() pinned to the whole of level `mip`, or to None."""
    cache = window._cache
    cache.max_bytes *= 8  # every checked level resident at once, plus FAR_TILES
    if mip is None:
        monkeypatch.setattr(window.map_view, "viewport_chunk_target", lambda: None)
        return
    rng = cache.chunk_index_range(mip, 0, 0, *cache.canvas_dims(mip))
    monkeypatch.setattr(window.map_view, "viewport_chunk_target", lambda: (mip, *rng))


def _spy_patches(window, monkeypatch) -> list:
    """Every patch_rects() call from here on, as (rects, levels)."""
    cache = window._cache
    handed = []
    real = cache.patch_rects

    def patch_rects(rects, levels=None):
        handed.append((list(rects), levels))
        return real(rects, levels=levels)

    monkeypatch.setattr(cache, "patch_rects", patch_rects)
    return handed


def _warm_far(window) -> dict:
    """FAR_TILES resident at every checked level; {key: id(chunk)} of every chunk then cached."""
    cache = window._cache
    for mip in LEVELS:
        tp = cache.mip_tile_px(mip)
        cache.render_rect(*(v * tp for v in FAR_TILES), mip=mip)
    return {key: id(chunk) for key, chunk in cache._cache.items()}


def _keys_under(cache, rects, mip) -> set:
    keys = set()
    for rect in rects:
        rng = cache.chunk_range_under(rect, mip)
        if rng is not None:
            keys |= {(mip, cx, cy) for cy in range(rng[1], rng[3] + 1) for cx in range(rng[0], rng[2] + 1)}
    return keys


def _assert_visible_patch(window, what: str, handed: list, ids: dict) -> None:
    """One patch_rects(levels=(0,)) call; mip 0 patched in place; mips -1 and 1
    dropped their chunks under the rects and kept one off them."""
    cache = window._cache
    assert [levels for _rects, levels in handed] == [(0,)], f"{what}: {handed}"
    rects = handed[0][0]
    now = {key: id(chunk) for key, chunk in cache._cache.items()}
    under0 = _keys_under(cache, rects, 0)
    assert under0 & set(ids), f"{what}: no mip-0 chunk was cached under the rects"
    for key, ident in ids.items():
        if key[0] == 0:
            assert now.get(key) == ident, f"{what}: mip-0 chunk {key} was replaced or evicted"
    for mip in (-1, 1):
        under = _keys_under(cache, rects, mip)
        assert under & set(ids), f"{what}: no mip-{mip} chunk was cached under the rects"
        assert not under & set(now), f"{what}: mip {mip} kept {sorted(under & set(now))} under the rects"
        kept = [key for key in ids if key[0] == mip and key not in under and now.get(key) == ids[key]]
        assert kept, f"{what}: mip {mip} kept no chunk off the rects"


def test_flat_single_unit_edits_patch_the_visible_level_and_drop_the_others(art, monkeypatch) -> None:  # noqa: F811
    """T1: Place, a Move drag and a Delete each hand patch_rects() levels=(0,)
    with mip 0 in view; mip 0's chunks are patched in place, mips -1 and 1 drop
    theirs under the rects and keep one off them, and every level equals a fresh cache."""
    from PyQt5.QtCore import QPointF, Qt

    window = _window()
    try:
        units = _setup_units(window)
        tp = window.map_view._tile_pixels
        window.map_view.scale(4.0, 4.0)
        window.map_view.centerOn(QPointF(28 * tp, 22 * tp))
        _pin_view(window, monkeypatch, 0)

        def place() -> None:
            window.units_panel.select_object(HERO)
            window.units_panel.select_owner(1)
            window.place_unit_action.setChecked(True)
            window.on_unit_place(QPointF(30.5 * tp, 24.5 * tp), Qt.NoModifier)
            assert window.scenario.unit_manager.units[1][-1].unit_const == HERO

        def move() -> None:
            _select(window, 1, units[0])
            _gesture(window, (20, 20), (22, 22), tool="move")
            assert (int(units[0].x), int(units[0].y)) == (22, 22)

        def delete() -> None:
            _select(window, 1, units[3])
            window.on_unit_delete(Qt.NoModifier)
            assert units[3] not in window.scenario.unit_manager.units[1]

        for what, run in (("Place", place), ("Move drag", move), ("Delete", delete)):
            before = _warm(window)
            ids = _warm_far(window)
            handed = _spy_patches(window, monkeypatch)
            run()
            _assert_visible_patch(window, what, handed, ids)
            if what == "Place":
                # A .5 unit draws on its footprint alone, so TASK-711's spill adds no rect.
                mm = window.scenario.map_manager
                placed = window.scenario.unit_manager.units[1][-1]
                footprint = render_units.unit_occupied_tiles(placed, mm.map_width, mm.map_height)
                tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
                assert handed[0][0] == render_paint.flat_tile_rects(footprint, tile_px), handed
            _check(window, what, before)
    finally:
        conftest.close_window(window)


def test_a_wholesale_flat_unit_edit_rebuilds_only_the_visible_icon_layer(art, monkeypatch) -> None:  # noqa: F811
    """T2: a single-unit Nudge the cache cannot splice takes the wholesale
    source path; afterwards only mip 0 holds an icon layer (none rebuilt for
    -1 or 1 inside the handler), and every level equals a fresh cache."""
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        units = _setup_units(window)
        _pin_view(window, monkeypatch, 0)
        cache = window._cache
        monkeypatch.setattr(cache, "_flat_splice_eligible", lambda changed: False)
        counts = _count_paths(window, monkeypatch)
        _select(window, 1, units[0])
        before = _warm(window)
        handed = _spy_patches(window, monkeypatch)

        # A whole tile keeps the hero at .5, so no TASK-711 spill joins the wholesale path's rects.
        assert window.on_unit_nudge(1, 0, Qt.ShiftModifier)

        assert counts["rows"] >= 1, f"the Nudge did not take the wholesale source path: {counts}"
        assert [levels for _rects, levels in handed] == [(0,)], handed
        icons = cache._level_icon_layers
        assert icons.get(0), "the visible level's icon layer was not rebuilt"
        assert -1 not in icons and 1 not in icons, f"icon layers rebuilt in the handler: {sorted(icons)}"
        _check(window, "wholesale Nudge", before)
    finally:
        conftest.close_window(window)


def _draw_window(monkeypatch):
    """The blank template, top-down Flat, Terrain mode, Draw with Trees on, mip 0 pinned in view."""
    from testkit.viewer_family import set_viewer_global

    window = conftest.terrain_edit_window()
    window.iso_action.setChecked(False)
    window.terrain_style_combo.setCurrentText("Flat")
    window._on_tool_selected("draw")
    window.paint_trees_check.setChecked(True)
    window.paint_eye_candy_check.setChecked(False)
    window.terrain_panel.set_terrain(FOREST_OAK)
    assert isinstance(window._cache, FlatChunkCache) and window._cache.sprites_enabled
    # The blank template has too few units for a batch to beat Flat's wholesale rebuild.
    set_viewer_global(monkeypatch, "_SPLICE_COST_RATIO", 0)
    _pin_view(window, monkeypatch, 0)
    return window


def _spy_region_evictions(window, monkeypatch) -> list:
    """Every cache invalidate_region() call from here on, as (bbox, levels, terrain_changed)."""
    cache = window._cache
    calls = []
    real = cache.invalidate_region

    def invalidate(bbox, levels=None, terrain_changed=True):
        calls.append((bbox, levels, terrain_changed))
        return real(bbox, levels=levels, terrain_changed=terrain_changed)

    monkeypatch.setattr(cache, "invalidate_region", invalidate)
    return calls


def _stroke_end_under(window, monkeypatch, tiles, ratio: float):
    """A live-painted Draw stroke over `tiles` at the default ratio, every
    level rendered over it, then `ratio` set and the spies armed just before
    on_edit_stroke_end(). Returns (patches, evictions, before)."""
    from testkit.viewer_family import set_viewer_global

    cache = window._cache
    set_viewer_global(monkeypatch, "_FLAT_EVICT_RATIO", 1.0)
    before = _shown(window)
    window.on_edit_stroke_start()
    for x, y in tiles:
        window.on_edit_stroke_tile(x, y, 0)
    xs, ys = [x for x, _y in tiles], [y for _x, y in tiles]
    bbox = (min(xs) * cache.tile_px, min(ys) * cache.tile_px, (max(xs) + 1) * cache.tile_px, (max(ys) + 1) * cache.tile_px)
    _shown(window)
    for mip in LEVELS:
        assert _keys_under(cache, [bbox], mip) & set(cache._cache), f"mip {mip}: nothing cached under the stroke"
    set_viewer_global(monkeypatch, "_FLAT_EVICT_RATIO", ratio)
    patches = _spy_patches(window, monkeypatch)
    evictions = _spy_region_evictions(window, monkeypatch)
    window.on_edit_stroke_end()
    return patches, evictions, before


def test_a_flat_batch_unit_edit_evicts_its_bbox_past_the_ratio_and_patches_under_it(art, monkeypatch) -> None:  # noqa: F811
    """T3: a spliced Draw stroke end with Trees on. At _FLAT_EVICT_RATIO 0 it
    hands patch_rects() nothing and every level's chunks under the bbox are
    gone; at inf it patches levels=(0,); a non-batch Nudge at ratio 0 still
    patches. Every level equals a fresh cache after each."""
    from PyQt5.QtCore import Qt

    from testkit.viewer_family import set_viewer_global

    window = _draw_window(monkeypatch)
    try:
        cache = window._cache
        after_calls = []
        real_after = window._after_unit_mutation

        def after(changed=None, **kwargs):
            after_calls.append((changed, kwargs.get("batch", False)))
            return real_after(changed, **kwargs)

        monkeypatch.setattr(window, "_after_unit_mutation", after)

        patches, evictions, before = _stroke_end_under(window, monkeypatch, STROKE_A, 0.0)
        changed, batch = after_calls[-1]
        assert changed and batch, f"the stroke end was not a spliced batch: {after_calls[-1]}"
        assert patches == [], patches
        ((bbox, levels, terrain_changed),) = evictions
        assert levels is None and terrain_changed is False, evictions
        for mip in LEVELS:
            assert not _keys_under(cache, [bbox], mip) & set(cache._cache), f"ratio 0: mip {mip} kept chunks"
        _check(window, "ratio 0 stroke end", before)

        patches, evictions, before = _stroke_end_under(window, monkeypatch, STROKE_B, float("inf"))
        changed, batch = after_calls[-1]
        assert changed and batch, f"the stroke end was not a spliced batch: {after_calls[-1]}"
        assert [levels for _rects, levels in patches] == [(0,)], patches
        assert evictions == [], evictions
        _check(window, "ratio inf stroke end", before)

        set_viewer_global(monkeypatch, "_FLAT_EVICT_RATIO", 0.0)
        window.mode_combo.setCurrentText("Units")
        tree = next(u for u in window.scenario.unit_manager.units[0] if (int(u.x), int(u.y)) == STROKE_B[0])
        _select(window, 0, tree)
        before = _warm(window)
        patches = _spy_patches(window, monkeypatch)
        assert window.on_unit_nudge(0, 1, Qt.ShiftModifier)
        assert not after_calls[-1][1], "the Nudge was a batch"
        assert [levels for _rects, levels in patches] == [(0,)], patches
        _check(window, "Nudge at ratio 0", before)
    finally:
        window.edit_history.mark_saved()
        conftest.close_window(window)


def test_a_flat_unit_edit_with_no_viewport_target_patches_every_level(art, monkeypatch) -> None:  # noqa: F811
    """T4: viewport_chunk_target() None: a Place hands patch_rects() levels=None
    and every level equals a fresh cache."""
    from PyQt5.QtCore import QPointF, Qt

    window = _window()
    try:
        _setup_units(window)
        _pin_view(window, monkeypatch, None)
        tp = window.map_view._tile_pixels
        before = _warm(window)
        handed = _spy_patches(window, monkeypatch)
        window.units_panel.select_object(HERO)
        window.units_panel.select_owner(1)
        window.place_unit_action.setChecked(True)
        window.on_unit_place(QPointF(30.5 * tp, 24.5 * tp), Qt.NoModifier)
        assert window.scenario.unit_manager.units[1][-1].unit_const == HERO
        assert [levels for _rects, levels in handed] == [None], handed
        _check(window, "Place with no target", before)
    finally:
        conftest.close_window(window)


def test_a_unit_brush_flush_and_stroke_end_patch_the_visible_level(art, monkeypatch) -> None:  # noqa: F811
    """T5: a Unit Brush stroke at 100% density over two tiles, flushed after
    the first: the flush and the stroke end (its pending list non-empty) each
    hand patch_rects() levels=(0,), and every level equals a fresh cache after the end."""
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        _setup_units(window)
        _pin_view(window, monkeypatch, 0)
        assert window.units_panel.select_owner(1)
        assert window.units_panel.pick_object(HERO)
        window.unit_brush_action.setChecked(True)
        window.brush_size_spin.setValue(1)
        window.unit_brush_density_spin.setValue(100)
        before = _warm(window)
        handed = _spy_patches(window, monkeypatch)
        window.map_view._stroke_button = Qt.LeftButton
        window.on_edit_stroke_start()
        window.on_edit_stroke_tiles([(22, 24)], Qt.NoModifier)
        window._flush_unit_stroke_refresh()
        assert [levels for _rects, levels in handed] == [(0,)], f"the flush: {handed}"
        window.on_edit_stroke_tiles([(26, 24)], Qt.NoModifier)
        assert window._unit_stroke_pending_splices, "the second tile queued nothing for the stroke end"
        window.on_edit_stroke_end()
        window.map_view._stroke_button = None
        assert [levels for _rects, levels in handed] == [(0,), (0,)], f"the stroke end: {handed}"
        _check(window, "Unit Brush", before)
    finally:
        conftest.close_window(window)


def test_flat_convert_to_a_player_filters_hide_then_unhide_shows_the_units(art) -> None:  # noqa: F811
    """TASK-031.02 step 2, view level. Pass conditions:
    - with Player 2 unticked in Filters, a Convert stroke over a P1 hero hands
      it to Player 2, and every checked level matches a fresh cache under that
      filter (the hero is gone from view, so each level changed);
    - ticking Player 2 back on: every checked level matches a fresh cache
      again and differs from the hidden state, so the converted hero reappears."""
    window = _window()
    try:
        units = _setup_units(window)
        window.player_actions[2].setChecked(False)
        window.units_panel.select_owner(2)
        window.brush_size_spin.setValue(1)
        before = _warm(window)
        _gesture(window, (24, 20), tool="convert")
        assert units[1] in window.scenario.unit_manager.units[2]
        _check(window, "Convert to a hidden player", before)

        hidden = _warm(window)
        window.player_actions[2].setChecked(True)
        _check(window, "Un-hide", hidden)
    finally:
        conftest.close_window(window)


# --- Off-centre units draw past their footprint (TASK-711) ---

# P1 hero 20.5 plainly nudged: both sides spill, then the spill moves to the left (dx < 0).
_NUDGES = ((1, 20.6), (1, 20.7), (-1, 20.6), (-1, 20.5), (-1, 20.4))


def _nudge_and_check(window, hero, steps) -> None:
    """Plain (0.1-tile) Nudges of the selected `hero` along x, each `_check()`ed."""
    from PyQt5.QtCore import Qt

    for dx, x in steps:
        before = _warm(window)
        assert window.on_unit_nudge(dx, 0, Qt.NoModifier)
        assert hero.x == pytest.approx(x)
        _check(window, f"plain Nudge {dx:+d} to x {x}", before)


@pytest.mark.parametrize("target", [0, None], ids=["mip0-in-view", "no-target"])
def test_a_plain_flat_nudge_repaints_the_tile_an_off_centre_unit_spills_into(art, monkeypatch, target) -> None:  # noqa: F811
    """T1, the reported case: a plain Nudge moves the hero 0.1 tile, so it draws
    across into the next tile; every level equals a fresh cache after each
    step, the left-hand spill (x 20.4) included. With no viewport target every
    level patches in place, so each level's rects are checked, not evicted."""
    window = _window()
    try:
        units = _setup_units(window)
        _pin_view(window, monkeypatch, target)
        _select(window, 1, units[0])
        _nudge_and_check(window, units[0], _NUDGES)
    finally:
        conftest.close_window(window)


def test_other_flat_edits_of_an_off_centre_unit_repaint_its_spill(art, monkeypatch) -> None:  # noqa: F811
    """T2: a hero at x 24.7 (spilling into tile 25): a Shift Nudge +y, a Delete
    (old rows only), the Delete's undo, and an off-grid (Alt) Place at x 30.7
    (a spliced add, new rows only), each leaving every level equal to a fresh cache."""
    from PyQt5.QtCore import QPointF, Qt

    window = _window()
    try:
        _setup_units(window)
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Setup", [1]):
            hero = model.add(1, HERO, 24.7, 24.5)
        _pin_view(window, monkeypatch, 0)
        _select(window, 1, hero)

        before = _warm(window)
        assert window.on_unit_nudge(0, 1, Qt.ShiftModifier)
        assert (hero.x, hero.y) == (pytest.approx(24.7), pytest.approx(25.5))
        _check(window, "Shift Nudge +y", before)

        before = _warm(window)
        window.on_unit_delete(Qt.NoModifier)
        assert hero not in window.scenario.unit_manager.units[1]
        _check(window, "Delete", before)

        # Flat takes this undo wholesale (a mid-list restore), so the off-grid Place is the spliced add.
        before = _warm(window)
        window.undo()
        assert any(u.reference_id == hero.reference_id for u in window.scenario.unit_manager.units[1])
        _check(window, "undo of the Delete", before)

        before = _warm(window)
        tp = window.map_view._tile_pixels
        window.units_panel.select_object(HERO)
        window.units_panel.select_owner(1)
        window.place_unit_action.setChecked(True)
        window.on_unit_place(QPointF(30.7 * tp, 24.5 * tp), Qt.AltModifier)
        placed = window.scenario.unit_manager.units[1][-1]
        assert placed.unit_const == HERO and placed.x == pytest.approx(30.7, abs=0.05), (placed.unit_const, placed.x)
        _check(window, "off-grid Place", before)
    finally:
        conftest.close_window(window)


PALISADE = 72  # the art fixture draws each stored shape in its own colour


def test_a_wall_move_repaints_the_spill_of_an_off_centre_neighbour_it_reshapes(art, monkeypatch) -> None:  # noqa: F811
    """TASK-735: B at x 17.7 (spilling into tile 18) stores the diagonal-run
    shape 4 with one neighbour (C, NE), so it draws the tower. A Shift Nudge
    brings A to its SW: B now draws 4 with no rewrite (it already stores 4), so
    only A is in the edit, and its 8-neighbour widening reaches B's tile but
    not tile 18. Every level must still equal a fresh cache."""
    from PyQt5.QtCore import Qt

    from descape import unit_sprites

    window = _window()
    try:
        _setup_units(window)
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Setup", [1]):
            wall_a = model.add(1, PALISADE, 15.5, 27.5)
            wall_b = model.add(1, PALISADE, 17.7, 26.5, rotation=4.0)
            model.add(1, PALISADE, 18.5, 25.5)
        _pin_view(window, monkeypatch, 0)
        _select(window, 1, wall_a)
        b_draw = lambda: render_units.wall_variant_rotation_overrides(window.scenario).get(  # noqa: E731
            (1, window.scenario.unit_manager.units[1].index(wall_b))
        )
        assert b_draw() == unit_sprites.WALL_TOWER, "B does not draw the tower before the move"
        before = _warm(window)
        assert window.on_unit_nudge(1, 0, Qt.ShiftModifier)
        assert (int(wall_a.x), int(wall_a.y)) == (16, 27)
        assert wall_b.rotation == 4.0 and b_draw() is None, "B was rewritten, or still draws an override"
        _check(window, "Shift Nudge of A beside B", before)
    finally:
        conftest.close_window(window)


def test_a_plain_flat_nudge_with_sprites_off_repaints_the_spill(art, monkeypatch) -> None:  # noqa: F811
    """T3: T1's first two steps with Show sprites off, where the coloured rect
    shifts by the same offset."""
    window = _window()
    try:
        units = _setup_units(window)
        window.show_sprites_action.setChecked(False)
        assert not window._cache.sprites_enabled
        _pin_view(window, monkeypatch, 0)
        _select(window, 1, units[0])
        _nudge_and_check(window, units[0], _NUDGES[:2])
    finally:
        conftest.close_window(window)


# --- TASK-576: wall Delete, GAIA restore and the Eraser's window splice ------

_RUN_Y = 26


def _palisade_run(window, xs) -> dict:
    """An integer-encoded PALISADE run on _RUN_Y: ends store the tower (2), the rest 0."""
    model = window._ensure_unit_edits()
    with window._unit_edit(model, "Setup", [1]):
        return {
            x: model.add(1, PALISADE, x + 0.5, _RUN_Y + 0.5, rotation=0.0 if min(xs) < x < max(xs) else 2.0)
            for x in xs
        }


def _filler(window) -> None:
    """Off-view units, so a 1-unit batch stays under _if_spliceable()'s cost ratio."""
    model = window._ensure_unit_edits()
    with window._unit_edit(model, "Setup", [3]):
        for i in range(2 * viewer_history._SPLICE_COST_RATIO):
            model.add(3, VILLAGER, 50.5 + i, 60.5)


def _spy_refreshes(window, monkeypatch) -> list:
    refreshes = []
    real = window._after_unit_mutation
    monkeypatch.setattr(
        window, "_after_unit_mutation", lambda changed=None, **kw: (refreshes.append(changed), real(changed, **kw))[1]
    )
    return refreshes


def _assert_fresh(window, what: str, levels=LEVELS) -> None:
    for mip in levels:
        assert np.array_equal(_level(window, mip), _fresh(window, mip)), f"{what}: level {mip} differs from a fresh cache"


def test_a_reshaping_wall_delete_splices_and_its_undo_and_redo_match_fresh(art, monkeypatch) -> None:  # noqa: F811
    """T3: GH #340's single Delete of a mid-run wall hands _after_unit_mutation()
    one splice list, walks no rows, rewrites both neighbours to run ends, and
    leaves every level like a fresh cache; undo and redo do too."""
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        _setup_units(window)
        row = _palisade_run(window, range(18, 23))
        _pin_view(window, monkeypatch, 0)
        before = _warm(window)
        refreshes = _spy_refreshes(window, monkeypatch)
        counts = _count_paths(window, monkeypatch)

        _select(window, 1, row[20])
        window.on_unit_delete(Qt.NoModifier)

        assert not any(u is row[20] for u in window.scenario.unit_manager.units[1])
        assert (row[19].rotation, row[21].rotation) == (2.0, 2.0), "the neighbours were not rewritten"
        assert len(refreshes) == 1 and refreshes[0], f"expected one spliced refresh: {refreshes}"
        assert counts == {"splices": 1, "rows": 0}, counts
        _check(window, "reshaping wall Delete", before)
        after = _shown(window)
        window.undo()
        _check(window, "its undo", after)
        window.redo()
        _assert_fresh(window, "its redo")
    finally:
        conftest.close_window(window)


def test_a_gaia_delete_undo_splices_its_mid_list_restore(art, monkeypatch) -> None:  # noqa: F811
    """T4: undo of a GAIA unit's Delete puts it back mid-list, which now splices."""
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        _setup_units(window)
        _filler(window)
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Setup", [0]):
            first = model.add(0, HERO, 18.5, 26.5)
            model.add(0, HERO, 22.5, 26.5)
        _pin_view(window, monkeypatch, 0)
        _select(window, 0, first)
        window.on_unit_delete(Qt.NoModifier)
        before = _warm(window)
        refreshes = _spy_refreshes(window, monkeypatch)
        counts = _count_paths(window, monkeypatch)

        window.undo()

        assert window.scenario.unit_manager.units[0].index(first) == 0, "the fixture's restore is not mid-list"
        assert len(refreshes) == 1 and refreshes[0] is not None, f"the undo went whole canvas: {refreshes}"
        assert counts == {"splices": 1, "rows": 0}, counts
        _check(window, "GAIA Delete undo", before)
    finally:
        conftest.close_window(window)


def test_a_delete_that_reshapes_no_wall_leaves_a_stale_own_tile_index_unbuilt(art) -> None:  # noqa: F811
    """Only GH #340's rewrites read the own-tile index: a plain Delete with no
    current index (an undo splices one only if it was built) must not pay a
    whole-map build for it."""
    from PyQt5.QtCore import Qt

    window = _window()
    try:
        _setup_units(window)
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Setup", [0]):
            unit = model.add(0, HERO, 18.5, 26.5)
        window.undo()
        window.redo()
        assert render_units.live_own_tile_index(window.scenario) is None, "the fixture left a current own-tile index"
        unit = next(u for u in window.scenario.unit_manager.units[0] if (u.x, u.y) == (18.5, 26.5))
        _select(window, 0, unit)
        window.on_unit_delete(Qt.NoModifier)
        assert render_units.live_own_tile_index(window.scenario) is None, "the Delete built the own-tile index"
    finally:
        conftest.close_window(window)


def test_an_eraser_flush_over_a_wall_run_splices_inside_its_window(art, monkeypatch) -> None:  # noqa: F811
    """T8: a level first built mid-stroke walks the live lists; the flush drops
    it, splices the erased wall with its reshaped neighbours, and every level
    equals a fresh cache after the flush and after the stroke ends."""
    window = _window()
    try:
        _setup_units(window)
        _filler(window)
        row = _palisade_run(window, range(18, 23))
        _pin_view(window, monkeypatch, 0)
        window.eraser_action.setChecked(True)
        window.brush_size_spin.setValue(1)
        for name, action in window.eraser_target_actions.items():
            action.setChecked(name == "buildings")
        _level(window, 0)
        assert 1 not in window._cache._level_icon_layers, "level 1 must first build inside the window"
        refreshes = _spy_refreshes(window, monkeypatch)

        window.on_edit_stroke_start()
        window.on_edit_stroke_tiles([(20, _RUN_Y)], 0)
        assert not any(u is row[20] for u in window.scenario.unit_manager.units[1])
        _level(window, 1)  # a zoom onto a never-built level, mid-drag
        assert ("icons", 1) in window._cache._window_built, "level 1 was not built inside the window"
        window._erase_refresh_timer.stop()
        window._flush_erase_refresh()

        assert len(refreshes) == 1 and refreshes[0], f"the flush did not splice: {refreshes}"
        assert any(s.unit is row[20] for s in refreshes[0])
        _assert_fresh(window, "after the flush")
        window.on_edit_stroke_end()
        assert (row[19].rotation, row[21].rotation) == (2.0, 2.0)
        _assert_fresh(window, "after the stroke end")
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_reshaping_wall_delete_in_stepped_and_sloped_matches_a_fresh_render(style, run_wall_install) -> None:  # noqa: F811
    """T3's twin: the same single Delete, now handed splices, takes Stepped/Sloped's
    wholesale sources with the reach-padded scoped repaint (const:remove)."""
    from PyQt5.QtCore import Qt

    from descape.render_cache import IsoChunkCache, SlopedChunkCache
    from descape.viewer import ViewerWindow

    conftest.ensure_qapp()
    window = ViewerWindow()
    try:
        window.load_scenario(UNITS_FIXTURE_PATH)
        window.terrain_style_combo.setCurrentText(style.capitalize())
        window.show_garrisoned_action.setChecked(True)  # the fixture's garrisoned villager, as the oracle draws it
        window.mode_combo.setCurrentText("Units")
        assert isinstance(window._cache, IsoChunkCache if style == "stepped" else SlopedChunkCache)
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Add walls", [1]):
            row = {x: model.add(1, RUN_WALL_CONST, x + 0.5, 40.5, rotation=RUN_WALL_RADIAN) for x in range(38, 43)}
        canvas_w, canvas_h = window._cache.canvas_dims(0)
        before = window._cache.render_rect(0, 0, canvas_w, canvas_h).copy()
        refreshes = []
        real = window._after_unit_mutation
        window._after_unit_mutation = lambda changed=None, **kw: (refreshes.append(changed), real(changed, **kw))[1]

        _select(window, 1, row[40])
        window.on_unit_delete(Qt.NoModifier)

        assert len(refreshes) == 1 and refreshes[0], f"expected one spliced refresh: {refreshes}"
        after = window._cache.render_rect(0, 0, canvas_w, canvas_h).copy()
        assert not np.array_equal(after, before)
        assert np.array_equal(after, _oracle(style, window.scenario, sprites=True)[:canvas_h, :canvas_w])
    finally:
        window.edit_history.mark_saved()
        window.close()
