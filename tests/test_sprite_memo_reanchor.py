"""TASK-050: a sprite memo entry whose key differs only in its height sample is
re-anchored, not re-resolved. tests/test_sprite_memo.py holds the walk-level
contract; this file holds the plan's harder layer fixtures (draped, shared
anchors, sliced on a chunk edge), the oracle injects, and the cache paths that
reach the walk with a retained memo: an over-cap patch, a deferred over-cap
flush, a splice before a later rebuild, and a warm voided mid-walk.

Every case checks three things: no _resolve_unit_sprite() call, at least one
re-anchor actually taken, and the result equal to a fresh build.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from test_elevation_unit_splice import BASE_ELEVATION, _make_cache, _patch_edit, _place
from test_native_composite import native_kernel  # noqa: F401 -- fixture
from test_sprite_edit_bbox import sprite_install  # noqa: F401 -- fixture
from test_sprite_memo import (
    CONST,
    FARM,
    Unit,
    _draws_by_unit,
    _fresh,
    _normalized,
    _raise_all,
    _ResolveCounter,
    _scenario,
    _Style,
    _units,
    _walk,
)
from test_stepped_defer_offscreen import MIPS, OFFSCREEN, TILE_A, TILE_B, _assert_matches_fresh, _resident_cache, _step, _stroke
from test_stepped_defer_offscreen import _scenario as _defer_scenario

from descape import composite_backend, iso_geometry, level_warm, render_sprites, unit_sprites
from descape.elevation_tools import set_tiles_elevation
from descape.render_cache import IsoChunkCache
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.terrain_palette import BUILDING_TILE_SPANS, FOUNDATION_TERRAIN
from descape.unit_filter import UnitFilter
from testkit.render_family import set_render_cache_global, set_render_global

pytestmark = pytest.mark.usefixtures("sprite_install")

DRAPE = CONST + 1  # a pasture-like const: drape plus art


class _ReanchorCounter:
    def __init__(self, monkeypatch):
        self.calls = 0
        real = render_sprites._reanchor_contribution

        def counted(*args, **kwargs):
            self.calls += 1
            return real(*args, **kwargs)

        set_render_global(monkeypatch, "_reanchor_contribution", counted)


def _sliced(monkeypatch) -> None:
    monkeypatch.setitem(BUILDING_TILE_SPANS, CONST, (3, 3))


def _with_drape(monkeypatch) -> None:
    graphics = unit_sprites.graphic_map()
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: {**graphics, DRAPE: graphics[CONST]})
    monkeypatch.setitem(BUILDING_TILE_SPANS, DRAPE, (2, 2))
    monkeypatch.setitem(FOUNDATION_TERRAIN, DRAPE, FOUNDATION_TERRAIN[FARM])
    monkeypatch.setitem(render_sprites._DRAPED_BY_GAME, "aoe2", frozenset({DRAPE}))


def _rich_scenario(monkeypatch):
    """_scenario() with every CONST sliced over 3x3, a draped unit with art,
    and a second unit on (40, 40), sharing the first one's anchors."""
    _sliced(monkeypatch)
    _with_drape(monkeypatch)
    scenario = _scenario()
    _units(scenario)[2] += [Unit(40.5, 40.5, CONST, rotation=2.0), Unit(55.0, 45.0, DRAPE)]
    return scenario


def _height_edit(scenario) -> None:
    _raise_all(scenario)
    scenario.map_manager.get_tile(60, 60).elevation += 1  # under the fractional-point unit


def _reuse_problems(memo, new_memo, units) -> list:
    """Each re-anchored entry must hand on its old memo's own draw object,
    and so its own RGBA array: an equal copy is a regression the pixels miss."""
    problems = []
    for unit in units:
        if memo.entries[id(unit)][2] is None:
            continue
        for o, n in zip(_draws_by_unit(memo, unit), _draws_by_unit(new_memo, unit), strict=True):
            if o[0] is not n[0] or o[0].rgba is not n[0].rgba:
                problems.append((unit.x, unit.y, type(n[0]).__name__))
    return problems


def _all_units(scenario) -> list:
    return [u for units in _units(scenario) for u in units]


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_draped_shared_and_sliced_units_reanchor_to_a_fresh_layer(monkeypatch, sloped):
    scenario = _rich_scenario(monkeypatch)
    style = _Style(sloped, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    drape = _units(scenario)[2][-1]
    assert memo.entries[id(drape)][2].by_anchor and memo.entries[id(drape)][2].farm_tiles, "the drape lost its art"
    first, twin = _units(scenario)[1][0], _units(scenario)[2][-2]
    keys = [{k for k, *_ in memo.entries[id(u)][2].runs()} for u in (first, twin)]
    assert keys[0] & keys[1], "the two units on one tile share no anchor"
    moved = [e for u in _all_units(scenario) if memo.entries[id(u)][2] for e in _draws_by_unit(memo, u)]
    assert any(type(e[0]) is unit_sprites.MovedSlice for e in moved), "nothing sliced"
    _height_edit(scenario)
    counter, reanchors = _ResolveCounter(monkeypatch), _ReanchorCounter(monkeypatch)
    layer, new_memo = _walk(style, memo)
    assert counter.calls == 0 and reanchors.calls >= 5
    assert _normalized(layer) == _normalized(_fresh(style))
    assert _reuse_problems(memo, new_memo, _all_units(scenario)) == []


def _lifted_inject(monkeypatch, name: str) -> None:
    real = render_sprites._SpriteContribution.lifted

    def entry_map(out, fn):
        return tuple.__new__(type(out), [
            fn(e) if isinstance(e, tuple) and len(e) == 5 and isinstance(e[0], unit_sprites.SpriteDraw) else e
            for e in out
        ])

    def copied_rgba(e):
        return (dataclasses.replace(e[0], rgba=e[0].rgba.copy()), *e[1:])

    def wrong_key(e):
        d = e[0]
        return (dataclasses.replace(d, key=(d.key[0] + 1, d.key[1])), *e[1:]) if type(d) is unit_sprites.MovedSlice else e

    injects = {
        "stale_y": lambda self, dy, rise: real(self, 0, rise),
        "stale_rise": lambda self, dy, rise: real(self, dy, self[5][3]),
        "copied_rgba": lambda self, dy, rise: entry_map(real(self, dy, rise), copied_rgba),
        "wrong_moved_key": lambda self, dy, rise: entry_map(real(self, dy, rise), wrong_key),
    }
    monkeypatch.setattr(render_sprites._SpriteContribution, "lifted", injects[name])


@pytest.mark.parametrize("inject", ["stale_y", "stale_rise", "copied_rgba", "wrong_moved_key"])
def test_each_oracle_catches_its_inject(monkeypatch, inject):
    """The layer comparison catches a stale y, a stale rise and a wrong
    MovedSlice.key; only the identity check catches a copied RGBA, whose
    bytes agree."""
    scenario = _rich_scenario(monkeypatch)
    style = _Style(True, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    _height_edit(scenario)
    _lifted_inject(monkeypatch, inject)
    layer, new_memo = _walk(style, memo)
    layer_ok = _normalized(layer) == _normalized(_fresh(style))
    identity_ok = _reuse_problems(memo, new_memo, _all_units(scenario)) == []
    assert (layer_ok, identity_ok) == {"copied_rgba": (True, False), "wrong_moved_key": (False, False)}.get(
        inject, (False, True)
    )


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_a_hidden_unit_reanchors_when_shown_after_a_height_edit(monkeypatch, sloped):
    """A hidden unit's entry is carried unchecked through the walks that skip
    it; shown again after an elevation edit, its key misses in height alone."""
    scenario = _scenario()
    style = _Style(sloped, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    hide = UnitFilter(players=frozenset({0, 2}))
    _hidden, memo = _walk(style, memo, unit_filter=hide)
    _height_edit(scenario)
    counter, reanchors = _ResolveCounter(monkeypatch), _ReanchorCounter(monkeypatch)
    hidden, memo = _walk(style, memo, unit_filter=hide)
    hidden_reanchors = reanchors.calls
    shown, _ = _walk(style, memo)
    assert counter.calls == 0 and reanchors.calls > hidden_reanchors > 0
    assert _normalized(hidden) == _normalized(_fresh(style, unit_filter=hide))
    assert _normalized(shown) == _normalized(_fresh(style))


# --- the cache paths that rebuild a level from its retained memo ------------


def _chunk_edge_x(cache, y: int, span: int) -> int:
    """The tile x whose sprite paint point lies nearest a level-0 chunk edge."""
    proj = cache._levels[0].proj if hasattr(cache, "_levels") else cache.proj

    def off_edge(x):
        ax, _ = iso_geometry.map_point_to_screen(x + span / 2, y + span / 2, 0, proj)
        r = ax % cache.chunk_px
        return min(r, cache.chunk_px - r)

    return min(range(30, 90), key=off_edge)


def _cap_name(style: str) -> str:
    return "_SLOPED_ELEV_SPLICE_MAX_UNITS" if style == "sloped" else "_ELEV_SPLICE_MAX_UNITS"


def _full(cache, mip: int) -> np.ndarray:
    return cache.render_rect(0, 0, *cache.canvas_dims(mip), mip=mip)


@pytest.mark.half_tile_px
@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.quick_keep(style="stepped", backend="numpy")
@pytest.mark.quick_keep(style="sloped", backend="native")
def test_an_over_cap_patch_and_its_undo_redo_render_like_a_fresh_cache(style, backend, request, monkeypatch):
    """Elevate, undo and redo past the splice cap: each bumps the gen and every
    level rebuilds from its retained memo, re-anchoring and resolving nothing,
    to the pixels of a fresh cache at mip 0 and a nonzero mip. The units are
    sliced over 3x3 and one sits on a level-0 chunk edge."""
    if backend == "native":
        request.getfixturevalue("native_kernel")
    _sliced(monkeypatch)
    with composite_backend.use_backend(backend):
        scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
        for t in scenario.map_manager.terrain:
            t.elevation = BASE_ELEVATION
        cache = _make_cache(style, scenario)
        edge_x = _chunk_edge_x(cache, 50, 3)
        units = [_place(scenario, p, CONST, x + 1.5, 50 + 1.5) for p, x in ((1, edge_x), (2, edge_x + 6), (1, 40))]
        cache = _make_cache(style, scenario, sprites=True)
        other = next(m for m in cache.mip_levels() if m != 0)
        _full(cache, other)
        set_render_cache_global(monkeypatch, _cap_name(style), 0)
        tiles = [(int(u.x), int(u.y)) for u in units]
        mm = scenario.map_manager

        def shift(by):
            return lambda: set_tiles_elevation(mm, [(x, y, mm.get_tile(x, y).elevation + by) for x, y in tiles])

        for name, edit in (("edit", shift(1)), ("undo", shift(-1)), ("redo", shift(1))):
            memos = {m: cache._levels[m].memo for m in (0, other)}
            assert all(memos.values()), name
            counter, reanchors = _ResolveCounter(monkeypatch), _ReanchorCounter(monkeypatch)
            gen = cache._source_gen
            _patch_edit(style, cache, scenario, edit)
            assert cache._source_gen != gen, f"{name}: the patch spliced instead of going over the cap"
            got = {mip: _full(cache, mip) for mip in (0, other)}
            assert counter.calls == 0 and reanchors.calls >= 2 * len(units), name
            fresh = _make_cache(style, scenario, sprites=True)
            for mip in (0, other):
                assert np.array_equal(got[mip], _full(fresh, mip)), f"{name} mip {mip}"
                assert cache._levels[mip].memo is not memos[mip], f"{name} mip {mip}: no rebuild"


def _memo_snapshot(cache) -> dict:
    return {m: dict(cache._levels[m].memo.entries) for m in MIPS}


def _assert_memos_untouched(cache_memos: dict, snapshot: dict) -> None:
    for mip, memo in cache_memos.items():
        assert memo.entries.keys() == snapshot[mip].keys(), f"mip {mip}"
        for k, (unit, key, contribution) in snapshot[mip].items():
            got = memo.entries[k]
            assert got[0] is unit and got[1] == key and got[2] is contribution, f"mip {mip}"


@pytest.mark.parametrize("read", ["paint", "warm"])
def test_a_deferred_over_cap_flush_rebuilds_from_the_memo(read, monkeypatch):
    scenario, _units = _defer_scenario()
    cache = _resident_cache(scenario)
    set_render_cache_global(monkeypatch, "_ELEV_SPLICE_MAX_UNITS", 2)
    gen = cache._source_gen
    _stroke(cache, scenario)
    assert cache._source_gen == gen and all(cache._levels[m].pending_elev for m in OFFSCREEN), "vacuous"
    memos = {m: cache._levels[m].memo for m in OFFSCREEN}
    counter, reanchors = _ResolveCounter(monkeypatch), _ReanchorCounter(monkeypatch)
    if read == "paint":
        for mip in OFFSCREEN:
            cache._level(mip)
    else:
        warmer = level_warm.LevelWarmer()
        warmer.start(cache, list(OFFSCREEN))
        warmer.run_to_completion()
    for mip in OFFSCREEN:
        assert cache._levels[mip].memo is not memos[mip], f"mip {mip}: the flush spliced or did nothing"
    assert counter.calls == 0 and reanchors.calls >= 3 * len(OFFSCREEN)
    _assert_matches_fresh(cache, scenario, rebuilt=OFFSCREEN)


def test_a_splice_before_a_wholesale_rebuild_reanchors_from_the_older_memo(monkeypatch):
    """An under-cap splice moves a unit in the installed layer and leaves the
    memo at the old height; the later over-cap rebuild reads the memo's own
    geometry, never the newer layer, and leaves that memo untouched."""
    scenario, _units = _defer_scenario()
    cache = _resident_cache(scenario)
    gen = cache._source_gen
    old_memos = {m: cache._levels[m].memo for m in MIPS}
    snapshot = _memo_snapshot(cache)
    _step(cache, scenario, [TILE_A], rebuild_levels=None)
    assert cache._source_gen == gen, "the first step did not splice"
    assert all(cache._levels[m].memo is old_memos[m] for m in MIPS)
    set_render_cache_global(monkeypatch, "_ELEV_SPLICE_MAX_UNITS", 0)
    counter, reanchors = _ResolveCounter(monkeypatch), _ReanchorCounter(monkeypatch)
    _step(cache, scenario, [TILE_B], rebuild_levels=None)
    assert cache._source_gen != gen, "the second step did not go wholesale"
    for mip in MIPS:
        cache._level(mip)
    assert counter.calls == 0 and reanchors.calls >= 2 * len(MIPS)
    _assert_memos_untouched(old_memos, snapshot)
    _assert_matches_fresh(cache, scenario, rebuilt=MIPS)


def test_a_warm_voided_mid_walk_installs_nothing_and_leaves_its_memo(monkeypatch):
    scenario, _units = _defer_scenario()
    cache = _resident_cache(scenario)
    old_memos = {m: cache._levels[m].memo for m in MIPS}
    snapshot = _memo_snapshot(cache)
    set_render_cache_global(monkeypatch, "_ELEV_SPLICE_MAX_UNITS", 0)
    _step(cache, scenario, [TILE_A])
    assert cache._levels[-1].gen != cache._source_gen, "vacuous: -1 is current"
    monkeypatch.setattr(level_warm, "BUDGET_MS", 0)
    reanchors = _ReanchorCounter(monkeypatch)
    warmer = level_warm.LevelWarmer()
    warmer.start(cache, [-1])
    while reanchors.calls == 0:
        assert warmer.tick(), "vacuous: the warm finished before reaching a unit"
    commits = []
    real = IsoChunkCache._commit_level
    monkeypatch.setattr(IsoChunkCache, "_commit_level", lambda self, *a: (commits.append(a[0]), real(self, *a))[1])
    _step(cache, scenario, [TILE_B])
    warmer.run_to_completion()
    assert -1 not in commits, "a warm started before the edit installed its layer"
    _assert_memos_untouched(old_memos, snapshot)
    counter = _ResolveCounter(monkeypatch)
    for mip in MIPS:
        cache._level(mip)
    assert counter.calls == 0
    _assert_matches_fresh(cache, scenario, rebuilt=MIPS)
