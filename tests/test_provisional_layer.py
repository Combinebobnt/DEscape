"""The provisional view layer of a pending level (TASK-031.108): byte identity
with the full level, per candidate tile and per chunk (plan B2), and the drops
that keep a stale layer from ever compositing (B5).

The synthetic map is dense on purpose: 1x1 objects whose sprites reach three
tiles past their hotspot on every side, 4x4 buildings, 3x3 farms, and tiles
holding two objects, so a range's edge always cuts something that reaches in
from outside, a footprint whose own tile is outside, and a farm. The revert
control zeroes the closure seed's padding and must fail. The corpus
test repeats the identity on real files with real art (AOE2DE_INSTALL_PATH)."""

from __future__ import annotations

import numpy as np
import provisional_harness as H
import pytest
from test_sprite_edit_bbox import REACH_NAMES, Unit

from descape import (
    asset_source,
    iso_geometry,
    render_iso,
    render_paint,
    render_sloped,
    render_units,
    scenario_io,
    unit_sprites,
)
from descape.render_cache import IsoChunkCache, SlopedChunkCache
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.view_layers import LayerState
from testkit.render_family import set_render_cache_global, set_render_global

from test_unit_sprites import CONST, FILE_NAME, build_sld

STYLES = ("stepped", "sloped", "iso-flat")
# Reach of three whole tiles past the hotspot on every side at native scale.
SPRITE_CANVAS = 6 * unit_sprites.NATIVE_TILE_W
BUILDING = 33  # 4x4 in BUILDING_TILE_SPANS, drawn with the synthetic sprite
FARM = 10  # 3x3 with a foundation terrain and no art: a drape only
POINTS = {"centre": (60.0, 60.0), "corner": (14.0, 12.0), "edge": (100.0, 61.0)}
RESIDUALS = (1.0, 0.5)


@pytest.fixture
def big_sprite_install(tmp_path, monkeypatch):
    """tests/test_sprite_edit_bbox.py's sprite_install with a second, 4x4 const
    on the same art and the reach constants pinned to this canvas."""
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(4, canvas=SPRITE_CANVAS))
    entry = {"graphic_id": 1, "file_name": FILE_NAME, "angle_count": 4, "mirroring_mode": 6, "frame_count": 1}
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: {CONST: entry, BUILDING: dict(entry, graphic_id=2)})
    for name in REACH_NAMES:
        monkeypatch.setattr(unit_sprites, name, SPRITE_CANVAS // 2)
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


def _scenario():
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    mm = scenario.map_manager
    for y in range(mm.map_height):
        for x in range(mm.map_width):
            mm.get_tile(x, y).elevation = (x // 6 + y // 9) % 4
    units = scenario.unit_manager.units
    for n, (y, x) in enumerate((y, x) for y in range(2, 118, 4) for x in range(2, 118, 4)):
        player = n % 3
        units[player].append(Unit(x + 0.5, y + 0.5, CONST, rotation=float(n % 4)))
        if n % 5 == 0:
            # A second object on the same tile: the insertion merge orders the two.
            units[(player + 1) % 3].append(Unit(x + 0.8, y + 0.2, CONST))
    for n, (y, x) in enumerate((y, x) for y in range(5, 112, 11) for x in range(7, 112, 11)):
        units[1 + n % 2].append(Unit(float(x), float(y), BUILDING))
        units[1 + (n + 1) % 2].append(Unit(x + 4.5, y + 4.5, FARM))
    return scenario


def _cache(scenario, style: str):
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "sloped":
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
        return SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=True, layers=LayerState())
    elevations, proj = render_iso.elevations_and_proj(scenario)
    if style == "iso-flat":
        elevations = np.zeros_like(elevations)
    return IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True, layers=LayerState())


def _case(P, F, mip: int, chunks) -> list[str] | None:
    """Mismatches between P's provisional composite of `chunks` and F's full
    level, per tile and per chunk byte; None when the view job skipped (B7)."""
    P.drop_provisional()
    if not P.build_provisional(mip, chunks):
        return None
    view = P.provisional_view(mip)
    assert view is not None
    out = H.mismatches(P, mip, view, F._level(mip), chunks)
    got = H.chunk_bytes(P, mip, chunks)
    assert not P.is_level_resident(mip), "the provisional composite built the level"
    want = H.chunk_bytes(F, mip, chunks)
    out += [f"chunk {k}: bytes differ" for k in want if got[k] != want[k]]
    return out


def _sweep(scenario, style: str, pads=None) -> tuple[int, list[str]]:
    """(cases built, every mismatch) over every level, point and residual;
    `pads` replaces the closure seed's padding (the revert control)."""
    P, F = _cache(scenario, style), _cache(scenario, style)
    if pads is not None:
        P._closure_pads = lambda proj: pads
    built, bad = 0, []
    for mip in P.mip_levels():
        for label, point in POINTS.items():
            for residual in RESIDUALS:
                chunks = H.view_chunks(P, mip, H.map_point_px(P, mip, point), residual)
                found = _case(P, F, mip, chunks)
                if found is None:
                    continue
                built += 1
                bad += [f"mip {mip} {label} res {residual}: {m}" for m in found]
    return built, bad


@pytest.mark.usefixtures("big_sprite_install")
@pytest.mark.parametrize("style", STYLES)
def test_the_provisional_layer_equals_the_full_level_on_every_range_tile(style) -> None:
    built, bad = _sweep(_scenario(), style)
    # The two finest levels (64 and 128 px) hold the view's range well under MAX_UNIT_SHARE.
    assert built >= 2 * len(POINTS) * len(RESIDUALS) - 2, f"vacuous: only {built} view jobs installed"
    assert not bad, "\n".join(bad[:20])


@pytest.mark.usefixtures("big_sprite_install")
@pytest.mark.parametrize("style", ("stepped", "sloped"))
def test_revert_control_a_closure_short_of_the_sprite_reach_is_caught(style) -> None:
    """The seed without its reach padding: the objects whose sprites reach the
    range from outside it are missed, and the harness must say so. Shrinking the
    sweeps by one tile instead was measured and is not caught: the need worklist
    re-admits a unit through any key or footprint that overlaps the range."""
    _built, bad = _sweep(_scenario(), style, pads=(0, 0, 0, 0))
    assert bad, "the harness passed a closure short of the sprite reach: its checks are vacuous"


# --- B7: when the view job skips --------------------------------------------------------------


@pytest.mark.usefixtures("big_sprite_install")
def test_no_view_job_with_the_switch_off_sprites_off_a_resident_level_or_a_pending_reach(monkeypatch) -> None:
    scenario = _scenario()
    cache = _cache(scenario, "stepped")
    mip = max(cache.mip_levels())
    chunks = H.view_chunks(cache, mip, H.map_point_px(cache, mip, POINTS["centre"]), 1.0)
    assert cache.view_warm_job(mip, chunks) is not None, "vacuous: no view job at all"
    set_render_cache_global(monkeypatch, "PROVISIONAL_VIEW_LAYER", False)
    assert cache.view_warm_job(mip, chunks) is None
    monkeypatch.undo()
    monkeypatch.setattr(unit_sprites, "sprite_reach", lambda: {unit_sprites.PENDING_REACH})
    assert cache.view_warm_job(mip, chunks) is None
    monkeypatch.undo()
    cache._level(mip)
    assert cache.view_warm_job(mip, chunks) is None
    off = _cache(scenario, "stepped")
    off.set_sprites_enabled(False)
    assert off.view_warm_job(mip, chunks) is None


@pytest.mark.usefixtures("big_sprite_install")
def test_a_closure_past_the_unit_share_installs_nothing() -> None:
    cache = _cache(_scenario(), "stepped")
    mip = min(cache.mip_levels())
    whole = (0, 0, *(d // cache.chunk_px for d in cache.canvas_dims(mip)))
    assert not cache.build_provisional(mip, whole)
    assert cache.provisional_view(mip) is None


# --- TASK-838: every step of the walk is bounded -----------------------------------------------


class _Counting:
    """A mapping read only through get(), counting the reads: one per closure tile visit."""

    def __init__(self, inner) -> None:
        self.inner, self.n = inner, 0

    def get(self, key, default=None):
        self.n += 1
        return self.inner.get(key, default)


def _counted_job(cache, mip: int, chunks, monkeypatch):
    """(job, own-tile counter, footprint-bucket counter) for a view job whose two tile maps count reads."""
    own = _Counting(render_units.unit_own_tile_index(cache.scenario))
    by_tile = _Counting(cache.units_by_tile)
    set_render_global(monkeypatch, "unit_own_tile_index", lambda _scenario: own)
    monkeypatch.setattr(cache, "units_by_tile", by_tile, raising=False)
    return cache.view_warm_job(mip, chunks), own, by_tile


def _yields(cache, mip: int, chunks) -> int:
    gen, n = cache.view_warm_job(mip, chunks).gen, 0
    for _ in gen:
        n += 1
    return n


@pytest.mark.usefixtures("big_sprite_install")
def test_a_one_tile_closure_and_assembly_slice_keeps_the_layer_identical(monkeypatch) -> None:
    """D7: slicing moves only where the walk pauses, never an order, so the
    layer stays byte-identical with every slice at its smallest."""
    scenario = _scenario()
    cache = _cache(scenario, "stepped")
    mip = max(cache.mip_levels())
    chunks = H.view_chunks(cache, mip, H.map_point_px(cache, mip, POINTS["centre"]), 1.0)
    coarse = _yields(cache, mip, chunks)
    set_render_cache_global(monkeypatch, "CLOSURE_SLICE", 1)
    set_render_global(monkeypatch, "ASSEMBLY_SLICE", 1)
    assert _yields(cache, mip, chunks) > coarse + 100, "vacuous: the tiny slices added no steps"
    built, bad = _sweep(scenario, "stepped")
    assert built >= 2 * len(POINTS) * len(RESIDUALS) - 2, f"vacuous: only {built} view jobs installed"
    assert not bad, "\n".join(bad[:20])


@pytest.mark.usefixtures("big_sprite_install")
@pytest.mark.parametrize("style", ("stepped", "sloped"))
def test_no_step_of_the_closure_visits_more_than_a_slice_of_tiles(style, monkeypatch) -> None:
    """Roll #86's fix: between two yields the walk reads at most CLOSURE_SLICE
    footprint buckets, and at most that many own tiles per unit a bucket can
    hold. The unsliced walk took the whole seed in one step."""
    slice_ = 16
    set_render_cache_global(monkeypatch, "CLOSURE_SLICE", slice_)
    cache = _cache(_scenario(), style)
    mip = max(cache.mip_levels())
    chunks = H.view_chunks(cache, mip, H.map_point_px(cache, mip, POINTS["centre"]), 1.0)
    bucket = max(len(units) for units in cache.units_by_tile.values())
    job, own, by_tile = _counted_job(cache, mip, chunks, monkeypatch)
    steps, prior = [], (0, 0)
    while True:
        try:
            next(job.gen)
            done = None
        except StopIteration as stop:
            done = stop
        steps.append((own.n - prior[0], by_tile.n - prior[1]))
        prior = (own.n, by_tile.n)
        if done is not None:
            break
    assert done.value is not None, "vacuous: the view job skipped"
    assert own.n > 4 * slice_ and by_tile.n > 4 * slice_, "vacuous: the closure is under a few slices"
    worst = max(steps)
    assert all(o <= slice_ * bucket and b <= slice_ for o, b in steps), (worst, slice_, bucket)


@pytest.mark.usefixtures("big_sprite_install")
def test_a_closure_past_the_unit_share_skips_before_visiting_the_seed_and_sweep(monkeypatch) -> None:
    """Roll #15's fix (D3): the share is checked at every slice, so a skip
    returns None before its seed and sweep are visited whole."""
    cache = _cache(_scenario(), "stepped")
    mip = min(cache.mip_levels())
    whole = (0, 0, *(d // cache.chunk_px for d in cache.canvas_dims(mip)))
    lvl, mm = cache._levels[mip], cache.scenario.map_manager
    left, up, right, down = cache._closure_pads(lvl.proj)
    x0, y0, x1, y1 = cache._chunk_range_rect(mip, whole)
    w, h = mm.map_width, mm.map_height
    seed = iso_geometry.tiles_in_screen_rect(x0 - right, y0 - down, x1 + left, y1 + up, w, h, lvl.proj)
    sweep = iso_geometry.tiles_in_screen_rect(x0, y0, x1, y1, w, h, lvl.proj)
    job, own, by_tile = _counted_job(cache, mip, whole, monkeypatch)
    assert render_paint._drain(job.gen) is None
    assert own.n + by_tile.n < len(seed) + len(sweep), (own.n, by_tile.n, len(seed), len(sweep))


# --- B5: the drops ------------------------------------------------------------------------------


def _pending(style: str = "stepped"):
    """A cache whose finest level holds a provisional state and its range's chunks."""
    cache = _cache(_scenario(), style)
    mip = max(cache.mip_levels())
    chunks = H.view_chunks(cache, mip, H.map_point_px(cache, mip, POINTS["centre"]), 1.0)
    assert cache.build_provisional(mip, chunks)
    H.chunk_bytes(cache, mip, chunks)
    assert any(k[0] == mip for k in cache._cache) and not cache.is_level_resident(mip)
    return cache, mip, chunks


def _no_build(cache, mip: int, monkeypatch) -> None:
    real = cache._level

    def level(m):
        assert m != mip or cache.is_level_resident(m), f"built pending level {m}"
        return real(m)

    monkeypatch.setattr(cache, "_level", level)


def _dropped(cache, mip: int) -> None:
    assert cache.provisional_view(mip) is None and not cache.has_provisional(mip)
    assert not any(k[0] == mip for k in cache._cache), "a non-resident level kept chunks"


def _a_unit(cache):
    return next(u for units in cache.scenario.unit_manager.units for u in units if u.unit_const == CONST)


EDITS = {
    "terrain": lambda c, mip: c.patch((0, 0, 64, 64)),
    "elevation": lambda c, mip: c.patch((0, 0, 64, 64), elevation_changed={(1, 1)}),
    "terrain-rects": lambda c, mip: c.patch_terrain_rects([(0, 0, 64, 64)], [mip]),
    "units": lambda c, mip: c.invalidate_units(None),
    "wholesale": lambda c, mip: c.refresh_wholesale([]),
    "unit-filter": lambda c, mip: c.set_unit_filter(type(c.unit_filter)(show_gaia=not c.unit_filter.show_gaia)),
    "layers": lambda c, mip: c.set_layers(LayerState(farm_overlay=not c.layers.farm_overlay)),
    "sprites": lambda c, mip: c.set_sprites_enabled(False),
}


@pytest.mark.usefixtures("big_sprite_install")
@pytest.mark.parametrize("style", ("stepped", "sloped"))
@pytest.mark.parametrize("edit", EDITS)
def test_every_source_change_drops_the_state_and_its_chunks_without_building(style, edit, monkeypatch) -> None:
    cache, mip, _chunks = _pending(style)
    _no_build(cache, mip, monkeypatch)
    EDITS[edit](cache, mip)
    _dropped(cache, mip)


@pytest.mark.usefixtures("big_sprite_install")
def test_a_unit_gen_move_reads_as_absent() -> None:
    """The Eraser mid-drag moves only unit_gen, which reaches no cache hook: the stamp covers it."""
    cache, mip, chunks = _pending()
    cache.scenario.unit_gen = (getattr(cache.scenario, "unit_gen", None) or 0) + 1
    assert cache.provisional_view(mip) is None
    assert not cache.chunks_ready(mip, (*chunks[:2], *chunks[:2]))


@pytest.mark.usefixtures("big_sprite_install")
def test_readiness_is_the_range_only() -> None:
    cache, mip, chunks = _pending()
    c0x, c0y, c1x, c1y = chunks
    assert cache.chunks_ready(mip, chunks)
    assert cache.chunks_ready(mip, (c1x, c1y, c1x, c1y))
    assert not cache.chunks_ready(mip, (c0x, c0y, c1x + 1, c0y))
    assert not cache.chunks_ready(mip, None)
    assert not cache.chunks_ready(mip - 1, (0, 0, 0, 0))


@pytest.mark.usefixtures("big_sprite_install")
def test_the_full_install_keeps_the_range_chunks_and_clears_the_state() -> None:
    cache, mip, _chunks = _pending()
    before = {k: v.tobytes() for k, v in cache._cache.items() if k[0] == mip}
    cache._level(mip)
    assert cache.is_level_resident(mip) and not cache.has_provisional(mip)
    assert {k: v.tobytes() for k, v in cache._cache.items() if k[0] == mip} == before


@pytest.mark.usefixtures("big_sprite_install")
def test_a_pooled_job_prepared_at_the_range_is_refused_once_the_state_is_dropped() -> None:
    cache, mip, chunks = _pending()
    c0x, c0y = chunks[:2]
    cache._cache.pop((mip, c0x, c0y))
    job = cache.prepare_chunk_job(mip, c0x, c0y)
    if job is None:
        pytest.skip("no pooled job path on this backend")
    cache.drop_provisional(mip)
    assert not cache.install_chunk(job, True)
    assert (mip, c0x, c0y) not in cache._cache


@pytest.mark.usefixtures("big_sprite_install")
def test_an_edit_at_a_level_holding_provisional_chunks_sizes_its_repaint_by_reach() -> None:
    """The level's own layer exists but is stale: only the provisional clause falls back."""
    cache = _cache(_scenario(), "stepped")
    mip = max(cache.mip_levels())
    cache._level(mip)
    cache._refresh_all_units()
    chunks = H.view_chunks(cache, mip, H.map_point_px(cache, mip, POINTS["centre"]), 1.0)
    assert cache.build_provisional(mip, chunks)
    H.chunk_bytes(cache, mip, chunks)
    assert cache._levels[mip].building_bboxes is not None and mip in cache.resident_levels()
    assert cache._extent_fallback([], mip)


@pytest.mark.usefixtures("big_sprite_install")
def test_a_flush_at_another_level_drops_the_state_it_stales() -> None:
    """A flush moves _splice_epoch, which stales the pending level's stamp: it must drop its chunks too."""
    cache, mip, _chunks = _pending()
    other = mip - 1
    cache._level(other)
    unit = _a_unit(cache)
    cache._levels[other].pending_elev = {(int(unit.x), int(unit.y))}
    epoch = cache._splice_epoch
    cache._level(other)
    assert cache._splice_epoch != epoch, "vacuous: the flush spliced nothing"
    _dropped(cache, mip)


# --- the corpus: real files, real art -----------------------------------------------------------


def _real_install():
    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible: set AOE2DE_INSTALL_PATH")


@pytest.mark.corpus
@pytest.mark.parametrize("style", STYLES)
def test_real_files_provisional_layer_equals_the_full_level(scenario_path, style) -> None:
    _real_install()
    scenario = scenario_io.load_map_and_units(str(scenario_path))
    P, F = _cache(scenario, style), _cache(scenario, style)
    points = {**{k: (scenario.map_manager.map_width * v[0] / 120, scenario.map_manager.map_height * v[1] / 120)
                 for k, v in POINTS.items()}, "dense": H.densest_point(scenario)}
    built, bad = 0, []
    for mip in [m for m in P.mip_levels() if P.mip_tile_px(m) in (128, 192)]:
        for label, point in points.items():
            for residual in RESIDUALS:
                chunks = H.view_chunks(P, mip, H.map_point_px(P, mip, point), residual)
                found = _case(P, F, mip, chunks)
                if found is not None:
                    built += 1
                    bad += [f"mip {mip} {label} res {residual}: {m}" for m in found]
    assert built, "vacuous: no view job installed"
    assert not bad, "\n".join(bad[:20])
