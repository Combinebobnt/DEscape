"""An elevation patch re-anchors only the units whose placement reads a
changed height, instead of rebuilding every unit's sprite and building bbox
(2026-09-24 plan, "anchor-local unit-source splice"). See
render_cache_splice._elevation_splices and _reanchor_units for the guard and the
batch splice this file exercises.

Stepped reads a unit's OWN tile only; Sloped reads its own tile's four
corners, each of which blends the 3x3 around it, so Sloped dilates the
changed set by one tile and Stepped does not. The neighbour tests below pin
both halves.

Same fixture posture as tests/test_invalidate_units_splice.py (whose helpers
this reuses): BLANK_TEMPLATE_PATH with duck-typed units appended BEFORE the
cache is built. That ordering matters here: render_units.unit_own_tile_index() and
render_units.wall_variant_rotation_overrides() are current only at the
scenario.unit_gen they were built or spliced at, which a bare list append never bumps.

Sloped fixtures carry one far-away bump (BUMP_TILE) so the first raise does
not move _unit_rise_headroom_px from 0 to one elev_step: that transition
changes every building's bbox and rebuilds the bbox layer whole, and has its
own tests.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_bystander_grid_patch import grid_state
from test_farm_terrain import FAKE_FARM_CONST, fake_farm  # noqa: F401 -- fake_farm is a fixture
from test_invalidate_units_splice import (
    MILL_CONST,
    Unit,
    _call_counts,
    _decorated_mill,
    shared_art_install,  # noqa: F401 -- pytest fixture, imported for its name
    slotted_composite_install,  # noqa: F401 -- pytest fixture, imported for its name
    traced,  # noqa: F401 -- pytest fixture, imported for its name
)
from test_sprite_edit_bbox import REACH_NAMES, sprite_install  # noqa: F401 -- fixture

from descape import (
    asset_source,
    composite_backend,
    debug_log,
    perf_trace,
    render_bbox,
    render_cache_splice,
    render_paint,
    render_sloped,
    render_sprites,
    render_units,
    unit_sprites,
)
from descape.elevation_tools import set_tiles_elevation
from descape.render_bbox import dirty_screen_bbox_iso, dirty_screen_bbox_sloped
from descape.render_cache import IsoChunkCache, SlopedChunkCache
from descape.render_cache_splice import UnitSplice
from descape.render_iso import elevations_and_proj, render_terrain_iso_with_proj
from descape.render_paint import tile_pixels_for_map
from descape.render_sloped import render_terrain_sloped_with_proj, sloped_elevations_and_proj
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.unit_filter import UnitFilter
from testkit.render_family import set_render_cache_global, set_render_global

import conftest
from test_unit_sprites import CONST as SPRITE_CONST
from test_unit_sprites import FILE_NAME, build_sld

pytestmark = pytest.mark.half_tile_px

STYLES = ["stepped", "sloped"]
BASE_ELEVATION = 5
BUMP_TILE = (110, 110)
UNIT_TILE = (40, 40)
NEIGHBOUR_TILE = (41, 40)
MARK_CONST = 999999  # resolves to no graphic: a plain coloured mark, span (1, 1)
WALL_CONST = 72  # a real _ROTATION_VARIANT_CONSTS member


def _scenario(flat: bool = False):
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for t in scenario.map_manager.terrain:
        t.elevation = BASE_ELEVATION
    if not flat:
        scenario.map_manager.get_tile(*BUMP_TILE).elevation = BASE_ELEVATION + 1
    return scenario


def _place(scenario, player_id: int, const: int, x: float, y: float, rotation: float = 0.0) -> Unit:
    unit = Unit(x, y, const, rotation)
    scenario.unit_manager.units[player_id].append(unit)
    return unit


def _make_cache(style: str, scenario, sprites: bool = False, unit_filter: UnitFilter = UnitFilter()):
    mm = scenario.map_manager
    tile_px = tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "stepped":
        elevations, proj = elevations_and_proj(scenario)
        cache = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=sprites, unit_filter=unit_filter)
    else:
        elevations, corner_rise, proj = sloped_elevations_and_proj(scenario)
        cache = SlopedChunkCache(
            scenario, elevations, corner_rise, proj, tile_px, sprites=sprites, unit_filter=unit_filter
        )
    cache.render_rect(0, 0, *cache.canvas_dims(0), mip=0)
    return cache


def _raise(style: str, cache, scenario, tiles) -> set:
    """The Elevate tool's +1 on `tiles`, through the same three calls
    ViewerWindow's stroke makes: set_tiles_elevation, the dirty bbox (which
    also writes cache.elevations in place and fills elevation_changed), then
    patch(). Repaints the whole canvas afterwards so the pixel oracle checks
    source state, not the dirty bbox."""
    mm = scenario.map_manager
    return _patch_edit(style, cache, scenario, lambda: set_tiles_elevation(
        mm, [(x, y, mm.get_tile(x, y).elevation + 1) for x, y in tiles]
    ))


def _patch_edit(style: str, cache, scenario, edit) -> set:
    """_raise()'s dirty bbox, patch() and repaint around any elevation edit."""
    mm = scenario.map_manager
    before = [t.elevation for t in mm.terrain]
    edit()
    dirty = [i for i, t in enumerate(mm.terrain) if t.elevation != before[i]]
    changed: set = set()
    bbox_fn = dirty_screen_bbox_iso if style == "stepped" else dirty_screen_bbox_sloped
    bbox = bbox_fn(
        scenario, dirty, cache.elevations, cache.proj, with_units=True,
        with_sprites=cache.sprites_enabled, elevation_changed=changed,
    )
    assert changed, "the raise changed nothing"
    cache.patch(bbox, elevation_changed=changed)
    cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
    return changed


def _oracle(style: str, scenario, sprites: bool) -> np.ndarray:
    if style == "stepped":
        return render_terrain_iso_with_proj(scenario, with_units=True, with_sprites=sprites)[0]
    return render_terrain_sloped_with_proj(scenario, with_units=True, with_sprites=sprites)[0]


def _assert_pixels_match(style: str, cache, scenario, sprites: bool, counts=None) -> None:
    """counts, if given, is checked between the cache's repaint and the
    oracle's own render, which calls the wholesale walks itself."""
    canvas_w, canvas_h = cache.canvas_dims(0)
    stitched = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0)
    if counts is not None:
        _no_wholesale(counts)
    assert np.array_equal(stitched, _oracle(style, scenario, sprites)[:canvas_h, :canvas_w])


def _source_state(cache, mip: int = 0):
    """building_bboxes, its bystander grid and the SpriteLayer as plain
    comparable values. A SpriteDraw holds an ndarray, so draws compare by
    identity: both caches get theirs from unit_sprites' own memo."""
    lvl = cache._level(mip)
    bboxes, sprites, grid = lvl.building_bboxes, lvl.sprites, lvl.bystander_grid
    layer = None if sprites is None else (
        {k: [(id(d), px, py, rise, o) for d, px, py, rise, o in v] for k, v in sprites.by_anchor.items()},
        dict(sprites.bboxes), sprites.skip_ids, dict(sprites.farm_by_tile),
    )
    return dict(bboxes), layer, grid_state(grid)


def _assert_matches_fresh_cache(style: str, cache, scenario, sprites: bool, unit_filter=UnitFilter()) -> None:
    fresh = _make_cache(style, scenario, sprites=sprites, unit_filter=unit_filter)
    assert _source_state(cache) == _source_state(fresh)


def _resolve_calls(monkeypatch) -> list:
    """Every unit render_sprites._resolve_unit_sprite() is asked about, in order."""
    calls = []
    real = render_sprites._resolve_unit_sprite

    def counted(*args, **kwargs):
        calls.append(args[9])
        return real(*args, **kwargs)

    set_render_global(monkeypatch, "_resolve_unit_sprite", counted)
    return calls


def _no_wholesale(counts) -> None:
    assert counts == {"building_bboxes": 0, "sprites": 0}, "the elevation patch took the wholesale path"


# --- the splice fires -------------------------------------------------------


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("sprites", [False, True])
def test_a_lone_unit_on_a_raised_tile_splices(style, sprites, sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    unit = _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    _place(scenario, 2, MILL_CONST, 60.0, 60.0)
    cache = _make_cache(style, scenario, sprites=sprites)
    before = _source_state(cache)
    counts = _call_counts(monkeypatch)
    resolved = _resolve_calls(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE, (60, 60), (59, 59)])

    _no_wholesale(counts)
    if sprites:
        assert unit in resolved, "the raised unit was never re-resolved"
    assert _source_state(cache) != before, "the raise moved nothing, so this proves nothing"
    _assert_pixels_match(style, cache, scenario, sprites, counts)
    _assert_matches_fresh_cache(style, cache, scenario, sprites)


@pytest.mark.parametrize("style", STYLES)
def test_a_neighbour_of_the_raised_tile_moves_on_sloped_only(style, sprite_install, monkeypatch):  # noqa: F811
    """Sloped's radius 1 vs Stepped's radius 0. On Sloped a unit one tile off
    the raised tile rides the raised corners; on Stepped it reads only its own
    tile, so it must not even be re-resolved."""
    scenario = _scenario()
    neighbour = _place(scenario, 1, SPRITE_CONST, NEIGHBOUR_TILE[0] + 0.5, NEIGHBOUR_TILE[1] + 0.5)
    cache = _make_cache(style, scenario, sprites=True)
    before = _source_state(cache)
    counts = _call_counts(monkeypatch)
    resolved = _resolve_calls(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE])

    _no_wholesale(counts)
    if style == "sloped":
        assert neighbour in resolved
        assert _source_state(cache)[1] != before[1], "the neighbour's sprite did not move"
    else:
        assert neighbour not in resolved, "Stepped re-resolved a unit whose own tile did not change"
        assert _source_state(cache) == before
    _assert_pixels_match(style, cache, scenario, True, counts)
    _assert_matches_fresh_cache(style, cache, scenario, True)


@pytest.fixture
def wall_install(tmp_path, monkeypatch):
    """WALL_CONST as a 5-variant graphic whose frames differ in colour, so a
    wall drawn at the wrong variant is a pixel mismatch. Reach pinned to the
    canvas like sprite_install's, for the same reason."""
    canvas = 4 * unit_sprites.NATIVE_TILE_W
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    # No player-colour mask: a full-coverage one tints every frame alike.
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(5, canvas=canvas, playercolor=False))
    monkeypatch.setattr(
        unit_sprites, "graphic_map",
        lambda: {WALL_CONST: {"graphic_id": 1, "file_name": FILE_NAME, "angle_count": 5,
                              "mirroring_mode": 0, "frame_count": 1, "rotation_is_variant": True}},
    )
    for name in REACH_NAMES:
        monkeypatch.setattr(unit_sprites, name, canvas // 2)
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


@pytest.mark.parametrize("style", STYLES)
def test_a_wall_beside_the_change_keeps_its_neighbour_derived_shape(style, wall_install, monkeypatch):
    """Walls are splice-safe for an elevation edit (their override is a pure
    function of unit data), but only if the splice passes the REAL override
    dict: the stored rotation here is a radian-encoded variant the override
    replaces, so resolving with {} would draw the wrong frame."""
    scenario = _scenario()
    radian = 2 * (2 * np.pi / 5)  # variant 2, radian-encoded, so the file is radian
    for x in (39, 40, 41):
        _place(scenario, 1, WALL_CONST, x + 0.5, UNIT_TILE[1] + 0.5, radian)
    overrides = render_units.wall_variant_rotation_overrides(scenario)
    assert overrides, "no wall is overridden, so {} and the real dict coincide"
    assert any(unit_sprites.variant_index(WALL_CONST, v) != 2 for v in overrides.values()), (
        "every override equals the stored variant, so {} and the real dict coincide"
    )
    cache = _make_cache(style, scenario, sprites=True)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE])

    _no_wholesale(counts)
    _assert_pixels_match(style, cache, scenario, True, counts)
    _assert_matches_fresh_cache(style, cache, scenario, True)


@pytest.mark.parametrize("style", STYLES)
def test_a_slotted_composite_re_anchors_every_slot(style, slotted_composite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    mill = _place(scenario, 1, MILL_CONST, 40.0, 40.0)
    cache = _make_cache(style, scenario, sprites=True)
    # Two slots plus the front piece's outer columns (TASK-221): the whole 2x2 footprint.
    mm = scenario.map_manager
    footprint = set(render_units.unit_occupied_tiles(mill, mm.map_width, mm.map_height))
    assert set(_source_state(cache)[1][0]) == footprint, "the fixture is not producing slots and columns"
    before = _source_state(cache)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE])

    _no_wholesale(counts)
    after = _source_state(cache)
    assert after[1][0].keys() == before[1][0].keys()
    assert all(after[1][0][k] != before[1][0][k] for k in before[1][0]), "a slot stayed at the old height"
    _assert_pixels_match(style, cache, scenario, True, counts)
    _assert_matches_fresh_cache(style, cache, scenario, True)


@pytest.mark.parametrize("style", STYLES)
def test_an_off_centre_mark_keeps_its_bystander_bbox(style, monkeypatch):
    """_building_bboxes_iso keeps an off-centre 1x1 mark (it straddles a tile
    boundary); the pre-plan splice treated only span > 1 as a building and
    would have dropped it. Sprites off, so the building part is all there is."""
    scenario = _scenario()
    mark = _place(scenario, 1, MARK_CONST, UNIT_TILE[0] + 0.85, UNIT_TILE[1] + 0.2)
    assert render_units.unit_paint_offset(mark) != (0.0, 0.0)
    cache = _make_cache(style, scenario)
    assert UNIT_TILE in _source_state(cache)[0], "the fixture mark carries no bbox to keep"
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE])

    _no_wholesale(counts)
    assert UNIT_TILE in _source_state(cache)[0], "the splice dropped the off-centre mark's bbox"
    _assert_pixels_match(style, cache, scenario, False, counts)
    _assert_matches_fresh_cache(style, cache, scenario, False)


@pytest.mark.parametrize("style", STYLES)
def test_a_filtered_out_unit_stays_absent(style, sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    hidden = _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    _place(scenario, 2, SPRITE_CONST, 60.5, 60.5)
    unit_filter = UnitFilter(players=frozenset({2}))
    cache = _make_cache(style, scenario, sprites=True, unit_filter=unit_filter)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE, (60, 60)])

    _no_wholesale(counts)
    assert id(hidden) not in _source_state(cache)[1][2]
    canvas_w, canvas_h = cache.canvas_dims(0)
    fresh = _make_cache(style, scenario, sprites=True, unit_filter=unit_filter)
    got = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0)
    assert np.array_equal(got, fresh.render_rect(0, 0, canvas_w, canvas_h, mip=0))
    assert _source_state(cache) == _source_state(fresh)


# --- shared tiles splice their whole component (2026-09-28 plan) ------------
# shared_art_install draws MILL_CONST and SPRITE_CONST with one team-tinted
# graphic, so co-occupants overlap on screen and paint order shows as pixels.


def _splice_calls(monkeypatch) -> list:
    """Every _elevation_splices() result, in call order."""
    calls = []
    real = render_cache_splice._elevation_splices

    def recorded(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(out)
        return out

    set_render_cache_global(monkeypatch, "_elevation_splices", recorded)
    return calls


def _component(calls) -> list[int]:
    """The one splice call's unit ids, in the order it spliced them. Ids, since
    the fixture Unit is a dataclass: two stacked units compare equal."""
    assert len(calls) == 1 and calls[0] is not None, f"expected one component splice, got {calls}"
    return [id(s.unit) for s in calls[0]]


def _ids(*units) -> list[int]:
    return [id(u) for u in units]


def _assert_spliced(style, cache, scenario, sprites, counts, unit_filter=UnitFilter()) -> None:
    """No wholesale walk, then source state and pixels equal a fresh cache's
    (and the oracle's, unfiltered)."""
    canvas_w, canvas_h = cache.canvas_dims(0)
    stitched = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0)
    _no_wholesale(counts)
    fresh = _make_cache(style, scenario, sprites=sprites, unit_filter=unit_filter)
    assert _source_state(cache) == _source_state(fresh)
    assert np.array_equal(stitched, fresh.render_rect(0, 0, canvas_w, canvas_h, mip=0))
    if unit_filter == UnitFilter():
        assert np.array_equal(stitched, _oracle(style, scenario, sprites)[:canvas_h, :canvas_w])


@pytest.mark.parametrize("owners", [(1, 2), (2, 1)], ids=["low-first", "high-first"])
@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("style", STYLES)
def test_a_shared_own_tile_splices(style, sprites, owners, shared_art_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    placed = [_place(scenario, p, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5) for p in owners]
    cache = _make_cache(style, scenario, sprites=sprites)
    before = _source_state(cache)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE])

    walk = [u for _, u in sorted(zip(owners, placed, strict=True), key=lambda pu: pu[0])]
    assert _component(calls) == _ids(*walk), "the component is not in walk order"
    # Sprites off, a centred 1x1 unit holds no source key at all.
    assert _source_state(cache) != before or not sprites, "the raise moved nothing, so this proves nothing"
    _assert_spliced(style, cache, scenario, sprites, counts)


@pytest.mark.parametrize("style", STYLES)
def test_a_shared_tile_re_anchors_into_sub_tile_depth_order(style, shared_art_install, monkeypatch):  # noqa: F811
    """TASK-016: two units on UNIT_TILE listed against their depth order. Sloped
    raises the one neighbour that moves only the tile's (x+1, y+1) corner, so
    their rises change by different amounts; the splice rebuilds the tile in
    depth order, exactly as a fresh cache does."""
    scenario = _scenario()
    x, y = UNIT_TILE
    near = _place(scenario, 1, SPRITE_CONST, x + 0.1, y + 0.6)
    far = _place(scenario, 2, SPRITE_CONST, x + 0.8, y + 0.7)
    cache = _make_cache(style, scenario, sprites=True)
    rises = [e[3] for e in _source_state(cache)[1][0][UNIT_TILE]]
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [UNIT_TILE if style == "stepped" else (x + 1, y + 1)])

    assert _component(calls) == _ids(near, far)
    entries = _source_state(cache)[1][0][UNIT_TILE]
    orders = [e[4] for e in entries]
    assert orders == sorted(orders) == [far.y - far.x, near.y - near.x], "the tile is not in depth order"
    moved = [e[3] - before for e, before in zip(entries, rises, strict=True)]
    assert any(moved) and (style == "stepped" or moved[0] != moved[1]), f"rises moved by {moved}"
    _assert_spliced(style, cache, scenario, True, counts)


@pytest.mark.parametrize("raised", ["mill", "decoration"])
@pytest.mark.parametrize(("mill_owner", "decor_owner"), [(1, 3), (3, 1)])
@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.quick_keep(style="stepped", sprites=False, mill_owner=1, decor_owner=3, raised="mill")
@pytest.mark.quick_keep(style="sloped", sprites=True, mill_owner=3, decor_owner=1, raised="decoration")
def test_a_decorated_mill_splices_as_one_component(
    style, sprites, mill_owner, decor_owner, raised, shared_art_install, monkeypatch  # noqa: F811
):
    """Raising either one's own tile re-derives both, in walk order: in one
    owner order the raised unit sorts after its co-occupant."""
    scenario = _scenario()
    mill, decor = _decorated_mill(scenario, mill_owner, decor_owner)
    cache = _make_cache(style, scenario, sprites=sprites)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    target = mill if raised == "mill" else decor
    _raise(style, cache, scenario, [(int(target.x), int(target.y))])

    want = [mill, decor] if mill_owner < decor_owner else [decor, mill]
    assert _component(calls) == _ids(*want)
    _assert_spliced(style, cache, scenario, sprites, counts)


def _mill_chain(scenario):
    """Mills A-B-C overlapping in a row (owners 5, 3, 1), plus one far away."""
    a = _place(scenario, 5, MILL_CONST, 60.0, 60.0)  # x 59..60
    b = _place(scenario, 3, MILL_CONST, 61.0, 60.0)  # x 60..61
    c = _place(scenario, 1, MILL_CONST, 62.0, 60.0)  # x 61..62
    _place(scenario, 3, MILL_CONST, 30.0, 30.0)
    return a, b, c


@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("style", STYLES)
def test_a_chain_component_re_derives_units_off_the_raised_tile(style, sprites, shared_art_install, monkeypatch):  # noqa: F811
    """Only A's own tile rises; C shares no tile with A but does with B."""
    scenario = _scenario()
    a, b, c = _mill_chain(scenario)
    cache = _make_cache(style, scenario, sprites=sprites)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [(60, 60)])

    assert _component(calls) == _ids(c, b, a), "the component is not [C, B, A] in walk order"
    _assert_spliced(style, cache, scenario, sprites, counts)


@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("style", STYLES)
def test_a_filter_hidden_co_occupant_stays_out_of_the_component(style, sprites, shared_art_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    mill, decor = _decorated_mill(scenario, 1, 3)
    hidden = _place(scenario, 2, SPRITE_CONST, decor.x, decor.y)
    unit_filter = UnitFilter(players=frozenset({1, 3}))
    cache = _make_cache(style, scenario, sprites=sprites, unit_filter=unit_filter)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [(int(decor.x), int(decor.y))])

    component = _component(calls)
    assert id(hidden) not in component
    assert component == _ids(mill, decor)
    _assert_spliced(style, cache, scenario, sprites, counts, unit_filter)


@pytest.mark.parametrize("sprites", [False, True])
def test_a_sloped_neighbour_pair_is_seeded_by_the_dilation(sprites, shared_art_install, monkeypatch):  # noqa: F811
    """The shared tile is one off the raised tile, so only Sloped's radius-1
    dilation reaches it."""
    scenario = _scenario()
    pair = [_place(scenario, p, SPRITE_CONST, NEIGHBOUR_TILE[0] + 0.5, NEIGHBOUR_TILE[1] + 0.5) for p in (2, 1)]
    cache = _make_cache("sloped", scenario, sprites=sprites)
    before = _source_state(cache)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _raise("sloped", cache, scenario, [UNIT_TILE])

    assert _component(calls) == _ids(*pair[::-1])
    assert _source_state(cache) != before or not sprites, "the pair did not move with the raised corners"
    _assert_spliced("sloped", cache, scenario, sprites, counts)


@pytest.mark.parametrize("style", STYLES)
def test_a_wall_in_a_shared_component_keeps_its_neighbour_derived_shape(style, wall_install, monkeypatch):
    """A Mill overlapping the run's end wall pulls it into the component (on
    Stepped as a co-occupant, not a seed), and it must re-derive with the real
    overrides, not {}."""
    scenario = _scenario()
    radian = 2 * (2 * np.pi / 5)
    walls = [_place(scenario, 1, WALL_CONST, x + 0.5, UNIT_TILE[1] + 0.5, radian) for x in (39, 40, 41)]
    mill = _place(scenario, 2, MILL_CONST, 42.0, 41.0)  # x 41..42, y 40..41: shares the (41, 40) wall's tile
    overrides = render_units.wall_variant_rotation_overrides(scenario)
    assert any(unit_sprites.variant_index(WALL_CONST, v) != 2 for v in overrides.values()), (
        "every override equals the stored variant, so {} and the real dict coincide"
    )
    cache = _make_cache(style, scenario, sprites=True)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [(42, 41)])

    component = _component(calls)
    assert id(walls[2]) in component and id(mill) in component
    _assert_spliced(style, cache, scenario, True, counts)


# --- fallbacks --------------------------------------------------------------


def _set_caps(monkeypatch, cap: int) -> None:
    """Both styles' elevation splice caps."""
    set_render_cache_global(monkeypatch, "_ELEV_SPLICE_MAX_UNITS", cap)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", cap)


def _assert_fell_back(cache, counts) -> None:
    cache.render_rect(0, 0, *cache.canvas_dims(0), mip=0)  # the wholesale path is lazy
    assert counts["building_bboxes"] >= 1, "this edit should have taken the wholesale fallback"


@pytest.mark.parametrize("style", STYLES)
def test_a_component_over_the_cap_falls_back(style, shared_art_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _mill_chain(scenario)
    cache = _make_cache(style, scenario, sprites=True)
    _set_caps(monkeypatch, 2)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [(60, 60)])

    _assert_fell_back(cache, counts)
    _assert_pixels_match(style, cache, scenario, True)


@pytest.mark.parametrize("style", STYLES)
def test_a_stroke_over_the_unit_threshold_falls_back(style, sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _place(scenario, 1, SPRITE_CONST, 30.5, 30.5)
    _place(scenario, 1, SPRITE_CONST, 50.5, 50.5)
    cache = _make_cache(style, scenario, sprites=True)
    _set_caps(monkeypatch, 1)
    counts = _call_counts(monkeypatch)

    _raise(style, cache, scenario, [(30, 30), (50, 50)])

    _assert_fell_back(cache, counts)
    _assert_pixels_match(style, cache, scenario, True)


# --- Sloped headroom changes: the bbox layer alone --------------------------


def _wholesale_calls(monkeypatch) -> list:
    """The headroom (extra_top) of every Sloped level build, in call order,
    plus "sprites" for each whole sprite walk (the sliced one the cache calls,
    which _call_counts() does not see). A build is lazy, so it lands in the
    next composite: read this after a render_rect (_assert_rebuilt())."""
    calls = []
    real = SlopedChunkCache._commit_level
    monkeypatch.setattr(
        SlopedChunkCache, "_commit_level", lambda self, mip, *a: (calls.append(a[-1]), real(self, mip, *a))[1]
    )
    real_walk = render_sprites.sprite_draws_by_anchor_sliced
    set_render_global(
        monkeypatch, "sprite_draws_by_anchor_sliced", lambda *a, **k: (calls.append("sprites"), real_walk(*a, **k))[1]
    )
    return calls


def _assert_rebuilt(cache, wholesale: list, gen: int) -> list:
    """The edit bumped the gen and the next whole-canvas composite built the
    level: the wholesale fallback. Returns the builds' headrooms."""
    assert cache._source_gen > gen, "the edit spliced instead of bumping the gen"
    cache.render_rect(0, 0, *cache.canvas_dims(0), mip=0)
    builds = [h for h in wholesale if h != "sprites"]
    assert builds, "no level build ran after the gen bump"
    return builds


def _lower(cache, scenario, tiles) -> set:
    mm = scenario.map_manager
    return _patch_edit("sloped", cache, scenario, lambda: set_tiles_elevation(
        mm, [(x, y, mm.get_tile(x, y).elevation - 1) for x, y in tiles]
    ))


def _assert_bbox_only(cache, scenario, counts, wholesale, pack, headroom) -> None:
    """The headroom moved, one bbox walk and no sprite walk or wholesale
    rebuild ran, the pack was refreshed rather than dropped, and source state
    and pixels equal a fresh cache's."""
    assert cache._headroom == headroom
    assert not wholesale, "the headroom change rebuilt every unit layer"
    assert counts == {"building_bboxes": 1, "sprites": 0}, counts
    assert cache._unit_pack is pack, "the headroom change dropped the unit pack"
    _assert_pixels_match("sloped", cache, scenario, True)
    _assert_matches_fresh_cache("sloped", cache, scenario, True)


def test_a_sloped_headroom_change_rebuilds_only_the_bboxes(sprite_install, monkeypatch):  # noqa: F811
    """The first raise on a truly flat map moves the headroom from 0 to one
    elev_step, which widens EVERY building's bbox, not just the re-anchored
    ones; the undo back to flat narrows them again."""
    scenario = _scenario(flat=True)
    _place(scenario, 1, MILL_CONST, 60.0, 60.0)
    _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    cache = _make_cache("sloped", scenario, sprites=True)
    elev_step = cache.proj.elev_step
    assert cache._headroom == 0
    wholesale = _wholesale_calls(monkeypatch)

    for move, headroom in ((_raise, elev_step), (_lower, 0)):
        pack = cache._unit_pack
        assert (pack is not None) == (composite_backend.native is not None)
        wholesale.clear()  # the last round's fresh cache was built wholesale
        counts = _call_counts(monkeypatch)
        if move is _raise:
            _raise("sloped", cache, scenario, [UNIT_TILE])
        else:
            _lower(cache, scenario, [UNIT_TILE])
        _assert_bbox_only(cache, scenario, counts, wholesale, pack, headroom)


def test_an_empty_component_still_widens_every_bbox(sprite_install, monkeypatch):  # noqa: F811
    """A flat-map raise with no unit within radius 1 splices nothing, but the
    headroom still moves, so the Mill's bbox must widen anyway. The footprint
    must set the bbox top, so the Mill is drawn with no art: with real art its
    sprite reaches higher and the merged top correctly does not move."""
    scenario = _scenario(flat=True)
    _place(scenario, 1, MILL_CONST, 60.0, 60.0)
    cache = _make_cache("sloped", scenario, sprites=True)
    before = dict(cache.building_bboxes)
    assert not cache._levels[0].sprites.bboxes, "the Mill drew art, so its sprite, not the headroom, sets the bbox top"
    wholesale = _wholesale_calls(monkeypatch)
    calls = _splice_calls(monkeypatch)
    pack = cache._unit_pack
    counts = _call_counts(monkeypatch)

    _raise("sloped", cache, scenario, [(20, 20)])

    assert calls == [[]], "the raise reached a unit, so the component is not empty"
    assert before and cache.building_bboxes.keys() == before.keys()
    for key, (x0, y0, x1, y1) in before.items():
        nx0, ny0, nx1, ny1 = cache.building_bboxes[key]
        assert ny0 < y0 and (nx0, nx1, ny1) == (x0, x1, y1), f"{key}'s bbox did not widen upward"
    _assert_bbox_only(cache, scenario, counts, wholesale, pack, cache.proj.elev_step)


def test_a_two_level_step_on_a_sloped_map_rebuilds_only_the_bboxes(sprite_install, monkeypatch):  # noqa: F811
    """The propagation's gap-fill shape: a 2-level diagonal pair appearing on
    an already non-flat map moves the headroom from one elev_step to two.
    Raw-assigned, as the gap-fill branch writes it."""
    scenario = _scenario()
    _place(scenario, 1, MILL_CONST, 60.0, 60.0)
    unit = _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    cache = _make_cache("sloped", scenario, sprites=True)
    elev_step = cache.proj.elev_step
    assert cache._headroom == elev_step
    wholesale = _wholesale_calls(monkeypatch)
    calls = _splice_calls(monkeypatch)
    pack = cache._unit_pack
    counts = _call_counts(monkeypatch)

    def gap_fill():
        mm = scenario.map_manager
        mm.get_tile(*UNIT_TILE).elevation = BASE_ELEVATION + 1
        mm.get_tile(UNIT_TILE[0] + 1, UNIT_TILE[1] + 1).elevation = BASE_ELEVATION + 2

    _patch_edit("sloped", cache, scenario, gap_fill)

    assert _component(calls) == _ids(unit)
    _assert_bbox_only(cache, scenario, counts, wholesale, pack, 2 * elev_step)


def test_a_sloped_headroom_change_over_the_cap_still_falls_back(shared_art_install, monkeypatch):  # noqa: F811
    scenario = _scenario(flat=True)
    _mill_chain(scenario)
    cache = _make_cache("sloped", scenario, sprites=True)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 2)
    wholesale = _wholesale_calls(monkeypatch)
    gen = cache._source_gen

    _raise("sloped", cache, scenario, [(60, 60)])

    builds = _assert_rebuilt(cache, wholesale, gen)
    assert builds[0] == cache.proj.elev_step, "an over-cap headroom change should have gone wholesale"
    assert cache._headroom == cache.proj.elev_step
    _assert_pixels_match("sloped", cache, scenario, True)
    _assert_matches_fresh_cache("sloped", cache, scenario, True)


@pytest.mark.parametrize("flat", [True, False], ids=["headroom-moves", "headroom-held"])
def test_a_headroom_change_says_so_on_the_op_line(flat, traced):  # noqa: F811
    scenario = _scenario(flat=flat)
    _place(scenario, 1, MILL_CONST, 60.0, 60.0)
    cache = _make_cache("sloped", scenario)

    with perf_trace.op("Set elevation"):
        _raise("sloped", cache, scenario, [(60, 60)])
    perf_trace.flush_idle()

    line = next(line for line in debug_log.get_log_text().splitlines() if "perf op set-elevation" in line)
    if flat:
        assert f"elev_headroom=0->{cache.proj.elev_step}@0" in line, line
    else:
        assert "elev_headroom" not in line, line


def test_a_headroom_change_logs_nothing_with_perf_trace_off():
    scenario = _scenario(flat=True)
    _place(scenario, 1, MILL_CONST, 60.0, 60.0)
    cache = _make_cache("sloped", scenario)
    debug_log.clear()
    assert not perf_trace.is_enabled()

    _raise("sloped", cache, scenario, [(60, 60)])
    perf_trace.flush_idle()

    assert cache._headroom > 0
    assert "elev_headroom" not in debug_log.get_log_text()


# --- Sloped's own cap and exact seeds (TASK-031.35) ---------------------------


def _set_one(style: str, cache, scenario, tile, level) -> set:
    """A raw single-tile write, as an undo restores one."""
    return _patch_edit(style, cache, scenario, lambda: setattr(scenario.map_manager.get_tile(*tile), "elevation", level))


@pytest.mark.parametrize("style", STYLES)
def test_each_style_uses_its_own_cap(style, shared_art_install, monkeypatch):  # noqa: F811
    """A 3-member component between Stepped's cap (2) and Sloped's (3):
    Sloped splices the raise, its undo and redo, Stepped falls back on each."""
    scenario = _scenario()
    _mill_chain(scenario)
    cache = _make_cache(style, scenario, sprites=True)
    set_render_cache_global(monkeypatch, "_ELEV_SPLICE_MAX_UNITS", 2)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 3)
    calls = _splice_calls(monkeypatch)

    for edit in ("raise", "undo", "redo"):
        calls.clear()
        counts = _call_counts(monkeypatch)
        gen = getattr(cache, "_source_gen", None)
        if edit == "raise":
            _raise(style, cache, scenario, [(60, 60)])
        else:
            _set_one(style, cache, scenario, (60, 60), BASE_ELEVATION + (edit == "redo"))
        if style == "sloped":
            assert len(_component(calls)) == 3, edit
            _assert_spliced(style, cache, scenario, True, counts)
        else:
            assert calls == [None] and cache._source_gen == gen + 1, f"{edit}: Stepped spliced past its cap"
            _assert_pixels_match(style, cache, scenario, True)
            _assert_matches_fresh_cache(style, cache, scenario, True)


def test_a_sloped_component_past_its_own_cap_falls_back(shared_art_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _mill_chain(scenario)
    cache = _make_cache("sloped", scenario, sprites=True)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 2)
    wholesale = _wholesale_calls(monkeypatch)
    gen = cache._source_gen

    _raise("sloped", cache, scenario, [(60, 60)])

    _assert_rebuilt(cache, wholesale, gen)
    _assert_pixels_match("sloped", cache, scenario, True)
    _assert_matches_fresh_cache("sloped", cache, scenario, True)


@pytest.mark.parametrize("cap", [2, 3], ids=["refused", "spliced"])
def test_a_refused_sloped_splice_says_so_on_the_op_line(cap, shared_art_install, traced, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _mill_chain(scenario)
    cache = _make_cache("sloped", scenario)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", cap)

    with perf_trace.op("Undo"):
        _raise("sloped", cache, scenario, [(60, 60)])
    perf_trace.flush_idle()

    line = next(line for line in debug_log.get_log_text().splitlines() if "perf op undo" in line)
    if cap == 2:
        assert "elev_splice_refused=3/2" in line, line
    else:
        assert "elev_splice_refused" not in line, line


def test_a_refused_sloped_splice_logs_nothing_with_perf_trace_off(shared_art_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _mill_chain(scenario)
    cache = _make_cache("sloped", scenario)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 2)
    wholesale = _wholesale_calls(monkeypatch)
    gen = cache._source_gen
    debug_log.clear()
    assert not perf_trace.is_enabled()

    _raise("sloped", cache, scenario, [(60, 60)])

    _assert_rebuilt(cache, wholesale, gen)
    assert "elev_splice_refused" not in debug_log.get_log_text()


# A lowering of TALL from BASE+1, beside HELD at BASE+1: every corner of HELD
# stays up (max rule), so its unit reads nothing new; DIAG's shared corner drops.
TALL, HELD, DIAG = (40, 40), (41, 40), (39, 39)


def _held_ring(scenario):
    mm = scenario.map_manager
    for tile in (TALL, HELD):
        mm.get_tile(*tile).elevation = BASE_ELEVATION + 1
    return {t: _place(scenario, 1, MARK_CONST, t[0] + 0.5, t[1] + 0.5) for t in (TALL, HELD, DIAG)}


@pytest.mark.parametrize("sprites", [False, True])
def test_a_ring_tile_held_up_by_a_higher_neighbour_stays_out_of_the_component(sprites, sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    units = _held_ring(scenario)
    cache = _make_cache("sloped", scenario, sprites=sprites)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _set_one("sloped", cache, scenario, TALL, BASE_ELEVATION)

    assert sorted(_component(calls)) == sorted(_ids(units[TALL], units[DIAG]))
    _assert_spliced("sloped", cache, scenario, sprites, counts)


def test_a_raise_seeds_the_whole_ring(sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    ring = [(UNIT_TILE[0] + dx, UNIT_TILE[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    units = [_place(scenario, 1, MARK_CONST, x + 0.5, y + 0.5) for x, y in ring]
    cache = _make_cache("sloped", scenario, sprites=True)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _raise("sloped", cache, scenario, [UNIT_TILE])

    assert sorted(_component(calls)) == sorted(_ids(*units))
    _assert_spliced("sloped", cache, scenario, True, counts)


@pytest.mark.parametrize("sprites", [False, True])
def test_a_filled_pit_re_anchors_its_own_unit(sprites, monkeypatch):
    """A one-tile pit raised level with its neighbours moves none of its
    corners (each was already held up), but its own elevation feeds the
    Mill's bbox, so E itself must seed."""
    scenario = _scenario()
    scenario.map_manager.get_tile(*UNIT_TILE).elevation = BASE_ELEVATION - 1
    mill = _place(scenario, 1, MILL_CONST, float(UNIT_TILE[0]), float(UNIT_TILE[1]))  # own tile UNIT_TILE
    cache = _make_cache("sloped", scenario, sprites=sprites)
    before = cache.building_bboxes[UNIT_TILE]
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _set_one("sloped", cache, scenario, UNIT_TILE, BASE_ELEVATION)

    assert cache.building_bboxes[UNIT_TILE] != before, "the pit fill left the Mill's bbox stale"
    _assert_spliced("sloped", cache, scenario, sprites, counts)
    assert _component(calls) == _ids(mill)


# TASK-008: with UNIT_TILE's E, SW and NE neighbours one up, lowering the NE
# one flips UNIT_TILE's fold (NE-SW to NW-SE) and moves none of its corners.
# That direction matters: a fold dropped on the way is read as NE-SW.
FOLD_HILL, FOLD_EDIT = ((41, 40), (39, 41), (41, 39)), (41, 39)


@pytest.mark.parametrize("sprites", [False, True])
def test_a_fold_flip_with_no_corner_change_re_rises_its_units(sprites, sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    for tile in FOLD_HILL:
        scenario.map_manager.get_tile(*tile).elevation = BASE_ELEVATION + 1
    # Off-centre, so the rise reads the fold: a centred mark conforms and never does.
    const = SPRITE_CONST if sprites else MARK_CONST
    held = _place(scenario, 1, const, UNIT_TILE[0] + 0.3, UNIT_TILE[1] + 0.6)
    edited = _place(scenario, 1, MARK_CONST, FOLD_EDIT[0] + 0.5, FOLD_EDIT[1] + 0.5)
    cache = _make_cache("sloped", scenario, sprites=sprites)
    x, y = UNIT_TILE
    old_corners, old_fold = cache.corner_rise[y:y + 2, x:x + 2].copy(), bool(cache.fold[y, x])
    assert UNIT_TILE in cache.elevation_seed_tiles({FOLD_EDIT}, {FOLD_EDIT: BASE_ELEVATION})
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)

    _set_one("sloped", cache, scenario, FOLD_EDIT, BASE_ELEVATION)

    assert np.array_equal(cache.corner_rise[y:y + 2, x:x + 2], old_corners), "the fixture moved a corner"
    assert (old_fold, bool(cache.fold[y, x])) == (False, True), "the fixture did not flip the fold to NW-SE"
    assert sorted(_component(calls)) == sorted(_ids(held, edited))
    _assert_spliced("sloped", cache, scenario, sprites, counts)


@pytest.mark.parametrize("distance", [1, 2])
def test_a_farm_near_the_edit_matches_a_fresh_cache(distance, fake_farm, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _place(scenario, 2, FAKE_FARM_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    cache = _make_cache("sloped", scenario, sprites=True)
    counts = _call_counts(monkeypatch)

    _raise("sloped", cache, scenario, [(UNIT_TILE[0] + distance, UNIT_TILE[1])])

    _assert_spliced("sloped", cache, scenario, True, counts)


@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("side", ["under", "over"])
def test_the_viewer_predictor_agrees_with_the_patch(style, side, sprite_install, monkeypatch):  # noqa: F811
    """_elevation_bumps_anyway(), asked with the map edited and the cache not,
    against what the patch then does, one member each side of the cap. The
    held ring makes Sloped's dilation and exact seeds disagree (3 vs 2)."""
    from types import SimpleNamespace

    from descape.viewer import ViewerWindow

    scenario = _scenario()
    _held_ring(scenario)
    cache = _make_cache(style, scenario)
    members = 2 if style == "sloped" else 1
    cap = members if side == "under" else members - 1
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS" if style == "sloped" else "_ELEV_SPLICE_MAX_UNITS", cap)
    window = SimpleNamespace(_cache=cache, scenario=scenario)
    calls = _splice_calls(monkeypatch)
    predicted = []

    def edit():
        scenario.map_manager.get_tile(*TALL).elevation = BASE_ELEVATION
        predicted.append(ViewerWindow._elevation_bumps_anyway(window, {TALL}))

    _patch_edit(style, cache, scenario, edit)

    assert predicted == [calls == [None]] == [side == "over"], (predicted, calls)


# --- Sloped on the shared lazy level machinery (TASK-031.59) ------------------


def _walk_calls(monkeypatch) -> list:
    """One entry per whole sprite walk (the sliced one every build runs)."""
    walks = []
    real = render_sprites.sprite_draws_by_anchor_sliced
    set_render_global(monkeypatch, "sprite_draws_by_anchor_sliced", lambda *a, **k: (walks.append(1), real(*a, **k))[1])
    return walks


def _sloped_bbox(cache, scenario, edit) -> tuple:
    """Applies the map edit, then the dirty bbox, which writes cache.elevations
    in place: (bbox, elevation_changed), patching nothing."""
    before = [t.elevation for t in scenario.map_manager.terrain]
    edit()
    return _sloped_bbox_since(cache, scenario, before)


def _sloped_bbox_since(cache, scenario, before: list) -> tuple:
    """_sloped_bbox() for a map edit already applied over `before`'s elevations."""
    mm = scenario.map_manager
    dirty = [i for i, t in enumerate(mm.terrain) if t.elevation != before[i]]
    changed: set = set()
    bbox = dirty_screen_bbox_sloped(
        scenario, dirty, cache.elevations, cache.proj, with_units=True,
        with_sprites=cache.sprites_enabled, elevation_changed=changed,
    )
    assert changed, "the edit changed no elevation"
    return bbox, changed


def _raise_edit(scenario, tiles):
    mm = scenario.map_manager
    return lambda: set_tiles_elevation(mm, [(x, y, mm.get_tile(x, y).elevation + 1) for x, y in tiles])


def test_a_paste_whose_elevation_splice_is_refused_builds_the_unit_layers_once(shared_art_install, monkeypatch):  # noqa: F811
    """TASK-031.28. A paste or undo that adds units and moves elevations runs
    invalidate_units(splice_levels=False) before the tile patch, the viewer's
    order. With the patch's own splice refused too, both calls used to build
    the unit layers eagerly (two sprite walks); now each bumps the gen and the
    next composite builds once."""
    scenario = _scenario()
    _mill_chain(scenario)
    cache = _make_cache("sloped", scenario, sprites=True)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 2)
    mm = scenario.map_manager
    added = _place(scenario, 1, SPRITE_CONST, 20.5, 20.5)
    added.player = 1
    scenario.unit_gen += 1
    tiles = tuple(render_units.unit_occupied_tiles(added, mm.map_width, mm.map_height))
    splice = UnitSplice(1, len(scenario.unit_manager.units[1]) - 1, added, None, (20, 20), (), tiles)
    walks = _walk_calls(monkeypatch)

    before = [t.elevation for t in mm.terrain]
    _raise_edit(scenario, [(60, 60)])()
    cache.invalidate_units([splice], splice_levels=False)
    bbox, changed = _sloped_bbox_since(cache, scenario, before)
    cache.patch(bbox, elevation_changed=changed)
    cache.render_rect(0, 0, *cache.canvas_dims(0), mip=0)

    assert len(walks) == 1, f"{len(walks)} sprite walks for one paste"
    cache.invalidate_region((0, 0, *cache.canvas_dims(0)))
    _assert_pixels_match("sloped", cache, scenario, True)
    _assert_matches_fresh_cache("sloped", cache, scenario, True)


def test_a_refused_sloped_elevation_patch_builds_lazily_on_the_next_composite(shared_art_install, monkeypatch):  # noqa: F811
    """The refusal bumps the gen and builds nothing; patch()'s own composite
    then builds level 0 once, and every resident chunk, none evicted, equals a
    fresh cache's (the whole canvas was rendered right before the edit)."""
    scenario = _scenario()
    _mill_chain(scenario)
    cache = _make_cache("sloped", scenario, sprites=True)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 2)
    resident, gen = set(cache._cache), cache._source_gen
    wholesale = _wholesale_calls(monkeypatch)

    bbox, changed = _sloped_bbox(cache, scenario, _raise_edit(scenario, [(60, 60)]))
    cache.patch_sources(bbox, elevation_changed=changed)

    assert cache._source_gen == gen + 1, "the over-cap splice did not bump the gen"
    assert not wholesale, "the refusal built the unit layers eagerly"
    assert not cache.is_level_resident(0)
    cache.patch_composite(bbox)
    assert wholesale.count("sprites") == 1 and len(wholesale) == 2, wholesale
    assert set(cache._cache) == resident, "the patch evicted chunks"
    fresh = _make_cache("sloped", scenario, sprites=True)
    for key in sorted(resident):
        assert np.array_equal(cache._cache[key], fresh._cache[key]), f"patched chunk {key} differs from a fresh cache"


def test_a_unit_edit_on_a_stale_sloped_level_sizes_its_mark_with_the_live_headroom(monkeypatch):
    """A refused, headroom-raising elevation patch leaves level 0 stale with its
    chunks still resident, so a unit edit there is sized tight from the level's
    state. Its building bbox must take the live headroom, not the stale level's
    extra_top of 0, or the repaint misses the mark's raised top. Sprites off, so
    the mark is the extent's only contributor."""
    scenario = _scenario(flat=True)
    mill, _b, _c = _mill_chain(scenario)
    cache = _make_cache("sloped", scenario)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 2)
    gen = cache._source_gen

    bbox, changed = _sloped_bbox(cache, scenario, _raise_edit(scenario, [(60, 60)]))
    cache.patch_sources(bbox, elevation_changed=changed)

    lvl = cache._levels[0]
    assert cache._source_gen == gen + 1 and lvl.gen == gen, "the over-cap splice did not leave level 0 stale"
    assert lvl.extra_top == 0 and cache._target_headroom == cache.proj.elev_step
    mm = scenario.map_manager
    own = (int(mill.x), int(mill.y))
    tiles = tuple(render_units.unit_occupied_tiles(mill, mm.map_width, mm.map_height))
    index = next(i for i, u in enumerate(scenario.unit_manager.units[5]) if u is mill)
    splice = UnitSplice(5, index, mill, own, own, tiles, tiles)
    assert not cache._extent_fallback([splice], 0), "the stale level took the reach fallback"

    x0, y0, x1, y1 = cache.sprite_extent_after([splice], 0)
    wx0, wy0, wx1, wy1 = render_bbox._building_bbox_for(
        mill, mm.map_width, mm.map_height, cache.proj, cache.elevations, cache._target_headroom
    )
    assert x0 <= wx0 and y0 <= wy0 and x1 >= wx1 and y1 >= wy1, "the extent misses the mark's live headroom"
    assert cache._levels[0].gen == gen, "sizing the edit rebuilt the stale level"


def _deferred_cases(case: str, monkeypatch):
    """(scenario, raise steps) for the deferred-flush test."""
    if case == "two_splices":
        scenario = _scenario()
        _mill_chain(scenario)
        _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
        return scenario, [[(60, 60)], [UNIT_TILE]]
    if case == "headroom_empty":
        scenario = _scenario(flat=True)
        _place(scenario, 1, MILL_CONST, 60.0, 60.0)
        return scenario, [[(20, 20)]]
    assert case == "between_caps"
    scenario = _scenario()
    _mill_chain(scenario)
    set_render_cache_global(monkeypatch, "_ELEV_SPLICE_MAX_UNITS", 2)
    set_render_cache_global(monkeypatch, "_SLOPED_ELEV_SPLICE_MAX_UNITS", 3)
    return scenario, [[(60, 60)]]


@pytest.mark.parametrize("case", ["two_splices", "headroom_empty", "between_caps"])
def test_a_deferred_sloped_elevation_patch_flushes_once_on_the_next_composite(case, shared_art_install, monkeypatch):  # noqa: F811
    """patch(rebuild_levels=()) leaves level 0 current with pending tiles and
    evicts the bbox's chunks; the next composite flushes once and splices,
    building nothing. headroom_empty is _flush_pending()'s empty-union branch
    (the headroom moves with no unit in reach, so only the bboxes rebuild);
    between_caps is a union over Stepped's cap but within Sloped's."""
    from test_convert_splice_corpus import _pack_state

    scenario, steps = _deferred_cases(case, monkeypatch)
    cache = _make_cache("sloped", scenario, sprites=True)
    pack = cache._levels[0].unit_pack
    flushes = []
    real_flush = SlopedChunkCache._flush_pending
    monkeypatch.setattr(SlopedChunkCache, "_flush_pending", lambda self, mip: (flushes.append(mip), real_flush(self, mip))[1])
    wholesale = _wholesale_calls(monkeypatch)
    calls = _splice_calls(monkeypatch)
    counts = _call_counts(monkeypatch)
    headroom = cache._headroom

    for tiles in steps:
        bbox, changed = _sloped_bbox(cache, scenario, _raise_edit(scenario, tiles))
        cache.patch(bbox, elevation_changed=changed, rebuild_levels=())
        lvl = cache._levels[0]
        assert lvl.gen == cache._source_gen and lvl.pending_elev, "level 0 did not defer the splice"
        assert not set(cache._cache) & _keys_over(cache, 0, bbox), "a deferring level kept a chunk over the bbox"
    assert not flushes and not wholesale and counts == {"building_bboxes": 0, "sprites": 0}
    if case != "headroom_empty":
        assert all(c for c in calls), "a step's own splice was empty or refused"
    calls.clear()

    cache.render_rect(0, 0, *cache.canvas_dims(0), mip=0)

    assert flushes == [0], flushes
    assert calls and calls[0] is not None, "the flush went wholesale"
    assert not wholesale, "the flush built the level"
    assert counts["building_bboxes"] == (case == "headroom_empty"), counts
    assert (cache._headroom != headroom) == (case == "headroom_empty")
    if composite_backend.native is not None:
        assert cache._unit_pack_of(0, create=False) is pack, "the flush did not refresh the pack onto the new corner_rise"
        fresh = _make_cache("sloped", scenario, sprites=True)
        keys: dict = {}
        assert _pack_state(pack, keys) == _pack_state(fresh._unit_pack_of(0, create=True), keys)
    _assert_pixels_match("sloped", cache, scenario, True)
    _assert_matches_fresh_cache("sloped", cache, scenario, True)


def test_a_sloped_warm_across_an_empty_component_elevation_patch_is_refused(sprite_install):  # noqa: F811
    """The patch's splice is empty and no level is current, so neither the gen
    nor the splice epoch moves; only corner_rise is replaced. The install's
    heights check is what refuses the half-walked layer."""
    scenario = _scenario()
    _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    mm = scenario.map_manager
    elevations, corner_rise, proj = sloped_elevations_and_proj(scenario)
    cache = SlopedChunkCache(
        scenario, elevations, corner_rise, proj, tile_pixels_for_map(mm.map_width, mm.map_height), sprites=True
    )
    job = cache.level_warm_job(0)
    assert job is not None, "an unbuilt Sloped level has nothing to warm"
    next(job.gen)
    gen, epoch, heights = cache._source_gen, cache._splice_epoch, cache.corner_rise

    bbox, changed = _sloped_bbox(cache, scenario, _raise_edit(scenario, [(100, 20)]))
    cache.patch(bbox, elevation_changed=changed)

    assert cache.corner_rise is not heights
    assert (cache._source_gen, cache._splice_epoch) == (gen, epoch), "a counter moved, so this is not the heights check"
    assert cache._levels[0].gen != cache._source_gen
    assert job.install(render_paint._drain(job.gen)) is False, "the warm installed a layer built on the old corner_rise"
    assert not cache.is_level_resident(0)
    _assert_pixels_match("sloped", cache, scenario, True)


@pytest.mark.parametrize("first", ["composite", "property"])
def test_a_fresh_sloped_cache_builds_level_0_lazily(first, sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    mm = scenario.map_manager
    walks = _walk_calls(monkeypatch)
    elevations, corner_rise, proj = sloped_elevations_and_proj(scenario)
    cache = SlopedChunkCache(
        scenario, elevations, corner_rise, proj, tile_pixels_for_map(mm.map_width, mm.map_height), sprites=True
    )

    assert cache._levels[0].gen == -1 and not walks, "construction built level 0"
    assert not cache.is_level_resident(0)
    if first == "composite":
        cache.render_rect(0, 0, 64, 64, mip=0)
    else:
        assert cache.sprites is not None
    assert cache._levels[0].gen == cache._source_gen and len(walks) == 1


# --- Stepped's per-level laziness and warms ---------------------------------


def test_a_stale_stepped_level_is_left_stale_and_rebuilds_fresh(sprite_install, monkeypatch):  # noqa: F811
    scenario = _scenario()
    _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    cache = _make_cache("stepped", scenario, sprites=True)
    assert not cache.is_level_resident(1), "level 1 was built by the fixture"

    _raise("stepped", cache, scenario, [UNIT_TILE])

    assert cache._levels[1].sprites is None and not cache.is_level_resident(1), "the splice touched a stale level"
    fresh = _make_cache("stepped", scenario, sprites=True)
    assert _source_state(cache, mip=1) == _source_state(fresh, mip=1)


def test_a_warm_started_before_an_elevation_splice_is_refused(sprite_install):  # noqa: F811
    """The splice does not bump _source_gen, so the warm's install predicate
    needs the splice epoch to see that its half-walked layer is stale."""
    scenario = _scenario()
    _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    cache = _make_cache("stepped", scenario, sprites=True)
    job = cache.level_warm_job(1)
    assert job is not None
    gen_before = cache._source_gen

    _raise("stepped", cache, scenario, [UNIT_TILE])

    assert cache._source_gen == gen_before, "the splice bumped the gen, so this is not testing the epoch"
    assert job.install(render_paint._drain(job.gen)) is False
    assert not cache.is_level_resident(1)


# --- end to end through the viewer ------------------------------------------


def _brush_9_window(style: str, shown: bool = False):
    """terrain_edit_window() (shown_terrain_window() when `shown`) in `style`
    with the end-to-end test's stacked sprites and Mills added and level 0
    resident; the Elevate tool at brush 9."""
    window = conftest.shown_terrain_window() if shown else conftest.terrain_edit_window()
    scenario = window.scenario
    scenario.map_manager.get_tile(*BUMP_TILE).elevation = 1
    units = window._ensure_unit_edits()
    for x, y in ((32.5, 40.5), (36.5, 37.5), (40.5, 43.5), (47.5, 40.5)):
        units.add(1, SPRITE_CONST, x, y)
    units.add(2, MILL_CONST, 44.0, 38.0)
    units.add(3, SPRITE_CONST, 34.5, 41.5)
    units.add(2, SPRITE_CONST, 34.5, 41.5)
    units.add(1, SPRITE_CONST, 37.5, 41.5)  # the Mill below's sprite anchor tile, (37, 41)
    units.add(3, MILL_CONST, 38.0, 41.0)  # x 37..38, y 40..41
    # A style round trip rebuilds the cache from the edited scenario.
    window.terrain_style_combo.setCurrentText("Sloped" if style == "Stepped" else "Stepped")
    window.terrain_style_combo.setCurrentText(style)
    window._cache.render_rect(0, 0, *window._cache.canvas_dims(0), mip=0)
    window._on_tool_selected("elevation")
    window.brush_size_spin.setValue(9)
    return window


def _brush_9_drag(window) -> None:
    window.on_edit_stroke_start()
    for x in range(30, 50):
        window.on_edit_stroke_tile(x, 40, 0)
    window.on_edit_stroke_end()


def _assert_live_matches_numpy(style: str, window, cache, counts, step: str) -> None:
    """The window kept `cache`, its level 0 repaint took no wholesale walk,
    and it equals a fresh full render under numpy (TASK-031.08). Zeroes counts
    after, since the oracle walks too."""
    assert cache.sprites_enabled
    if os.environ.get("DESCAPE_REQUIRE_NATIVE") == "1":
        assert composite_backend.active_backend() == "native", composite_backend.unavailable_reason
    assert window._cache is cache, f"{step}: rebuilt the cache"
    canvas_w, canvas_h = cache.canvas_dims(0)
    stitched = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0)
    assert counts == {"building_bboxes": 0, "sprites": 0}, f"{step}: took the wholesale path"
    with composite_backend.use_backend("numpy"):
        full = _oracle(style.lower(), window.scenario, True)
    assert np.array_equal(stitched, full[:canvas_h, :canvas_w]), f"{step}: differs from a fresh numpy render"
    counts.update(building_bboxes=0, sprites=0)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
@pytest.mark.parametrize("style", ["Stepped", "Sloped"])
def test_a_brush_9_elevate_stroke_undoes_and_redoes_to_a_fresh_render(style, sprite_install, monkeypatch):  # noqa: F811
    """TASK-031.06 step 4 / TASK-031.07 step 2 (Elevate): the brush-9 stroke,
    then window.undo() and window.redo(). After each step:
    - the window keeps its cache and the repaint takes no wholesale walk;
    - level 0, never repainted whole in between, equals a fresh numpy render.
    And undo puts every tile's elevation back, redo the stroke's.

    The stroke is a real multi-step Elevate drag through ViewerWindow, with NO
    repaint of the whole canvas afterwards: this checks the dirty bbox and the
    splice together, the way the app composes them. A stacked sprite pair (a
    shared by_anchor key, so paint order is in pixels) and a Mill with a unit
    on its anchor tile (MILL_CONST has no art here, so that one checks the bbox
    union and the component walk) make it the end-to-end shared-tile check.
    The oracle renders under numpy, so a native live path is held to numpy."""
    window = _brush_9_window(style)
    try:
        cache = window._cache
        terrain = window.scenario.map_manager.terrain
        start = [t.elevation for t in terrain]
        counts = _call_counts(monkeypatch)
        _brush_9_drag(window)
        stroked = [t.elevation for t in terrain]
        assert stroked != start, "the stroke raised nothing -- vacuous"
        _assert_live_matches_numpy(style, window, cache, counts, "stroke")
        for step, act, want in (("undo", window.undo, start), ("redo", window.redo, stroked)):
            act()
            assert [t.elevation for t in terrain] == want, f"{step}: elevations"
            _assert_live_matches_numpy(style, window, cache, counts, step)
    finally:
        conftest.close_window(window)


def _wheel_notch(view, out: bool) -> None:
    """One real 120-unit wheel notch at the viewport centre as a fresh gesture
    (test_zoom_status's _wheel()), then the paint it schedules."""
    from PyQt5.QtCore import QPoint, QPointF, Qt
    from PyQt5.QtGui import QWheelEvent
    from PyQt5.QtWidgets import QApplication

    centre = QPointF(view.viewport().rect().center())
    angle = QPoint(0, -120 if out else 120)
    event = QWheelEvent(centre, centre, QPoint(0, 0), angle, Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    view._end_wheel_gesture()
    view.wheelEvent(event)
    QApplication.processEvents()


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
@pytest.mark.parametrize("style", ["Stepped", "Sloped"])
def test_a_brush_9_elevate_stroke_leaves_no_level_stale_after_a_zoom_out_and_back(
    style, sprite_install, monkeypatch,  # noqa: F811
):
    """TASK-031.06 step 5 at viewer level: the brush-9 Elevate drag in a shown
    window, then one wheel notch out and one back.
    - before the drag the view shows mip 0, and mip 0 and mip -1 are both wholly resident
    - the drag changes mip -1's pixels (not vacuous)
    - the drag defers mip -1 (pending_elev non-empty), so the zoom is what has to flush it
    - the notch out shows mip -1 and its paint clears that pending set; the notch back shows mip 0
    - the window keeps its cache and _source_gen never moves
    - no unit walk runs through the notch out; after the notch back the only walks are first builds
      of levels the zoom's level warm added, never a rebuild of mip 0 or -1
    - after the round trip, both levels' whole canvases equal a fresh numpy cache's"""
    from PyQt5.QtGui import QTransform
    from PyQt5.QtWidgets import QApplication

    from descape import iso_geometry

    window = _brush_9_window(style, shown=True)
    try:
        cache = window._cache
        view = window.map_view
        cache.max_bytes *= 8  # room for both levels at once
        # One lattice point above the mip -1 boundary (0.5): one notch out lands on mip -1's stop, one back on mip 0.
        view.setTransform(QTransform.fromScale(0.5 * 2 ** (1 / 3), 0.5 * 2 ** (1 / 3)))
        view.centerOn(*iso_geometry.tile_screen_origin(40, 40, 0, window._iso_proj))
        QApplication.processEvents()
        assert view.viewport_chunk_target()[0] == 0
        levels = (0, -1)
        for mip in levels:
            cache.render_rect(0, 0, *cache.canvas_dims(mip), mip=mip)
        for mip in levels:
            cx0, cy0, cx1, cy1 = cache.chunk_index_range(mip, 0, 0, *cache.canvas_dims(mip))
            resident = sum(1 for m, _cx, _cy in cache._cache if m == mip)
            assert resident == (cx1 - cx0 + 1) * (cy1 - cy0 + 1), f"mip {mip}: {resident} chunks resident"
        before = cache.render_rect(0, 0, *cache.canvas_dims(-1), mip=-1).copy()
        gen = cache._source_gen
        initial = {mip for mip in cache.mip_levels() if cache.is_level_resident(mip)}
        counts = _call_counts(monkeypatch)

        _brush_9_drag(window)
        assert cache._levels[-1].pending_elev, "mip -1 spliced inside the stroke -- the zoom flushes nothing"
        _wheel_notch(view, out=True)
        assert view.viewport_chunk_target()[0] == -1, "one notch out did not show mip -1"
        assert not cache._levels[-1].pending_elev, "the paint at mip -1 left its deferred splice unflushed"
        _no_wholesale(counts)
        _wheel_notch(view, out=False)
        assert view.viewport_chunk_target()[0] == 0, "one notch back did not show mip 0"

        assert window._cache is cache, "rebuilt the cache"
        assert cache._source_gen == gen, "a step bumped the gen (wholesale level rebuild)"
        live = {mip: cache.render_rect(0, 0, *cache.canvas_dims(mip), mip=mip) for mip in levels}
        assert not np.array_equal(live[-1], before), "the drag changed nothing at mip -1 -- vacuous"
        # A warm tick can yield after starting sprites but before installing the neighbour.
        # A tick never starts a second job, so finish only that walk, not the queue.
        warmer = window._level_warmer
        job, mip = warmer._job, warmer._job_mip
        if job is not None and job.kind == "walk" and mip not in initial:
            for _ in range(1000):
                warmer.tick()
                if warmer._job is not job:
                    break
            assert cache.is_level_resident(mip), f"warm did not install mip {mip}"
        built = [mip for mip in cache.mip_levels() if mip not in initial and cache.is_level_resident(mip)]
        assert counts["building_bboxes"] == len(built) and counts["sprites"] <= len(built), (
            f"unit walks {counts} beyond the first builds of {built}"
        )
        if os.environ.get("DESCAPE_REQUIRE_NATIVE") == "1":
            assert composite_backend.active_backend() == "native", composite_backend.unavailable_reason
        with composite_backend.use_backend("numpy"):
            fresh = _fresh_window_cache(style, window)
            for mip, pixels in live.items():
                assert np.array_equal(pixels, fresh.render_rect(0, 0, *cache.canvas_dims(mip), mip=mip)), (
                    f"mip {mip} differs from a fresh numpy render after the zoom round trip"
                )
    finally:
        conftest.close_window(window)


# --- a gen-bumping step rebuilds the visible level only -------------------


def _keys_over(cache, mip: int, bbox) -> set:
    lx0, ly0, lx1, ly1 = cache._bbox_to_level(mip, bbox)
    cx0, cy0, cx1, cy1 = cache.chunk_index_range(mip, lx0, ly0, lx1, ly1)
    return {(mip, cx, cy) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)}


def test_rebuild_levels_leaves_another_stale_level_stale_and_evicts_only_its_bbox(
    sprite_install, monkeypatch,  # noqa: F811
):
    """A stacked pair over a cap of 1 makes the elevation splice fall back (gen
    bump). With rebuild_levels=(0,) only level 0 rebuilds; level -1's chunks
    over the bbox are evicted and the rest kept, and both levels still match a
    fresh cache."""
    scenario = _scenario()
    _place(scenario, 1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    _place(scenario, 2, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
    cache = _make_cache("stepped", scenario, sprites=True)
    cache.render_rect(0, 0, *cache.canvas_dims(-1), mip=-1)
    assert cache.is_level_resident(-1)
    resident_before = {k for k in cache._cache if k[0] == -1}
    gen = cache._source_gen
    set_render_cache_global(monkeypatch, "_ELEV_SPLICE_MAX_UNITS", 1)
    counts = _call_counts(monkeypatch)

    mm = scenario.map_manager
    before = [t.elevation for t in mm.terrain]
    set_tiles_elevation(mm, [(*UNIT_TILE, BASE_ELEVATION + 1)])
    dirty = [i for i, t in enumerate(mm.terrain) if t.elevation != before[i]]
    changed: set = set()
    bbox = dirty_screen_bbox_iso(
        scenario, dirty, cache.elevations, cache.proj, with_units=True, with_sprites=True, elevation_changed=changed,
    )
    cache.patch(bbox, elevation_changed=changed, rebuild_levels=(0,))

    assert cache._source_gen > gen, "the splice did not fall back -- vacuous"
    assert cache.is_level_resident(0), "the visible level was not rebuilt"
    assert not cache.is_level_resident(-1), "the other level was rebuilt inside the patch"
    assert counts["building_bboxes"] == 1, "a level other than 0 rebuilt its bboxes"
    over = _keys_over(cache, -1, bbox)
    kept = {k for k in cache._cache if k[0] == -1}
    assert not kept & over, "a stale level's chunk over the bbox survived"
    assert kept == resident_before - over, "chunks off the bbox were evicted too"
    assert kept, "every level -1 chunk lay over the bbox -- vacuous"

    fresh = _make_cache("stepped", scenario, sprites=True)
    for key in sorted(k for k in cache._cache if k[0] == 0):
        assert np.array_equal(cache._cache[key], fresh.get_chunk(*key)), f"patched {key} differs from a fresh cache"
    for key in sorted(resident_before):
        assert np.array_equal(cache.get_chunk(*key), fresh.get_chunk(*key)), f"level -1 {key} differs from a fresh cache"


def _cap_name(style: str) -> str:
    return "_ELEV_SPLICE_MAX_UNITS" if style == "Stepped" else "_SLOPED_ELEV_SPLICE_MAX_UNITS"


def _fresh_window_cache(style: str, window):
    """A fresh cache of `style` over the window's scenario, sprites on."""
    scenario = window.scenario
    mm = scenario.map_manager
    tile_px = tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "Stepped":
        return IsoChunkCache(scenario, window._iso_elevations.copy(), window._iso_proj, tile_px, sprites=True)
    elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
    return SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=True)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
@pytest.mark.parametrize("style", ["Stepped", "Sloped"])
def test_a_gen_bumping_elevate_step_in_a_shown_window_rebuilds_the_visible_level_only(
    style, sprite_install, monkeypatch,  # noqa: F811
):
    """The viewer's Stepped and Sloped branches pass the viewport's mip as
    rebuild_levels (Sloped since TASK-031.60). Needs a SHOWN window: with no
    viewport target it keeps rebuilding every level. A stacked pair over a
    cap of 1 forces the gen bump."""
    window = conftest.shown_terrain_window()
    try:
        scenario = window.scenario
        scenario.map_manager.get_tile(*BUMP_TILE).elevation = 1
        units = window._ensure_unit_edits()
        units.add(1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
        units.add(2, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
        # Through the other style first, so the cache is rebuilt with the units.
        window.terrain_style_combo.setCurrentText("Sloped" if style == "Stepped" else "Stepped")
        window.terrain_style_combo.setCurrentText(style)
        cache = window._cache
        assert cache.sprites_enabled
        visible = window.map_view.viewport_chunk_target()[0]
        other = visible + 1 if visible + 1 in cache.mip_levels() else visible - 1
        # Visible last, as a paint leaves it: at 32 px base `other` is level 0, whose whole canvas
        # is the default byte budget alone and would evict the visible level (TASK-724).
        for mip in (other, visible):
            cache.render_rect(0, 0, *cache.canvas_dims(mip), mip=mip)
        assert cache.is_level_resident(other)
        cx0, cy0, cx1, cy1 = cache.chunk_index_range(visible, 0, 0, *cache.canvas_dims(visible))
        on_screen = {(visible, cx, cy) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)}
        assert on_screen <= set(cache._cache), "the visible level is not wholly cached, as a shown one is"
        other_before = {k for k in cache._cache if k[0] == other}
        gen = cache._source_gen
        set_render_cache_global(monkeypatch, _cap_name(style), 1)

        window._on_tool_selected("elevation")
        window.brush_size_spin.setValue(1)
        window.on_edit_stroke_start()
        window.on_edit_stroke_tile(*UNIT_TILE, 0)
        window.on_edit_stroke_end()

        assert window._cache is cache, "the stroke rebuilt the cache"
        assert cache._source_gen > gen, "the splice did not fall back -- vacuous"
        assert cache.is_level_resident(visible)
        assert not cache.is_level_resident(other), "the non-visible level rebuilt inside the stroke"
        other_after = {k for k in cache._cache if k[0] == other}
        assert other_after < other_before, "vacuous: no cached chunk of the other level lay under the step"
        fresh = _fresh_window_cache(style, window)
        for mip in (visible, other):
            dims = cache.canvas_dims(mip)
            assert np.array_equal(cache.render_rect(0, 0, *dims, mip=mip), fresh.render_rect(0, 0, *dims, mip=mip)), (
                f"level {mip} differs from a fresh cache"
            )
    finally:
        conftest.close_window(window)


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
@pytest.mark.parametrize("style", ["Stepped", "Sloped"])
def test_the_level_warm_after_a_gen_bumping_step_rebuilds_a_stale_non_neighbour_level(
    style, sprite_install, monkeypatch,  # noqa: F811
):
    """After a gen-bump step leaves a resident level stale, the stroke-end level
    warm rebuilds it even when it is not a neighbour of the opening level.
    A stacked pair over a cap of 1 forces the gen bump."""
    from PyQt5.QtGui import QTransform

    from descape import level_warm, settings

    monkeypatch.setattr(settings, "_preload_zoom_levels", True)
    window = conftest.shown_terrain_window()
    try:
        scenario = window.scenario
        scenario.map_manager.get_tile(*BUMP_TILE).elevation = 1
        units = window._ensure_unit_edits()
        units.add(1, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
        units.add(2, SPRITE_CONST, UNIT_TILE[0] + 0.5, UNIT_TILE[1] + 0.5)
        window.terrain_style_combo.setCurrentText("Sloped" if style == "Stepped" else "Stepped")
        window.terrain_style_combo.setCurrentText(style)
        cache = window._cache
        view = window.map_view
        view.setTransform(QTransform())
        visible = view.viewport_chunk_target()[0]
        neighbours = level_warm.neighbour_mips(cache, view._fit_baseline_scale() * view.devicePixelRatioF())
        others = [m for m in cache.mip_levels() if m != visible and m not in neighbours]
        assert others, "every level is visible or a neighbour -- vacuous"
        other = others[0]
        for mip in (visible, other):
            cache.render_rect(0, 0, *cache.canvas_dims(mip), mip=mip)
        gen = cache._source_gen
        set_render_cache_global(monkeypatch, _cap_name(style), 1)

        window._on_tool_selected("elevation")
        window.brush_size_spin.setValue(1)
        window.on_edit_stroke_start()
        window.on_edit_stroke_tile(*UNIT_TILE, 0)
        window.on_edit_stroke_end()

        assert cache._source_gen > gen, "the splice did not fall back -- vacuous"
        assert not cache.is_level_resident(other), "the stroke itself rebuilt the other level -- vacuous"
        window._level_warmer.run_to_completion()
        assert window._cache is cache
        assert cache.is_level_resident(other), "the level warm left the stale level stale"
        fresh = _fresh_window_cache(style, window)
        dims = cache.canvas_dims(other)
        assert np.array_equal(cache.render_rect(0, 0, *dims, mip=other), fresh.render_rect(0, 0, *dims, mip=other))
    finally:
        conftest.close_window(window)
