"""Verifies descape.unit_pick -- phase 3's P3-c.

The load-bearing check here is the **ID-plane oracle**. Everything else in
this file is a property check; the oracle is the only thing that can catch a
paint-order mismatch, which is the failure mode that actually matters: a
pick that disagrees with what the compositor drew means clicking a unit
selects a different one, and no amount of "the index looks right" testing
finds that.

The oracle works by re-running the compositor's OWN unit loop -- the same
depth_order() walk, the same per-tile bucket order, the same
per-footprint-tile diamond placement -- but painting a unique per-unit ID
instead of a color. That plane is then, by construction, the ground truth
for "which unit is visible at this pixel", and pick_unit() must agree with
it everywhere.

Documented residual, measured rather than assumed away:
iso_geometry.screen_to_tile() returns None on skirt-face pixels (phase 2's
own accepted behavior), where pick_unit() treats the unit as unoccluded. The
Stepped oracle therefore requires every disagreement to be a pixel where
screen_to_tile() returns None -- it does not simply tolerate mismatches.
"""

from __future__ import annotations

import numpy as np
import pytest

from descape import iso_geometry, render_iso, render_paint, render_sloped, render_sprites, render_units, unit_kind, unit_pick
from descape.scenario_io import load_map_and_units
from descape.terrain_palette import BUILDING_TILE_OFFSETS, BUILDING_TILE_SPANS, TREE_UNIT_IDS, tile_span
from descape.unit_filter import GAIA_PLAYER_ID, UnitFilter
from descape.unit_pick import (
    build_index,
    pick_unit,
    stack_cycle_step,
    stack_groups,
    stack_scan,
    unit_key,
    unit_polygons,
    unit_rise_px_for,
    units_in_rect,
    units_in_screen_rect,
)
from testkit.fakes import (
    FakeScenario,
    SyntheticTile,
    SyntheticUnit,
)

RNG_SEED = 20260819
SAMPLE_PIXELS = 4000




_TREE_CONST = min(TREE_UNIT_IDS)
_BUILDING_CONST = next(uid for uid, (sx, sy) in BUILDING_TILE_SPANS.items() if sx == 4 and sy == 4)
_PLAIN_CONST = next(uid for uid in range(1, 10_000) if uid not in TREE_UNIT_IDS and uid not in BUILDING_TILE_SPANS)

MAP_W = MAP_H = 20


def _scenario(elevated: bool = False, ramped: bool = False) -> FakeScenario:
    """A 20x20 map with a deliberately awkward unit population: a 4x4
    building, a second building overlapping its footprint edge, stacked
    units on one exact tile, and scattered trees.

    elevated raises a band of tiles so a building's slab sits at a different
    height from the terrain under part of its own footprint -- the case
    asymmetry 1 exists for, and the one a screen_to_tile-based pick would
    get wrong.

    ramped is the Sloped counterpart, and it is a DIFFERENT shape on
    purpose: a west-to-east ramp climbing one level per tile straight
    through where the units stand, so every tile under them has four corner
    rises that genuinely differ. `elevated`'s band is flat on both sides of
    a single sharp edge, so most of the map's tiles are planar there and the
    per-column resample -- the thing a Sloped pick has to agree with -- is
    barely exercised. Both are run against the sloped oracle: the ramp for
    coverage, the band because its 3-level step deliberately violates this
    project's +-1-elevation-neighbour invariant and so stretches the
    candidate loop's own bound further than legal terrain ever would.
    """
    tiles = []
    for y in range(MAP_H):
        for x in range(MAP_W):
            # Band placed so the 4x4 building at (10.5, 10.5) STRADDLES its
            # edge (footprint x/y 9..12): tile 9 stays at 0 while 10-12 rise.
            # A band that merely contained the whole footprint would make the
            # asymmetry-2 check below vacuous.
            if ramped:
                elevation = max(0, min(4, x - 8))
            else:
                elevation = 3 if (elevated and 10 <= x <= 16 and 10 <= y <= 16) else 0
            tiles.append(SyntheticTile(x=x, y=y, elevation=elevation))

    ref = iter(range(1, 10_000))
    units_by_player = [[] for _ in range(9)]
    units_by_player[GAIA_PLAYER_ID] = [
        SyntheticUnit(x=3.5, y=3.5, unit_const=_TREE_CONST, reference_id=next(ref)),
        SyntheticUnit(x=4.5, y=3.5, unit_const=_TREE_CONST, reference_id=next(ref)),
        SyntheticUnit(x=11.5, y=11.5, unit_const=_TREE_CONST, reference_id=next(ref)),
    ]
    units_by_player[1] = [
        # A 4x4 building straddling the raised band's edge when elevated.
        # Deliberately at a half-tile coordinate, so nothing here may assume
        # the footprint is centred on the own tile -- an even span has no
        # centre tile at all.
        SyntheticUnit(x=10.5, y=10.5, unit_const=_BUILDING_CONST, reference_id=next(ref)),
        # Overlaps the building's own footprint -- later in order, so it
        # must win any pixel the two share.
        SyntheticUnit(x=12.5, y=9.5, unit_const=_BUILDING_CONST, reference_id=next(ref)),
    ]
    units_by_player[2] = [
        # Two units on one exact tile: only `order` disambiguates them.
        SyntheticUnit(x=6.5, y=15.5, unit_const=_PLAIN_CONST, reference_id=next(ref)),
        SyntheticUnit(x=6.5, y=15.5, unit_const=_PLAIN_CONST, reference_id=next(ref)),
    ]
    units_by_player[4] = [SyntheticUnit(x=17.5, y=6.5, unit_const=_PLAIN_CONST, reference_id=next(ref))]
    return FakeScenario(MAP_W, MAP_H, tiles, units_by_player)


def _tile_px() -> int:
    return render_paint.tile_pixels_for_map(MAP_W, MAP_H)


# --- index ------------------------------------------------------------


def test_index_expands_footprints_not_just_own_tiles() -> None:
    scn = _scenario()
    index = build_index(scn)
    building = next(e for e in index.entries if e.unit.unit_const == _BUILDING_CONST)
    # A multi-tile building must be reachable from a corner of its footprint,
    # not only from its own tile. The corner is read off unit_tile_bounds
    # rather than written as own - 2: that literal is only the true corner for
    # an odd span on an integer coordinate, and this fixture is neither, so a
    # hardcoded offset would silently assert about a tile well inside the
    # footprint and prove less than it looks like it does.
    x0, x1, y0, y1 = render_units.unit_tile_bounds(building.unit, MAP_W, MAP_H)
    assert (x1 - x0, y1 - y0) == (4, 4)
    for corner in ((x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)):
        assert building.order in index.by_tile[corner], corner
    assert (building.own_x, building.own_y) != (x0, y0)


def test_index_order_matches_paint_order_and_is_dense() -> None:
    scn = _scenario()
    index = build_index(scn)
    assert [e.order for e in index.entries] == list(range(len(index.entries)))
    # Player-then-unit-list order, exactly as the renderers iterate.
    assert [e.player_id for e in index.entries] == sorted(e.player_id for e in index.entries)


def test_by_key_addresses_units_stably() -> None:
    scn = _scenario()
    index = build_index(scn)
    for entry in index.entries:
        assert index.entry_for_key(unit_key(entry.player_id, entry.unit)) is entry


def test_filtered_units_are_absent_from_the_index_entirely() -> None:
    scn = _scenario()
    index = build_index(scn, UnitFilter(show_trees=False))
    assert all(e.unit.unit_const != _TREE_CONST for e in index.entries)
    # And therefore unpickable: no tile bucket may still reference one.
    referenced = {o for orders in index.by_tile.values() for o in orders}
    assert all(index.entries[o].unit.unit_const != _TREE_CONST for o in referenced)


def test_off_map_units_are_dropped() -> None:
    scn = _scenario()
    scn.unit_manager.units[1].append(
        SyntheticUnit(x=MAP_W + 5.5, y=2.5, unit_const=_PLAIN_CONST, reference_id=9999)
    )
    index = build_index(scn)
    assert all(e.own_x < MAP_W for e in index.entries)


# --- the ID-plane oracle ----------------------------------------------


def _paint_offset(unit) -> tuple[float, float]:
    """How far off its own tile a unit's mark paints, in continuous tile
    units -- off-grid placement's Stage 1.

    Re-derived here rather than calling render_units.unit_paint_offset(), matching
    how _unit_rise() re-derives the rise below and for the same reason: an
    oracle that reused the code under test could not catch the renderer and
    the picker agreeing on a wrong shift. Zero on a span > 1 axis (buildings
    stay half-tile-quantized slabs) and `coord - int(coord) - 0.5` otherwise,
    which is 0.0 for the 88.0% of corpus units sitting at an exact `.5`.
    """
    span_x, span_y = tile_span(unit.unit_const, render_units.NON_BUILDING_SPAN)
    dx = unit.x - int(unit.x) - 0.5 if span_x <= 1 else 0.0
    dy = unit.y - int(unit.y) - 0.5 if span_y <= 1 else 0.0
    return dx, dy


def _flat_id_plane(scn, index, tile_px: int) -> np.ndarray:
    """Re-runs composite_rect_flat()'s effective unit loop painting order+1.

    Flat blits opaque rects in ascending index order, so painting in the
    same order and letting later writes win reproduces exactly what's
    visible. Each rect carries _paint_offset()'s shift (off-grid placement,
    Stage 1), which is zero for every building and for every unit at an
    exact `.5`.
    """
    plane = np.zeros((MAP_H * tile_px, MAP_W * tile_px), dtype=np.int32)
    for entry in index.entries:
        bounds = render_units.unit_tile_bounds(entry.unit, MAP_W, MAP_H)
        tx0, tx1, ty0, ty1 = bounds
        dx, dy = _paint_offset(entry.unit)
        ox, oy = round(dx * tile_px), round(dy * tile_px)
        y0, y1 = max(0, ty0 * tile_px + oy), max(0, ty1 * tile_px + oy)
        x0, x1 = max(0, tx0 * tile_px + ox), max(0, tx1 * tile_px + ox)
        plane[y0:y1, x0:x1] = entry.order + 1
    return plane


def _stepped_id_plane(scn, index, tile_px: int, elevations, proj, map_w=None, map_h=None) -> np.ndarray:
    """Re-runs _paint_tile_and_units_iso()'s own loop: for each tile in
    depth_order, clear that tile's terrain diamond (terrain occludes any
    unit painted earlier, at a farther tile), then paint ONE diamond as its
    own ID for each unit whose FOOTPRINT covers this tile, in bucket order.

    The two coordinates are deliberately different, and mixing them up is
    the natural typo: the diamond is painted at THIS tile's screen position,
    but at the UNIT'S OWN tile's elevation -- a multi-tile building is still
    one flat slab at a single height (asymmetry 1), it just no longer paints
    that whole slab at its own tile's moment in the walk.

    Since off-grid placement's Stage 1 the diamond is positioned by its CENTRE
    whenever _paint_offset() is nonzero, matching render_units._draw_unit_iso.

    Skirts are deliberately not painted. pick_unit() treats a
    screen_to_tile()-None pixel (which is what a skirt pixel is) as
    unoccluded, and the assertion below requires every disagreement to be
    exactly such a pixel -- so leaving skirts out keeps the oracle honest
    rather than papering over that residual.
    """
    map_w = MAP_W if map_w is None else map_w
    map_h = MAP_H if map_h is None else map_h
    canvas_w, canvas_h = proj.canvas_w, proj.canvas_h
    plane = np.zeros((canvas_h, canvas_w), dtype=np.int32)
    dst_y, dst_x, _sy, _sx = iso_geometry.diamond_indices(tile_px)

    by_footprint_tile: dict[tuple[int, int], list] = {}
    for entry in index.entries:
        for fx, fy in render_units.unit_occupied_tiles(entry.unit, map_w, map_h):
            by_footprint_tile.setdefault((fx, fy), []).append(entry)

    def paint(base_x, base_y, value):
        yy, xx = base_y + dst_y, base_x + dst_x
        ok = (yy >= 0) & (yy < canvas_h) & (xx >= 0) & (xx < canvas_w)
        plane[yy[ok], xx[ok]] = value

    for raw_x, raw_y in iso_geometry.depth_order(map_w, map_h):
        x, y = int(raw_x), int(raw_y)
        e = int(elevations[y, x])
        bx, by = iso_geometry.tile_screen_origin(x, y, e, proj)
        paint(bx, by, 0)
        for entry in by_footprint_tile.get((x, y), ()):
            ue = int(elevations[entry.own_y, entry.own_x])
            dx, dy = _paint_offset(entry.unit)
            if dx or dy:
                cx, cy = iso_geometry.map_point_to_screen(
                    x + 0.5 + dx, y + 0.5 + dy, ue * proj.elev_step, proj
                )
                ox, oy = cx - proj.half_w, cy - proj.half_h
            else:
                ox, oy = iso_geometry.tile_screen_origin(x, y, ue, proj)
            paint(ox, oy, entry.order + 1)
    return plane


def _sloped_geometry(scn, elev_step_pct: int = 50):
    """(elevations, corner_rise, proj) for a synthetic scenario, at a chosen
    elev_step_pct stop.

    Built here rather than through render_sloped.sloped_elevations_and_proj()
    from before that function took an explicit elev_step_pct: the
    candidate-loop bound below has to be exercised at several stops (Sloped
    defaults to 100; the Appearance slider reaches 200, which makes every
    rise -- and so the loop -- longer). Everything else matches that function
    exactly, corner_headroom_steps=1 included."""
    mm = scn.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    elevations = np.zeros((mm.map_height, mm.map_width), dtype=np.int64)
    for tile in mm.terrain:
        elevations[tile.y, tile.x] = tile.elevation
    proj = iso_geometry.canvas_size_and_origin(
        mm.map_width,
        mm.map_height,
        tile_px,
        iso_geometry.MIN_ELEVATION,
        iso_geometry.MAX_ELEVATION,
        elev_step_pct=elev_step_pct,
        corner_headroom_steps=1,
    )
    corner_rise = iso_geometry.corner_rise_px(elevations, proj, rule=render_sloped.SLOPE_CORNER_RULE)
    return elevations, corner_rise, proj


def _unit_rise(entry, corner_rise) -> int:
    """The rise render_sloped._paint_tile_and_units_sloped places this unit at,
    derived the way the RENDERER derives it (iso_geometry.unit_rise_px on
    the unit's own tile and sub-tile fractions) rather than by calling
    unit_pick's own helper -- an oracle that reused the picker's code could
    not catch the two disagreeing."""
    unit = entry.unit
    return iso_geometry.unit_rise_px(
        corner_rise, entry.own_x, entry.own_y, unit.x - entry.own_x, unit.y - entry.own_y
    )


def _sloped_id_plane(index, tile_px, corner_rise, proj, map_w=None, map_h=None) -> np.ndarray:
    """_stepped_id_plane()'s Sloped twin: re-runs
    _paint_tile_and_units_sloped()'s own loop, painting order+1.

    Three differences from the Stepped oracle, all load-bearing. Terrain
    clears its WARPED quad (sloped_quad_indices, based at
    tile_screen_origin(x, y, 0) - d_min, the placement convention
    _render_tile_sloped documents), not a uniform diamond. A CENTRED 1x1
    unit's marker is painted through that SAME warped-quad call, at its own
    tile's corners (Track C6) -- so the split is encoded here too, not
    just in the real renderer, which is what makes this an oracle for the
    conforming-marker fix rather than a restatement of the pre-C6 shape. A
    multi-tile unit's diamond still sits at its own PIXEL rise -- one
    height for the whole footprint, painted at each covering tile's own
    screen position -- and since off-grid placement's Stage 1 an OFF-CENTRE 1x1
    unit joins it there, at its own shifted centre rather than at its tile's
    warped quad (a conforming quad cannot express a sub-tile position).

    No skirts to leave out, unlike the Stepped oracle: Sloped paints none,
    so this plane has no pixel where the pick is allowed to disagree.
    """
    map_w = MAP_W if map_w is None else map_w
    map_h = MAP_H if map_h is None else map_h
    canvas_w, canvas_h = proj.canvas_w, proj.canvas_h
    plane = np.zeros((canvas_h, canvas_w), dtype=np.int32)
    d_dst_y, d_dst_x, _sy, _sx = iso_geometry.diamond_indices(tile_px)

    by_footprint_tile: dict[tuple[int, int], list] = {}
    for entry in index.entries:
        for fx, fy in render_units.unit_occupied_tiles(entry.unit, map_w, map_h):
            by_footprint_tile.setdefault((fx, fy), []).append(entry)

    def paint(base_x, base_y, dy, dx, value):
        yy, xx = base_y + dy, base_x + dx
        ok = (yy >= 0) & (yy < canvas_h) & (xx >= 0) & (xx < canvas_w)
        plane[yy[ok], xx[ok]] = value

    for raw_x, raw_y in iso_geometry.depth_order(map_w, map_h):
        x, y = int(raw_x), int(raw_y)
        corners = (
            int(corner_rise[y, x]),
            int(corner_rise[y, x + 1]),
            int(corner_rise[y + 1, x]),
            int(corner_rise[y + 1, x + 1]),
        )
        bx, by = iso_geometry.tile_screen_origin(x, y, 0, proj)
        s_dst_y, s_dst_x, _ssy, _ssx, _uv = iso_geometry.sloped_quad_indices(tile_px, *corners)
        paint(bx, by - min(corners), s_dst_y, s_dst_x, 0)
        for entry in by_footprint_tile.get((x, y), ()):
            span_x, span_y = tile_span(entry.unit.unit_const, render_units.NON_BUILDING_SPAN)
            dx, dy = _paint_offset(entry.unit)
            if span_x <= 1 and span_y <= 1 and (dx, dy) == (0.0, 0.0):
                paint(bx, by - min(corners), s_dst_y, s_dst_x, entry.order + 1)
            else:
                rise = _unit_rise(entry, corner_rise)
                if dx or dy:
                    # map_point_to_screen already subtracts the rise, so this
                    # base is the diamond's bbox top-left outright -- unlike
                    # the unshifted branch, which subtracts it by hand.
                    cx, cy = iso_geometry.map_point_to_screen(x + 0.5 + dx, y + 0.5 + dy, rise, proj)
                    paint(cx - proj.half_w, cy - proj.half_h, d_dst_y, d_dst_x, entry.order + 1)
                else:
                    paint(bx, by - rise, d_dst_y, d_dst_x, entry.order + 1)
    return plane


def _sloped_terrain_tiles(scn, corner_rise, proj, tile_px) -> np.ndarray:
    """The whole canvas as one tile-id plane -- what
    render_cache.SlopedChunkCache.pick_tile() resolves a click through, built here
    without a cache so this file stays Qt-free and chunk-free."""
    return render_sloped.composite_ids_rect_sloped(
        scn, 0, 0, proj.canvas_w, proj.canvas_h, corner_rise, proj, tile_px
    )


def test_flat_pick_agrees_with_the_id_plane() -> None:
    scn = _scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    plane = _flat_id_plane(scn, index, tile_px)

    rng = np.random.default_rng(RNG_SEED)
    ys = rng.integers(0, plane.shape[0], SAMPLE_PIXELS)
    xs = rng.integers(0, plane.shape[1], SAMPLE_PIXELS)
    for sx, sy in zip(xs.tolist(), ys.tolist(), strict=True):
        got = pick_unit(index, "flat", sx, sy, tile_px, MAP_W, MAP_H)
        expected = int(plane[sy, sx])
        assert (0 if got is None else got.order + 1) == expected, f"flat pick disagreed at ({sx}, {sy})"


@pytest.mark.parametrize("elevated", [False, True], ids=["flat-ground", "raised-band"])
def test_stepped_pick_agrees_with_the_id_plane(elevated: bool) -> None:
    scn = _scenario(elevated=elevated)
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    plane = _stepped_id_plane(scn, index, tile_px, elevations, proj)

    rng = np.random.default_rng(RNG_SEED)
    ys = rng.integers(0, plane.shape[0], SAMPLE_PIXELS)
    xs = rng.integers(0, plane.shape[1], SAMPLE_PIXELS)

    disagreements = 0
    hits = 0
    for sx, sy in zip(xs.tolist(), ys.tolist(), strict=True):
        got = pick_unit(index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
        expected = int(plane[sy, sx])
        actual = 0 if got is None else got.order + 1
        if expected:
            hits += 1
        if actual == expected:
            continue
        disagreements += 1
        # Not a tolerance: every disagreement must be exactly the documented
        # skirt residual, where screen_to_tile() has no analytic inverse.
        assert iso_geometry.screen_to_tile(sx, sy, elevations, proj) is None, (
            f"stepped pick disagreed at ({sx}, {sy}): expected {expected}, got {actual}, "
            "and this pixel is NOT a skirt-face pixel"
        )
    assert hits > 0, "sampled no unit pixels at all -- the oracle would be vacuous"
    # Recorded so a regression that turns the whole plane into skirt-residual
    # excuses shows up as a number change, not a silent pass.
    assert disagreements < hits, f"{disagreements} disagreements against only {hits} unit pixels"


def test_stepped_pick_takes_an_already_resolved_terrain_tile() -> None:
    """The caller may hand pick_unit() the tile it has already unprojected
    for its own use, instead of paying screen_to_tile() twice for one pixel.

    Two things have to hold, and the second is why the None case is here: an
    argument that is silently ignored and recomputed would satisfy the
    parity check on its own. An explicit None means "no terrain here", so an
    occluded unit becomes visible, which nothing but a consumed argument can
    produce.
    """
    scn = _scenario(elevated=True)
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)

    rng = np.random.default_rng(RNG_SEED)
    ys = rng.integers(0, proj.canvas_h, SAMPLE_PIXELS)
    xs = rng.integers(0, proj.canvas_w, SAMPLE_PIXELS)

    hits = 0
    revealed = 0
    for sx, sy in zip(xs.tolist(), ys.tolist(), strict=True):
        default = pick_unit(index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
        threaded = pick_unit(
            index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj,
            terrain_tile=iso_geometry.screen_to_tile(sx, sy, elevations, proj),
        )
        assert threaded is default, f"the resolved tile changed the pick at ({sx}, {sy})"
        if default is not None:
            hits += 1
        unoccluded = pick_unit(
            index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj, terrain_tile=None,
        )
        assert unoccluded is default or default is None
        if unoccluded is not default:
            revealed += 1
    assert hits > 0, "sampled no unit pixels at all, so the parity check would be vacuous"
    assert revealed > 0, "no sampled pixel had a terrain-occluded unit; terrain_tile=None proved nothing"


def test_sloped_pick_takes_an_already_resolved_terrain_tile() -> None:
    """Sloped's half of the same contract, on the fixture's 4x4 building.

    A multi-tile footprint keeps the membership test on diamond_membership(),
    so terrain_tile decides occlusion alone. A 1x1 unit's membership collapses
    onto terrain_tile, which would conflate the two.
    """
    scn = _scenario(ramped=True)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    terrain = _sloped_terrain_tiles(scn, corner_rise, proj, tile_px)
    entry = next(e for e in index.entries if e.unit.unit_const == _BUILDING_CONST)
    plane = _sloped_id_plane(index, tile_px, corner_rise, proj)

    pixels = np.argwhere(plane == entry.order + 1)
    assert pixels.size, "the building is not visible anywhere, so there is nothing to pick"
    sy, sx = (int(v) for v in pixels[len(pixels) // 2])
    tile_id = int(terrain[sy, sx])
    tile = None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)

    def _pick(**kwargs):
        return pick_unit(
            index, "sloped", sx, sy, tile_px, MAP_W, MAP_H, None, proj,
            corner_rise=corner_rise, **kwargs,
        )

    assert _pick(terrain_tile=tile) is entry
    # The near corner outranks every footprint tile's own depth key, so
    # handing it in must occlude the building, and None must un-occlude it.
    # Both fail if terrain_tile is recomputed rather than read.
    assert _pick(terrain_tile=(0, MAP_H - 1)) is None
    assert _pick(terrain_tile=None) is entry


def test_stepped_pick_agrees_with_the_id_plane_on_a_real_file(scenario_path) -> None:
    """The plan's own corpus-tier requirement: run the oracle against a real
    scenario, not just the synthetic fixture.

    Real files bring what no hand-built fixture does -- thousands of GAIA
    objects stacked on shared tiles, real elevation, and real footprint
    overlap between buildings and the clutter around them.

    Size-gated, and the gate is the honest part: the ID plane is a
    full-canvas int32 array, which on the 480x480 corpus outlier is tens of
    GB. Those files skip with a named reason rather than the whole check
    quietly being written to avoid them. The corpus subset's 144x144 file is
    ~0.17 GB and runs.
    """
    scenario = load_map_and_units(scenario_path)
    mm = scenario.map_manager
    w, h = mm.map_width, mm.map_height
    tile_px = render_paint.tile_pixels_for_map(w, h)
    elevations, proj = render_iso.elevations_and_proj(scenario)

    plane_bytes = proj.canvas_w * proj.canvas_h * 4
    if plane_bytes > 512 * 1024**2:
        pytest.skip(
            f"{scenario_path.name}: a {proj.canvas_w}x{proj.canvas_h} int32 ID plane is "
            f"{plane_bytes / 1024**3:.1f} GB -- the painted-plane oracle does not scale here"
        )

    index = build_index(scenario)
    if not index.entries:
        pytest.skip(f"{scenario_path.name} has no on-map units to pick")
    plane = _stepped_id_plane(scenario, index, tile_px, elevations, proj, w, h)

    rng = np.random.default_rng(RNG_SEED)
    ys = rng.integers(0, proj.canvas_h, SAMPLE_PIXELS)
    xs = rng.integers(0, proj.canvas_w, SAMPLE_PIXELS)

    hits = 0
    for sx, sy in zip(xs.tolist(), ys.tolist(), strict=True):
        expected = int(plane[sy, sx])
        got = pick_unit(index, "stepped", sx, sy, tile_px, w, h, elevations, proj)
        actual = 0 if got is None else got.order + 1
        if expected:
            hits += 1
        if actual == expected:
            continue
        assert iso_geometry.screen_to_tile(sx, sy, elevations, proj) is None, (
            f"{scenario_path.name}: pick disagreed at ({sx}, {sy}): expected {expected}, "
            f"got {actual}, and this pixel is NOT a skirt-face pixel"
        )
    assert hits > 0, f"{scenario_path.name}: sampled no unit pixels -- the oracle would be vacuous"


@pytest.mark.parametrize(
    "kwargs", [{"ramped": True}, {"elevated": True}], ids=["ramp", "three-level-step"]
)
def test_sloped_pick_agrees_with_the_id_plane(kwargs) -> None:
    """Track C5's load-bearing check, and the reason a flat fixture would
    not do: on flat ground every sloped_quad_indices call degenerates to a
    plain diamond and the whole per-column resample this pick has to agree
    with never runs.

    Zero disagreements allowed, unlike the Stepped oracle above: Sloped
    paints no skirts, so it has no pixel where screen_to_tile()'s documented
    residual could excuse one.
    """
    scn = _scenario(**kwargs)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    plane = _sloped_id_plane(index, tile_px, corner_rise, proj)
    terrain = _sloped_terrain_tiles(scn, corner_rise, proj, tile_px)

    rng = np.random.default_rng(RNG_SEED)
    ys = rng.integers(0, plane.shape[0], SAMPLE_PIXELS)
    xs = rng.integers(0, plane.shape[1], SAMPLE_PIXELS)

    hits = 0
    for sx, sy in zip(xs.tolist(), ys.tolist(), strict=True):
        tile_id = int(terrain[sy, sx])
        tile = None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)
        got = pick_unit(
            index,
            "sloped",
            sx,
            sy,
            tile_px,
            MAP_W,
            MAP_H,
            None,
            proj,
            corner_rise=corner_rise,
            terrain_tile=tile,
        )
        expected = int(plane[sy, sx])
        if expected:
            hits += 1
        assert (0 if got is None else got.order + 1) == expected, (
            f"sloped pick disagreed at ({sx}, {sy}): expected {expected}, "
            f"got {0 if got is None else got.order + 1}"
        )
    assert hits > 0, "sampled no unit pixels at all -- the oracle would be vacuous"


def test_sloped_pick_covers_every_pixel_of_a_1x1_units_own_tile_and_no_other() -> None:
    """Track C6's pick-vs-paint agreement check for the conforming 1x1
    marker: since a 1x1 unit's pixel set IS its own tile's warped pixel set
    (render_sloped._draw_unit_sloped's `corners` mode), pick_unit must return it at
    every one of those pixels, and at none outside them -- the unit-side
    analogue of test_sloped_geometry.py's tile-vs-tile agreement checks.

    Scoped to a local window around the tile rather than the whole canvas:
    that is where a spill would show up, and scanning the whole canvas
    pixel-by-pixel in pure Python would be far too slow for the default
    tier.
    """
    scn = _scenario(ramped=True)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    terrain = _sloped_terrain_tiles(scn, corner_rise, proj, tile_px)

    # player 4's is the only _PLAIN_CONST alone on its own tile (player 2's
    # pair of _PLAIN_CONST units share one tile, which is a tie-break case
    # for a DIFFERENT test, not this one).
    entry = next(e for e in index.entries if e.unit.unit_const == _PLAIN_CONST and e.player_id == 4)
    own_x, own_y = entry.own_x, entry.own_y
    own_id = own_y * MAP_W + own_x
    half_w, half_h = proj.half_w, proj.half_h

    base_x, base_y = iso_geometry.tile_screen_origin(own_x, own_y, 0, proj)
    d_nw = int(corner_rise[own_y, own_x])
    d_ne = int(corner_rise[own_y, own_x + 1])
    d_sw = int(corner_rise[own_y + 1, own_x])
    d_se = int(corner_rise[own_y + 1, own_x + 1])
    margin = max(d_nw, d_ne, d_sw, d_se) - min(d_nw, d_ne, d_sw, d_se) + half_h
    y0 = max(0, base_y - margin)
    y1 = min(terrain.shape[0], base_y + 2 * half_h + margin)
    x0 = max(0, base_x - margin)
    x1 = min(terrain.shape[1], base_x + 2 * half_w + margin)
    assert y1 > y0 and x1 > x0, "the own tile's own window fell entirely off-canvas"

    hits = 0
    for sy in range(y0, y1):
        for sx in range(x0, x1):
            tile_id = int(terrain[sy, sx])
            tile = None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)
            got = pick_unit(
                index, "sloped", sx, sy, tile_px, MAP_W, MAP_H, None, proj,
                corner_rise=corner_rise, terrain_tile=tile,
            )
            is_this_unit = got is not None and got.order == entry.order
            if tile_id == own_id:
                hits += 1
                assert is_this_unit, (
                    f"({sx}, {sy}) is inside the unit's own tile's painted footprint but "
                    f"pick_unit did not return it"
                )
            else:
                assert not is_this_unit, (
                    f"({sx}, {sy}) is OUTSIDE the unit's own tile (terrain tile id {tile_id}) "
                    "but pick_unit returned this unit anyway -- the marker spilled"
                )
    assert hits > 0, "sampled no pixels of the unit's own tile -- the check would be vacuous"


# AoE2 Farm: has a FOUNDATION_TERRAIN entry and no .sld, so it is the
# multi-tile const that drapes (Track C6) -- see test_sloped_sprites.py's
# own FARM_CONST for the same fact, re-derived here rather than imported so
# this file doesn't gain a cross-test-module dependency for one integer.
_FARM_CONST = 50


def test_sloped_pick_covers_every_pixel_of_a_farms_own_footprint_and_no_other() -> None:
    """The multi-tile twin of the 1x1 check above: a draped farm's pixel
    set is its own 9 footprint tiles' warped pixel set (render_sloped.py's farm
    case in _paint_tile_and_units_sloped), so pick_unit must agree at every
    one of those pixels, and at none outside them.

    farms_draped=True throughout: this is the sprites-on case, where the
    farm actually IS drawn draped. See the sprites-off test below for the
    other half of the contract.
    """
    tiles = [
        SyntheticTile(x=x, y=y, elevation=max(0, min(4, x - 8)))
        for y in range(MAP_H)
        for x in range(MAP_W)
    ]
    units = [[] for _ in range(9)]
    units[1] = [SyntheticUnit(x=10.5, y=10.5, unit_const=_FARM_CONST, reference_id=1)]
    scn = FakeScenario(MAP_W, MAP_H, tiles, units)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    terrain = _sloped_terrain_tiles(scn, corner_rise, proj, tile_px)

    entry = index.entries[0]
    own_tiles = render_units.unit_occupied_tiles(entry.unit, MAP_W, MAP_H)
    assert len(own_tiles) == 9, "fixture must be a real 3x3 farm or this proves nothing"
    own_ids = {ty * MAP_W + tx for tx, ty in own_tiles}
    half_w, half_h = proj.half_w, proj.half_h

    xs = [tx for tx, _ty in own_tiles]
    ys = [ty for _tx, ty in own_tiles]
    x0t, x1t, y0t, y1t = min(xs), max(xs) + 1, min(ys), max(ys) + 1
    base_x0, base_y0 = iso_geometry.tile_screen_origin(x0t, y0t, 0, proj)
    base_x1, base_y1 = iso_geometry.tile_screen_origin(x1t - 1, y1t - 1, 0, proj)
    margin = 2 * half_h
    y0 = max(0, base_y0 - margin)
    y1 = min(terrain.shape[0], base_y1 + 2 * half_h + margin)
    x0 = max(0, base_x0 - margin)
    x1 = min(terrain.shape[1], base_x1 + 2 * half_w + margin)
    assert y1 > y0 and x1 > x0, "the farm's own window fell entirely off-canvas"

    hits = 0
    for sy in range(y0, y1):
        for sx in range(x0, x1):
            tile_id = int(terrain[sy, sx])
            tile = None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)
            got = pick_unit(
                index, "sloped", sx, sy, tile_px, MAP_W, MAP_H, None, proj,
                corner_rise=corner_rise, terrain_tile=tile, farms_draped=True,
            )
            is_this_unit = got is not None and got.order == entry.order
            if tile_id in own_ids:
                hits += 1
                assert is_this_unit, f"({sx}, {sy}) is on the farm's own footprint but pick_unit missed it"
            else:
                assert not is_this_unit, (
                    f"({sx}, {sy}) is OFF the farm's footprint (terrain tile id {tile_id}) but "
                    "pick_unit returned it anyway -- the drape spilled"
                )
    assert hits > 0, "sampled no pixels of the farm's own footprint -- the check would be vacuous"


@pytest.mark.parametrize(
    "farm_first",
    [
        pytest.param(True, id="unit-after-farm"),
        pytest.param(False, id="farm-after-unit"),
    ],
)
def test_sloped_pick_returns_a_1x1_unit_standing_on_a_draped_farm_in_either_index_order(farm_first: bool) -> None:
    """GH #84: with sprites on, the farm paints as its tile's own terrain and
    the unit's marker paints over it, whatever order the two sit in the index.
    So every pixel of the unit's tile must pick the unit, not the farm."""
    tiles = [
        SyntheticTile(x=x, y=y, elevation=max(0, min(4, x - 8)))
        for y in range(MAP_H)
        for x in range(MAP_W)
    ]
    farm = SyntheticUnit(x=10.5, y=10.5, unit_const=_FARM_CONST, reference_id=1)
    # A footprint tile off the farm's own tile, at an exact .5 (zero paint offset).
    unit = SyntheticUnit(x=11.5, y=10.5, unit_const=_PLAIN_CONST, reference_id=2)
    units = [[] for _ in range(9)]
    units[1] = [farm, unit] if farm_first else [unit, farm]
    scn = FakeScenario(MAP_W, MAP_H, tiles, units)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    terrain = _sloped_terrain_tiles(scn, corner_rise, proj, tile_px)

    unit_entry = next(e for e in index.entries if e.unit is unit)
    farm_entry = next(e for e in index.entries if e.unit is farm)
    assert (farm_entry.order > unit_entry.order) is not farm_first, "index order is not the one parametrized"
    own = (unit_entry.own_x, unit_entry.own_y)
    assert own in render_units.unit_occupied_tiles(farm, MAP_W, MAP_H), "the unit must stand on the farm"

    pixels = np.argwhere(terrain == own[1] * MAP_W + own[0])
    assert pixels.size, "the unit's tile painted no pixels"
    for sy, sx in (pixels[0], pixels[len(pixels) // 2], pixels[-1]):
        got = pick_unit(
            index, "sloped", int(sx), int(sy), tile_px, MAP_W, MAP_H, None, proj,
            corner_rise=corner_rise, terrain_tile=own, farms_draped=True,
        )
        assert got is not None and got.unit is unit, (
            f"({sx}, {sy}) on the unit's tile picked {None if got is None else got.unit.unit_const}"
        )


def test_sloped_pick_and_highlight_keep_a_farm_as_a_diamond_when_not_draped() -> None:
    """The sprites-off half of the farms_draped contract: when a farm is
    NOT currently drawn draped (farms_draped=False, its default), pick_unit
    and unit_polygons must agree with the plain-diamond mark
    _paint_tile_and_units_sloped still paints in that case -- not silently
    keep testing "is this pixel on the farm's terrain tile", which is a
    DIFFERENT shape and would disagree with what the render modules paint whenever
    sprites are off. Regression for exactly the gap this parameter closes.
    """
    tiles = [
        SyntheticTile(x=x, y=y, elevation=max(0, min(4, x - 8)))
        for y in range(MAP_H)
        for x in range(MAP_W)
    ]
    units = [[] for _ in range(9)]
    units[1] = [SyntheticUnit(x=10.5, y=10.5, unit_const=_FARM_CONST, reference_id=1)]
    scn = FakeScenario(MAP_W, MAP_H, tiles, units)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    entry = index.entries[0]

    # Oracle: the plain diamond _draw_unit_sloped's non-corners branch paints
    # for this farm's OWN tile at its own rise -- same expression
    # unit_rise_px_for()/diamond_membership() below must agree with.
    rise = unit_rise_px_for(entry, corner_rise)
    origin_sx = proj.origin_x + (entry.own_x + entry.own_y) * proj.half_w
    origin_row = proj.origin_y + (entry.own_y - entry.own_x) * proj.half_h - rise
    sx, sy = origin_sx + proj.half_w, origin_row + proj.half_h  # the diamond's own centre pixel
    assert iso_geometry.diamond_membership(sx - origin_sx, sy - origin_row, proj.half_w, proj.half_h)

    terrain = _sloped_terrain_tiles(scn, corner_rise, proj, tile_px)
    tile_id = int(terrain[sy, sx])
    tile = None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)
    got = pick_unit(
        index, "sloped", sx, sy, tile_px, MAP_W, MAP_H, None, proj,
        corner_rise=corner_rise, terrain_tile=tile, farms_draped=False,
    )
    assert got is not None and got.order == entry.order, (
        "the farm's own diamond centre pixel must still pick as the farm when farms_draped=False"
    )

    polygons = unit_polygons(
        entry, "sloped", tile_px, MAP_W, MAP_H, None, proj, corner_rise=corner_rise, farms_draped=False,
    )
    assert len(polygons) == 9, "a non-draped farm's highlight must still be one diamond per footprint tile"
    for tx, ty in render_units.unit_occupied_tiles(entry.unit, MAP_W, MAP_H):
        ox, oy = iso_geometry.tile_screen_origin(tx, ty, 0, proj)
        expected = [
            (ox + proj.half_w, oy - rise),
            (ox + 2 * proj.half_w, oy - rise + proj.half_h),
            (ox + proj.half_w, oy - rise + 2 * proj.half_h),
            (ox, oy - rise + proj.half_h),
        ]
        assert expected in polygons, f"missing the plain diamond for footprint tile ({tx}, {ty})"


def _ramped_farm_scenario(*extra) -> FakeScenario:
    """A 3x3 farm at (10.5, 10.5) on the one-level-per-tile ramp, so its
    footprint tiles sit at elevations 1, 2 and 3, plus `extra` player-1 units."""
    tiles = [
        SyntheticTile(x=x, y=y, elevation=max(0, min(4, x - 8)))
        for y in range(MAP_H)
        for x in range(MAP_W)
    ]
    units = [[] for _ in range(9)]
    units[1] = [SyntheticUnit(x=10.5, y=10.5, unit_const=_FARM_CONST, reference_id=1), *extra]
    return FakeScenario(MAP_W, MAP_H, tiles, units)


def test_stepped_pick_covers_every_pixel_of_a_draped_farms_own_footprint_and_no_other() -> None:
    """TASK-015: a draped Stepped farm paints each footprint tile as that
    tile's own terrain, at that tile's own elevation, so pick follows the
    terrain tile under the pixel. Skirt pixels (screen_to_tile None) are the
    documented residual and are skipped."""
    scn = _ramped_farm_scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    entry = index.entries[0]
    own_tiles = set(render_units.unit_occupied_tiles(entry.unit, MAP_W, MAP_H))
    assert len(own_tiles) == 9, "fixture must be a real 3x3 farm or this proves nothing"
    assert len({int(elevations[ty, tx]) for tx, ty in own_tiles}) == 3, "the farm must straddle three levels"

    origins = [iso_geometry.tile_screen_origin(tx, ty, int(elevations[ty, tx]), proj) for tx, ty in own_tiles]
    margin = 2 * proj.half_h
    x0 = max(0, min(ox for ox, _oy in origins) - margin)
    x1 = min(proj.canvas_w, max(ox for ox, _oy in origins) + 2 * proj.half_w + margin)
    y0 = max(0, min(oy for _ox, oy in origins) - margin)
    y1 = min(proj.canvas_h, max(oy for _ox, oy in origins) + 2 * proj.half_h + margin)

    hits = misses = 0
    for sy in range(y0, y1):
        for sx in range(x0, x1):
            tile = iso_geometry.screen_to_tile(sx, sy, elevations, proj)
            if tile is None:
                continue
            got = pick_unit(
                index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj,
                terrain_tile=tile, farms_draped=True,
            )
            if tile in own_tiles:
                hits += 1
                assert got is entry, f"({sx}, {sy}) is on footprint tile {tile} but pick missed the farm"
            else:
                misses += 1
                assert got is None, f"({sx}, {sy}) is on tile {tile}, off the farm, but picked it"
    assert hits > 0 and misses > 0, "the window must hold both footprint and outside pixels"


@pytest.mark.parametrize(
    "farm_first",
    [
        pytest.param(True, id="unit-after-farm"),
        pytest.param(False, id="farm-after-unit"),
    ],
)
def test_stepped_pick_returns_a_1x1_unit_standing_on_a_draped_farm_in_either_index_order(farm_first: bool) -> None:
    """GH #84's Stepped twin (TASK-015): the draped farm paints as the tile's
    terrain and the unit's marker over it, whatever their index order."""
    scn = _ramped_farm_scenario()
    farm = scn.unit_manager.units[1][0]
    unit = SyntheticUnit(x=11.5, y=10.5, unit_const=_PLAIN_CONST, reference_id=2)
    scn.unit_manager.units[1] = [farm, unit] if farm_first else [unit, farm]
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)

    unit_entry = next(e for e in index.entries if e.unit is unit)
    farm_entry = next(e for e in index.entries if e.unit is farm)
    assert (farm_entry.order > unit_entry.order) is not farm_first, "index order is not the one parametrized"
    own = (unit_entry.own_x, unit_entry.own_y)
    assert own in render_units.unit_occupied_tiles(farm, MAP_W, MAP_H), "the unit must stand on the farm"

    ox, oy = iso_geometry.tile_screen_origin(own[0], own[1], int(elevations[own[1], own[0]]), proj)
    cx, cy = ox + proj.half_w, oy + proj.half_h
    for sx, sy in ((cx, cy), (cx - proj.half_w // 2, cy), (cx + proj.half_w // 2, cy), (cx, cy + proj.half_h // 2)):
        assert iso_geometry.screen_to_tile(sx, sy, elevations, proj) == own
        got = pick_unit(index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj, farms_draped=True)
        assert got is not None and got.unit is unit, (
            f"({sx}, {sy}) on the unit's tile picked {None if got is None else got.unit.unit_const}"
        )


def _iso_terrain_tile(style: str, scn, sx: int, sy: int, elevations, corner_rise, proj, tile_px: int):
    if style == "stepped":
        return iso_geometry.screen_to_tile(sx, sy, elevations, proj)
    tile_id = int(_sloped_terrain_tiles(scn, corner_rise, proj, tile_px)[sy, sx])
    return None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)


def _iso_pick(style: str, index, sx: int, sy: int, tile_px: int, elevations, corner_rise, proj, tile):
    return pick_unit(
        index, style, sx, sy, tile_px, MAP_W, MAP_H, elevations if style == "stepped" else None, proj,
        corner_rise=corner_rise, terrain_tile=tile, farms_draped=True, sprites_on=True,
    )


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_units_mark_overhanging_a_nearer_draped_farm_tile_picks_like_flat(style: str) -> None:
    """With sprites on every unit paints after all terrain, so a villager
    whose mark spills from its own farm tile onto the next one nearer the
    camera covers the drape there. Stepped and Sloped must pick it, as Flat
    does, rather than the farm painted as that nearer tile's terrain."""
    tiles = [SyntheticTile(x=x, y=y, elevation=0) for y in range(MAP_H) for x in range(MAP_W)]
    farm = SyntheticUnit(x=10.5, y=10.5, unit_const=_FARM_CONST, reference_id=1)
    villager = SyntheticUnit(x=10.5, y=10.9, unit_const=_PLAIN_CONST, reference_id=2)
    units = [[] for _ in range(9)]
    units[1] = [farm, villager]
    scn = FakeScenario(MAP_W, MAP_H, tiles, units)
    index = build_index(scn)
    tile_px = _tile_px()
    assert render_units.unit_paint_offset(villager) != (0.0, 0.0), "the villager's mark must be off-centre to overhang"

    flat = pick_unit(
        index, "flat", int(10.5 * tile_px), int(11.2 * tile_px), tile_px, MAP_W, MAP_H,
        farms_draped=True, sprites_on=True,
    )
    assert flat is not None and flat.unit is villager, "Flat is the reference: the villager's rect covers (10.5, 11.2)"

    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scn)
        corner_rise = None
    else:
        elevations, corner_rise, proj = _sloped_geometry(scn)
    sx, sy = (int(v) for v in iso_geometry.map_point_to_screen(10.5, 11.2, 0, proj))
    tile = _iso_terrain_tile(style, scn, sx, sy, elevations, corner_rise, proj, tile_px)
    assert tile == (10, 11) and tile in render_units.unit_occupied_tiles(farm, MAP_W, MAP_H), (
        f"the pixel must sit on the farm tile nearer the camera than the villager's own, got {tile}"
    )
    got = _iso_pick(style, index, sx, sy, tile_px, elevations, corner_rise, proj, tile)
    assert got is not None and got.unit is flat.unit, (
        f"{style} picked {None if got is None else got.unit.unit_const}, Flat picked the villager"
    )


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_draped_farm_still_picks_where_it_occludes_a_lower_units_overhang(style: str) -> None:
    """The other half of the rule above: where a nearer, strictly higher farm
    tile covers the overhanging mark, the pixel shows the drape, so pick
    falls back to the farm rather than to nothing."""
    villager = SyntheticUnit(x=9.9, y=10.5, unit_const=_PLAIN_CONST, reference_id=2)
    scn = _ramped_farm_scenario(villager)
    farm = scn.unit_manager.units[1][0]
    index = build_index(scn)
    tile_px = _tile_px()
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scn)
        corner_rise = None
    else:
        elevations, corner_rise, proj = _sloped_geometry(scn)

    entry = next(e for e in index.entries if e.unit is villager)
    rise = (
        int(elevations[entry.own_y, entry.own_x]) * proj.elev_step
        if style == "stepped"
        else unit_rise_px_for(entry, corner_rise)
    )
    own_tiles = set(render_units.unit_occupied_tiles(farm, MAP_W, MAP_H))
    farm_hits = villager_hits = 0
    # Every sample lies inside the villager's own diamond, centred on (9.9, 10.5).
    for fx in np.linspace(9.45, 10.35, 10):
        for fy in np.linspace(10.05, 10.95, 10):
            sx, sy = (int(v) for v in iso_geometry.map_point_to_screen(fx, fy, rise, proj))
            tile = _iso_terrain_tile(style, scn, sx, sy, elevations, corner_rise, proj, tile_px)
            if tile is None:
                continue
            assert tile in own_tiles, f"({sx}, {sy}) resolved to {tile}, off the farm"
            got = _iso_pick(style, index, sx, sy, tile_px, elevations, corner_rise, proj, tile)
            assert got is not None, f"({sx}, {sy}) on farm tile {tile} picked nothing"
            if got.unit is farm:
                farm_hits += 1
            else:
                assert got.unit is villager
                villager_hits += 1
    assert farm_hits > 0 and villager_hits > 0, (
        f"the window must hold both an occluded overhang and a visible mark ({farm_hits}, {villager_hits})"
    )


def test_stepped_pick_and_highlight_keep_a_farm_as_a_diamond_when_not_draped() -> None:
    """farms_draped=False: the farm keeps its plain mark, one diamond per
    footprint tile all at its OWN tile's elevation, in pick and highlight."""
    scn = _ramped_farm_scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    entry = index.entries[0]
    own_e = int(elevations[entry.own_y, entry.own_x])

    ox, oy = iso_geometry.tile_screen_origin(entry.own_x, entry.own_y, own_e, proj)
    sx, sy = ox + proj.half_w, oy + proj.half_h
    assert pick_unit(index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj, farms_draped=False) is entry

    polygons = unit_polygons(entry, "stepped", tile_px, MAP_W, MAP_H, elevations, proj, farms_draped=False)
    expected = [
        unit_pick.diamond_points(*iso_geometry.tile_screen_origin(tx, ty, own_e, proj), proj.half_w, proj.half_h)
        for tx, ty in render_units.unit_occupied_tiles(entry.unit, MAP_W, MAP_H)
    ]
    assert len(polygons) == 9 and polygons == expected


def test_stepped_highlight_of_a_draped_farm_traces_each_tile_at_its_own_elevation() -> None:
    scn = _ramped_farm_scenario()
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    entry = index.entries[0]
    polygons = unit_polygons(entry, "stepped", _tile_px(), MAP_W, MAP_H, elevations, proj, farms_draped=True)
    expected = [
        unit_pick.diamond_points(
            *iso_geometry.tile_screen_origin(tx, ty, int(elevations[ty, tx]), proj), proj.half_w, proj.half_h
        )
        for tx, ty in render_units.unit_occupied_tiles(entry.unit, MAP_W, MAP_H)
    ]
    assert len(polygons) == 9 and polygons == expected
    own_e = int(elevations[entry.own_y, entry.own_x])
    assert polygons != unit_polygons(entry, "stepped", _tile_px(), MAP_W, MAP_H, elevations, proj), (
        f"the ramp must put some footprint tile off the own level {own_e}, or this proves nothing"
    )


@pytest.mark.parametrize("pct", [25, 50, 100, 200])
def test_sloped_pick_finds_every_unit_at_every_elev_step_stop(pct: int) -> None:
    """The candidate loop's own bound, at the stops it actually has to
    survive. Under-enumerating d = y - x returns None on a real unit, which
    reads as "nothing there" rather than as a bug -- so this walks EVERY
    unit rather than sampling, and does it at the extreme stops of the
    Appearance slider (this machine persists 50; the slider reaches 200,
    which makes every rise, and so the loop, four times longer).
    """
    scn = _scenario(ramped=True)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn, elev_step_pct=pct)
    plane = _sloped_id_plane(index, tile_px, corner_rise, proj)
    terrain = _sloped_terrain_tiles(scn, corner_rise, proj, tile_px)

    for entry in index.entries:
        pixels = np.argwhere(plane == entry.order + 1)
        if pixels.size == 0:
            continue  # fully occluded by later terrain; nothing to pick
        sy, sx = (int(v) for v in pixels[len(pixels) // 2])
        tile_id = int(terrain[sy, sx])
        tile = None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)
        got = pick_unit(
            index, "sloped", sx, sy, tile_px, MAP_W, MAP_H, None, proj,
            corner_rise=corner_rise, terrain_tile=tile,
        )
        assert got is not None and got.order == entry.order, (
            f"unit order={entry.order} is visible at ({sx}, {sy}) at elev_step_pct={pct}, but the "
            f"pick returned {None if got is None else got.order} -- candidate loop under-enumerated?"
        )


def test_stepped_pick_never_returns_a_filtered_unit() -> None:
    scn = _scenario()
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    index = build_index(scn, UnitFilter(show_trees=False))

    rng = np.random.default_rng(RNG_SEED)
    ys = rng.integers(0, proj.canvas_h, 1500)
    xs = rng.integers(0, proj.canvas_w, 1500)
    for sx, sy in zip(xs.tolist(), ys.tolist(), strict=True):
        got = pick_unit(index, "stepped", sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
        assert got is None or got.unit.unit_const != _TREE_CONST


def test_sloped_pick_returns_none_without_its_own_height_field() -> None:
    """The inverse of the pin C5 removed. Sloped is pickable now, but it
    reads corner_rise, not elevations -- a caller that hands it Stepped's
    arguments must get None rather than a plausible wrong answer off the
    wrong height field."""
    scn = _scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    assert pick_unit(index, "sloped", 10, 10, tile_px, MAP_W, MAP_H, elevations, proj) is None


def test_unknown_style_raises() -> None:
    scn = _scenario()
    index = build_index(scn)
    with pytest.raises(ValueError):
        pick_unit(index, "hexagonal", 0, 0, _tile_px(), MAP_W, MAP_H)


# --- highlight geometry -----------------------------------------------


def test_flat_polygon_matches_the_drawn_rect() -> None:
    scn = _scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    entry = next(e for e in index.entries if e.unit.unit_const == _BUILDING_CONST)
    polygons = unit_polygons(entry, "flat", tile_px, MAP_W, MAP_H)
    assert len(polygons) == 1
    tx0, tx1, ty0, ty1 = render_units.unit_tile_bounds(entry.unit, MAP_W, MAP_H)
    assert polygons[0] == [
        (tx0 * tile_px, ty0 * tile_px),
        (tx1 * tile_px, ty0 * tile_px),
        (tx1 * tile_px, ty1 * tile_px),
        (tx0 * tile_px, ty1 * tile_px),
    ]


def test_stepped_polygons_sit_at_the_units_own_elevation_not_each_tiles() -> None:
    """The asymmetry-2 regression. On a map where the building's footprint
    spans tiles at two different terrain heights, every one of its diamonds
    must sit at the unit's OWN tile's elevation -- matching _draw_unit_iso's
    flat slab. Using each footprint tile's own elevation would look correct
    on flat ground and silently drift apart here.
    """
    scn = _scenario(elevated=True)
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    entry = next(e for e in index.entries if e.unit.unit_const == _BUILDING_CONST)

    tx0, tx1, ty0, ty1 = render_units.unit_tile_bounds(entry.unit, MAP_W, MAP_H)
    footprint_elevs = {int(elevations[fy, fx]) for fy in range(ty0, ty1) for fx in range(tx0, tx1)}
    assert len(footprint_elevs) > 1, "fixture must span two terrain heights or this proves nothing"

    own_elev = int(elevations[entry.own_y, entry.own_x])
    polygons = unit_polygons(entry, "stepped", tile_px, MAP_W, MAP_H, elevations, proj)
    expected = []
    for fy in range(ty0, ty1):
        for fx in range(tx0, tx1):
            ox, oy = iso_geometry.tile_screen_origin(fx, fy, own_elev, proj)
            expected.append(
                [
                    (ox + proj.half_w, oy),
                    (ox + 2 * proj.half_w, oy + proj.half_h),
                    (ox + proj.half_w, oy + 2 * proj.half_h),
                    (ox, oy + proj.half_h),
                ]
            )
    assert polygons == expected


def test_sloped_polygons_return_none_without_corner_rise() -> None:
    scn = _scenario()
    index = build_index(scn)
    entry = index.entries[0]
    assert unit_polygons(entry, "sloped", _tile_px(), MAP_W, MAP_H) is None


def test_sloped_polygons_sit_at_the_units_own_rise_not_each_tiles() -> None:
    """Asymmetry 2 in Sloped's own terms: every diamond of a multi-tile
    building must sit at the unit's own interpolated PIXEL rise, matching
    render_sloped._draw_unit_sloped's flat pad -- not at each footprint tile's own
    surface, which would look right on flat ground and drift apart on the
    ramp this fixture puts the building on.
    """
    scn = _scenario(ramped=True)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    entry = next(e for e in index.entries if e.unit.unit_const == _BUILDING_CONST)

    tx0, tx1, ty0, ty1 = render_units.unit_tile_bounds(entry.unit, MAP_W, MAP_H)
    spread = corner_rise[ty0 : ty1 + 1, tx0 : tx1 + 1]
    assert int(spread.max() - spread.min()) > 0, "fixture went flat -- per-tile heights would agree"

    rise = _unit_rise(entry, corner_rise)
    polygons = unit_polygons(
        entry, "sloped", tile_px, MAP_W, MAP_H, None, proj, corner_rise=corner_rise
    )
    expected = []
    for fy in range(ty0, ty1):
        for fx in range(tx0, tx1):
            ox, oy = iso_geometry.tile_screen_origin(fx, fy, 0, proj)
            expected.append(
                [
                    (ox + proj.half_w, oy - rise),
                    (ox + 2 * proj.half_w, oy - rise + proj.half_h),
                    (ox + proj.half_w, oy - rise + 2 * proj.half_h),
                    (ox, oy - rise + proj.half_h),
                ]
            )
    assert polygons == expected


# --- units_in_rect (b2.1) -----------------------------------------------


def test_units_in_rect_covers_a_small_area() -> None:
    scn = _scenario()
    index = build_index(scn)
    # The two GAIA trees at (3.5, 3.5) and (4.5, 3.5) sit on tiles (3, 3) and
    # (4, 3) -- a rect covering exactly those two tiles must return exactly
    # those two units and nothing from the rest of the fixture's population.
    found = units_in_rect(index, 3, 3, 5, 4)
    assert {(e.player_id, e.unit.reference_id) for e in found} == {
        (GAIA_PLAYER_ID, scn.unit_manager.units[GAIA_PLAYER_ID][0].reference_id),
        (GAIA_PLAYER_ID, scn.unit_manager.units[GAIA_PLAYER_ID][1].reference_id),
    }


def test_units_in_rect_dedupes_a_multi_tile_footprint() -> None:
    scn = _scenario()
    index = build_index(scn)
    building = next(e for e in index.entries if e.unit.unit_const == _BUILDING_CONST and e.player_id == 1)
    tx0, tx1, ty0, ty1 = render_units.unit_tile_bounds(building.unit, MAP_W, MAP_H)
    assert (tx1 - tx0, ty1 - ty0) == (4, 4)
    # A rect covering the whole 4x4 footprint must return the building
    # exactly once, not once per covered tile.
    found = units_in_rect(index, tx0, ty0, tx1, ty1)
    assert found.count(building) == 1


def test_units_in_rect_is_empty_outside_every_footprint() -> None:
    scn = _scenario()
    index = build_index(scn)
    assert units_in_rect(index, 0, 0, 1, 1) == []


def test_units_in_rect_respects_the_filter() -> None:
    """Filtered units are absent from build_index() entirely (settled fact
    4/hard rule in the plan: honouring the filter means querying the index,
    not the scenario), so a rect over a hidden tree's tile must not surface
    it -- there is no separate visibility flag to check here."""
    scn = _scenario()
    index = build_index(scn, UnitFilter(show_trees=False))
    found = units_in_rect(index, 3, 3, 5, 4)
    assert found == []


# --- units_in_screen_rect (GH #114) ---------------------------------------


def _footprint_anchor(entry, rise_px: int, proj) -> tuple[int, int]:
    """Where the unit's drawn footprint centre lands on screen, re-derived
    here rather than through unit_pick: bbox midpoint on a span > 1 axis,
    the stored coordinate on a span-1 axis."""
    tx0, tx1, ty0, ty1 = render_units.unit_tile_bounds(entry.unit, MAP_W, MAP_H)
    cx = (tx0 + tx1) / 2 if tx1 - tx0 > 1 else entry.unit.x
    cy = (ty0 + ty1) / 2 if ty1 - ty0 > 1 else entry.unit.y
    return iso_geometry.map_point_to_screen(cx, cy, rise_px, proj)


def _stepped_anchor(entry, elevations, proj) -> tuple[int, int]:
    return _footprint_anchor(entry, int(elevations[entry.own_y, entry.own_x]) * proj.elev_step, proj)


def _around(point, pad: int = 3) -> tuple[int, int, int, int]:
    x, y = point
    return x - pad, y - pad, x + pad, y + pad


def _old_marquee_orders(index, rect, elevations, proj) -> list[int]:
    """The pre-#114 Stepped marquee, replicated: sample the terrain tile on a
    tile_px grid across the rect, take the tiles' bounding box, and return
    every unit with a footprint tile in it."""
    left, top, right, bottom = rect
    step = proj.tile_px
    tiles = [
        tile
        for y in [*range(top, bottom, step), bottom]
        for x in [*range(left, right, step), right]
        if (tile := iso_geometry.screen_to_tile(x, y, elevations, proj)) is not None
    ]
    if not tiles:
        return []
    txs, tys = [t[0] for t in tiles], [t[1] for t in tiles]
    return [e.order for e in units_in_rect(index, min(txs), min(tys), max(txs) + 1, max(tys) + 1)]


def test_marquee_strip_below_a_base_selects_only_what_stands_in_it() -> None:
    """GH #114's screenshot case. A wide, thin strip through the stack below
    the raised base: the old tile-bbox rule's diamond reached up into the
    base and grabbed the building; the anchor rule returns only the stack."""
    scn = _scenario(elevated=True)
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    stack = [e for e in index.entries if e.player_id == 2]
    building = next(e for e in index.entries if e.unit.unit_const == _BUILDING_CONST and e.player_id == 1)
    ax, ay = _stepped_anchor(stack[0], elevations, proj)
    rect = (ax - 144, ay - 14, ax + 196, ay + 16)

    _bx, by = _stepped_anchor(building, elevations, proj)
    assert not rect[1] <= by <= rect[3], "the building's anchor must lie outside the strip"
    assert building.order in _old_marquee_orders(index, rect, elevations, proj), (
        "fixture no longer reproduces the old diamond overshoot; this test would prove nothing"
    )

    found = units_in_screen_rect(index, "stepped", *rect, elevations=elevations, proj=proj)
    assert found == stack


def test_sloped_marquee_selects_an_elevated_unit_where_it_is_drawn() -> None:
    scn = _scenario(ramped=True)
    index = build_index(scn)
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    entry = next(e for e in index.entries if e.player_id == 4)
    rise = _unit_rise(entry, corner_rise)
    assert rise > 6, "the unit must stand visibly above its ground tile or this proves nothing"

    raised = _around(_footprint_anchor(entry, rise, proj))
    ground = _around(_footprint_anchor(entry, 0, proj))
    kwargs = {"proj": proj, "corner_rise": corner_rise}
    assert units_in_screen_rect(index, "sloped", *raised, **kwargs) == [entry]
    assert units_in_screen_rect(index, "sloped", *ground, **kwargs) == []


def test_marquee_selects_a_building_by_its_footprint_centre_not_a_corner() -> None:
    scn = _stack_scenario((10.5, 10.5, _BUILDING_CONST))
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    (building,) = index.entries
    tx0, _tx1, ty0, _ty1 = render_units.unit_tile_bounds(building.unit, MAP_W, MAP_H)
    corner = iso_geometry.map_point_to_screen(tx0 + 0.5, ty0 + 0.5, 0, proj)
    kwargs = {"elevations": elevations, "proj": proj}
    assert units_in_screen_rect(index, "stepped", *_around(corner), **kwargs) == []
    centre = _stepped_anchor(building, elevations, proj)
    assert units_in_screen_rect(index, "stepped", *_around(centre), **kwargs) == [building]


def test_marquee_selects_an_off_centre_unit_by_its_real_position() -> None:
    scn = _stack_scenario((6.9, 6.5, _PLAIN_CONST))
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    (entry,) = index.entries
    kwargs = {"elevations": elevations, "proj": proj}
    tile_centre = iso_geometry.map_point_to_screen(6.5, 6.5, 0, proj)
    real = iso_geometry.map_point_to_screen(6.9, 6.5, 0, proj)
    assert units_in_screen_rect(index, "stepped", *_around(tile_centre), **kwargs) == []
    assert units_in_screen_rect(index, "stepped", *_around(real), **kwargs) == [entry]


def test_marquee_over_a_stack_returns_every_member() -> None:
    scn = _scenario()
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    stack = [e for e in index.entries if e.player_id == 2]
    assert len(stack) == 2
    rect = _around(_stepped_anchor(stack[0], elevations, proj))
    assert units_in_screen_rect(index, "stepped", *rect, elevations=elevations, proj=proj) == stack


def test_marquee_whole_canvas_returns_every_entry_in_order() -> None:
    scn = _scenario(elevated=True)
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    rect = (0, 0, proj.canvas_w, proj.canvas_h)
    assert units_in_screen_rect(index, "stepped", *rect, elevations=elevations, proj=proj) == index.entries


def test_screen_rect_marquee_never_returns_a_filtered_unit() -> None:
    scn = _scenario()
    elevations, proj = render_iso.elevations_and_proj(scn)
    shown = build_index(scn)
    tree = next(e for e in shown.entries if e.unit.unit_const == _TREE_CONST)
    rect = _around(_stepped_anchor(tree, elevations, proj))
    kwargs = {"elevations": elevations, "proj": proj}
    assert units_in_screen_rect(shown, "stepped", *rect, **kwargs) == [tree]
    hidden = build_index(scn, UnitFilter(show_trees=False))
    assert units_in_screen_rect(hidden, "stepped", *rect, **kwargs) == []


def _dense_scenario(base: FakeScenario, count: int = 600) -> FakeScenario:
    """`base`'s terrain with `count` random units on top: more entries than
    most rects' tile bbox has tiles, so the by_tile path actually runs."""
    rng = np.random.default_rng(RNG_SEED)
    consts = [_PLAIN_CONST, _TREE_CONST, _BUILDING_CONST, _GATE_CONST]
    units_by_player = [[] for _ in range(9)]
    units_by_player[3] = [
        SyntheticUnit(
            x=round(float(rng.uniform(0, MAP_W)), 1),
            y=round(float(rng.uniform(0, MAP_H)), 1),
            unit_const=consts[int(rng.integers(len(consts)))],
            reference_id=i + 1,
        )
        for i in range(count)
    ]
    return FakeScenario(MAP_W, MAP_H, list(base.map_manager.terrain), units_by_player)


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_screen_rect_prefilters_agree_with_a_plain_anchor_scan(style: str) -> None:
    """The by_tile and rise-band prefilters must be pure optimisations: an
    under-enumeration would silently read as "nothing there". Random rects,
    thin strips, partly off-canvas ones and small ones, against a scan that
    anchor-tests every entry."""
    scn = _dense_scenario(_scenario(elevated=style == "stepped", ramped=style == "sloped"))
    if style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scn)
        kwargs = {"elevations": elevations, "proj": proj}
    else:
        _elevations, corner_rise, proj = _sloped_geometry(scn)
        kwargs = {"corner_rise": corner_rise, "proj": proj}
    index = build_index(scn)
    anchors = []
    for entry in index.entries:
        if style == "stepped":
            anchors.append(_stepped_anchor(entry, elevations, proj))
        else:
            anchors.append(_footprint_anchor(entry, _unit_rise(entry, corner_rise), proj))

    rng = np.random.default_rng(RNG_SEED)
    hits = 0
    for i in range(600):
        if i % 3 == 0:
            # Tight rects near a real anchor, so the positive case is sampled too.
            ax, ay = anchors[int(rng.integers(len(anchors)))]
            left, top = ax - int(rng.integers(0, 40)), ay - int(rng.integers(0, 40))
            w, h = int(rng.integers(0, 80)), int(rng.integers(0, 80))
        else:
            left = int(rng.integers(-200, proj.canvas_w))
            top = int(rng.integers(-200, proj.canvas_h))
            w = int(rng.integers(0, proj.canvas_w))
            h = int(rng.integers(0, 12)) if i % 3 == 1 else int(rng.integers(0, proj.canvas_h))
        right, bottom = left + w, top + h
        expected = [
            e for e, (ax, ay) in zip(index.entries, anchors, strict=True) if left <= ax <= right and top <= ay <= bottom
        ]
        got = units_in_screen_rect(index, style, left, top, right, bottom, **kwargs)
        assert got == expected, f"rect {(left, top, right, bottom)}"
        hits += bool(expected)
    assert hits > 100, "too few non-empty rects sampled for this to prove anything"
    # Degenerate rects exactly on each anchor: the closed edges, and the
    # rounding margin a unit on a tile boundary (x = n.0) needs.
    for entry, (ax, ay) in zip(index.entries, anchors, strict=True):
        assert entry in units_in_screen_rect(index, style, ax, ay, ax, ay, **kwargs)


def test_screen_rect_marquee_skips_an_entry_moved_off_map() -> None:
    """patch_index_for_move keeps the entry of a unit moved off-map; the
    whole-canvas scan must skip it rather than index past the height field."""
    scn = _stack_scenario((10.5, 10.5, _BUILDING_CONST), (6.5, 6.5, _PLAIN_CONST))
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    building, plain = index.entries
    for entry in (building, plain):
        old_bounds = render_units.unit_tile_bounds(entry.unit, MAP_W, MAP_H)
        entry.unit.x = entry.unit.y = MAP_W + 5.5
        unit_pick.patch_index_for_move(scn, index, entry.player_id, entry.unit, old_bounds)
    rect = (0, 0, proj.canvas_w, proj.canvas_h)
    assert units_in_screen_rect(index, "stepped", *rect, elevations=elevations, proj=proj) == []


@pytest.mark.parametrize("style", ["flat", "hexagonal"])
def test_screen_rect_marquee_rejects_other_styles(style: str) -> None:
    index = build_index(_scenario())
    with pytest.raises(ValueError):
        units_in_screen_rect(index, style, 0, 0, 100, 100)


def test_screen_rect_marquee_is_empty_without_its_height_field() -> None:
    scn = _scenario()
    index = build_index(scn)
    elevations, proj = render_iso.elevations_and_proj(scn)
    _elev, corner_rise, sloped_proj = _sloped_geometry(scn)
    rect = (0, 0, proj.canvas_w, proj.canvas_h)
    assert units_in_screen_rect(index, "stepped", *rect, proj=proj) == []
    assert units_in_screen_rect(index, "stepped", *rect, elevations=elevations) == []
    # Stepped's arguments are the wrong height field for Sloped.
    assert units_in_screen_rect(index, "sloped", *rect, elevations=elevations, proj=sloped_proj) == []
    assert units_in_screen_rect(index, "sloped", *rect, corner_rise=corner_rise) == []


# --- Part 2: diagonal gates' sparse footprint ---------------------------

# The "e gate" shape (see tools/gen_unit_render_data.py's building_tiles
# docs): local offsets #.../.##./.##./...# inside the 4x4 bbox.
_GATE_CONST = next(
    uid for uid, offs in BUILDING_TILE_OFFSETS.items() if offs == frozenset({(0, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 3)})
)
# The other of the two sparse shapes (tests/test_unit_footprints.py's
# _N_GATE_SHAPE) -- no pick test touched this one before the 2026-09-08
# automation pass; every gap-tile check below runs it alongside _GATE_CONST.
_N_GATE_CONST = next(
    uid for uid, offs in BUILDING_TILE_OFFSETS.items() if offs == frozenset({(0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (3, 0)})
)
# Own tile at integer coords, so bbox is exactly tiles 8..11 on both axes
# (own-tile invariant: local offset (2, 2) always).
_GATE_X = _GATE_Y = 10.0
_GATE_BBOX0 = 8
# Local offset (2, 2) -> absolute (10, 10): the one occupied tile common to
# BOTH sparse shapes, so a single hit-check tile covers either const.
_GATE_OCCUPIED_TILE = (10, 10)
# (0, 3) -> absolute (8, 11): a real bbox tile the E shape does NOT occupy,
# kept as its own constant for the two non-parametrized tests below that only
# need one representative gap tile.
_GATE_GAP_TILE = (_GATE_BBOX0, _GATE_BBOX0 + 3)
# Every one of the 4x4 bbox's 10 gap tiles (16 - the 6-tile shape), derived
# rather than hardcoded -- the gate-orientation-cycling checklist's own step
# 7 text said "two", which was wrong.
_GATE_GAP_CASES = [
    (const, (_GATE_BBOX0 + i, _GATE_BBOX0 + j))
    for const in (_GATE_CONST, _N_GATE_CONST)
    for i in range(4)
    for j in range(4)
    if (i, j) not in BUILDING_TILE_OFFSETS[const]
]


def _gate_scenario(unit_const: int = _GATE_CONST) -> FakeScenario:
    tiles = [SyntheticTile(x=x, y=y, elevation=0) for y in range(MAP_W) for x in range(MAP_W)]
    units_by_player = [[] for _ in range(9)]
    units_by_player[1] = [SyntheticUnit(x=_GATE_X, y=_GATE_Y, unit_const=unit_const, reference_id=1)]
    return FakeScenario(MAP_W, MAP_W, tiles, units_by_player)


def _tile_center(tx: int, ty: int, proj) -> tuple[int, int]:
    ox, oy = iso_geometry.tile_screen_origin(tx, ty, 0, proj)
    return ox + proj.half_w, oy + proj.half_h


def test_a_diagonal_gate_occupies_exactly_6_bbox_tiles() -> None:
    scn = _gate_scenario()
    gate = scn.unit_manager.units[1][0]
    bounds = render_units.unit_tile_bounds(gate, MAP_W, MAP_W)
    assert bounds == (_GATE_BBOX0, _GATE_BBOX0 + 4, _GATE_BBOX0, _GATE_BBOX0 + 4)
    tiles = render_units.unit_occupied_tiles(gate, MAP_W, MAP_W)
    assert len(tiles) == 6
    assert _GATE_OCCUPIED_TILE in tiles
    assert _GATE_GAP_TILE not in tiles


def test_flat_pick_and_draw_still_treat_a_gate_as_its_full_rect() -> None:
    """The Flat carve-out: bucketing, drawing, and picking all stay the
    unmodified 4x4 rect for Flat, on purpose -- Part 2's sparsity is
    Stepped/Sloped-only. A click on the "gap" tile (8, 11), which the gate
    does NOT occupy per Part 2, must still hit it in Flat, matching
    _draw_unit()'s still-unmodified full-rect paint."""
    scn = _gate_scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    gx, gy = _GATE_GAP_TILE
    sx, sy = gx * tile_px + tile_px // 2, gy * tile_px + tile_px // 2
    got = pick_unit(index, "flat", sx, sy, tile_px, MAP_W, MAP_W)
    assert got is not None and got.unit.unit_const == _GATE_CONST


def test_exactly_ten_gap_tiles_per_shape() -> None:
    """The 4x4 bbox minus the 6-tile shape is 10 tiles, not the "two" the
    gate-orientation-cycling checklist's own step 7 used to say."""
    assert sum(1 for const, _ in _GATE_GAP_CASES if const == _GATE_CONST) == 10
    assert sum(1 for const, _ in _GATE_GAP_CASES if const == _N_GATE_CONST) == 10


@pytest.mark.parametrize("unit_const, gap_tile", _GATE_GAP_CASES)
def test_stepped_pick_hits_an_occupied_tile_and_misses_a_gap_tile(unit_const, gap_tile) -> None:
    scn = _gate_scenario(unit_const)
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)

    ox, oy = _tile_center(*_GATE_OCCUPIED_TILE, proj)
    hit = pick_unit(index, "stepped", ox, oy, tile_px, MAP_W, MAP_W, elevations, proj)
    assert hit is not None and hit.unit.unit_const == unit_const

    gx, gy = _tile_center(*gap_tile, proj)
    miss = pick_unit(index, "stepped", gx, gy, tile_px, MAP_W, MAP_W, elevations, proj)
    assert miss is None, (unit_const, gap_tile)


@pytest.mark.parametrize("unit_const, gap_tile", _GATE_GAP_CASES)
def test_sloped_pick_hits_an_occupied_tile_and_misses_a_gap_tile(unit_const, gap_tile) -> None:
    scn = _gate_scenario(unit_const)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)

    ox, oy = _tile_center(*_GATE_OCCUPIED_TILE, proj)
    hit = pick_unit(
        index, "sloped", ox, oy, tile_px, MAP_W, MAP_W, None, proj, corner_rise=corner_rise
    )
    assert hit is not None and hit.unit.unit_const == unit_const

    gx, gy = _tile_center(*gap_tile, proj)
    miss = pick_unit(
        index, "sloped", gx, gy, tile_px, MAP_W, MAP_W, None, proj, corner_rise=corner_rise
    )
    assert miss is None, (unit_const, gap_tile)


def test_stepped_unit_polygons_only_covers_the_occupied_set() -> None:
    scn = _gate_scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    entry = index.entries[0]

    polygons = unit_polygons(entry, "stepped", tile_px, MAP_W, MAP_W, elevations=elevations, proj=proj)
    assert len(polygons) == 6

    occupied = set(render_units.unit_occupied_tiles(entry.unit, MAP_W, MAP_W))
    expected_centers = {_tile_center(tx, ty, proj) for tx, ty in occupied}
    got_centers = set()
    for poly in polygons:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        got_centers.add((round(sum(xs) / 4), round(sum(ys) / 4)))
    assert got_centers == expected_centers


@pytest.mark.parametrize("unit_const", [_GATE_CONST, _N_GATE_CONST])
def test_sloped_unit_polygons_only_covers_the_occupied_set(unit_const) -> None:
    """The Sloped twin of the Stepped check above (GH #86's gate step): one
    diamond per occupied tile, none on the 10 gap tiles."""
    scn = _gate_scenario(unit_const)
    index = build_index(scn)
    tile_px = _tile_px()
    _elevations, corner_rise, proj = _sloped_geometry(scn)
    entry = index.entries[0]

    polygons = unit_polygons(entry, "sloped", tile_px, MAP_W, MAP_W, None, proj, corner_rise=corner_rise)
    assert len(polygons) == 6

    occupied = set(render_units.unit_occupied_tiles(entry.unit, MAP_W, MAP_W))
    # Flat ground, so the unit's rise is 0 and each diamond centres on its tile.
    expected_centers = {_tile_center(tx, ty, proj) for tx, ty in occupied}
    got_centers = set()
    for poly in polygons:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        got_centers.add((round(sum(xs) / 4), round(sum(ys) / 4)))
    assert got_centers == expected_centers


def test_flat_unit_polygons_still_covers_the_full_rect() -> None:
    scn = _gate_scenario()
    index = build_index(scn)
    tile_px = _tile_px()
    entry = index.entries[0]
    polygons = unit_polygons(entry, "flat", tile_px, MAP_W, MAP_W)
    assert len(polygons) == 1  # one axis-aligned rect, not per-tile diamonds
    x0, y0 = _GATE_BBOX0 * tile_px, _GATE_BBOX0 * tile_px
    x1, y1 = (_GATE_BBOX0 + 4) * tile_px, (_GATE_BBOX0 + 4) * tile_px
    assert polygons == [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]


# --- stacked units --------------------------------------------------------


def _stack_scenario(*placements) -> FakeScenario:
    """One player's units, in paint order, from (x, y, unit_const) triples;
    reference_id is the 1-based position."""
    tiles = [SyntheticTile(x=x, y=y, elevation=0) for y in range(MAP_H) for x in range(MAP_W)]
    units_by_player = [[] for _ in range(9)]
    units_by_player[1] = [
        SyntheticUnit(x=x, y=y, unit_const=const, reference_id=i + 1) for i, (x, y, const) in enumerate(placements)
    ]
    return FakeScenario(MAP_W, MAP_H, tiles, units_by_player)


def _group_refs(groups, tile) -> list[int]:
    return [e.unit.reference_id for e in groups[tile]]


def test_two_units_at_an_identical_point_are_a_stack_listed_top_first() -> None:
    groups = stack_groups(build_index(_stack_scenario((6.5, 6.5, _PLAIN_CONST), (6.5, 6.5, _PLAIN_CONST))))
    assert list(groups) == [(6, 6)]
    assert _group_refs(groups, (6, 6)) == [2, 1]


def test_two_units_on_one_tile_at_different_sub_tile_points_are_not_stacked() -> None:
    assert stack_groups(build_index(_stack_scenario((6.25, 6.25, _PLAIN_CONST), (6.75, 6.75, _PLAIN_CONST)))) == {}


def test_a_unit_under_a_building_is_stacked_and_one_over_it_is_not() -> None:
    under = stack_groups(build_index(_stack_scenario((9.5, 9.5, _PLAIN_CONST), (10.5, 10.5, _BUILDING_CONST))))
    assert _group_refs(under, (9, 9)) == [2, 1]
    over = stack_groups(build_index(_stack_scenario((10.5, 10.5, _BUILDING_CONST), (9.5, 9.5, _PLAIN_CONST))))
    assert over == {}


@pytest.mark.parametrize(
    ("point", "hidden"),
    [((9.9, 10.5), True), ((9.1, 10.5), False), ((10.5, 9.2), False), ((12.9, 12.9), False), ((12.5, 12.5), True)],
)
def test_task051_an_off_centre_unit_whose_mark_leans_past_the_slab_is_not_hidden(point, hidden) -> None:
    """The 4x4 covers tiles 9..12; a mark leaning into tile 8 or 13 shows past its edge."""
    groups = stack_groups(build_index(_stack_scenario((*point, _PLAIN_CONST), (10.5, 10.5, _BUILDING_CONST))))
    assert bool(groups) is hidden, groups


_BLOCKER_1X3 = 2423


@pytest.mark.parametrize("style", ["flat", "stepped"])
def test_picking_a_1x3_blockers_side_tile_selects_it(style) -> None:
    """GH #121: the blocker's span reaches pick, so its end tiles are its own."""
    scn = _stack_scenario((3.5, 9.5, _BLOCKER_1X3))
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    for ty in (8, 10):
        if style == "flat":
            sx, sy = 3 * tile_px + tile_px // 2, ty * tile_px + tile_px // 2
        else:
            sx, sy = _tile_center(3, ty, proj)
        entry = pick_unit(index, style, sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
        assert entry is not None and entry.unit.unit_const == _BLOCKER_1X3, (style, ty)


def test_a_1x1_unit_under_a_blockers_side_tile_is_hidden() -> None:
    """The named side effect of the span: _hides() now treats a blocker as a
    multi-tile slab over a 1x1 unit it was placed after."""
    under = stack_groups(build_index(_stack_scenario((3.5, 8.5, _PLAIN_CONST), (3.5, 9.5, _BLOCKER_1X3))))
    assert _group_refs(under, (3, 8)) == [2, 1]
    over = stack_groups(build_index(_stack_scenario((3.5, 9.5, _BLOCKER_1X3), (3.5, 8.5, _PLAIN_CONST))))
    assert over == {}


def test_a_building_carrying_three_stacks_yields_three_separate_groups() -> None:
    scn = _stack_scenario(
        (9.5, 9.5, _PLAIN_CONST), (10.5, 11.5, _PLAIN_CONST), (12.5, 12.5, _PLAIN_CONST), (10.5, 10.5, _BUILDING_CONST)
    )
    groups = stack_groups(build_index(scn))
    assert sorted(groups) == [(9, 9), (10, 11), (12, 12)]
    assert all(len(members) == 2 for members in groups.values())


def test_a_filtered_out_unit_is_in_no_group() -> None:
    scn = _stack_scenario((6.5, 6.5, _PLAIN_CONST), (6.5, 6.5, _PLAIN_CONST))
    assert stack_groups(build_index(scn, UnitFilter(players=frozenset({2})))) == {}


@pytest.mark.parametrize("gate_const", [_GATE_CONST, _N_GATE_CONST])
def test_a_unit_on_a_diagonal_gate_gap_tile_is_not_a_phantom_stack(gate_const) -> None:
    gap = next(
        (_GATE_BBOX0 + i, _GATE_BBOX0 + j) for i in range(4) for j in range(4) if (i, j) not in BUILDING_TILE_OFFSETS[gate_const]
    )
    scn = _stack_scenario((gap[0] + 0.5, gap[1] + 0.5, _PLAIN_CONST), (_GATE_X, _GATE_Y, gate_const))
    assert stack_groups(build_index(scn)) == {}


def test_identical_buildings_stack_and_a_merely_overlapping_neighbour_is_excluded() -> None:
    scn = _stack_scenario(
        (10.5, 10.5, _BUILDING_CONST), (10.5, 10.5, _BUILDING_CONST), (12.5, 10.5, _BUILDING_CONST)
    )
    groups = stack_groups(build_index(scn))
    own = (10, 10)
    assert list(groups) == [own]
    # Unit 3 overlaps tile (10, 10)'s bucket but coincides with nothing.
    assert _group_refs(groups, own) == [2, 1]


def test_hidden_count_is_not_member_count_minus_one() -> None:
    scn = _stack_scenario((9.5, 9.5, _PLAIN_CONST), (10.5, 10.5, _BUILDING_CONST), (10.5, 9.5, _BUILDING_CONST))
    (members, hidden), = stack_scan(build_index(scn)).values()
    assert (len(members), hidden) == (3, 1)


# GH #193: passable eye candy never stacks; obstacles still do.
_GRASS_CONST = 301  # Grass Patch Green
_ROCK_CONST = 623  # Rock 1


def test_the_stack_test_consts_are_what_they_say() -> None:
    assert _GRASS_CONST in unit_kind.passable_eye_candy_consts()
    assert _ROCK_CONST in unit_kind.obstacle_consts()
    assert _PLAIN_CONST not in unit_kind.eye_candy_consts()
    for const in (_GRASS_CONST, _ROCK_CONST):
        assert tile_span(const, render_units.NON_BUILDING_SPAN) == (1, 1)


def test_grass_under_a_building_is_not_a_stack() -> None:
    scn = _stack_scenario((9.5, 9.5, _GRASS_CONST), (11.5, 11.5, _GRASS_CONST), (10.5, 10.5, _BUILDING_CONST))
    assert stack_groups(build_index(scn)) == {}


def test_a_unit_on_two_stacked_grass_tufts_is_not_a_stack() -> None:
    scn = _stack_scenario((6.5, 6.5, _GRASS_CONST), (6.5, 6.5, _GRASS_CONST), (6.5, 6.5, _PLAIN_CONST))
    assert stack_groups(build_index(scn)) == {}


def test_a_unit_on_grass_at_one_point_is_not_a_stack() -> None:
    assert stack_groups(build_index(_stack_scenario((6.5, 6.5, _GRASS_CONST), (6.5, 6.5, _PLAIN_CONST)))) == {}


def test_grass_painted_over_a_unit_at_one_point_still_stacks() -> None:
    """The tuft would otherwise win every click and the unit could not be reached."""
    groups = stack_groups(build_index(_stack_scenario((6.5, 6.5, _PLAIN_CONST), (6.5, 6.5, _GRASS_CONST))))
    assert _group_refs(groups, (6, 6)) == [2, 1]
    picked = groups[(6, 6)][0]
    assert stack_cycle_step(groups[(6, 6)], picked, 0)[0].unit.reference_id == 1


def test_grass_beside_a_unit_under_a_building_is_left_out_of_the_stack() -> None:
    scn = _stack_scenario((9.5, 9.5, _GRASS_CONST), (9.5, 9.5, _PLAIN_CONST), (10.5, 10.5, _BUILDING_CONST))
    (members, hidden), = stack_scan(build_index(scn)).values()
    assert [e.unit.reference_id for e in members] == [3, 2]
    assert hidden == 1


def test_a_rock_under_a_building_still_stacks() -> None:
    groups = stack_groups(build_index(_stack_scenario((9.5, 9.5, _ROCK_CONST), (10.5, 10.5, _BUILDING_CONST))))
    assert _group_refs(groups, (9, 9)) == [2, 1]


@pytest.mark.parametrize("style", ["flat", "stepped"])
def test_pick_unit_cover_returns_pick_units_winner_and_its_covering_tile(style) -> None:
    scn = _stack_scenario((9.5, 9.5, _PLAIN_CONST), (10.5, 10.5, _BUILDING_CONST))
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    if style == "flat":
        sx, sy = 9 * tile_px + tile_px // 2, 9 * tile_px + tile_px // 2
    else:
        sx, sy = _tile_center(9, 9, proj)
    args = (index, style, sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
    entry, cover = unit_pick.pick_unit_cover(*args)
    assert entry is pick_unit(*args)
    assert entry.unit.reference_id == 2
    assert cover == (9, 9)


def _appended_cross_owner_index():
    """A player-1 and a player-2 unit at one point, then a second player-1
    unit appended the way Place does: list end, then patch_index_for_add."""
    tiles = [SyntheticTile(x=x, y=y, elevation=0) for y in range(MAP_H) for x in range(MAP_W)]
    units_by_player = [[] for _ in range(9)]
    units_by_player[1] = [SyntheticUnit(x=6.5, y=6.5, unit_const=_PLAIN_CONST, reference_id=1)]
    units_by_player[2] = [SyntheticUnit(x=6.5, y=6.5, unit_const=_PLAIN_CONST, reference_id=2)]
    scn = FakeScenario(MAP_W, MAP_H, tiles, units_by_player)
    index = build_index(scn)
    added = SyntheticUnit(x=6.5, y=6.5, unit_const=_PLAIN_CONST, reference_id=3)
    scn.unit_manager.units[1].append(added)
    unit_pick.patch_index_for_add(scn, index, 1, added)
    return scn, index


@pytest.mark.parametrize("style", ["flat", "stepped", "sloped"])
def test_an_appended_unit_does_not_outrank_a_later_players_unit(style) -> None:
    """TASK-004: the append's `order` is last, but a rebuild paints it inside
    player 1's block, under player 2's unit, and pick must agree."""
    scn, index = _appended_cross_owner_index()
    assert [e.unit.reference_id for e in index.entries] == [1, 2, 3]  # else no drift to cover
    tile_px = _tile_px()
    if style == "flat":
        sx, sy = 6 * tile_px + tile_px // 2, 6 * tile_px + tile_px // 2
        entry = pick_unit(index, style, sx, sy, tile_px, MAP_W, MAP_H)
    elif style == "stepped":
        elevations, proj = render_iso.elevations_and_proj(scn)
        sx, sy = _tile_center(6, 6, proj)
        entry = pick_unit(index, style, sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
    else:
        _elevations, corner_rise, proj = _sloped_geometry(scn)
        sx, sy = _tile_center(6, 6, proj)
        entry = pick_unit(
            index, style, sx, sy, tile_px, MAP_W, MAP_H, None, proj, corner_rise=corner_rise, terrain_tile=(6, 6)
        )
    assert entry is not None and (entry.player_id, entry.unit.reference_id) == (2, 2)


def test_an_appended_units_stack_is_ordered_like_a_rebuild() -> None:
    scn, index = _appended_cross_owner_index()
    keys = [(e.player_id, e.unit.reference_id) for e in stack_groups(index)[(6, 6)]]
    assert keys == [(e.player_id, e.unit.reference_id) for e in stack_groups(build_index(scn))[(6, 6)]]
    assert keys == [(2, 2), (1, 3), (1, 1)]


def test_an_appended_slab_does_not_hide_a_later_players_unit() -> None:
    """A rebuild paints player 1's new building before player 2's 1x1 unit
    under it, so the unit stays visible and there is no stack."""
    tiles = [SyntheticTile(x=x, y=y, elevation=0) for y in range(MAP_H) for x in range(MAP_W)]
    units_by_player = [[] for _ in range(9)]
    units_by_player[2] = [SyntheticUnit(x=9.5, y=9.5, unit_const=_PLAIN_CONST, reference_id=1)]
    scn = FakeScenario(MAP_W, MAP_H, tiles, units_by_player)
    index = build_index(scn)
    slab = SyntheticUnit(x=10.5, y=10.5, unit_const=_BUILDING_CONST, reference_id=2)
    scn.unit_manager.units[1].append(slab)
    unit_pick.patch_index_for_add(scn, index, 1, slab)
    assert stack_groups(build_index(scn)) == {}
    assert stack_groups(index) == {}


# Per file, (groups, hidden units), re-measured rather than trusted. Summed over
# the full corpus: 830 groups / 1151 hidden = the sizing plan's 826 / 1147 plus
# its 5 duplicate-building cases, which that plan counted separately, less the
# 2 old-allies groups GH #121 dissolved (a 1x1 unit on a now 3x1 blocker's point),
# plus the 1 El Cid 4 group GH #178's 2x2 fish made (a Shore Fish under a Perch),
# plus the 51 groups TASK-134's doodad footprints made (a 1x1 unit under a later
# mountain or ruin; +4 more in 8tp3w9j, which this table does not list), less the
# 219 groups / 260 hidden GH #193 dropped over these files (passable eye candy is
# never a hidden member). Comments give each row before GH #193.
_STACKS_PER_FILE = {
    "0_June_Event_Scenario.aoe2scenario": (13, 13),  # (14, 14)
    "2_Joan_coop_1_v0_13.aoe2scenario": (7, 7),  # (13, 14)
    "2_Joan_coop_2_v0_15.aoe2scenario": (6, 6),  # (8, 8)
    "2_Joan_coop_3_v0_14.aoe2scenario": (1, 1),  # (5, 5)
    "2_Joan_coop_4_v0_13.aoe2scenario": (3, 3),
    "2_Joan_coop_5_v0_13.aoe2scenario": (14, 15),  # (38, 44); (15, 16) before TASK-051
    "2_Joan_coop_6_v0_14.aoe2scenario": (12, 15),  # (21, 25)
    "C2_ElCid_coop_1_v0_16.aoe2scenario": (85, 86),  # (90, 92); (88, 89) before TASK-051
    "C2_ElCid_coop_2_v0_13.aoe2scenario": (20, 20),  # (21, 21); (19, 19) before TASK-134's doodad spans
    "C2_ElCid_coop_3_v0_12.aoe2scenario": (7, 7),  # (14, 26); (9, 10) before TASK-051
    "C2_ElCid_coop_4_v0_13.aoe2scenario": (47, 47),  # (54, 54); (53, 53) before GH #178's 2x2 Perch at (60, 4)
    "C2_ElCid_coop_5_v0_14.aoe2scenario": (8, 8),  # (18, 18)
    "C2_ElCid_coop_6_v0_13.aoe2scenario": (5, 5),  # (17, 21)
    "F7_2_Dos Pilas (648).aoe2scenario": (78, 88),  # (92, 103); (91, 102) before TASK-134, (80, 90) before TASK-051
    "F7_3_York (865).aoe2scenario": (71, 78),  # (85, 93); (74, 81) before TASK-051
    "R4_LeLoi_4.aoe2scenario": (130, 354),  # (201, 441); (162, 402) before TASK-134, (131, 355) before TASK-051
    "atilla_1_scn_resaved.aoe2scenario": (54, 67),  # (83, 96); (82, 95) before TASK-134
    "blank_map.aoe2scenario": (0, 0),
    # (104, 124); (98, 118) before GH #121, (96, 116) before TASK-134. Two of
    # its stacks are grass painted over a unit at its exact point. (89, 109) before TASK-051.
    "old-allies-final-v2.aoe2scenario": (86, 102),
    "ring75_v0_scx_resaved.aoe2scenario": (0, 0),
}


def test_the_per_file_stack_table_sums_to_the_sizing_measurement() -> None:
    assert sum(g for g, _h in _STACKS_PER_FILE.values()) == 826 + 5 - 2 + 1 + 51 - 219 - 15
    assert sum(h for _g, h in _STACKS_PER_FILE.values()) == 1147 + 5 - 2 + 1 + 51 - 260 - 20


@pytest.mark.corpus
def test_stack_groups_match_the_measured_corpus_counts(corpus_files) -> None:
    measured = {}
    for path in corpus_files:
        if path.name not in _STACKS_PER_FILE:
            continue
        groups = stack_scan(build_index(load_map_and_units(path)))
        measured[path.name] = (len(groups), sum(hidden for _members, hidden in groups.values()))
    assert measured, "no corpus file from the measured table is present"
    assert measured == {name: _STACKS_PER_FILE[name] for name in measured}


# --- GH #143: merge_footprint_polygons ---------------------------------------


def _shoelace(polygon) -> float:
    return abs(
        sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1], strict=True))
    ) / 2


def _one_unit_entry(unit_const: int, x: float, y: float, map_w: int = MAP_W, map_h: int = MAP_H):
    tiles = [SyntheticTile(x=tx, y=ty, elevation=0) for ty in range(map_h) for tx in range(map_w)]
    units_by_player = [[] for _ in range(9)]
    units_by_player[1] = [SyntheticUnit(x=x, y=y, unit_const=unit_const, reference_id=1)]
    scn = FakeScenario(map_w, map_h, tiles, units_by_player)
    return scn, build_index(scn).entries[0]


def _stepped_polygons(unit_const: int, x: float, y: float):
    scn, entry = _one_unit_entry(unit_const, x, y)
    elevations, proj = render_iso.elevations_and_proj(scn)
    return unit_polygons(entry, "stepped", _tile_px(), MAP_W, MAP_H, elevations=elevations, proj=proj)


def _assert_one_ring_tracing(merged, polygons) -> None:
    """One ring, built only from input vertices, enclosing exactly the tiles' area."""
    assert len(merged) == 1, f"{len(merged)} rings"
    (ring,) = merged
    inputs = {point for polygon in polygons for point in polygon}
    assert set(ring) <= inputs
    assert len(set(ring)) == len(ring)
    assert _shoelace(ring) == pytest.approx(sum(_shoelace(p) for p in polygons))


def test_merge_passes_a_single_polygon_through() -> None:
    polygon = [[(0, 0), (4, 0), (4, 4), (0, 4)]]
    assert unit_pick.merge_footprint_polygons(polygon) == polygon


def test_merge_turns_a_2x2_stepped_building_into_its_4_corners() -> None:
    house = 70
    assert BUILDING_TILE_SPANS[house] == (2, 2)
    polygons = _stepped_polygons(house, 10.0, 10.0)
    assert len(polygons) == 4
    merged = unit_pick.merge_footprint_polygons(polygons)
    _assert_one_ring_tracing(merged, polygons)
    points = [p for polygon in polygons for p in polygon]
    corners = {
        min(points, key=lambda p: p[1]),
        max(points, key=lambda p: p[0]),
        max(points, key=lambda p: p[1]),
        min(points, key=lambda p: p[0]),
    }
    assert set(merged[0]) == corners


_BLOCKER_3X1 = 2424


def test_merge_turns_a_3x1_blocker_into_one_ring() -> None:
    assert tile_span(_BLOCKER_3X1, render_units.NON_BUILDING_SPAN) == (3, 1)
    polygons = _stepped_polygons(_BLOCKER_3X1, 10.5, 10.5)
    assert len(polygons) == 3
    merged = unit_pick.merge_footprint_polygons(polygons)
    _assert_one_ring_tracing(merged, polygons)
    assert len(merged[0]) == 4


_DORADO = 455
_WHALE = 2625


def test_a_dorados_flat_outline_is_2x2_centred_on_its_whole_coordinate() -> None:
    """GH #178: fish outlined a 1-tile square, where the in-game box is about 2x2."""
    _scn, entry = _one_unit_entry(_DORADO, 10.0, 10.0)
    tp = _tile_px()
    assert unit_polygons(entry, "flat", tp, MAP_W, MAP_H) == [
        [(9 * tp, 9 * tp), (11 * tp, 9 * tp), (11 * tp, 11 * tp), (9 * tp, 11 * tp)]
    ]


@pytest.mark.parametrize(("const", "x", "span"), [(_DORADO, 10.0, 2), (_WHALE, 10.5, 3)])
def test_a_deep_fishs_stepped_outline_is_one_ring_centred_on_the_fish(const, x, span) -> None:
    polygons = _stepped_polygons(const, x, x)
    assert len(polygons) == span * span
    merged = unit_pick.merge_footprint_polygons(polygons)
    _assert_one_ring_tracing(merged, polygons)
    scn, _entry = _one_unit_entry(const, x, x)
    _elevations, proj = render_iso.elevations_and_proj(scn)
    centre = iso_geometry.map_point_to_screen(x, x, 0, proj)
    xs = [p[0] for p in merged[0]]
    ys = [p[1] for p in merged[0]]
    assert ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2) == pytest.approx(centre, abs=1)
    assert (max(xs) - min(xs)) == pytest.approx(2 * proj.half_w * span)


_MNTN3 = 744  # 6x6 (TASK-134)


@pytest.mark.parametrize("style", ["flat", "stepped"])
def test_picking_a_mountains_outer_tile_selects_it(style) -> None:
    """TASK-134: a mountain read as 1x1, so only its centre tile picked it."""
    scn = _stack_scenario((10.0, 10.0, _MNTN3))
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    for tx, ty in ((7, 7), (12, 12), (7, 12), (12, 7)):
        if style == "flat":
            sx, sy = tx * tile_px + tile_px // 2, ty * tile_px + tile_px // 2
        else:
            sx, sy = _tile_center(tx, ty, proj)
        entry = pick_unit(index, style, sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
        assert entry is not None and entry.unit.unit_const == _MNTN3, (style, tx, ty)


def test_a_mountains_outline_is_6x6() -> None:
    _scn, entry = _one_unit_entry(_MNTN3, 10.0, 10.0)
    tp = _tile_px()
    assert unit_polygons(entry, "flat", tp, MAP_W, MAP_H) == [
        [(7 * tp, 7 * tp), (13 * tp, 7 * tp), (13 * tp, 13 * tp), (7 * tp, 13 * tp)]
    ]
    polygons = _stepped_polygons(_MNTN3, 10.0, 10.0)
    assert len(polygons) == 36
    _assert_one_ring_tracing(unit_pick.merge_footprint_polygons(polygons), polygons)


_LEVIATHAN_WRECK = 2353  # 4x4 (TASK-277)


@pytest.mark.parametrize("style", ["flat", "stepped"])
def test_picking_a_leviathan_wrecks_outer_tile_selects_it(style) -> None:
    """TASK-277: a wreck read as 1x1, so only its anchor tile picked it."""
    scn = _stack_scenario((10.0, 10.0, _LEVIATHAN_WRECK))
    index = build_index(scn)
    tile_px = _tile_px()
    elevations, proj = render_iso.elevations_and_proj(scn)
    for tx, ty in ((8, 8), (11, 11), (8, 11), (11, 8)):
        if style == "flat":
            sx, sy = tx * tile_px + tile_px // 2, ty * tile_px + tile_px // 2
        else:
            sx, sy = _tile_center(tx, ty, proj)
        entry = pick_unit(index, style, sx, sy, tile_px, MAP_W, MAP_H, elevations, proj)
        assert entry is not None and entry.unit.unit_const == _LEVIATHAN_WRECK, (style, tx, ty)


def test_a_leviathan_wrecks_outline_is_4x4() -> None:
    _scn, entry = _one_unit_entry(_LEVIATHAN_WRECK, 10.0, 10.0)
    tp = _tile_px()
    assert unit_polygons(entry, "flat", tp, MAP_W, MAP_H) == [
        [(8 * tp, 8 * tp), (12 * tp, 8 * tp), (12 * tp, 12 * tp), (8 * tp, 12 * tp)]
    ]
    polygons = _stepped_polygons(_LEVIATHAN_WRECK, 10.0, 10.0)
    assert len(polygons) == 16
    _assert_one_ring_tracing(unit_pick.merge_footprint_polygons(polygons), polygons)


def test_a_1x1_unit_under_a_later_painted_mountain_is_a_stack_member() -> None:
    """TASK-134 decision 5: true to mark painting, and what keeps the unit
    reachable (a second click). One placed after the mountain is not stacked."""
    under = stack_groups(build_index(_stack_scenario((8.5, 8.5, _PLAIN_CONST), (10.0, 10.0, _MNTN3))))
    assert _group_refs(under, (8, 8)) == [2, 1]
    over = stack_groups(build_index(_stack_scenario((10.0, 10.0, _MNTN3), (8.5, 8.5, _PLAIN_CONST))))
    assert over == {}


def test_merge_returns_disjoint_polygons_unchanged() -> None:
    polygons = [[(0, 0), (2, 0), (2, 2), (0, 2)], [(5, 5), (7, 5), (7, 7), (5, 7)]]
    assert unit_pick.merge_footprint_polygons(polygons) == polygons


@pytest.mark.parametrize("gate_const", [_GATE_CONST, _N_GATE_CONST])
def test_merge_refuses_a_diagonal_gate_whose_tiles_touch_only_at_corners(gate_const) -> None:
    """A pinch vertex (degree 4) has no single outer ring, so the unit stays per-tile."""
    assert _GATE_CONST == 659  # stone gate, e orientation
    polygons = _stepped_polygons(gate_const, _GATE_X, _GATE_Y)
    assert len(polygons) == 6
    assert unit_pick.merge_footprint_polygons(polygons) == polygons


# GH #143 Step 0, measured 2026-10-05 over 432 random 3x3 draped farms: one ring on
# every 1-level and ramp field (216/216), but 60/216 multi-level fields left gaps.
_FARM_MERGE_PROJ_ARGS = (5, 5, 64, 0, 3, 50)
_FARM_ONE_LEVEL_RISE = np.array(
    [[0, 0, 0, 0, 0, 0], [0, 0, 8, 8, 0, 0], [0, 8, 8, 0, 8, 0], [0, 0, 8, 0, 0, 0], [0, 8, 0, 8, 8, 0], [0, 0, 0, 0, 0, 0]]
)
_FARM_MULTI_LEVEL_RISE = np.array(
    [
        [0, 8, 8, 16, 16, 0],
        [24, 24, 24, 24, 16, 0],
        [24, 24, 24, 24, 16, 0],
        [0, 16, 16, 16, 8, 8],
        [8, 16, 24, 24, 24, 16],
        [8, 16, 24, 24, 24, 16],
    ]
)


def _draped_farm_polygons(corner_rise):
    _scn, entry = _one_unit_entry(_FARM_CONST, 2.5, 2.5, 5, 5)
    assert render_sprites._terrain_overlay_for(_FARM_CONST) is not None
    proj = iso_geometry.canvas_size_and_origin(*_FARM_MERGE_PROJ_ARGS, corner_headroom_steps=1)
    polygons = unit_polygons(entry, "sloped", 64, 5, 5, None, proj, corner_rise=corner_rise, farms_draped=True)
    assert len(polygons) == 9
    return polygons


def test_merge_joins_a_draped_farm_on_one_level_slopes() -> None:
    polygons = _draped_farm_polygons(_FARM_ONE_LEVEL_RISE)
    merged = unit_pick.merge_footprint_polygons(polygons)
    _assert_one_ring_tracing(merged, polygons)


def test_merge_leaves_a_draped_farm_over_multi_level_steps_per_tile() -> None:
    polygons = _draped_farm_polygons(_FARM_MULTI_LEVEL_RISE)
    assert unit_pick.merge_footprint_polygons(polygons) == polygons


def test_merging_the_same_farm_again_reuses_the_ring(monkeypatch) -> None:
    """Every unit edit re-merges every farm in scope; a draped one costs ~1.6 ms uncached."""
    unit_pick._merged_ring.cache_clear()
    calls = []
    real = unit_pick._unit_segments
    monkeypatch.setattr(unit_pick, "_unit_segments", lambda polygon: calls.append(1) or real(polygon))
    polygons = _draped_farm_polygons(_FARM_ONE_LEVEL_RISE)
    first = unit_pick.merge_footprint_polygons(polygons)
    segment_calls = len(calls)
    assert segment_calls == 9
    assert unit_pick.merge_footprint_polygons(_draped_farm_polygons(_FARM_ONE_LEVEL_RISE)) == first
    assert len(calls) == segment_calls


def _key(entry) -> tuple[int, int] | None:
    return None if entry is None else unit_pick.unit_key(entry.player_id, entry.unit)


def test_every_query_on_a_tombstoned_index_matches_a_fresh_build() -> None:
    """TASK-764: after patch_index_for_remove() leaves a hole, every reader
    answers as a rebuild of the edited scenario does, for each unit removed."""
    tile_px = _tile_px()
    base = _scenario(elevated=True)
    for player_id, units in enumerate(base.unit_manager.units):
        for at in range(len(units)):
            scn = _scenario(elevated=True)
            index = build_index(scn)
            victim = scn.unit_manager.units[player_id].pop(at)
            indexed = unit_pick.unit_key(player_id, victim) in index.by_key
            unit_pick.patch_index_for_remove(index, player_id, victim)
            fresh = build_index(scn)
            assert index.tombstones == int(indexed)

            for ty in range(MAP_H):
                for tx in range(MAP_W):
                    sx, sy = tx * tile_px + tile_px // 2, ty * tile_px + tile_px // 2
                    got = pick_unit(index, "flat", sx, sy, tile_px, MAP_W, MAP_H)
                    want = pick_unit(fresh, "flat", sx, sy, tile_px, MAP_W, MAP_H)
                    assert _key(got) == _key(want), (player_id, at, tx, ty)
            scan = {t: ([_key(e) for e in m], h) for t, (m, h) in unit_pick.stack_scan(index).items()}
            assert scan == {t: ([_key(e) for e in m], h) for t, (m, h) in unit_pick.stack_scan(fresh).items()}
            for scope in unit_pick.FOOTPRINT_SCOPES:
                got_keys = [_key(e) for e in unit_pick.footprint_entries(index, scope)]
                assert got_keys == [_key(e) for e in unit_pick.footprint_entries(fresh, scope)]
            assert {_key(e) for e in units_in_rect(index, 0, 0, MAP_W, MAP_H)} == set(fresh.by_key)
            elevations, proj = render_iso.elevations_and_proj(scn)
            rect = (0, 0, proj.canvas_w, proj.canvas_h)
            got = units_in_screen_rect(index, "stepped", *rect, elevations=elevations, proj=proj)
            want = units_in_screen_rect(fresh, "stepped", *rect, elevations=elevations, proj=proj)
            assert [_key(e) for e in got] == [_key(e) for e in want]
