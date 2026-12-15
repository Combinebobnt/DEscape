"""Stitched chunks must be byte-identical to a full sprite render (P3-g3).

**This is the load-bearing check of the whole sprite step**, and it is here
because the thing it guards is invisible in any single-chunk render.

A sprite is far larger than the tile diamond it stands on -- a villager's is a
200x200 native canvas against a 64x32 diamond -- so its pixels routinely cross
chunk boundaries. composite_rect_iso only visits tiles it believes affect the
rect, and _building_bboxes_iso deliberately skips single-tile units on the
stated grounds that they "can't make a neighbour a bystander". That premise is
true for coloured marks and false for sprites. If merge_sprite_bboxes does not
lift it, every sprite clips at its owning chunk's edge -- a visible artifact,
not a latent one, and one that a full-canvas render never shows.

The second property pinned here is that each sprite pixel paints ONCE. The
diamond path buckets a multi-tile building into every footprint tile and paints
one diamond per bucket; doing that with a sprite would draw it N times, and
because a sprite is mostly transparent the repeats would show as a smeared
stack rather than as a clean overdraw. Since TASK-221 a multi-tile sprite paints
as column slices at several tiles, which must partition it.

Synthetic bytes and a tmp install throughout -- no game assets, matching the
suite's standing posture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from descape import (
    asset_source,
    iso_geometry,
    render_bbox,
    render_cache,
    render_iso,
    render_paint,
    render_sloped,
    render_sprites,
    render_units,
    sprite_fade,
    unit_pick,
    unit_sprites,
    unit_state,
)
from descape.terrain_palette import BUILDING_TILE_SPANS, FOUNDATION_TERRAIN, PLAYER_COLORS
from testkit.render_family import set_render_global

from test_unit_sprites import CONST, FILE_NAME, build_sld

MAP_W = MAP_H = 12
CHUNK = 128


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
    status: int = unit_state.ALIVE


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
    """Same duck-typing the other default-tier render tests use for synthetic
    maps; this module keeps its own copy rather than importing one, matching
    tests/test_unit_filter.py's own reasoning."""

    def __init__(self, tiles, units_by_player):
        self.map_manager = _MapManager(tiles)
        self.unit_manager = _UnitManager(units_by_player)
        # Identity default -- no synthetic scenario here stores a color
        # override.
        self.player_colors = tuple(PLAYER_COLORS)
        self.team_indices = tuple(range(len(PLAYER_COLORS)))


def _scenario(units_by_player, *, elevation=0):
    tiles = [Tile(x, y, elevation) for y in range(MAP_H) for x in range(MAP_W)]
    return _Scenario(tiles, units_by_player)


@pytest.fixture
def sprite_install(tmp_path, monkeypatch):
    """A tmp install holding one sprite that is much bigger than its tile.

    The canvas is 4 * NATIVE_TILE_W, so the sprite reaches two whole tiles to
    either side of its anchor. That size is the point, not incidental: at
    1 * NATIVE_TILE_W it reaches only half a diamond, and
    iso_geometry.tiles_in_screen_rect already pulls the immediate neighbours in
    for unrelated reasons -- so the widening's own mutation check passes
    vacuously and proves nothing. Real sprites are 200 to 1300px canvases
    against a 64x32 diamond, so this is the realistic case, not a stressed one.
    """
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{FILE_NAME}.sld").write_bytes(
        build_sld(4, canvas=4 * unit_sprites.NATIVE_TILE_W)
    )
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


def _chunked(scn, full, elevations, proj, sprites):
    """Every CHUNK-sized rect composited in isolation, stitched back together
    -- the same shape tests/test_flat_chunks.py's own stitching check uses."""
    mm = scn.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    units_by_tile = render_units._units_by_tile(scn)
    bboxes = render_bbox._building_bboxes_iso(scn, mm.map_width, mm.map_height, proj, elevations)
    merged = render_sprites.merge_sprite_bboxes(bboxes, sprites)
    out = np.zeros_like(full)
    h, w = full.shape[:2]
    for y0 in range(0, h, CHUNK):
        for x0 in range(0, w, CHUNK):
            x1, y1 = min(x0 + CHUNK, w), min(y0 + CHUNK, h)
            out[y0:y1, x0:x1] = render_iso.composite_rect_iso(
                scn, x0, y0, x1, y1, elevations, proj, tile_px,
                units_by_tile, merged, sprites=sprites,
            )
    return out


def test_stitched_chunks_match_the_full_sprite_render(sprite_install):
    scn = _scenario([[], [Unit(4.0, 4.0, CONST), Unit(8.0, 7.0, CONST)]])
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    assert sprites.skip_ids, "the fixture resolved no sprites, so this proves nothing"

    got = _chunked(scn, full, elevations, proj, sprites)
    assert np.array_equal(got, full)


def test_without_the_widening_a_sprite_clips_at_a_chunk_edge(sprite_install):
    """The mutation check: drop merge_sprite_bboxes and the stitch must FAIL.

    Without this, the test above passes just as happily if composite_rect_iso
    happened to visit the anchor tile for some unrelated reason, and the
    widening would be untested while looking covered.
    """
    scn = _scenario([[], [Unit(4.0, 4.0, CONST)]])
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)

    mm = scn.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    units_by_tile = render_units._units_by_tile(scn)
    unwidened = render_bbox._building_bboxes_iso(
        scn, mm.map_width, mm.map_height, proj, elevations
    )
    out = np.zeros_like(full)
    h, w = full.shape[:2]
    for y0 in range(0, h, CHUNK):
        for x0 in range(0, w, CHUNK):
            x1, y1 = min(x0 + CHUNK, w), min(y0 + CHUNK, h)
            out[y0:y1, x0:x1] = render_iso.composite_rect_iso(
                scn, x0, y0, x1, y1, elevations, proj, tile_px,
                units_by_tile, unwidened, sprites=sprites,
            )
    assert not np.array_equal(out, full)


def test_a_sprite_paints_each_column_once_at_its_front_tile(sprite_install, monkeypatch):
    """A multi-tile building reaches the diamond path once per footprint tile.
    Its sprite must reach the compositor as column slices that partition it,
    so each pixel paints once (TASK-221). A slice paints at a footprint tile on
    its own screen columns' diagonal lines, or at sprite_anchor_tile(), the
    tile LAST in depth_order, which overhanging columns keep."""
    span = (3, 3)
    monkeypatch.setitem(BUILDING_TILE_SPANS, CONST, span)
    scn = _scenario([[], [Unit(5.5, 5.5, CONST)]])
    _, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    set_render_global(monkeypatch, "SPRITE_COLUMN_SLICING", False)
    whole = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    set_render_global(monkeypatch, "SPRITE_COLUMN_SLICING", True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)

    tiles = render_units.unit_occupied_tiles(scn.unit_manager.units[1][0], MAP_W, MAP_H)
    key = unit_sprites.sprite_anchor_tile(tiles)
    [(parent, px, py, _, _)] = render_sprites.unpacked(whole.by_anchor[key])
    x0 = px - parent.hotspot_x
    covered = np.zeros(parent.rgba.shape[1], dtype=int)
    entries = [(k, entry) for k, v in sprites.by_anchor.items() for entry in render_sprites.unpacked(v)]
    for k, (draw, dpx, dpy, _, _) in entries:
        assert (dpx, dpy, draw.hotspot_y) == (px, py, parent.hotspot_y)
        c0 = dpx - draw.hotspot_x - x0
        c1 = c0 + draw.rgba.shape[1]
        assert np.array_equal(draw.rgba, parent.rgba[:, c0:c1])
        covered[c0:c1] += 1
        assert k in tiles
        assert (k != key) == (type(draw) is unit_sprites.MovedSlice)
        if k != key:
            # The front tile of each of its strips: the tile on lines s - 1 and s latest in depth order.
            first, last = ((x0 + c - proj.origin_x) // proj.half_w for c in (c0, c1 - 1))
            for s in range(first, last + 1):
                on_lines = [t for t in tiles if t[0] + t[1] in (s - 1, s)]
                assert k == max(on_lines, key=lambda t: (t[1] - t[0], t[0])), (k, s, c0, c1)
    assert (covered == 1).all(), "a column painted twice or not at all"
    assert key in sprites.by_anchor
    assert sum(k != key for k, _ in entries) >= 2, "no column moved off the key, so this proves nothing"


def test_a_sprite_bearing_units_mark_is_not_drawn_underneath(sprite_install):
    """A sprite has transparent pixels, so an un-skipped coloured diamond shows
    as a fringe around the unit rather than being hidden by it."""
    scn = _scenario([[], [Unit(4.0, 4.0, CONST)]])
    unit = scn.unit_manager.units[1][0]
    _, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    assert id(unit) in sprites.skip_ids


@pytest.fixture
def composite_sprite_install(tmp_path, monkeypatch):
    """A tmp install holding a two-piece composite building (the annex-
    composite shape: a town centre, a pasture) -- both pieces much bigger
    than their tile, same reasoning as sprite_install's own docstring, and
    the second piece offset well outside the first's own canvas so a bbox
    union bug (only unioning the parent's own piece) is visible rather than
    accidentally covered by overlap."""
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    canvas = 4 * unit_sprites.NATIVE_TILE_W
    piece_b_name = "t_piece_b_x1"
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(1, canvas=canvas))
    (graphics / f"{piece_b_name}.sld").write_bytes(build_sld(1, canvas=canvas))
    monkeypatch.setattr(
        unit_sprites, "graphic_map",
        lambda: {CONST: {
            "graphic_id": 1, "file_name": FILE_NAME, "angle_count": 1,
            "mirroring_mode": 0, "frame_count": 1,
            "pieces": [
                {"unit_id": CONST, "file_name": FILE_NAME, "angle_count": 1,
                 "frame_count": 1, "dx": 0, "dy": 0, "parent": True},
                {"unit_id": CONST + 1, "file_name": piece_b_name, "angle_count": 1,
                 "frame_count": 1, "dx": 2 * canvas, "dy": -canvas},
            ],
        }},
    )
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


def test_a_composite_units_stitched_chunks_match_the_full_render(composite_sprite_install):
    """Every piece of a multi-graphic composite (a town centre, a pasture)
    must reach the chunked compositor exactly like a plain sprite does --
    the P3-g3 stitching guarantee (this module's own opening docstring)
    extends to each piece's own offset anchor, not just the parent's.

    **Also the no-slot fallback pin**, which covers all 96 gate consts and the
    three decoration-shell walls: this fixture's pieces carry no `slot`, so
    both must still land on the unit's single anchor tile (asserted below).
    The slotted counterpart is
    test_a_slotted_composites_pieces_land_on_their_own_anchor_tiles."""
    scn = _scenario([[], [Unit(4.0, 4.0, CONST)]])
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    assert sprites.skip_ids, "the fixture resolved no sprites, so this proves nothing"

    assert len(sprites.by_anchor) == 1, "a piece with no slot paints at the unit's own anchor"
    anchor = next(iter(sprites.by_anchor))
    assert len(sprites.by_anchor[anchor]) == 2, "both composite pieces must reach the same anchor slot"

    got = _chunked(scn, full, elevations, proj, sprites)
    assert np.array_equal(got, full)


@pytest.fixture
def wall_composite_install(tmp_path, monkeypatch):
    """A decoration-shell wall's shape (consts 72/119/788): a 5-variant body
    marked parent plus a flag piece whose art exists at variant 2 only, both
    sharing the wall's own unit_id. The flag sits well outside the body so the
    composite's bbox is larger at variant 2 than at the other four."""
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    canvas = 4 * unit_sprites.NATIVE_TILE_W
    flag_name = "t_flag_x1"
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(5, canvas=canvas))
    (graphics / f"{flag_name}.sld").write_bytes(
        build_sld(5, canvas=canvas, empty_frames=frozenset({0, 1, 3, 4}))
    )
    piece = {"unit_id": CONST, "angle_count": 5, "frame_count": 1}
    monkeypatch.setattr(
        unit_sprites, "graphic_map",
        lambda: {CONST: {
            "graphic_id": 1, "file_name": FILE_NAME, "angle_count": 5,
            "mirroring_mode": 0, "frame_count": 1, "rotation_is_variant": True,
            "pieces": [
                {**piece, "file_name": FILE_NAME, "dx": 0, "dy": 0, "parent": True},
                {**piece, "file_name": flag_name, "dx": 2 * canvas, "dy": -canvas},
            ],
        }},
    )
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


def test_a_walls_per_variant_composite_bbox_stitches_at_every_variant(wall_composite_install):
    """Walls vastly outnumber gates in the corpus, so a chunk-seam regression
    shows there first. One wall per variant, each its own bbox size."""
    units = [Unit(2.0 + 2 * v, 2.0 + 2 * v, CONST, rotation=float(v)) for v in range(5)]
    scn = _scenario([[], units])
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    assert len(sprites.skip_ids) == 5, "every variant must draw, the flag's misses included"

    widths = [x1 - x0 for (x0, _y0, x1, _y1) in sprites.bboxes.values()]
    assert len(widths) == 5 and len(set(widths)) == 2, f"the variant-2 bbox should be wider: {widths}"
    assert sum(len(v) for v in sprites.by_anchor.values()) == 6

    got = _chunked(scn, full, elevations, proj, sprites)
    assert np.array_equal(got, full)


def test_an_unresolvable_unit_keeps_its_coloured_mark(sprite_install):
    """The fallback is what makes the sprite path strictly additive: a unit
    with no art draws the mark the sprites-off render draws.

    One deliberate difference since GH #107. With sprites on a mark is an
    object like any sprite, painted after all terrain, so its whole diamond
    shows. Sprites off it stays interleaved, and the tile in front repaints
    its quarter of this corner-centred mark."""
    unit = Unit(4.0, 4.0, CONST + 1)
    scn = _scenario([[], [unit]])
    _, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    assert not sprites.skip_ids and not sprites.by_anchor

    with_sprites, _, _ = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    without, _, _ = render_iso.render_terrain_iso_with_proj(scn, with_sprites=False)
    bare, _, _ = render_iso.render_terrain_iso_with_proj(scn, with_units=False)

    def diamond(base_y: int, base_x: int) -> np.ndarray:
        dst_y, dst_x, _sy, _sx = iso_geometry.diamond_indices(render_paint.tile_pixels_for_map(MAP_W, MAP_H))
        mask = np.zeros(bare.shape[:2], dtype=bool)
        mask[base_y + dst_y, base_x + dst_x] = True
        return mask

    whole = diamond(*render_units._unit_mark_base_iso(unit, 4, 4, proj, elevations))
    # (3, 4) is the one tile under the mark that comes after (4, 4) in depth order.
    front_x, front_y = iso_geometry.tile_screen_origin(3, 4, 0, proj)
    front = diamond(front_y, front_x)
    assert (whole & front).any(), "the mark does not reach the tile in front -- vacuous"
    assert np.array_equal(np.any(with_sprites != bare, axis=-1), whole)
    assert np.array_equal(np.any(without != bare, axis=-1), whole & ~front)
    assert np.array_equal(with_sprites[~front], without[~front])


@dataclass
class _PickableUnit(Unit):
    reference_id: int = 1


def _picked(scn, style, mask, elevations, corner_rise, proj, sprites_on) -> np.ndarray:
    """The pixels of `mask` where pick returns the scene's one unit, with the
    terrain tile resolved the way MapView resolves it per style."""
    index = unit_pick.build_index(scn)
    tile_px = render_paint.tile_pixels_for_map(MAP_W, MAP_H)
    ids = None
    if style == "sloped":
        ids = render_sloped.composite_ids_rect_sloped(scn, 0, 0, proj.canvas_w, proj.canvas_h, corner_rise, proj, tile_px)
    out = np.zeros_like(mask)
    for sy, sx in np.argwhere(mask).tolist():
        tile = unit_pick.UNRESOLVED_TILE
        if ids is not None:
            tile_id = int(ids[sy, sx])
            tile = None if tile_id == render_sloped.PICK_ID_NONE else (tile_id % MAP_W, tile_id // MAP_W)
        found = unit_pick.pick_unit(
            index, style, sx, sy, tile_px, MAP_W, MAP_H, elevations, proj,
            corner_rise=corner_rise, terrain_tile=tile, sprites_on=sprites_on,
        )
        out[sy, sx] = found is not None
    return out


def test_an_unresolvable_units_whole_mark_picks_with_sprites_on(sprite_install):
    """TASK-319, pick follows paint: the previous test's mark paints its whole
    diamond with sprites on, so all of it picks. Sprites off keeps the old
    answer, the diamond minus the quarter the tile in front repaints."""
    unit = _PickableUnit(4.0, 4.0, CONST + 1)
    scn = _scenario([[], [unit]])
    _, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    dst_y, dst_x, _sy, _sx = iso_geometry.diamond_indices(render_paint.tile_pixels_for_map(MAP_W, MAP_H))
    base_y, base_x = render_units._unit_mark_base_iso(unit, 4, 4, proj, elevations)
    whole = np.zeros((proj.canvas_h, proj.canvas_w), dtype=bool)
    whole[base_y + dst_y, base_x + dst_x] = True
    front_x, front_y = iso_geometry.tile_screen_origin(3, 4, 0, proj)
    front = np.zeros_like(whole)
    front[front_y + dst_y, front_x + dst_x] = True

    on = _picked(scn, "stepped", whole, elevations, None, proj, sprites_on=True)
    off = _picked(scn, "stepped", whole, elevations, None, proj, sprites_on=False)
    assert (int(on.sum()), int(whole.sum())) == (1024, 1024)
    assert np.array_equal(off, whole & ~front) and int(off.sum()) == 768


@pytest.mark.parametrize("front_elevation", [0, 1], ids=["front-level", "front-raised"])
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_fallback_mark_picks_exactly_where_it_paints(sprite_install, style, front_elevation):
    """Pick against the real render, sprites on and off, around the same mark
    with the tile in front level or one step up. Raised, Stepped's front tile
    stands strictly higher than the mark and covers it with sprites on too;
    Sloped's does not (its lowest corner is the mark's own rise)."""
    unit = _PickableUnit(4.0, 4.0, CONST + 1)
    tiles = [Tile(x, y, front_elevation if (x, y) == (3, 4) else 0) for y in range(MAP_H) for x in range(MAP_W)]
    scn = _Scenario(tiles, [[], [unit]])
    corner_rise = None
    if style == "stepped":
        bare, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_units=False)
    else:
        bare, elevations, corner_rise, proj = render_sloped.render_terrain_sloped_with_proj(scn, with_units=False)
    cx, cy = iso_geometry.map_point_to_screen(4.0, 4.0, 0, proj)
    window = np.zeros((proj.canvas_h, proj.canvas_w), dtype=bool)
    window[cy - 2 * proj.half_h : cy + 2 * proj.half_h, cx - 2 * proj.half_w : cx + 2 * proj.half_w] = True

    for sprites_on in (False, True):
        if style == "stepped":
            img, _, _ = render_iso.render_terrain_iso_with_proj(scn, with_sprites=sprites_on)
        else:
            img, _, _, _ = render_sloped.render_terrain_sloped_with_proj(scn, with_sprites=sprites_on)
        painted = np.any(img[: proj.canvas_h] != bare[: proj.canvas_h], axis=-1)
        assert painted.any() and not (painted & ~window).any(), "the window must hold the whole painted mark"
        picked = _picked(scn, style, window, elevations, corner_rise, proj, sprites_on)
        assert np.array_equal(picked, painted), (
            f"sprites {'on' if sprites_on else 'off'}: {int((picked & ~painted).sum())} px pick but do not "
            f"paint, {int((painted & ~picked).sum())} paint but do not pick"
        )


@pytest.mark.parametrize("span", [(1, 1), (3, 3), (5, 5)])
def test_an_odd_span_sprite_anchors_on_its_tiles_ground_centre(sprite_install, monkeypatch, span):
    """The check that was missing while every sprite rendered floating half a
    tile above the ground (found in a live window 2026-08-24, fixed same day).

    Nothing caught it because everything that touched the anchor shared its
    error: `sprite_draws_by_anchor` put ay at the tile's bounding-box TOP, and
    `_dirty_screen_bbox`'s slack band was written as `tile_origin_y -+ half_h`
    to match. Two wrongs agreeing is a green suite. Even the g3 plan's visual
    confirmation passed, because half a tile of float reads as plausible
    contact shadow -- so this asserts against `tile_screen_origin` instead,
    which is what actually paints the terrain.

    ODD spans only. An even span's footprint centre is a tile CORNER, not a
    tile centre (`_span_start`'s half-tile branch), so it legitimately sits
    half a tile off; parametrising over odd spans keeps the expected value a
    single unambiguous point. `test_the_bbox_covers_the_sprite_at_every_span_
    parity` is where the even cases are pinned.
    """
    monkeypatch.setitem(BUILDING_TILE_SPANS, CONST, span)
    tx = ty = MAP_W // 2
    scn = _scenario([[], [Unit(tx + 0.5, ty + 0.5, CONST)]], elevation=3)
    _full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)

    layer = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    assert layer.by_anchor, "no sprite resolved -- this test would assert nothing"
    _draw, ax, ay, rise, _order = next(iter(layer.by_anchor.values()))[0]
    assert rise == 3 * proj.elev_step

    sx, sy = iso_geometry.tile_screen_origin(tx, ty, 3, proj)
    centre = (sx + proj.half_w, sy + proj.half_h)
    assert (ax, ay) == centre, (
        f"span {span} sprite anchors at {(ax, ay)} but tile ({tx}, {ty})'s ground centre is "
        f"{centre} -- an offset of {(ax - centre[0], ay - centre[1])}. A dy of -half_h "
        f"({-proj.half_h}) is the float bug: tile_screen_origin returns the diamond's "
        f"BOUNDING-BOX top-left, so the ground point is half_h below it, not at it"
    )


def test_sprites_off_is_byte_identical_to_the_pre_sprite_render(sprite_install):
    """P3-g3 ships with SPRITES_ENABLED False, and the whole existing suite is
    that assertion. Pinned explicitly so flipping the default in P3-g4 is a
    deliberate act rather than something a refactor can do silently.

    Both assertions are wanted, and they say different things as of P3-g's
    toggle: SPRITES_ENABLED is now only IsoChunkCache's CONSTRUCTION default,
    while cache.sprites_enabled is the live per-instance flag everything
    actually reads. Pin the default AND the fact that it reaches an
    unparameterised cache."""
    scn = _scenario([[], [Unit(4.0, 4.0, CONST)]])
    assert render_cache.SPRITES_ENABLED is False
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=False)
    cache = render_cache.IsoChunkCache(
        scn, elevations, proj, render_paint.tile_pixels_for_map(MAP_W, MAP_H), chunk_px=CHUNK
    )
    assert cache.sprites_enabled is False
    assert cache._level(0).sprites is None

    w, h = cache.canvas_dims(0)
    assert np.array_equal(cache.render_rect(0, 0, min(w, 256), min(h, 256)), full[: min(h, 256), : min(w, 256)])


def test_the_chunk_cache_renders_sprites_when_enabled(sprite_install):
    """The viewer composites through IsoChunkCache, never through the full
    render, so the switch has to reach that path too or P3-g4 measures nothing.

    sprites=True at construction rather than a monkeypatch of SPRITES_ENABLED:
    as of P3-g's toggle that constant is only a default argument, evaluated
    once at import, so patching it would no longer reach this cache at all.
    """
    scn = _scenario([[], [Unit(4.0, 4.0, CONST), Unit(8.0, 7.0, CONST)]])
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    cache = render_cache.IsoChunkCache(
        scn, elevations, proj, render_paint.tile_pixels_for_map(MAP_W, MAP_H), chunk_px=CHUNK, sprites=True
    )
    assert cache._level(0).sprites is not None

    w, h = cache.canvas_dims(0)
    assert np.array_equal(cache.render_rect(0, 0, w, h), full[:h, :w])


# --- per-piece depth slots (annex-composite Step 3) --------------------

SLOT_CONST = CONST + 40
SLOT_SPAN = (2, 2)
REMOVE_STATE = 7
BACK_FILE, FRONT_FILE = "t_slot_back_x1", "t_slot_front_x1"


@pytest.fixture
def slotted_composite_install(tmp_path, monkeypatch):
    """A 2x2 composite whose two pieces carry their own depth slots, plus a
    plain 1x1 unit -- the town centre sandwich in miniature. Each of the three
    graphics has its own frame colour, so paint order is readable off pixels.

    The slots bracket tile (4, 4) in depth order: the back piece at (5, 4)
    paints before it, the front piece at (4, 5) after it."""
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    canvas = 4 * unit_sprites.NATIVE_TILE_W
    (graphics / f"{BACK_FILE}.sld").write_bytes(build_sld(1, canvas=canvas, colour_base=3, playercolor=False))
    (graphics / f"{FRONT_FILE}.sld").write_bytes(build_sld(1, canvas=canvas, colour_base=9, playercolor=False))
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(1, canvas=canvas, colour_base=17, playercolor=False))

    def piece(file_name, slot, dy):
        # Offset vertically so the two pieces only partly overlap: identical
        # offsets would leave the later one covering the earlier one entirely,
        # and "the unit painted over the back piece" would be unobservable.
        return {"unit_id": SLOT_CONST, "file_name": file_name, "angle_count": 1,
                "frame_count": 1, "dx": 0, "dy": dy, "parent": file_name == BACK_FILE,
                "slot": slot}

    monkeypatch.setattr(
        unit_sprites, "graphic_map",
        lambda: {
            SLOT_CONST: {
                "graphic_id": 1, "file_name": BACK_FILE, "angle_count": 1,
                "mirroring_mode": 0, "frame_count": 1,
                "pieces": [piece(BACK_FILE, [1, 0], -96), piece(FRONT_FILE, [0, 1], 96)],
            },
            CONST: {"graphic_id": 2, "file_name": FILE_NAME, "angle_count": 1,
                    "mirroring_mode": 0, "frame_count": 1},
        },
    )
    monkeypatch.setitem(BUILDING_TILE_SPANS, SLOT_CONST, SLOT_SPAN)
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


def test_a_slotted_composites_pieces_land_on_their_slots_and_column_fronts(slotted_composite_install):
    """Each piece paints at its own slot: the back piece wholly at (5, 4), since
    no column front is earlier than it, and the front piece at (4, 5) except
    for its columns over the side corners, which move to those corners
    (TASK-221). The degenerate case slots replaced put both pieces on one
    anchor -- the pin at test_a_composite_units_stitched_chunks_match_the_full_render
    still covers that for a piece with no slot."""
    scn = _scenario([[], [Unit(5.0, 5.0, SLOT_CONST)]])
    _, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    back, front = (p.draw for p in unit_sprites.sprite_pieces_for(SLOT_CONST, 0.0, 1, proj.half_w))

    keys: dict[str, set] = {"back": set(), "front": set()}
    for key, entries in sprites.by_anchor.items():
        for draw, *_ in render_sprites.unpacked(entries):
            assert np.shares_memory(draw.rgba, back.rgba) != np.shares_memory(draw.rgba, front.rgba)
            piece = "back" if np.shares_memory(draw.rgba, back.rgba) else "front"
            keys[piece].add((key, type(draw) is unit_sprites.MovedSlice))
    assert keys["back"] == {((5, 4), False)}
    assert keys["front"] == {((4, 5), False), ((4, 4), True), ((5, 5), True)}
    assert set(sprites.bboxes) == {(5, 4), (4, 5), (4, 4), (5, 5)}


def _visible(img, colour):
    return int(np.count_nonzero(np.all(img == np.array(colour, dtype=img.dtype), axis=2)))


def _piece_colour(draw):
    """The one opaque colour build_sld paints a frame in."""
    rgba = draw.rgba
    return tuple(int(v) for v in rgba[rgba.shape[0] // 2, rgba.shape[1] // 2, :3])


def test_a_unit_paints_between_a_slotted_composites_pieces(slotted_composite_install):
    """Step 3's whole point: a unit standing inside a town centre is painted
    OVER the back piece and UNDER the front one, instead of behind the whole
    building. Its tile (4, 4) sits between the two slots in depth order."""
    building = _scenario([[], [Unit(5.0, 5.0, SLOT_CONST)]])
    both = _scenario([[], [Unit(5.0, 5.0, SLOT_CONST), Unit(4.5, 4.5, CONST)]])
    alone = _scenario([[], [Unit(4.5, 4.5, CONST)]])

    half_w = render_iso.render_terrain_iso_with_proj(building, with_sprites=True)[2].half_w
    back, front = (_piece_colour(p.draw) for p in unit_sprites.sprite_pieces_for(
        SLOT_CONST, 0.0, 1, half_w))
    unit_colour = _piece_colour(unit_sprites.sprite_for(CONST, 0.0, 1, half_w))
    assert len({back, front, unit_colour}) == 3, "the three sprites must be distinguishable"

    before = render_iso.render_terrain_iso_with_proj(building, with_sprites=True)[0]
    after = render_iso.render_terrain_iso_with_proj(both, with_sprites=True)[0]
    solo = render_iso.render_terrain_iso_with_proj(alone, with_sprites=True)[0]

    assert _visible(after, unit_colour) > 0, "the unit drew nothing, so this proves nothing"
    # Over the back piece, under the front one -- both halves, or a degenerate
    # single-anchor placement would satisfy whichever half it kept.
    assert _visible(after, back) < _visible(before, back)
    assert _visible(after, front) == _visible(before, front)
    assert _visible(after, unit_colour) < _visible(solo, unit_colour)


_FADE = unit_state.GHOST_ALPHA


def _paint(pieces, order, origin, shape) -> np.ndarray:
    """`pieces` source-over a mid-grey float canvas whose top-left sits at `origin` from the anchor."""
    out = np.full((*shape, 3), 128.0)
    for i in order:
        piece = pieces[i]
        h, w = piece.draw.rgba.shape[:2]
        x0 = piece.dx - piece.draw.hotspot_x - origin[0]
        y0 = piece.dy - piece.draw.hotspot_y - origin[1]
        a = piece.draw.rgba[..., 3:4] / 255.0
        view = out[y0 : y0 + h, x0 : x0 + w]
        view[:] = piece.draw.rgba[..., :3] * a + view * (1.0 - a)
    return out


@pytest.mark.parametrize("smooth", [False, True], ids=["nearest", "smooth"])
def test_a_faded_slotted_composite_keeps_its_pieces_and_paints_the_flatten(slotted_composite_install, monkeypatch, smooth):
    """TASK-704: a Removed town centre keeps its pieces' slots, and its pieces,
    painted in either order, give the flatten's pixels wherever every alpha
    under them is 0 or 255. Elsewhere (Smooth Shrink's edges) they differ by
    at most 8 of 255: 6.3 measured on the real town centres 71, 109, 142 at
    half_w 16 to 64 (2026-11-28)."""
    half_w = 32
    monkeypatch.setattr(unit_sprites, "_smooth_shrink", smooth)
    alive = unit_sprites.sprite_pieces_for(SLOT_CONST, 0.0, 1, half_w)
    faded = unit_sprites.sprite_pieces_for(SLOT_CONST, 0.0, 1, half_w, alpha=_FADE)
    assert len(alive) == 2
    assert [(p.dx, p.dy, p.slot, p.ground) for p in faded] == [(p.dx, p.dy, p.slot, p.ground) for p in alive]
    assert unit_sprites.sprite_pieces_for(SLOT_CONST, 0.0, 1, half_w, alpha=_FADE) == faded, "not served from cache"

    flat = sprite_fade.faded_draw(SLOT_CONST, unit_sprites.graphic_map()[SLOT_CONST], 0.0, 1, half_w, 1.0, None, False, _FADE)
    origin, shape = (-flat.hotspot_x, -flat.hotspot_y), flat.rgba.shape[:2]
    expected = _paint([unit_sprites.SpritePiece(draw=flat, dx=0, dy=0)], [0], origin, shape)
    binary = np.ones(shape, dtype=bool)
    for piece in alive:
        h, w = piece.draw.rgba.shape[:2]
        x0, y0 = piece.dx - piece.draw.hotspot_x - origin[0], piece.dy - piece.draw.hotspot_y - origin[1]
        a = piece.draw.rgba[..., 3]
        binary[y0 : y0 + h, x0 : x0 + w] &= (a == 0) | (a == 255)
    assert binary.mean() > 0.8, "the fixture is mostly antialiased, so the exact check covers little"
    for order in ([0, 1], [1, 0]):
        got = _paint(faded, order, origin, shape)
        assert np.array_equal(np.rint(got[binary]), np.rint(expected[binary])), order
        assert np.abs(got - expected).max() <= 8, order

    monkeypatch.setattr(sprite_fade, "FADE_SLOTTED_IN_PLACE", False)
    [one] = unit_sprites.sprite_pieces_for(SLOT_CONST, 0.0, 1, half_w, alpha=_FADE)
    assert (one.dx, one.dy, one.slot) == (0, 0, None)
    assert np.array_equal(one.draw.rgba, flat.rgba)


def test_a_removed_slotted_composite_keeps_its_depth_keys(slotted_composite_install):
    """A Removed building between whose slots a live unit stands puts its
    faded pieces under the Alive building's keys, so the unit still paints
    between them; the move/place ghost gets one draw per piece."""
    def anchors(status):
        building = Unit(5.0, 5.0, SLOT_CONST, status=status)
        scn = _scenario([[], [building, Unit(4.5, 4.5, CONST)]])
        _, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
        sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
        ghost = render_sprites.unit_sprite_draws_at(scn, proj, elevations, None, 1, building)
        return {key: len(entries) for key, entries in sprites.by_anchor.items()}, sprites, ghost

    alive_keys, _, alive_ghost = anchors(unit_state.ALIVE)
    removed_keys, sprites, removed_ghost = anchors(REMOVE_STATE)
    assert removed_keys == alive_keys
    assert len(removed_ghost) == len(alive_ghost) == 2
    assert max(int(d.rgba[..., 3].max()) for d, *_ in removed_ghost) == round(255 * _FADE)
    assert all(int(draw.rgba[..., 3].max()) < 255 for key in [(5, 4)] for draw, *_ in render_sprites.unpacked(sprites.by_anchor[key]))


def test_a_removed_slotted_composite_still_paints_a_unit_between_its_pieces(slotted_composite_install, monkeypatch):
    """TASK-704: the unit's own colour shows on exactly the pixels it shows on
    beside the Alive building (over the back piece, under the front one); the
    flatten (switch off) paints the whole building on one side of it."""
    half_w = render_iso.render_terrain_iso_with_proj(_scenario([[], []]), with_sprites=True)[2].half_w
    unit_colour = np.array(_piece_colour(unit_sprites.sprite_for(CONST, 0.0, 1, half_w)), dtype=np.uint8)

    def unit_pixels(status):
        scn = _scenario([[], [Unit(5.0, 5.0, SLOT_CONST, status=status), Unit(4.5, 4.5, CONST)]])
        return np.all(render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)[0] == unit_colour, axis=2)

    alive = unit_pixels(unit_state.ALIVE)
    solo = np.all(render_iso.render_terrain_iso_with_proj(
        _scenario([[], [Unit(4.5, 4.5, CONST)]]), with_sprites=True)[0] == unit_colour, axis=2)
    assert 0 < alive.sum() < solo.sum(), "the front piece covers none of the unit, so order is unobservable"
    assert np.array_equal(unit_pixels(REMOVE_STATE), alive)
    monkeypatch.setattr(sprite_fade, "FADE_SLOTTED_IN_PLACE", False)
    assert not np.array_equal(unit_pixels(REMOVE_STATE), alive), "the flatten painted in depth order too"


def test_a_removed_pasture_keeps_its_faded_pieces_and_an_outline_only_drape(slotted_composite_install, monkeypatch):
    """TASK-704: a draped slotted composite (a pasture) takes both paths: cut
    pieces under the Alive keys, and drape tiles with no farm terrain."""
    monkeypatch.setitem(FOUNDATION_TERRAIN, SLOT_CONST, 7)
    monkeypatch.setitem(render_sprites._DRAPED_BY_GAME, "aoe2", frozenset({SLOT_CONST}))

    def layer(status):
        scn = _scenario([[], [Unit(5.0, 5.0, SLOT_CONST, status=status)]])
        _, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
        return render_sprites.sprite_draws_by_anchor(scn, proj, elevations)

    alive, removed = layer(unit_state.ALIVE), layer(REMOVE_STATE)
    assert {k: len(v) for k, v in removed.by_anchor.items()} == {k: len(v) for k, v in alive.by_anchor.items()}
    removed_draws = [draw for entries in removed.by_anchor.values() for draw, *_ in render_sprites.unpacked(entries)]
    assert all(int(draw.rgba[..., 3].max()) < 255 for draw in removed_draws)
    assert alive.farm_by_tile.keys() == removed.farm_by_tile.keys() and alive.farm_by_tile
    assert all(tid == 7 for tid, _c, _m in alive.farm_by_tile.values())
    assert all(tid is None for tid, _c, _m in removed.farm_by_tile.values())
    assert any(mask for _t, _c, mask in removed.farm_by_tile.values()), "no outline edge kept"


def test_a_data_mod_switch_keeps_installed_faded_draws(slotted_composite_install):
    unit_sprites.sprite_pieces_for(SLOT_CONST, 0.0, 1, 32, alpha=_FADE)
    unit_sprites.sprite_pieces_for(CONST, 0.0, 1, 32, alpha=_FADE)
    unit_sprites.icon_for(SLOT_CONST, 0.0, 1, 64, 64, alpha=_FADE)
    tags = ("fade", "fade-pieces", "alpha")

    def held():
        keys = [*unit_sprites._scaled_cache, *unit_sprites._icon_cache]
        return {tag for tag in tags for key in keys if tag in key}

    assert held() == set(tags)
    unit_sprites._drop_install_lacking_draws()
    assert held() == set(tags)


def test_a_slotted_composite_stitches_across_chunk_boundaries(slotted_composite_install):
    scn = _scenario([[], [Unit(5.0, 5.0, SLOT_CONST), Unit(4.5, 4.5, CONST)]])
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)
    assert np.array_equal(_chunked(scn, full, elevations, proj, sprites), full)


def test_an_edge_clipped_composite_keeps_every_slot_inside_the_map(slotted_composite_install):
    """A building hanging off the map edge derives its slots from the UNCLAMPED
    footprint start, so each one still has to be clamped back onto a real tile."""
    scn = _scenario([[], [Unit(0.0, 0.0, SLOT_CONST)]])
    full, elevations, proj = render_iso.render_terrain_iso_with_proj(scn, with_sprites=True)
    sprites = render_sprites.sprite_draws_by_anchor(scn, proj, elevations)

    assert sprites.by_anchor, "the clipped building resolved no pieces"
    for tx, ty in sprites.by_anchor:
        assert 0 <= tx < MAP_W and 0 <= ty < MAP_H, (tx, ty)
    assert np.array_equal(_chunked(scn, full, elevations, proj, sprites), full)
