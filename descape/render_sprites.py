"""The render's unit sprites: SpriteLayer, draped and farm tiles, draws by anchor, sprite resolution, SpriteMemo and sprite bbox merges."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from descape import (
    game_dataset,
    games,
    iso_geometry,
    mod_graphics,
    sprite_fade,
    sprite_walk_ctx,
    unit_kind,
    unit_sprites,
    unit_state,
)
from descape.render_paint import ASSEMBLY_SLICE, INK_NONE, _drain
from descape.render_units import (
    NON_BUILDING_SPAN,
    _span_start,
    _sprite_axis_centre,
    _unit_color,
    garrison_host_ids,
    player_art_for,
    stored_rotation,
    unit_footprint_centre,
    unit_occupied_tiles,
    unit_tile_bounds,
    wall_variant_rotation_overrides,
)
from descape.scenario_io import LoadedScenario
from descape.terrain_palette import (
    BUILDING_TILE_OFFSETS,
    BUILDING_TILE_SPANS,
    DOODAD_TILE_SPANS,
    FOUNDATION_TERRAIN,
    HERO_GLOW_CONSTS,
    STATIC_TILE_SPANS,
    TREE_UNIT_IDS,
    tile_span,
)
from descape.unit_filter import UnitFilter

# A layer or contribution entry is (draw, px, py, rise_px, order), its draw a SpriteDraw's `packed`
# exact tuple indexed by these; a moved column slice's alone has MOVED_KEY (TASK-031.106). Exact
# tuples of untracked values, so gc untracks them before they reach gen 2.
RGBA, HOTSPOT_X, HOTSPOT_Y, MOVED_KEY = 0, 1, 2, 3


def is_moved(draw: tuple) -> bool:
    """Whether an entry's packed draw is a moved column slice (unit_sprites.MovedSlice)."""
    return len(draw) == 4


def unpack(draw: tuple) -> unit_sprites.SpriteDraw:
    """An entry's packed draw as a new SpriteDraw, or MovedSlice for a moved slice, for cold readers."""
    return unit_sprites.MovedSlice(*draw) if len(draw) == 4 else unit_sprites.SpriteDraw(*draw)


def unpacked(entries) -> list[tuple[unit_sprites.SpriteDraw, int, int, int, float]]:
    """A layer value's (or a contribution's run of) entries with each draw unpack()ed, for cold readers."""
    return [(unpack(entry[0]), *entry[1:]) for entry in entries]


def _ink_floor(tiles: list, units_by_tile: dict, sprites: SpriteLayer, mark_rise) -> int:
    """The lowest base rise among the tiles' marks and sprites, INK_NONE with
    none: no tile at or below it can occlude anything. mark_rise(unit, tile)
    is the rise the objects half would record for that mark."""
    floor = INK_NONE
    skip, by_anchor = sprites.skip_ids, sprites.by_anchor
    for tile in tiles:
        key = (tile.x, tile.y)
        for unit, _color in units_by_tile.get(key, ()):
            if id(unit) not in skip:
                floor = min(floor, mark_rise(unit, tile))
        for entry in by_anchor.get(key, ()):
            floor = min(floor, entry[3])
    return floor


def unit_sprite_draws_at(
    scenario: LoadedScenario,
    proj: iso_geometry.IsoProjection,
    elevations: np.ndarray,
    corner_rise: np.ndarray | None,
    player_id: int,
    unit,
    rotation_override: float | None = None,
    tree_scale: float = 1.0,
    hero_glow: bool = False,
    wall_alpha: float = 1.0,
    fold: np.ndarray | None = None,
) -> list[tuple[object, int, int]]:
    """Every sprite piece `unit` would paint at its own stored position, as
    (draw, px, py) triples in canvas pixels, ordered the way the composite
    walk paints them -- row-major by anchor tile, matching `mm.terrain`.

    A thin call into _resolve_unit_sprite() rather than a re-derivation,
    deliberately: the anchor expression in there carries three separately
    documented traps (the trailing `+ half_h`, the fx/fy-versus-own_fx/own_fy
    split, and rise_px staying inside the round()), and a second copy of it
    would drift from the pixels the map actually draws.

    with_farms=False: a farm's overlay is terrain, not a sprite, so a farm
    resolves to nothing here and the caller falls back to the coloured mark.

    rotation_override is this unit's wall-connectivity-derived rotation, which
    the caller resolves ONCE -- wall_variant_rotation_overrides() is a walk
    over every unit in the file whenever its state rebuilds, and calling it per mouse-move
    is exactly the cost a preview exists to avoid. A drag also passes a moved
    wall's landing shape, or a reshaped neighbour's, planned per tile
    crossing over a scene walked once per drag (TASK-523), never a whole-file
    walk per mouse move.

    tree_scale must be the WINDOW's current View > Layers value: a ghost left
    on the default 1.0 would drag a tree at full size and snap it small on
    drop. hero_glow likewise, or a hero would lose its ring mid-drag, and
    wall_alpha, or a wall would drag opaque. fold goes with corner_rise, as
    sprite_draws_by_anchor()'s."""
    overrides = {} if rotation_override is None else {(player_id, 0): rotation_override}
    # Unsliced: the ghost draws as scaled QImages, where adjacent column slices would seam.
    contribution = _resolve_unit_sprite(
        scenario, proj, elevations, UnitFilter(), corner_rise, overrides, False,
        player_id, 0, unit, tree_scale, hero_glow, wall_alpha, sliced=False, fold=fold,
    )
    if contribution is None:
        return []
    # by_anchor entries also carry the base rise and order; callers here place by pixel only.
    by_anchor = contribution_by_anchor(contribution)
    return [
        (unpack(entry[0]), entry[1], entry[2])
        for key in sorted(by_anchor, key=lambda k: (k[1], k[0])) for entry in by_anchor[key]
    ]


@dataclass(frozen=True)
class SpriteLayer:
    """Everything the Stepped compositor needs to draw real sprites (P3-g3),
    precomputed once per elevations snapshot the same way units_by_tile and
    building_bboxes already are -- resolving and decoding a sprite per chunk
    would dominate a chunk's cost outright.

    by_anchor maps a tile to a tuple of the sprites that paint AT that tile, in
    sub-tile depth order with moved column slices last
    (_accumulate_contribution()), each as (draw, px, py, rise_px, order): the
    draw a SpriteDraw's `packed` tuple (RGBA..MOVED_KEY above), the
    anchor pixel, the unit's base rise, which decides what terrain may cover
    its ink (_paint_candidates_iso), and the merge's _sprite_order(). A
    multi-tile piece contributes one entry per column run
    (_sprite_columns(), TASK-221), each draw a slice of the piece
    with the same anchor pixel. bboxes is keyed the same way and merges
    straight into building_bboxes, so composite_rect_iso's existing bystander
    machinery pulls a sprite's anchor tile into the candidate set with no
    change to that function's logic at all.

    skip_ids holds id(unit) for every unit that resolved to a sprite, so its
    coloured diamond is not drawn underneath -- a sprite has transparent
    pixels, so an un-skipped mark shows as a coloured fringe around the
    building rather than being hidden. Object identity is safe here because
    the scenario holds every unit alive for the whole life of this snapshot,
    and by_anchor/units_by_tile are built from those same objects.

    by_anchor's values are tuples, never lists, once a layer is built
    (freeze_anchors(), TASK-031.106): with the packed draws they hold, gc
    untracks them, so a full collection skips them. Only a builder still
    merging into its own dict holds lists there, transiently: the walk
    before its freeze phase, the unit splice between its thaw and refreeze.

    farm_by_tile is the farm-terrain counterpart (P3 farm-terrain plan):
    unlike a sprite, a farm has no
    single anchor tile worth compositing at -- it repaints its OWN terrain
    id at EVERY footprint tile, exactly where _render_tile_iso already
    paints that tile's terrain -- so this is keyed by every covered tile,
    not just one. Value is (terrain_id, outline_color, edge_mask):
    terrain_id feeds _render_tile_iso's terrain_override (None for a
    ghosted farm: outline only, plain terrain under it), outline_color and
    edge_mask (a bitmask of iso_geometry.tile_edge_indices sides that sit on
    the footprint's OUTER boundary) drive the perimeter stroke that keeps a
    placed farm visually distinct from hand-painted farm terrain. A unit
    that lands here also enters skip_ids, same reason as a sprite: its
    coloured slab must not draw underneath.
    """

    by_anchor: dict[tuple[int, int], tuple[tuple[tuple, int, int, int, float], ...]]
    bboxes: dict[tuple[int, int], tuple[int, int, int, int]]
    skip_ids: frozenset[int]
    farm_by_tile: dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]]


# iso_geometry.tile_edge_indices side names this farm-outline edge_mask packs,
# one bit per side -- see sprite_draws_by_anchor's farm branch for how a
# footprint tile's boundary sides are derived from its bounds.
EDGE_LEFT = 1
EDGE_RIGHT = 2
EDGE_UP_LEFT = 4
EDGE_UP_RIGHT = 8
_FARM_EDGE_BITS = (
    (EDGE_LEFT, "left"),
    (EDGE_RIGHT, "right"),
    (EDGE_UP_LEFT, "up_left"),
    (EDGE_UP_RIGHT, "up_right"),
)


# Consts whose foundation terrain drapes UNDER their sprite rather than
# instead of it: placed Pastures, whose annex-tree art (GH #66) is a hut,
# posts and fences standing on the pasture ground, not a ground cover itself.
DRAPED_SPRITE_CONSTS: frozenset[int] = frozenset({1893, 1897})
# Return of Rome (GH #67, 2026-10-17): Farm 50 and RiceFarm 1187 have a sprite there, only
# the vases a rotation picks; the field is their foundation terrain (7, 63), as in game.
_ROR_DRAPED_SPRITE_CONSTS: frozenset[int] = frozenset({50, 1187, 1893, 1897})
_DRAPED_BY_GAME = games.PerGame(
    "render: consts whose foundation terrain drapes under their sprite",
    # The 1999 game and HD Edition: empty, their Farm 50 has no sprite to drape under. Age of Empires:
    # empty, its Farm 50's sprite is the field itself and its .dat gives no foundation terrain.
    {"aoe2": DRAPED_SPRITE_CONSTS, "ror": _ROR_DRAPED_SPRITE_CONSTS, "aoe1": frozenset(), "aoc": frozenset(), "hd": frozenset()},
)


def draped_sprite_consts() -> frozenset[int]:
    """The active game's DRAPED_SPRITE_CONSTS, read at call time so a
    monkeypatch.setitem() of one game's set holds."""
    return _DRAPED_BY_GAME.active()


def keeps_stored_point(unit_const: int, x: float, y: float) -> bool:
    """Whether a building's art paints at its stored point rather than its
    footprint centre (TASK-779): a square building wider than one tile whose
    x and y each sit on the half grid and each off its span's parity (`.5`
    for an even span, `.0` for an odd one). AoE2:DE was measured drawing
    such 2x2 Mills and a 4x4 Market there; odd spans follow unmeasured.

    False for mixed and (n, 1) shapes, the diagonal gates (BUILDING_TILE_OFFSETS,
    whose art stays on its wall run) and the draped consts (pastures, whose
    art stays on its drape): they keep _sprite_axis_centre() per axis. Draw
    only: the footprint, picking and every write path ignore it. Here, not in
    render_units, because the draped set is this module's."""
    if unit_const not in BUILDING_TILE_SPANS or unit_const in BUILDING_TILE_OFFSETS:
        return False
    span_x, span_y = tile_span(unit_const, NON_BUILDING_SPAN)
    if span_x != span_y or span_x <= 1:
        return False
    parity = span_x % 2
    for v in (x, y):
        twice = float(v) * 2
        if not twice.is_integer() or int(twice) % 2 == parity:
            return False
    return unit_const not in draped_sprite_consts()


def unit_drawn_centre(unit) -> tuple[float, float]:
    """The continuous map point a unit's art is drawn centred on: its stored
    point for a both-axes tie (keeps_stored_point()), else
    render_units.unit_footprint_centre(). Ignores TIE_ART_AT_STORED_POINT."""
    if keeps_stored_point(unit.unit_const, unit.x, unit.y):
        return unit.x, unit.y
    return unit_footprint_centre(unit)


# Revert switch: False drapes a ghosted farm's terrain at full strength, only its outline greyed.
GHOST_FARM_OUTLINE_ONLY = True


def _drape_terrain(unit, terrain_id: int) -> int | None:
    """The farm terrain a draped unit's tiles take: None for a ghosted one,
    which shows its greyed outline over the real terrain (TASK-704)."""
    return None if GHOST_FARM_OUTLINE_ONLY and unit_state.is_ghosted(unit) else terrain_id


def _farm_footprint_tiles(
    bounds: tuple[int, int, int, int], terrain_id: int | None, color: tuple[int, int, int]
) -> dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]]:
    """One draped unit's farm_by_tile entries: every footprint tile maps to
    (terrain_id, outline colour, the EDGE_* bits on the footprint's outer
    boundary). Shared by the iso sprite walk and flat_farm_tiles(). A None
    terrain_id (a ghosted farm under GHOST_FARM_OUTLINE_ONLY) keeps the
    tile's own terrain, so only the greyed outline shows."""
    tile_x0, tile_x1, tile_y0, tile_y1 = bounds
    farm_tiles: dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]] = {}
    for ty in range(tile_y0, tile_y1):
        for tx in range(tile_x0, tile_x1):
            mask = 0
            if tx == tile_x0:
                mask |= EDGE_LEFT
            if ty == tile_y1 - 1:
                mask |= EDGE_RIGHT
            if ty == tile_y0:
                mask |= EDGE_UP_LEFT
            if tx == tile_x1 - 1:
                mask |= EDGE_UP_RIGHT
            farm_tiles[(tx, ty)] = (terrain_id, color, mask)
    return farm_tiles


def flat_farm_tiles(
    scenario: LoadedScenario, unit_filter: UnitFilter = UnitFilter()
) -> tuple[dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]], set[int]]:
    """Top-down Flat's farm drape (GH #150): (by_tile, unit_ids), by_tile in
    SpriteLayer.farm_by_tile's shape and unit_ids the id(unit) of every unit
    that contributed. Walks players then units in list order, so a later
    farm wins an overlap as _accumulate_contribution() lets it. Mip-free:
    the caller paints each entry at its own tile_px."""
    mm = scenario.map_manager
    tile_w, tile_h = mm.map_width, mm.map_height
    by_tile: dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]] = {}
    unit_ids: set[int] = set()
    overlay: dict[int, int | None] = {}
    for player_id, units in enumerate(scenario.unit_manager.units):
        for unit in units:
            const = unit.unit_const
            if const not in overlay:
                overlay[const] = _terrain_overlay_for(const)
            terrain_id = overlay[const]
            if terrain_id is None or not unit_filter.matches(player_id, unit):
                continue
            bounds = unit_tile_bounds(unit, tile_w, tile_h)
            if bounds is None:
                continue
            color = _unit_color(unit, scenario.player_colors[player_id])
            by_tile.update(_farm_footprint_tiles(bounds, _drape_terrain(unit, terrain_id), color))
            unit_ids.add(id(unit))
    return by_tile, unit_ids


def _paint_farm_outline_flat(
    img: np.ndarray, base_y: int, base_x: int, tile_px: int, color: tuple[int, int, int], edge_mask: int
) -> None:
    """A Flat farm tile's 1px owner-colour perimeter, along the inside of its
    block on each outer side: EDGE_LEFT is x-low, EDGE_UP_RIGHT x-high,
    EDGE_UP_LEFT y-low, EDGE_RIGHT y-high (iso_geometry.tile_edge_indices'
    neighbour vocabulary). Clipped to img."""
    h, w = img.shape[:2]
    strips = []
    if edge_mask & EDGE_LEFT:
        strips.append((base_y, base_y + tile_px, base_x, base_x + 1))
    if edge_mask & EDGE_UP_RIGHT:
        strips.append((base_y, base_y + tile_px, base_x + tile_px - 1, base_x + tile_px))
    if edge_mask & EDGE_UP_LEFT:
        strips.append((base_y, base_y + 1, base_x, base_x + tile_px))
    if edge_mask & EDGE_RIGHT:
        strips.append((base_y + tile_px - 1, base_y + tile_px, base_x, base_x + tile_px))
    for sy0, sy1, sx0, sx1 in strips:
        y0, y1, x0, x1 = max(sy0, 0), min(sy1, h), max(sx0, 0), min(sx1, w)
        if y1 > y0 and x1 > x0:
            img[y0:y1, x0:x1] = color


def _terrain_overlay_for(unit_const: int) -> int | None:
    """The terrain id `unit_const` draws as instead of a coloured mark, or
    None. A real .sld always wins over a terrain override -- most consts
    carrying a foundation terrain (see FOUNDATION_TERRAIN's own docstring)
    are ordinary buildings whose foundation terrain is purely an in-game
    construction-outline hint, and must keep drawing as their sprite; Farm
    and its family are the only consts that end up with a foundation
    terrain AND no .sld today. Gated on TABLE membership, not decode
    success, so behavior stays deterministic across installs: a const
    whose .sld happens to be unreadable on THIS install must still fall
    back to the coloured mark, never silently pick up a terrain override
    instead. draped_sprite_consts() are the exception: their drape is
    unconditional, so it is just as deterministic."""
    if unit_const in unit_sprites.graphic_map() and unit_const not in draped_sprite_consts():
        return None
    return FOUNDATION_TERRAIN.get(unit_const)


def sprite_draws_by_anchor(
    scenario: LoadedScenario,
    proj: iso_geometry.IsoProjection,
    elevations: np.ndarray,
    unit_filter: UnitFilter = UnitFilter(),
    corner_rise: np.ndarray | None = None,
    with_farms: bool = True,
    tree_scale: float = 1.0,
    hero_glow: bool = False,
    wall_alpha: float = 1.0,
    fold: np.ndarray | None = None,
) -> SpriteLayer:
    """Resolves every visible unit to a real .sld sprite or a farm-terrain
    override, or leaves it to the coloured mark.

    A unit that resolves nowhere -- no graphic in the table and no
    foundation terrain, no install, a missing or unreadable file, or a
    frame that fails to decode -- is simply absent from every field here,
    which is exactly what makes the sprite/farm path strictly additive.

    **GAIA's `rotation` goes through stored_rotation().** For GAIA variant
    consts it is a tree/doodad graphic-variant index (integers well outside
    [0, 2*pi)), for GAIA ANGLE consts a facing (GH #217) -- see AGENTS.md's
    hard rule.

    corner_rise (Track P3-g6): pass Sloped's (h+1, w+1) corner-rise field to
    anchor sprites at iso_geometry.unit_rise_px() -- the same surface
    _paint_tile_and_units_sloped()/unit_pick.unit_rise_px_for() already use --
    instead of Stepped's flat `elevation * elev_step`. None (the default)
    keeps Stepped's exact expression, including its rounding, so
    render_terrain_sloped's flat-map byte-identity oracle stays exact
    character for character. fold: iso_geometry.tile_folds() of the same
    elevations, the unit's own tile's fold for unit_rise_px(); None only on
    a planar corner_rise (sprite_draws_by_anchor_sliced() raises otherwise).

    with_farms=False (Track P3-g6) suppresses the farm-terrain-override
    branch entirely -- neither farm_by_tile nor skip_ids gains an entry for
    a farm unit -- so Sloped keeps today's plain coloured mark for farms
    without a paint-time skip making them invisible. See
    _paint_tile_and_units_sloped's own farm handling for the other half of
    that deferral.

    tree_scale < 1.0 (View > Layers > Small Trees) draws TREE_UNIT_IDS art
    at that fraction of its usual size. bboxes follow it for free: they are
    derived from each piece's own rgba shape and hotspot, so a shrunk sprite
    reports a shrunk box.

    hero_glow=True (View > Layers > Hero Glow) rings HERO_GLOW_CONSTS art in
    gold. Off by default here, so a caller that never names it stays
    byte-identical; the chunk caches pass their LayerState's own value, which
    defaults on. The bboxes widen with the ring the same way.

    wall_alpha < 1.0 (View > Layers > Translucent Walls) fades
    unit_kind.wall_consts() art (GH #35); see unit_sprites.sprite_pieces_for()."""
    return _drain(sprite_draws_by_anchor_sliced(
        scenario, proj, elevations, unit_filter, corner_rise, with_farms, tree_scale, hero_glow, wall_alpha,
        fold=fold,
    ))


_NO_ENTRIES: Mapping = MappingProxyType({})

# One unit's resolved contribution to a SpriteLayer: an exact tuple, so gc untracks it (TASK-031.106).
Contribution = tuple


def make_contribution(skip_id: int, by_anchor: Mapping, bboxes: Mapping, farm_tiles: Mapping) -> Contribution:
    """One unit's resolved contribution to a SpriteLayer -- Batch D's D2
    extraction, so D4's splice can re-resolve a single edited unit against
    an already-built layer instead of re-walking every unit. Exactly one of
    (by_anchor, farm_tiles) is ever non-empty: a unit resolves to a real sprite,
    a farm-terrain override, or (returned as None by the resolver, never as
    a contribution) nothing at all -- see _resolve_unit_sprite().
    The one exception is DRAPED_SPRITE_CONSTS (pastures), which carry both.

    by_anchor/bboxes are keyed per PIECE depth slot, and a multi-tile piece
    per screen-column run (_sprite_columns(), TASK-221), so a building
    contributes to more than one anchor tile (a town centre's `main` paints
    three tiles earlier than the rest of it). Every key is inside the unit's
    own footprint, which is what lets a single-unit splice treat them all as
    this unit's alone.

    Stored flat (TASK-031.86): (skip_id, farm_tiles, then per anchor in
    by_anchor's order: anchor, bbox, n, its n draw entries), farm_tiles a
    tuple of (tile, value) pairs, () for none. The memo holds one per unit
    per level. An exact tuple of exact tuples (TASK-031.106, entries' draws
    packed), so gc untracks it before it reaches gen 2: a full collection
    walks none of it. contribution_runs() is the merge's view;
    contribution_by_anchor() and contribution_bboxes() build fresh dicts for
    colder readers."""
    flat: list = [skip_id, tuple(farm_tiles.items()) if farm_tiles else ()]
    for key, entries in by_anchor.items():
        flat += (key, bboxes[key], len(entries), *entries)
    return tuple(flat)


def contribution_farm_tiles(
    contribution: Contribution,
) -> dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]]:
    """A contribution's farm tiles as a fresh dict, {} for none."""
    return dict(contribution[1])


def contribution_runs(
    contribution: Contribution,
) -> Generator[tuple[tuple[int, int], tuple[int, int, int, int], int, int], None, None]:
    """(anchor, bbox, start, stop) per anchor, the entries being contribution[start:stop]."""
    at, end = 2, len(contribution)
    while at < end:
        n = contribution[at + 2]
        yield contribution[at], contribution[at + 1], at + 3, at + 3 + n
        at += 3 + n


def contribution_lifted(contribution: Contribution, dy: int, rise_px: int) -> Contribution:
    """A copy moved `dy` screen pixels down with every entry's rise set to
    `rise_px` (TASK-050): a height-only memo miss. Draws, x, order, keys
    and farm tiles are shared, never copied or mutated."""
    flat: list = [contribution[0], contribution[1]]
    for key, bbox, start, stop in contribution_runs(contribution):
        flat += (key, (bbox[0], bbox[1] + dy, bbox[2], bbox[3] + dy), stop - start)
        flat += [(e[0], e[1], e[2] + dy, rise_px, e[4]) for e in contribution[start:stop]]
    return tuple(flat)


def contribution_by_anchor(contribution: Contribution) -> dict[tuple[int, int], list[tuple[tuple, int, int, int, float]]]:
    return {key: list(contribution[start:stop]) for key, _bbox, start, stop in contribution_runs(contribution)}


def contribution_bboxes(contribution: Contribution) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    return {key: bbox for key, bbox, _start, _stop in contribution_runs(contribution)}


def _sprite_keeps_own_point(unit_const: int) -> bool:
    """A class-14 doodad or other static object with a footprint
    (DOODAD_TILE_SPANS, TASK-134; STATIC_TILE_SPANS, TASK-277) draws its sprite
    at its stored point and sorts it at its own tile, as before it had one. Its
    own tile is inside the footprint, so a splice still clears it. An invisible
    static (the flares) is the exception: its marker is the footprint itself,
    so it takes the building-like anchor and stays on its outline."""
    if unit_const in DOODAD_TILE_SPANS:
        return True
    return unit_const in STATIC_TILE_SPANS and unit_const not in unit_kind.invisible_consts()


# TASK-221: multi-tile sprite pieces paint per screen column (_sprite_columns()).
# False is the single-anchor render, the revert switch for tests, injects and the
# release diff. A memo invariant, so flipping it never serves the other state.
SPRITE_COLUMN_SLICING = True

# TASK-016: entries sharing a tile merge by _sprite_order(). False is the walk-order append, the
# revert switch for tests, injects and the release diff. Not a memo invariant: only the merge reads it.
SUBTILE_SPRITE_ORDER = True

# TASK-779: a both-axes tie building's art paints at its stored point (keeps_stored_point()).
# False paints it on its footprint centre again, the revert switch for tests, injects and the release diff.
TIE_ART_AT_STORED_POINT = True

# TASK-802: a tie's left-column strips key one tile right (_sprite_columns(tie=True)), so a unit on its
# art's left face line draws whole. False is the half-covered slicing, the revert switch for tests and injects.
TIE_FACE_LINE_IN_FRONT = True

_EDGE_EPS = 1e-6


def _sprite_order(piece: unit_sprites.SpritePiece, fx: float, fy: float, span: tuple[int, int]) -> float:
    """A piece's sub-tile depth among the entries at its tile (TASK-016): its
    ground point's `y - x`, nearer is larger. A slotted piece on the
    footprint's back edge only (my = -span_y/2 or mx = +span_x/2) is -inf, on
    its front edge only +inf: a unit on that slot tile stands inside the
    footprint, so in front of a back edge and behind a front one wherever
    along it. The side corners sit on one of each and keep their point depth."""
    mx, my = piece.ground
    if piece.slot is not None:
        hx, hy = span[0] / 2, span[1] / 2
        back = abs(my + hy) < _EDGE_EPS or abs(mx - hx) < _EDGE_EPS
        front = abs(mx + hx) < _EDGE_EPS or abs(my - hy) < _EDGE_EPS
        if back != front:
            return -np.inf if back else np.inf
    return (fy + my) - (fx + mx)


def _sprite_columns(
    occupied: list[tuple[int, int]],
    key: tuple[int, int],
    x0: int,
    w: int,
    proj: iso_geometry.IsoProjection,
    tie: bool = False,
) -> list[tuple[tuple[int, int], int, int, bool]]:
    """Where a multi-tile sprite piece's columns paint (TASK-221), as
    (anchor, c0, c1, moved) runs over its rgba's columns [0, w), the rgba's
    left edge at canvas x `x0`. `key` is the piece's own key (its clamped
    slot, or sprite_anchor_tile()), the tile the whole piece painted at
    before; `occupied` is unit_occupied_tiles().

    Screen strip s, [origin_x + s*half_w, origin_x + (s+1)*half_w), is
    covered by the tiles on lines x + y = s - 1 and s (tile_screen_origin()).
    Its front is the occupied tile there with the largest depth key
    (y - x, x), or, with none, the front of the nearest strip to its left.
    A strip paints at the earlier of its front and `key`, so a unit standing
    in front of a face sorts after that face's columns: in its own two
    columns a 1x1 tile outside the footprint never ties the front, and has
    the larger key exactly when it is nearer. A strip outside the occupied
    range (art overhanging the footprint, or a footprint clamped at the map
    edge) keeps `key`, as does a strip with no front at all. Adjacent strips
    with one anchor merge; moved is anchor != key.

    With `tie` (a both-axes tie's art, TASK-802), a strip its front heads
    (strip == x + y) anchors one tile right of it where that tile is
    occupied: tile (x - 1, y - 1) shares the strip at the same depth, and
    stands on the art's left face, so it must sort after the art there."""
    occupied_set = set(occupied) if tie else None
    fronts: dict[int, tuple[int, int]] = {}
    for tx, ty in occupied:
        for s in (tx + ty, tx + ty + 1):
            front = fronts.get(s)
            if front is None or (ty - tx, tx) > (front[1] - front[0], front[0]):
                fronts[s] = (tx, ty)
    lo, hi = min(fronts), max(fronts)
    key_depth = (key[1] - key[0], key[0])
    half_w, origin_x = proj.half_w, proj.origin_x
    runs: list[list] = []
    col = 0
    strip = (x0 - origin_x) // half_w
    front = None
    for s in range(lo, min(strip, hi + 1)):
        front = fronts.get(s, front)
    while col < w:
        end = min(w, origin_x + (strip + 1) * half_w - x0)
        anchor = key
        if lo <= strip <= hi:
            front = fronts.get(strip, front)
            cand = front
            if tie and cand is not None and strip == cand[0] + cand[1] and (cand[0] + 1, cand[1]) in occupied_set:
                cand = (cand[0] + 1, cand[1])
            if cand is not None and (cand[1] - cand[0], cand[0]) < key_depth:
                anchor = cand
        if runs and runs[-1][0] == anchor:
            runs[-1][2] = end
        else:
            runs.append([anchor, col, end])
        col = end
        strip += 1
    if not runs:
        return [(key, 0, w, False)]
    return [(anchor, c0, c1, anchor != key) for anchor, c0, c1 in runs]


def _tie_art(unit, span_x: int, span_y: int) -> bool:
    """Whether a building's art leaves its footprint centre for its stored
    point (keeps_stored_point(), TASK-779) while TIE_ART_AT_STORED_POINT holds."""
    return TIE_ART_AT_STORED_POINT and span_x == span_y > 1 and keeps_stored_point(unit.unit_const, unit.x, unit.y)


def _tie_column_offset(unit, span_x: int, span_y: int, half_w: int) -> int:
    """How far right of a piece's left edge its columns slice (_sprite_columns()):
    half_w for a tie, whose art paints that far left of its footprint, else 0."""
    return half_w if _tie_art(unit, span_x, span_y) else 0


def _sprite_paint_point(unit, span_x: int, span_y: int, own_point: bool) -> tuple[float, float]:
    """(fx, fy): where a unit's sprite paints, in continuous tile coords. The
    UNCLAMPED footprint centre, so a building hanging off a map edge still
    anchors on its true centre, or the stored point for
    _sprite_keeps_own_point() consts (`own_point`) and a both-axes tie
    building (_tie_art())."""
    if own_point or _tie_art(unit, span_x, span_y):
        return unit.x, unit.y
    return _sprite_axis_centre(unit.x, span_x), _sprite_axis_centre(unit.y, span_y)


def _sprite_rise_px(unit, proj, elevations: np.ndarray, corner_rise: np.ndarray | None, fold) -> int:
    """A unit's ground rise in screen pixels at its stored point. unit_rise_px()
    takes the stored point's fractions inside its own tile (unit.x - ux), not
    the paint point's fx/fy, which only the x/y placement uses. Mixing the two
    is how this file has produced green-suite bugs before (the half-tile
    floating-sprite bug map_point_to_screen records)."""
    ux, uy = int(unit.x), int(unit.y)
    if corner_rise is None:
        return int(elevations[uy, ux]) * proj.elev_step
    return iso_geometry.unit_rise_px(
        corner_rise, ux, uy, unit.x - ux, unit.y - uy, iso_geometry.tile_nwse(fold, ux, uy)
    )


def _resolve_unit_sprite(
    scenario: LoadedScenario,
    proj: iso_geometry.IsoProjection,
    elevations: np.ndarray,
    unit_filter: UnitFilter,
    corner_rise: np.ndarray | None,
    overrides: dict[tuple[int, int], float],
    with_farms: bool,
    player_id: int,
    i: int,
    unit,
    tree_scale: float = 1.0,
    hero_glow: bool = False,
    wall_alpha: float = 1.0,
    flag_hosts: frozenset[int] | None = None,
    sliced: bool = True,
    fold: np.ndarray | None = None,
    ctx: sprite_walk_ctx.WalkContext | None = None,
) -> Contribution | None:
    """Resolves ONE unit to its sprite or farm-terrain-override contribution
    -- the per-unit body sprite_draws_by_anchor_sliced()'s loop inlined
    before Batch D's D2, extracted verbatim (byte-identical prereq) so a
    future single-unit splice can call the same logic. None means the loop's
    own `continue` (filtered out, off-map, or resolves to neither a sprite
    nor a farm override) -- the caller's contract is identical to that
    `continue`.

    A unit that draws a sprite and holds a garrison (garrison_host_ids(),
    GH #203) also paints its garrison flag pieces, slot-free, so they key on
    its anchor tile after its own pieces. `flag_hosts` is that set when the
    caller already holds it (a walk fetches it once); None looks it up.

    `i` must be the unit's own position in scenario.unit_manager.units
    [player_id] -- see wall_variant_rotation_overrides()'s own docstring for
    why that, and not a filtered/skipped counter, is the override dict's key.

    `tree_scale` (View > Layers > Small Trees) reaches only TREE_UNIT_IDS
    consts -- the same set Filters' Show Trees owns, reused rather than
    re-derived, and deliberately not terrain_units.TREE_CONSTS, which is that
    set intersected with the auto-place table and so a strict subset. This is
    where the "which consts" decision lives; unit_sprites just takes a float.
    `hero_glow` is gated here the same way, to HERO_GLOW_CONSTS (GH #39), and
    `wall_alpha` to unit_kind.wall_consts(), the set
    Filters' Show Walls owns, gates included (GH #35). A unit whose Unit
    State is ghosted (unit_state.is_ghosted()) multiplies in
    unit_state.GHOST_ALPHA and draws no garrison flag: a removed host holds
    nothing at map start. Its farm drape keeps its tiles but not its farm
    terrain (_drape_terrain()), so only its greyed outline shows.

    A multi-tile unit that does not keep its own point paints each piece per
    screen column (TASK-221, _sprite_columns()) while `sliced` and
    SPRITE_COLUMN_SLICING hold: a column run anchored off the piece's own key
    is a unit_sprites.slice_draw() of it, keyed on its column's front tile,
    with a bbox from its own shape. `sliced=False` keeps whole pieces, for
    unit_sprite_draws_at()'s ghost. A both-axes tie (_tie_art()) paints at
    its stored point, half_w left of its footprint centre, and slices its
    columns from `x0 + half_w`, as the same building on parity would; its
    occupied tiles, anchor and slots stay the footprint's. Its left-column
    strips key one tile right so a face-line unit draws whole (TASK-802).

    `ctx` (the walk's sprite_walk_ctx.WalkContext, TASK-031.24) supplies the
    per-player and per-const constants and memoizes piece lists; its
    `flag_hosts` replaces the argument. None, every caller but the walk,
    derives them per unit and is the walk's reference in tests."""
    mm = scenario.map_manager
    tile_w, tile_h = mm.map_width, mm.map_height
    half_w = proj.half_w
    if not unit_filter.matches(player_id, unit):
        return None
    bounds = unit_tile_bounds(unit, tile_w, tile_h)
    if bounds is None:
        return None
    rotation = stored_rotation(player_id, unit)
    rotation = overrides.get((player_id, i), rotation)
    ghost = unit_state.is_ghosted(unit)
    reference_id = getattr(unit, "reference_id", None)
    if ctx is None:
        team_index = scenario.team_indices[player_id]
        # Short-circuits, so the wall set is only looked up with the wall row on.
        is_faded_wall = wall_alpha < 1.0 and unit.unit_const in unit_kind.wall_consts()
        art = player_art_for(scenario, player_id)
        pieces = unit_sprites.sprite_pieces_for(
            unit.unit_const, rotation, team_index, half_w,
            tree_scale if unit.unit_const in TREE_UNIT_IDS else 1.0,
            reference_id,
            hero_glow=hero_glow and unit.unit_const in HERO_GLOW_CONSTS,
            art=art,
            alpha=(wall_alpha if is_faded_wall else 1.0) * (unit_state.GHOST_ALPHA if ghost else 1.0),
        )
        terrain_id = _terrain_overlay_for(unit.unit_const) if with_farms else None
        draped = terrain_id is not None and unit.unit_const in draped_sprite_consts()
    else:
        team_index = ctx.team_indices[player_id]
        art = ctx.arts[player_id]
        span, own_point, overlay, is_tree, is_hero, is_wall, draped = ctx.const(unit.unit_const)
        pieces = ctx.pieces(
            unit.unit_const, rotation, team_index, half_w, tree_scale if is_tree else 1.0, reference_id,
            hero_glow and is_hero, art,
            (wall_alpha if wall_alpha < 1.0 and is_wall else 1.0) * (unit_state.GHOST_ALPHA if ghost else 1.0),
        )
        terrain_id = overlay if with_farms else None
    # A pasture (draped_sprite_consts()) carries both: its drape plus its annex-tree art.
    farm_tiles: dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]] = {}
    if terrain_id is not None and (not pieces or draped):
        player_color = (scenario.player_colors if ctx is None else ctx.player_colors)[player_id]
        farm_tiles = _farm_footprint_tiles(bounds, _drape_terrain(unit, terrain_id), _unit_color(unit, player_color))
    if not pieces:
        if not farm_tiles:
            return None
        return make_contribution(id(unit), _NO_ENTRIES, _NO_ENTRIES, farm_tiles)
    if ctx is not None:
        assert flag_hosts is None, "a walk context carries its own flag_hosts"
        flag_hosts = ctx.flag_hosts
    if not ghost and reference_id in (garrison_host_ids(scenario) if flag_hosts is None else flag_hosts):
        # A new list: sprite_pieces_for()'s may be a cached one.
        pieces = [*pieces, *unit_sprites.garrison_flag_pieces_for(unit.unit_const, team_index, half_w, art)]

    if ctx is None:
        span_x, span_y = tile_span(unit.unit_const, NON_BUILDING_SPAN)
        own_point = _sprite_keeps_own_point(unit.unit_const)
    else:
        span_x, span_y = span
    fx, fy = _sprite_paint_point(unit, span_x, span_y, own_point)
    ux, uy = int(unit.x), int(unit.y)
    rise_px = _sprite_rise_px(unit, proj, elevations, corner_rise, fold)
    # The trailing `+ half_h` and rise_px-inside-the-round() are both
    # load-bearing; map_point_to_screen's own docstring records why.
    ax, ay = iso_geometry.map_point_to_screen(fx, fy, rise_px, proj)

    # A piece carrying its own depth slot paints at THAT footprint tile's
    # moment instead of the unit's single anchor, which is what lets a unit
    # stand between a town centre's back and front pieces. Slotting moves
    # ordering only, never a pixel: px/py below are unchanged either way.
    occupied = None if own_point else unit_occupied_tiles(unit, tile_w, tile_h)
    anchor = (ux, uy) if own_point else unit_sprites.sprite_anchor_tile(occupied)
    columns = sliced and SPRITE_COLUMN_SLICING and occupied is not None and len(occupied) > 1
    # A tie's art paints half_w left of its footprint; its columns slice as the footprint's (TASK-779).
    slice_dx = _tie_column_offset(unit, span_x, span_y, half_w) if columns else 0
    # Not slice_dx != 0: the review pack's `unshifted` inject patches _tie_column_offset() alone.
    tie_face = columns and TIE_FACE_LINE_IN_FRONT and _tie_art(unit, span_x, span_y)
    tile_x0, tile_x1, tile_y0, tile_y1 = bounds
    # The unclamped footprint start, matching how a slot offset was derived;
    # bounds is already map-clamped and is the wrong origin to add to.
    slot_x0, slot_y0 = _span_start(unit.x, span_x), _span_start(unit.y, span_y)
    by_anchor: dict[tuple[int, int], list[tuple[tuple, int, int, int, float]]] = {}
    bboxes: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    span = (span_x, span_y)
    for piece in pieces:
        px, py = ax + piece.dx, ay + piece.dy
        order = _sprite_order(piece, fx, fy, span)
        if piece.slot is None:
            key = anchor
        else:
            key = (
                min(max(slot_x0 + piece.slot[0], tile_x0), tile_x1 - 1),
                min(max(slot_y0 + piece.slot[1], tile_y0), tile_y1 - 1),
            )
        draw = piece.draw
        h, w = draw.rgba.shape[:2]
        x0, y0 = px - draw.hotspot_x, py - draw.hotspot_y
        runs = _sprite_columns(occupied, key, x0 + slice_dx, w, proj, tie=tie_face) if columns else ((key, 0, w, False),)
        for run_key, c0, c1, moved in runs:
            if c0 == 0 and c1 == w and not moved:
                run_draw = draw
            else:
                run_draw = unit_sprites.slice_draw(draw, c0, c1, key if moved else None)
            by_anchor.setdefault(run_key, []).append((run_draw.packed, px, py, rise_px, order))
            run_bbox = (x0 + c0, y0, x0 + c1, y0 + h)
            bbox = bboxes.get(run_key)
            bboxes[run_key] = run_bbox if bbox is None else (
                min(bbox[0], run_bbox[0]),
                min(bbox[1], run_bbox[1]),
                max(bbox[2], run_bbox[2]),
                max(bbox[3], run_bbox[3]),
            )
    return make_contribution(id(unit), by_anchor, bboxes, farm_tiles)


@dataclass(frozen=True)
class SpriteMemo:
    """Per-unit contribution (make_contribution()) memo for one chunk-cache level, so a
    wholesale sprite-layer rebuild re-resolves only the units whose inputs
    changed and re-merges the rest (2026-09-25 sprite-contribution memo plan).

    `invariants` is everything _resolve_unit_sprite() reads that is the same
    for every unit of a walk (see _sprite_memo_invariants()). A walk given a
    memo whose invariants differ treats it as empty, so a Layers flip, a proj
    change or a Stepped/Sloped mix-up can never serve a stale contribution,
    whatever order a caller swaps its state in.

    `entries` maps id(unit) to (unit, key, contribution). Holding the unit
    keeps its id from being reused while the entry lives; the `is` check on
    lookup guards it anyway. contribution may be None (resolved to nothing).
    A key differing only in its height sample (_sprite_memo_key()) re-anchors
    the contribution vertically instead of re-resolving it (TASK-050); an
    unsampleable height on either side still re-resolves.
    The unit filter is not part of either: matches() runs before every
    lookup, since a garrison edit changes it without touching any key field.

    Never mutated after construction: a walk builds a fresh one holding only
    the units it saw, so deleted units drop out, and a warm still walking an
    older memo keeps getting correct (fully keyed) answers from it."""

    invariants: tuple = ()
    entries: dict = field(default_factory=dict)


def _sprite_memo_invariants(
    proj, mm, corner_rise, with_farms, tree_scale, hero_glow, wall_alpha=1.0
) -> tuple:
    return (
        proj, mm.map_width, mm.map_height, corner_rise is not None, with_farms, tree_scale, hero_glow, wall_alpha,
        mod_graphics.generation(), unit_sprites.hi_res_generation(), game_dataset.generation(),
        SPRITE_COLUMN_SLICING, GHOST_FARM_OUTLINE_ONLY, sprite_fade.FADE_SLOTTED_IN_PLACE, TIE_ART_AT_STORED_POINT,
        TIE_FACE_LINE_IN_FRONT,
    )


def _walk_const_record(unit_const: int) -> sprite_walk_ctx.ConstRecord:
    """One const's per-walk constants for sprite_walk_ctx.WalkContext, from the
    helpers _resolve_unit_sprite() calls without a context."""
    return (
        tile_span(unit_const, NON_BUILDING_SPAN), _sprite_keeps_own_point(unit_const), _terrain_overlay_for(unit_const),
        unit_const in TREE_UNIT_IDS, unit_const in HERO_GLOW_CONSTS, unit_const in unit_kind.wall_consts(),
        unit_const in draped_sprite_consts(),
    )


def walk_context(scenario, flag_hosts: frozenset[int]) -> sprite_walk_ctx.WalkContext:
    return sprite_walk_ctx.WalkContext(scenario, flag_hosts, _walk_const_record)


def _sprite_memo_key(
    scenario, heights: list, sloped: bool, overrides: dict, player_id: int, i: int, unit,
    ctx: sprite_walk_ctx.WalkContext, folds: list | None = None,
) -> tuple:
    """Every per-unit input of _resolve_unit_sprite() that isn't a memo
    invariant. `heights` is elevations (Stepped) or corner_rise (Sloped) as
    nested lists, read with the resolver's own indices so an elevation edit
    under a unit changes its key; Sloped keys the four corners, which with
    x/y and the tile's fold (`folds`, tile_folds() as nested lists; a fold
    can flip with all four corners unchanged) fully determine
    unit_rise_px(). An index the resolver would fail on
    keys as None and the resolver decides. The walk's `ctx` supplies team,
    colour, art and `flag_hosts` (the walk's garrison_host_ids()): whether the unit draws a garrison flag is set by
    other units' links, which no field of its own carries (GH #203). The
    Unit State fade (unit_state.is_ghosted()) is keyed too.

    The height sample is the last element (TASK-050): a miss in it alone
    reuses the contribution through _reanchor_contribution(). An input a
    sprite's look or x depends on never goes there. Flat, so an exact hit
    compares one tuple as before."""
    ux, uy = int(unit.x), int(unit.y)
    try:
        if sloped:
            row, below = heights[uy], heights[uy + 1]
            rise = (row[ux], row[ux + 1], below[ux], below[ux + 1], folds is not None and folds[uy][ux])
        else:
            rise = heights[uy][ux]
    except IndexError:
        rise = None
    reference_id = getattr(unit, "reference_id", None)
    return (
        unit.x, unit.y, unit.unit_const,
        overrides.get((player_id, i), stored_rotation(player_id, unit)),
        reference_id, player_id,
        ctx.team_indices[player_id], ctx.player_colors[player_id],
        ctx.arts[player_id], reference_id in ctx.flag_hosts, unit_state.is_ghosted(unit), rise,
    )


def _reanchor_contribution(
    contribution: Contribution | None, unit, proj, elevations, corner_rise, fold,
    ctx: sprite_walk_ctx.WalkContext,
) -> Contribution | None:
    """A memoized contribution moved to its unit's live ground height
    (TASK-050), for a key that differs from the memo's in its height sample
    only. Nothing a sprite resolves (art, pieces, column slices, keys, order,
    x) reads height, so only py, the bbox y bounds and each entry's rise move.
    The old rise is the entries' own, so the old ay is recomputed exactly; dy
    is the difference of the two rounded ays, never of the rises. None and a
    farm-only contribution carry no vertical data and come back as they are."""
    if contribution is None or len(contribution) == 2:
        return contribution
    old_rise = contribution[5][3]
    new_rise = _sprite_rise_px(unit, proj, elevations, corner_rise, fold)
    if new_rise == old_rise:
        return contribution
    span, own_point = ctx.const(unit.unit_const)[:2]
    fx, fy = _sprite_paint_point(unit, *span, own_point)
    dy = (
        iso_geometry.map_point_to_screen(fx, fy, new_rise, proj)[1]
        - iso_geometry.map_point_to_screen(fx, fy, old_rise, proj)[1]
    )
    return contribution_lifted(contribution, dy, new_rise)


def memo_contribution(
    entry, key: tuple, scenario, proj, elevations, unit_filter, corner_rise, overrides, with_farms: bool,
    player_id: int, i: int, unit, tree_scale: float, hero_glow: bool, wall_alpha: float, fold, ctx,
) -> Contribution | None:
    """A filter-visible unit's contribution given its old memo `entry` and
    fresh `key`: the entry's on an exact hit, re-anchored on a height-only
    miss (TASK-050), else resolved. The walk's memo branch and the provisional
    view job (render_cache_provisional) share it, so the two cannot differ."""
    if entry is not None and entry[0] is unit and entry[1] == key:
        return entry[2]
    if (
        entry is not None and entry[0] is unit and key[-1] is not None
        and entry[1][-1] is not None and entry[1][:-1] == key[:-1]
    ):
        return _reanchor_contribution(entry[2], unit, proj, elevations, corner_rise, fold, ctx)
    return _resolve_unit_sprite(
        scenario, proj, elevations, unit_filter, corner_rise, overrides, with_farms,
        player_id, i, unit, tree_scale, hero_glow, wall_alpha, fold=fold, ctx=ctx,
    )


def _accumulate_contribution(
    contribution: Contribution,
    by_anchor: dict[tuple[int, int], list | tuple],
    bboxes: dict[tuple[int, int], tuple[int, int, int, int]],
    skip_ids: set[int],
    farm_by_tile: dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]],
) -> None:
    """Merges one unit's contribution into a layer's four collections, in
    place. The wholesale walk and the chunk caches' unit splice both call it,
    so a splice that feeds units in walk order builds the walk's exact layer.
    Copies out of the contribution, never aliasing it, and never mutates a
    built layer's tuple: a key whose value is a tuple is thawed first, a new
    list stored back under the key and merged into (TASK-031.106). The caller
    refreezes (freeze_anchors()).

    A by_anchor list is its unmoved entries, then its moved column slices
    (is_moved(), unit_sprites.MovedSlice, TASK-221) stable-sorted by their piece's own
    key in depth order: each moved slice paints after every unmoved entry at
    its tile, and moved ones keep the order they painted in when each sat at
    its own key (pasture slots are not in depth order in the piece list).

    With SUBTILE_SPRITE_ORDER (TASK-016), each unmoved entry goes before the
    first unmoved entry whose order (_sprite_order(), the entry's last field)
    is strictly greater, scanning from just after this contribution's
    previous entry at the key. So ties keep walk order, a unit's own pieces
    keep their list order whatever their values, and an empty tile is a plain
    append. That is a stable sort only while a contribution's own values never
    decrease at one key, true of every shipped composite; a garrison flag
    appended after a Town Center's front piece is the known exception. Off, unmoved
    entries append in walk order. This merge is the order's only source:
    every consumer paints by_anchor as it stands."""
    if contribution[1]:
        # Later unit wins on overlap -- overlapping farms can't
        # happen in-game, but a scenario file can contain them, and a
        # byte-identity test needs a deterministic answer.
        farm_by_tile.update(contribution[1])
    ordered = SUBTILE_SPRITE_ORDER
    # contribution_runs() inlined: this is the warm walk's per-unit hot path. A packed
    # draw of length 4 is a moved slice (is_moved()), its [3] its piece's own key.
    stop, end = 2, len(contribution)
    while stop < end:
        key, own, start = contribution[stop], contribution[stop + 1], stop + 3
        stop = start + contribution[stop + 2]
        merged = by_anchor.get(key)
        if merged is None:
            merged = by_anchor[key] = []
        elif type(merged) is tuple:
            merged = by_anchor[key] = list(merged)
        # Where this contribution's next unmoved entry may go, at the earliest.
        lo = 0
        for i in range(start, stop):
            entry = contribution[i]
            draw = entry[0]
            if ordered and len(draw) != 4:
                at, n, order = lo, len(merged), entry[4]
                while at < n and len((other := merged[at])[0]) != 4 and other[4] <= order:
                    at += 1
                merged.insert(at, entry)
                lo = at + 1
                continue
            if len(draw) == 4:
                own_key = draw[3]
                depth = (own_key[1] - own_key[0], own_key[0])
                at = len(merged)
                while at and len(prev := merged[at - 1][0]) == 4 and (
                    (prev_key := prev[3])[1] - prev_key[0], prev_key[0]
                ) > depth:
                    at -= 1
            elif not merged or len(merged[-1][0]) != 4:
                merged.append(entry)
                continue
            else:
                at = len(merged) - 1
                while at and len(merged[at - 1][0]) == 4:
                    at -= 1
            merged.insert(at, entry)
        bbox = bboxes.get(key)
        bboxes[key] = own if bbox is None else (
            min(bbox[0], own[0]),
            min(bbox[1], own[1]),
            max(bbox[2], own[2]),
            max(bbox[3], own[3]),
        )
    skip_ids.add(contribution[0])


def freeze_anchors(by_anchor: dict[tuple[int, int], list | tuple], keys=None) -> None:
    """Turns each list value of `by_anchor` among `keys` (every key when None)
    into a tuple, in place (TASK-031.106): a built layer's values are tuples,
    which gc untracks. A key absent from the dict is skipped, so a splice may
    pass keys it cleared. Values only, so `keys` may be a live view."""
    for key in by_anchor if keys is None else keys:
        value = by_anchor.get(key)
        if type(value) is list:
            by_anchor[key] = tuple(value)


# The walk's freeze phase: keys per step (about 0.3 ms), read at call time so a test can patch it.
ANCHOR_FREEZE_SLICE = 2048
# What the walk yields before each freeze slice, so Perf Trace names the step `<label> freeze`.
FREEZE_STEP = object()
# What the provisional view walk yields before each closure slice (TASK-838): `<label> closure`.
CLOSURE_STEP = object()


def sprite_draws_by_anchor_sliced(
    scenario: LoadedScenario,
    proj: iso_geometry.IsoProjection,
    elevations: np.ndarray,
    unit_filter: UnitFilter = UnitFilter(),
    corner_rise: np.ndarray | None = None,
    with_farms: bool = True,
    tree_scale: float = 1.0,
    hero_glow: bool = False,
    wall_alpha: float = 1.0,
    memo: SpriteMemo | None = None,
    fold: np.ndarray | None = None,
) -> Generator[object, None, SpriteLayer | tuple[SpriteLayer, SpriteMemo]]:
    """sprite_draws_by_anchor() as a resumable generator -- one yield per
    unit, so level_warm.LevelWarmer can advance it a few milliseconds at a
    time and resume on the next event-loop tick. Each yield hands out the
    unit about to be resolved (no allocation; every drain ignores it), which
    Perf Trace's level-warm `max step` names. After the last unit, a freeze
    phase turns by_anchor's lists into tuples (freeze_anchors(), TASK-031.106),
    ANCHOR_FREEZE_SLICE keys per step, each step preceded by a FREEZE_STEP
    yield: ceil(keys / ANCHOR_FREEZE_SLICE) more yields, none for no keys.
    See that function for what
    the result actually is; this is a pure control-flow extraction of its
    body, and it is the ONLY copy of that walk (the public function above is
    a thin drain of this one), so the two can't drift.

    The SpriteLayer is the generator's RETURN value (StopIteration.value),
    never a yielded one: a partially-built layer must never be observable,
    since installing one would leave units silently missing from the level.

    The yield sits at the TOP of the per-unit body, before the filter and
    bounds `continue`s, so granularity is one yield per unit even for a walk
    that skips most of them -- a filtered-out unit costs a resume, not a
    whole unbounded run. Batch D's D2: the per-unit resolution itself is
    _resolve_unit_sprite() -- this loop only does the yield and the
    accumulation into by_anchor/bboxes/skip_ids/farm_by_tile.

    memo (a SpriteMemo, possibly empty): reuse its contributions for units
    whose key is unchanged and return (layer, fresh memo) instead of the
    layer alone. None keeps the exact memo-free walk. The merge below copies
    out of every contribution into its own lists, so a memoized one
    stays untouched by later layer splices."""
    iso_geometry.require_fold(corner_rise, fold, "sprite_draws_by_anchor()")
    overrides = wall_variant_rotation_overrides(scenario)
    ctx = walk_context(scenario, garrison_host_ids(scenario))
    by_anchor: dict[tuple[int, int], list] = {}
    bboxes: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    skip_ids: set[int] = set()
    farm_by_tile: dict[tuple[int, int], tuple[int | None, tuple[int, int, int], int]] = {}
    if memo is not None:
        invariants = _sprite_memo_invariants(
            proj, scenario.map_manager, corner_rise, with_farms, tree_scale, hero_glow, wall_alpha,
        )
        old = memo.entries if memo.invariants == invariants else {}
        entries: dict[int, tuple] = {}
        sloped = corner_rise is not None
        # A snapshot: a warm that outlives an edit under a unit is refused at install.
        heights = (corner_rise if sloped else elevations).tolist()
        folds = fold.tolist() if sloped and fold is not None else None

    for player_id, units in enumerate(scenario.unit_manager.units):
        for i, unit in enumerate(units):
            yield unit
            if memo is None:
                contribution = _resolve_unit_sprite(
                    scenario, proj, elevations, unit_filter, corner_rise, overrides, with_farms,
                    player_id, i, unit, tree_scale, hero_glow, wall_alpha, fold=fold, ctx=ctx,
                )
            else:
                if not unit_filter.matches(player_id, unit):
                    # Carried over unchecked, so re-showing a filter costs no resolves.
                    entry = old.get(id(unit))
                    if entry is not None:
                        entries[id(unit)] = entry
                    continue
                key = _sprite_memo_key(scenario, heights, sloped, overrides, player_id, i, unit, ctx, folds)
                contribution = memo_contribution(
                    old.get(id(unit)), key, scenario, proj, elevations, unit_filter, corner_rise, overrides,
                    with_farms, player_id, i, unit, tree_scale, hero_glow, wall_alpha, fold, ctx,
                )
                entries[id(unit)] = (unit, key, contribution)
            if contribution is not None:
                _accumulate_contribution(contribution, by_anchor, bboxes, skip_ids, farm_by_tile)
    # The freeze phase: a yield BEFORE each slice, so the first never shares the last unit's step.
    keys, step = list(by_anchor), ANCHOR_FREEZE_SLICE
    for at in range(0, len(keys), step):
        yield FREEZE_STEP
        freeze_anchors(by_anchor, keys[at:at + step])
    layer = SpriteLayer(
        by_anchor=by_anchor, bboxes=bboxes, skip_ids=frozenset(skip_ids), farm_by_tile=farm_by_tile
    )
    if memo is None:
        return layer
    return layer, SpriteMemo(invariants, entries)


def merge_sprite_bboxes(
    building_bboxes: dict[tuple[int, int], tuple[int, int, int, int]], sprites: SpriteLayer
) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    """building_bboxes unioned with a SpriteLayer's own, so composite_rect_iso
    pulls a sprite's anchor tile in as a bystander.

    **This is the half of P3-g3 that is easiest to skip and ships a VISIBLE
    chunk-seam clip rather than a latent bug.** _building_bboxes_iso is gated
    to span > 1 units, on the stated grounds that a single-tile object "can't
    make a neighbour a bystander". Sprites break that premise outright: a
    villager's sprite is a 200x200 native canvas against a 64x32 diamond, so
    even a 1x1 unit's pixels reach several tiles away and across chunk
    boundaries. Merging here lifts that gate for sprite-bearing units only,
    while a unit that fell back to a mark keeps today's behaviour exactly.

    Only ever grows a bbox, never shrinks one -- a coarser bystander flag is a
    no-op extra paint, per composite_rect_iso's own accepted tradeoff.

    A drain of merge_sprite_bboxes_sliced(), the only copy of the loop."""
    return _drain(merge_sprite_bboxes_sliced(building_bboxes, sprites))


def merge_sprite_bboxes_sliced(
    building_bboxes: dict[tuple[int, int], tuple[int, int, int, int]], sprites: SpriteLayer
) -> Generator[None, None, dict[tuple[int, int], tuple[int, int, int, int]]]:
    """merge_sprite_bboxes() as a resumable generator, at most ASSEMBLY_SLICE
    sprite keys per step. The merged dict is the return value."""
    if not sprites.bboxes:
        return building_bboxes
    step = ASSEMBLY_SLICE
    merged = dict(building_bboxes)
    for seen, (key, bbox) in enumerate(sprites.bboxes.items()):
        if seen and seen % step == 0:
            yield
        prior = merged.get(key)
        merged[key] = bbox if prior is None else (
            min(prior[0], bbox[0]),
            min(prior[1], bbox[1]),
            max(prior[2], bbox[2]),
            max(prior[3], bbox[3]),
        )
    return merged
