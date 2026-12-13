"""Footprint-aware unit hit-testing and selection geometry -- phase 3's
P3-c.

Qt-free on purpose, so it can be tested in the default tier without a `gui`
mark: unit_polygons() returns plain coordinate tuples and the viewer turns
them into QPolygonF. Import direction is one-way (render -> unit_filter,
unit_pick -> render), so there is no cycle.

Why an index rather than a scan
-------------------------------
This project's example scenarios reach ~10,871 units in one file. Neither
existing per-unit structure can answer "which unit is under this pixel":

- render_units._units_by_tile() is keyed on footprint tiles too, but it is a paint
  structure, not an identity one: its values are (unit, color) pairs with no
  `order`, no player_id, and no stable address, so it cannot disambiguate
  stacked units or survive a selection across a rebuild. It is also rebuilt
  on a different schedule -- it is filter-scoped like this index, but lives
  inside the chunk caches.
- render_flat._flat_unit_draws() is pixel-space, drops unit identity entirely,
  and is a construction-time snapshot held inside a chunk cache.

UnitIndex is therefore a third structure, keyed on every tile in a unit's
FOOTPRINT. That is what makes "click a building anywhere on its 4x4 slab"
work without a symmetric-radius search around its anchor tile -- deliberately
not added; the footprint expansion already answers the question exactly.

The two asymmetries this module exists to respect
-------------------------------------------------
Both are load-bearing, and both make the obvious reuse wrong:

1. render_units._unit_iso_footprint() paints every footprint tile at the unit's
   OWN tile's elevation, so a multi-tile building is a flat slab at one
   height. iso_geometry.screen_to_tile() is therefore NOT reusable for unit
   picking: it gates each candidate on `int(elevations[y, x]) == e`, which
   is exactly the wrong test for a unit diamond sitting over a tile at a
   different terrain height. pick_unit() reuses its *structure* and swaps
   that gate.
2. For the same reason a unit's highlight is not a union of per-tile terrain
   polygons -- every diamond sits at the unit's own elevation, not each
   footprint tile's own.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from descape import iso_geometry, render_sloped, render_sprites, render_units, unit_kind
from descape.terrain_palette import BUILDING_TILE_SPANS, tile_span
from descape.unit_filter import UnitFilter

# pick_unit()'s "the caller did not resolve a tile" default, distinct from an
# explicit None (which means "no terrain under this pixel"); see its docstring.
UNRESOLVED_TILE = object()


@dataclass(frozen=True)
class UnitEntry:
    """One pickable unit, with everything a pick or an inspector needs and
    nothing that would go stale.

    own_x/own_y are int(unit.x)/int(unit.y) -- the tile whose elevation the
    whole footprint is drawn at (see this module's asymmetry 1), not a
    footprint corner.
    """

    player_id: int
    unit: object  # AoE2ScenarioParser Unit; duck-typed, see render_units.py
    own_x: int
    own_y: int
    order: int
    # The by_tile rect this entry is registered under; None means no by_tile
    # membership (moved off-map, or a transient entry built outside any index).
    bounds: tuple[int, int, int, int] | None = field(default=None, compare=False)

    @property
    def rank(self) -> tuple[int, int]:
        """Paint order: player first, then index order, which is a rebuild's
        relative order after a build and after any number of appends,
        removals and slot-reusing re-adds (TASK-764)."""
        return (self.player_id, self.order)


@dataclass
class UnitIndex:
    """Footprint-expanded unit index -- built once per (scenario, filter),
    reused by every pick.

    Stores TILE COORDINATES ONLY, never elevations. That is deliberate: a
    terrain or elevation edit therefore never invalidates this index, and
    only a filter change or (phase 3.5) a unit mutation does. Elevation is
    read live from the caller's own elevations array at pick time, which is
    the same array MapView keeps in sync -- so a pick can never act on a
    stale height snapshot.
    """

    # Indexed by `order`; None is a removed unit's tombstone (TASK-764), so
    # iterate through live(), never this list directly.
    entries: list[UnitEntry | None] = field(default_factory=list)
    # Every tile in each unit's footprint, not just its own tile.
    by_tile: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    # (player_id, reference_id) -> entry. THE stable address of a unit: a
    # list index or object identity would not survive phase 3.5's add/remove.
    by_key: dict[tuple[int, int], UnitEntry] = field(default_factory=dict)
    # A removed key's old `order`, which a re-add (an undone Delete) may reuse.
    freed: dict[tuple[int, int], int] = field(default_factory=dict)
    tombstones: int = 0

    def entry_for_key(self, key: tuple[int, int]) -> UnitEntry | None:
        return self.by_key.get(key)

    def live(self):
        """Every indexed entry in `order`, skipping tombstones."""
        return (entry for entry in self.entries if entry is not None)

    def live_count(self) -> int:
        return len(self.by_key)

    def needs_compaction(self, extra: int = 0) -> bool:
        """Whether a patching caller should rebuild instead, `extra` more
        tombstones counted: only a rebuild clears them."""
        return self.tombstones + extra > max(1024, len(self.entries) // 4)


def unit_key(player_id: int, unit) -> tuple[int, int]:
    """The identity phase 3 selects by, resolved late through
    UnitIndex.by_key rather than held as an object reference."""
    return (player_id, unit.reference_id)


def build_index(scenario, unit_filter: UnitFilter = UnitFilter()) -> UnitIndex:
    """Builds the index in EXACTLY render_flat._flat_unit_draws()/render_units._units_by_tile()'s
    own player-then-unit-list iteration order. UnitEntry.rank, not `order`,
    is the paint order: patch_index_for_add() appends, and `rank` sorts that
    append into its owner's block where a rebuild would put it.

    Filtered units are absent entirely rather than flagged, so a hidden unit
    is not pickable -- the same object drives what's drawn and what's
    selectable, and the two cannot disagree.

    Off-map units (render_units.unit_tile_bounds() returns None) are dropped,
    exactly as _flat_unit_draws() already drops them. `order` is therefore an
    index over the SURVIVING units, not a position in unit_manager.units.
    That is fine because rank only ever compares it relatively, and dropping
    a prefix-consistent subset preserves relative order -- but it does mean
    order is not a stable unit address. by_key is. A fresh build is dense;
    patch_index_for_remove() leaves holes (tombstones) and appends leave
    orders out of player order, so no caller may rely on density.
    """
    mm = scenario.map_manager
    tile_w, tile_h = mm.map_width, mm.map_height
    index = UnitIndex()

    for player_id, units in enumerate(scenario.unit_manager.units):
        for unit in units:
            if not unit_filter.matches(player_id, unit):
                continue
            bounds = render_units.unit_tile_bounds(unit, tile_w, tile_h)
            if bounds is None:
                continue
            _append_entry(index, player_id, unit, bounds)
    return index


def _append_entry(
    index: UnitIndex, player_id: int, unit, bounds: tuple[int, int, int, int], order: int | None = None
) -> UnitEntry:
    """The shared tail of build_index()'s per-unit loop and
    patch_index_for_add() (Batch D's D4): adds one new entry at
    `order = len(index.entries)` (or into the tombstone at `order`) and
    registers it in by_key/by_tile, so a single Place gets the same
    footprint and key a full rebuild would give that unit. Not the same
    `order`, but the same relative `rank`: the owner's block sorts first
    (see build_index())."""
    tile_x0, tile_x1, tile_y0, tile_y1 = bounds
    entry = UnitEntry(
        player_id=player_id,
        unit=unit,
        own_x=int(unit.x),
        own_y=int(unit.y),
        order=len(index.entries) if order is None else order,
        bounds=bounds,
    )
    if order is None:
        index.entries.append(entry)
    else:
        index.entries[order] = entry
    index.by_key[unit_key(player_id, unit)] = entry
    for ty in range(tile_y0, tile_y1):
        for tx in range(tile_x0, tile_x1):
            index.by_tile.setdefault((tx, ty), []).append(entry.order)
    return entry


def _drop_from_tiles(index: UnitIndex, order: int, bounds: tuple[int, int, int, int]) -> None:
    x0, x1, y0, y1 = bounds
    for ty in range(y0, y1):
        for tx in range(x0, x1):
            orders = index.by_tile.get((tx, ty))
            if not orders:
                continue
            remaining = [o for o in orders if o != order]
            if remaining:
                index.by_tile[(tx, ty)] = remaining
            else:
                del index.by_tile[(tx, ty)]


# How far a positioned add walks its player's list for an indexed neighbour.
_NEIGHBOUR_WALK_CAP = 64
_TOO_FAR = object()


def _neighbour_order(index: UnitIndex, player_id: int, units, at: int, step: int):
    """The `order` of the nearest indexed unit before (step -1) or after (+1)
    position `at` in its player's list, None when the list ends first, or
    _TOO_FAR past the walk cap, or when a duplicated reference_id makes the
    neighbour's key name another unit."""
    for distance in range(1, _NEIGHBOUR_WALK_CAP + 1):
        position = at + step * distance
        if not 0 <= position < len(units):
            return None
        entry = index.by_key.get(unit_key(player_id, units[position]))
        if entry is not None:
            return entry.order if entry.unit is units[position] else _TOO_FAR
    return _TOO_FAR


def patch_index_for_add(
    scenario, index: UnitIndex, player_id: int, unit, unit_filter: UnitFilter = UnitFilter(), at: int | None = None
) -> bool:
    """UnitIndex update for one added unit. With `at` None (a Place, Batch
    D's D4) it appends: every existing entry's `order` stays valid, and the
    new entry's `rank` sorts after its own player's units and before every
    later player's, which is right for a unit at its list's tail.

    `at` is the unit's position in its player's list, for an add that may
    land mid-list (an undone Delete, TASK-764). The entry takes its own key's
    tombstone when that slot still ranks between its nearest indexed
    neighbours, else appends when no indexed unit follows it (a Cut then
    same-document Paste, which reuses the key at the tail). Otherwise only a
    rebuild can rank it: False, the caller's cue to rebuild. Also False when
    `at` does not hold `unit` or the key is already indexed.

    True, a no-op, if the filter hides the new unit or it landed off-map,
    matching build_index()'s own two drop conditions."""
    if not unit_filter.matches(player_id, unit):
        return True
    mm = scenario.map_manager
    bounds = render_units.unit_tile_bounds(unit, mm.map_width, mm.map_height)
    if bounds is None:
        return True
    key = unit_key(player_id, unit)
    if at is None:
        index.freed.pop(key, None)
        _append_entry(index, player_id, unit, bounds)
        return True
    units = scenario.unit_manager.units[player_id]
    if not 0 <= at < len(units) or units[at] is not unit or key in index.by_key:
        return False
    low = _neighbour_order(index, player_id, units, at, -1)
    high = _neighbour_order(index, player_id, units, at, 1)
    if low is _TOO_FAR or high is _TOO_FAR:
        return False
    slot = index.freed.pop(key, None)
    if (
        slot is not None
        and index.entries[slot] is None
        and (low is None or low < slot)
        and (high is None or slot < high)
    ):
        index.tombstones -= 1
        _append_entry(index, player_id, unit, bounds, order=slot)
        return True
    if high is None:
        _append_entry(index, player_id, unit, bounds)
        return True
    return False


def patch_index_for_remove(index: UnitIndex, player_id: int, unit) -> bool:
    """UnitIndex update for one removed unit (TASK-764): drops its key and
    by_tile membership and leaves a tombstone at its `order`, so every other
    entry's `order`, and with it every relative `rank`, is untouched. The
    slot is remembered in `freed` for a later re-add. A no-op for a unit
    with no entry (filtered, or never indexed). False, untouched, when the
    key's entry is another unit (a reference_id placed twice): only a
    rebuild indexes duplicates as build_index() does."""
    key = unit_key(player_id, unit)
    entry = index.by_key.get(key)
    if entry is None:
        return True
    if entry.unit is not unit:
        return False
    del index.by_key[key]
    if entry.bounds is not None:
        _drop_from_tiles(index, entry.order, entry.bounds)
    index.entries[entry.order] = None
    index.tombstones += 1
    index.freed[key] = entry.order
    return True


def patch_index_for_splices(scenario, index: UnitIndex, splices, unit_filter: UnitFilter = UnitFilter()) -> bool:
    """UnitIndex update for an undo or redo's render_cache_splice.UnitSplice
    list (TASK-764), in list order: each unit is moved, removed or (re-)added
    by whether a rebuild would index it now (its new own tile, the filter,
    on-map bounds), so a field edit that flips filter membership is covered
    too. An add takes `splice.index` as its list position. False, after a
    partial patch, when a rebuild is needed instead: an add only a rebuild
    can rank, a key held by another unit, or too many tombstones."""
    if index.needs_compaction(extra=len(splices)):
        return False
    mm = scenario.map_manager
    for splice in splices:
        unit = splice.unit
        old_player = splice.player_id if splice.old_player_id is None else splice.old_player_id
        old_key, new_key = unit_key(old_player, unit), unit_key(splice.player_id, unit)
        wanted = (
            splice.new_own_tile is not None
            and unit_filter.matches(splice.player_id, unit)
            and render_units.unit_tile_bounds(unit, mm.map_width, mm.map_height) is not None
        )
        held = index.by_key.get(old_key)
        if held is not None and held.unit is not unit:
            return False  # a reference_id placed twice
        indexed = held is not None
        if indexed and (old_key != new_key or not wanted):
            patch_index_for_remove(index, old_player, unit)
            indexed = False
        if not wanted:
            continue
        if indexed:
            patch_index_for_move(scenario, index, splice.player_id, unit)
        elif new_key not in index.by_key and not patch_index_for_add(
            scenario, index, splice.player_id, unit, unit_filter, at=splice.index
        ):
            return False
    return True


_STORED_BOUNDS = object()


def patch_index_for_move(
    scenario, index: UnitIndex, player_id: int, unit, old_bounds=_STORED_BOUNDS
) -> None:
    """Move-only UnitIndex update (Batch D's D4): a move never adds, removes
    or reorders entries, so `order` -- and every OTHER entry's `by_tile`
    membership -- stays untouched; only the moved entry's own_x/own_y and
    its own by_tile membership need to change.

    `unit` must already hold its POST-edit x/y (this is called after the
    model mutation, mirroring render_cache_splice.UnitSplice's own convention) --
    `old_bounds` is the caller's (D5's) own pre-edit
    render_units.unit_tile_bounds() result, since this function has no other way
    to recover the unit's old footprint once its coordinates have already
    moved. Uses unit_tile_bounds()'s RECT throughout, exactly as
    build_index() does -- not unit_occupied_tiles()'s sparse footprint --
    so by_tile membership matches what a full rebuild would produce.

    Scoped to a plain position change: a span-changing edit (gate
    orientation's set_unit_const) needs its OLD and NEW rects individually,
    which this function's single `old_bounds` parameter doesn't carry, and
    is out of scope here the same way it is for
    render_cache_splice._splice_eligible()'s wall/connector guard -- a caller
    should route that case through a full build_index() instead.

    `old_bounds` None is an entry this function itself left off-map (the
    new-bounds branch below keeps it without by_tile membership), so there is
    nothing to remove (TASK-468). Omitted, it is the entry's stored rect
    (UnitEntry.bounds, TASK-764), which a caller without the old state
    (undo/redo) relies on.

    A no-op if `unit` has no entry (filtered out, or never in the index to
    begin with) -- the caller's job to fall back to a full rebuild for those
    cases, mirroring UnitEntry's own by_key contract."""
    entry = index.by_key.get(unit_key(player_id, unit))
    if entry is None:
        return
    if old_bounds is _STORED_BOUNDS:
        old_bounds = entry.bounds
    if old_bounds is not None:
        _drop_from_tiles(index, entry.order, old_bounds)

    mm = scenario.map_manager
    new_bounds = render_units.unit_tile_bounds(unit, mm.map_width, mm.map_height)
    new_entry = replace(entry, own_x=int(unit.x), own_y=int(unit.y), bounds=new_bounds)
    index.entries[entry.order] = new_entry
    index.by_key[unit_key(player_id, unit)] = new_entry
    if new_bounds is None:
        return
    new_x0, new_x1, new_y0, new_y1 = new_bounds
    for ty in range(new_y0, new_y1):
        for tx in range(new_x0, new_x1):
            index.by_tile.setdefault((tx, ty), []).append(entry.order)


def _flat_key(entry: UnitEntry, draped: bool = False) -> tuple[int, tuple[int, int]]:
    """Flat's paint order is composite_rect_flat()'s own: it selects hits
    with np.nonzero (ascending indices, i.e. overlay_units' order) and blits
    opaque rects in that order, so last-drawn wins outright. `rank` is that
    order. A draped farm (GH #150) paints in the terrain pass, so it ranks
    under every other unit on its tile, as in _stepped_key()."""
    return (0 if draped else 1, entry.rank)


def _stepped_key(rank: tuple[int, int], x: int, y: int) -> tuple[int, int, tuple[int, int]]:
    """Stepped's paint order, reproduced exactly.

    depth_order() lexsorts (d = y - x, x), and render_units._units_by_tile()
    buckets a unit into EVERY footprint tile, so each of its diamonds paints
    at the position of the tile it covers -- not at the unit's own tile. The
    key is therefore a function of the COVERING tile (x, y), which for a
    multi-tile building differs per diamond.

    That is why this takes coordinates rather than reading own_x/own_y off
    the entry: those were here because a footprint extended past its own
    tile and same-d units could therefore overlap. Now the covering tile IS
    the paint position, and `rank` is what breaks a tie WITHIN one tile's
    bucket -- matching Flat's last-drawn-wins, which the renderer's
    per-tile bucketing made Stepped agree with.

    A draped farm is not ranked by this key at all: it paints AS terrain,
    under every unit whose mark covers the pixel, so both iso pick loops
    keep it apart from the unit candidates (_PickHits).
    """
    return (y - x, x, rank)


@dataclass
class _PickHits:
    """An iso pick loop's two answers. `unit` is the max-_stepped_key
    candidate that is not a draped farm; `draped` is the draped farm on the
    terrain tile under the pixel (GH #84, TASK-015). With sprites on every
    unit paints after all terrain, so a draped farm shows only where no unit
    covers the pixel or the winner is occluded (pick_unit_cover())."""

    unit: tuple[UnitEntry, tuple[int, int]] | None = None
    draped: tuple[UnitEntry, tuple[int, int]] | None = None
    _unit_k: tuple[int, int, tuple[int, int]] | None = None
    _draped_k: tuple[int, int, tuple[int, int]] | None = None

    def offer(self, entry: UnitEntry, x: int, y: int, is_draped_farm: bool) -> None:
        key = _stepped_key(entry.rank, x, y)
        if is_draped_farm:
            if self._draped_k is None or key > self._draped_k:
                self.draped, self._draped_k = (entry, (x, y)), key
        elif self._unit_k is None or key > self._unit_k:
            self.unit, self._unit_k = (entry, (x, y)), key


def _pick_unit_flat(
    index: UnitIndex, sx: int, sy: int, tile_px: int, tile_w: int, tile_h: int, farms_draped: bool = False
) -> tuple[UnitEntry, tuple[int, int]] | None:
    """The 3x3 tile neighbourhood, with a per-entry rect test (off-grid placement,
    Stage 1). A span-1 mark is shifted off its tile by up to half a tile per
    axis, so the clicked tile's own bucket under-enumerates: a unit at x = 10.9
    paints across the boundary into tile 11 and must be pickable there.

    Three tiles per axis, not two, and the reason is the bound rather than
    caution: |offset| < 0.5 tile, so a mark reaches at most one tile past its
    own in each direction. An under-enumerating pick loop returns None, which
    reads as "nothing there" rather than as a bug, so the widening is sized off
    that bound and not off a sampled case.

    index.by_tile buckets a unit into every tile of its rect, so a pixel
    matches at most one (entry, tile) pair: each bucket tile tests only the
    slice of the shifted rect that belongs to it. A zero offset collapses that
    test to "is the pixel in this tile", which is what the plain
    max-over-the-bucket used to be."""
    tx, ty = sx // tile_px, sy // tile_px
    best: tuple[UnitEntry, tuple[int, int]] | None = None
    best_key: tuple[int, tuple[int, int]] | None = None
    for y in range(ty - 1, ty + 2):
        for x in range(tx - 1, tx + 2):
            if not (0 <= x < tile_w and 0 <= y < tile_h):
                continue
            for order in index.by_tile.get((x, y), ()):
                entry = index.entries[order]
                dx, dy = render_units.unit_paint_offset(entry.unit)
                off_x, off_y = round(dx * tile_px), round(dy * tile_px)
                if not (x * tile_px + off_x <= sx < (x + 1) * tile_px + off_x):
                    continue
                if not (y * tile_px + off_y <= sy < (y + 1) * tile_px + off_y):
                    continue
                draped = farms_draped and render_sprites._terrain_overlay_for(entry.unit.unit_const) is not None
                key = _flat_key(entry, draped)
                if best_key is None or key > best_key:
                    best, best_key = (entry, (x, y)), key
    return best


def _pick_unit_stepped(
    index: UnitIndex,
    sx: int,
    sy: int,
    elevations: np.ndarray,
    proj: iso_geometry.IsoProjection,
    terrain_tile: tuple[int, int] | None = None,
    farms_draped: bool = False,
) -> _PickHits:
    """iso_geometry.screen_to_tile()'s structure with the elevation gate
    swapped for a unit-footprint gate (see this module's asymmetry 1).

    A draped farm (farms_draped, TASK-015) skips both gates and is hit only
    on `terrain_tile`, the tile under the pixel: the drape paints it as each
    footprint tile's own terrain, as in _pick_unit_sloped(). It is returned
    apart from the unit winner (_PickHits.draped).

    Each hit is (entry, (x, y)) -- the winner AND the footprint tile it was
    covering when it won, because that tile is its paint position (see
    _stepped_key) and pick_unit() needs it for the terrain compare. The
    winner's own tile is the wrong thing to compare there once a unit paints
    one diamond per footprint tile.

    Terrain occlusion is applied by the caller, pick_unit(), and the ORDER
    matters: losers are discarded here, before any terrain test, never
    after. Applying the terrain test per candidate and taking the max over
    the survivors is a different -- also defensible, but untested -- rule.
    """
    h, w = elevations.shape
    hits = _PickHits()

    for e in range(proj.min_elev, proj.max_elev + 1):
        u = sx - proj.origin_x - proj.half_w
        v = (sy - proj.origin_y - proj.half_h) + e * proj.elev_step
        cx = (u / proj.half_w - v / proj.half_h) / 2
        cy = (u / proj.half_w + v / proj.half_h) / 2
        fx0, fy0 = int(np.floor(cx)), int(np.floor(cy))
        # Widened by one tile in each direction (off-grid placement, Stage 1), and
        # membership moved INSIDE the per-entry loop, because two units
        # bucketed into the same tile no longer share one diamond position.
        #
        # The bound is derived, not sampled. Writing p = cx - x, q = cy - y,
        # diamond membership is exactly max(|p|, |q|) <= 0.5; a mark shifted by
        # (dx, dy) makes that max(|p - dx|, |q - dy|) <= 0.5, and
        # |dx|, |dy| < 0.5 (unit_paint_offset's own bound), so x lies in
        # [cx - 1, cx + 1]. floor(cx) - 1 .. floor(cx) + 2 covers that closed
        # interval for every real cx. Over-enumeration costs a dict lookup
        # that misses; under-enumeration returns None and reads as "nothing
        # there" rather than as a bug.
        for x in range(fx0 - 1, fx0 + 3):
            for y in range(fy0 - 1, fy0 + 3):
                if not (0 <= x < w and 0 <= y < h):
                    continue
                orders = index.by_tile.get((x, y))
                if not orders:
                    continue
                origin_sx, origin_sy = iso_geometry.tile_screen_origin(x, y, e, proj)
                for order in orders:
                    entry = index.entries[order]
                    is_draped_farm = farms_draped and render_sprites._terrain_overlay_for(entry.unit.unit_const) is not None
                    if is_draped_farm:
                        # Every e that reaches this tile gives the same key.
                        if (x, y) != terrain_tile:
                            continue
                    else:
                        # The swapped gate: this candidate diamond is only real
                        # if the unit's OWN tile sits at elevation e, since that
                        # is the single height its whole footprint is drawn at.
                        if int(elevations[entry.own_y, entry.own_x]) != e:
                            continue
                        dx, dy = render_units.unit_paint_offset(entry.unit)
                        if dx or dy:
                            cen_x, cen_y = iso_geometry.map_point_to_screen(
                                x + 0.5 + dx, y + 0.5 + dy, e * proj.elev_step, proj
                            )
                            ox, oy = cen_x - proj.half_w, cen_y - proj.half_h
                        else:
                            ox, oy = origin_sx, origin_sy
                        local_x, local_y = sx - ox, sy - oy
                        if not bool(iso_geometry.diamond_membership(local_x, local_y, proj.half_w, proj.half_h)):
                            continue
                    # index.by_tile is Flat's own full-rect bucketing, shared
                    # here rather than duplicated (see build_index's
                    # docstring); narrow to the real occupied set for the 36
                    # sparse diagonal-gate consts, so a click on a bbox "gap"
                    # tile a gate doesn't actually occupy correctly misses.
                    if not render_units.unit_occupies_tile(entry.unit, x, y):
                        continue
                    hits.offer(entry, x, y, is_draped_farm)
    return hits


def _pick_unit_sloped(
    index: UnitIndex,
    sx: int,
    sy: int,
    corner_rise: np.ndarray,
    proj: iso_geometry.IsoProjection,
    terrain_tile: tuple[int, int] | None,
    farms_draped: bool,
    fold: np.ndarray | None = None,
) -> _PickHits:
    """_pick_unit_stepped()'s shape, keyed on the SCREEN LATTICE instead of
    on integer elevation levels -- Track C5's Step 3.

    Returns the same _PickHits as the stepped branch: each hit the winner
    and the footprint tile it was covering when it won, since that tile is
    its paint position (see _stepped_key).

    Why a different parametrization. Stepped can enumerate candidates by
    elevation because every unit sits at an integer level; a Sloped unit
    sits at iso_geometry.unit_rise_px(), a per-unit PIXEL value with no
    small enumerable set. So this enumerates the two lattice coordinates
    directly instead:

      sx = origin_x + (x + y) * half_w + local_x,  local_x in [0, 2*half_w)
      sy = origin_y + (y - x) * half_h - rise + local_y, likewise for y

    The first confines s = x + y to a small window (a half-open window of
    width 2*half_w spans two multiples of half_w; off-grid placement's Stage 1
    adds one more candidate at each end, see the bound's own comment below),
    and the second confines d = y - x to a window whose width is set by the
    map's own rise range. s and d must share parity for (x, y) to be
    integral, so half the (s, d) pairs are rejected outright -- which is why
    the parity test below is exact arithmetic, not a filter that could drop
    a real candidate. Every surviving pair is still confirmed by
    diamond_membership() against that unit's OWN rise, so the window being
    generous costs lookups, never correctness.

    **The d bound is derived, and generous on purpose.** Under
    SLOPE_CORNER_RULE = "max" a corner can sit a level above its own tile,
    and elev_step scales with the persisted elev_step_pct stop (this
    machine holds 50; the Appearance slider reaches 200), so an
    under-enumerating loop would return None on a real unit -- which reads
    as "nothing there" rather than as a bug. The bound therefore comes from
    corner_rise's own min/max rather than from proj.max_elev, and carries
    a spare row at each end; over-enumeration costs a dict lookup that
    misses, since every candidate is still confirmed by
    diamond_membership() against that unit's OWN rise.

    No ID plane and no new cache, deliberately: Track C4's pick plane stays
    terrain-only (render_sloped.composite_ids_rect_sloped's own note), which is
    what keeps this branch clear of that plane's cost re-measurement.

    **A CENTRED 1x1 unit's membership test collapses onto `terrain_tile`
    (Track C6), instead of diamond_membership().** Centred, since off-grid
    placement's Stage 1: an off-centre unit is not painted through its tile's
    quad at all, so the collapse's whole justification stops applying to it
    and it takes the plain-diamond branch at its own shifted centre.
    Since render_sloped._draw_unit_sloped()
    now paints a 1x1 unit's marker through the exact same call that paints
    its own tile's terrain, "is (sx, sy) inside this unit's marker" and "is
    (sx, sy) inside this tile's own painted footprint" are the same
    question -- and the caller has already answered the second one, via
    SlopedChunkCache.pick_tile(), to resolve terrain occlusion below. This
    is occlusion-correct by construction: _render_tile_sloped_ids() paints
    in the same order as the colour pass, so pick_tile() == (x, y) holds
    exactly where (x, y)'s pixels are the ones actually visible on screen,
    including where a nearer tile's own warped quad has painted over part
    of this one. A farm (multi-tile, but draped like terrain -- Track C6's
    other half) collapses onto `terrain_tile` the same way, one footprint
    tile at a time, guarded on the same `_terrain_overlay_for(...) is not
    None` test the render path uses so pick and paint cannot disagree about
    which units are farms -- AND on `farms_draped`, since the render path
    only actually drapes a farm when sprites are on; with sprites off a
    farm is still a plain diamond (Scope's own residual), and this branch
    must not disagree with THAT too. Every other multi-tile footprint still uses
    diamond_membership() at its own rise, unchanged -- its marker is still
    a plain diamond."""
    h1, w1 = corner_rise.shape
    w, h = w1 - 1, h1 - 1
    half_w, half_h = proj.half_w, proj.half_h
    rise_lo, rise_hi = int(corner_rise.min()), int(corner_rise.max())

    q = (sx - proj.origin_x) // half_w
    v = sy - proj.origin_y
    # Both bounds carry one extra row/column for off-grid placement's Stage 1: an
    # off-centre mark's centre moves by (dx + dy) * half_w across and
    # (dy - dx) * half_h down, each strictly under one tile since
    # |dx|, |dy| < 0.5, so s and d each need exactly one more candidate at
    # each end. Over-enumeration costs a dict lookup that misses;
    # under-enumeration returns None and reads as "nothing there".
    d_lo = (v + rise_lo - 2 * half_h) // half_h - 2
    d_hi = (v + rise_hi) // half_h + 2

    hits = _PickHits()

    for d in range(d_lo, d_hi + 1):
        for s in range(q - 2, q + 2):
            if (s + d) % 2:
                continue
            x, y = (s - d) // 2, (s + d) // 2
            if not (0 <= x < w and 0 <= y < h):
                continue
            orders = index.by_tile.get((x, y))
            if not orders:
                continue
            origin_sx = proj.origin_x + (x + y) * half_w
            row = proj.origin_y + (y - x) * half_h
            for order in orders:
                entry = index.entries[order]
                span_x, span_y = tile_span(entry.unit.unit_const, render_units.NON_BUILDING_SPAN)
                paint_off = render_units.unit_paint_offset(entry.unit)
                is_draped_farm = farms_draped and render_sprites._terrain_overlay_for(entry.unit.unit_const) is not None
                if span_x <= 1 and span_y <= 1 and paint_off == (0.0, 0.0):
                    # Only at zero offset, matching the render path's own
                    # gate: the collapse is occlusion-correct BY CONSTRUCTION
                    # because the marker and the tile are the same pixels, and
                    # an off-centre marker is not painted through the tile's
                    # quad at all. Those fall to the diamond branch below.
                    if (x, y) != terrain_tile:
                        continue
                elif is_draped_farm:
                    # A farm actually drawn draped (Track C6): draped over
                    # its own footprint tiles' terrain, so "on this farm" is
                    # "on one of its own tiles" -- the multi-tile extension
                    # of the 1x1 case above, guarded on the SAME predicate
                    # the render path uses to decide a unit is a farm, PLUS
                    # farms_draped, so pick cannot disagree with paint about
                    # which units are farms NOR about whether farms are
                    # currently drawn draped at all (sprites off keeps every
                    # farm on the plain-diamond path below, see pick_unit's
                    # own farms_draped parameter).
                    if (x, y) != terrain_tile:
                        continue
                else:
                    # Per unit, not per tile: the whole footprint sits at ONE
                    # height (the flat pad _paint_tile_and_units_sloped paints),
                    # but two units covering this same tile can sit at two
                    # different heights, so membership cannot be hoisted out.
                    rise = unit_rise_px_for(entry, corner_rise, fold)
                    dx, dy = paint_off
                    if dx or dy:
                        cen_x, cen_y = iso_geometry.map_point_to_screen(
                            x + 0.5 + dx, y + 0.5 + dy, rise, proj
                        )
                        local_x, local_y = sx - (cen_x - half_w), sy - (cen_y - half_h)
                    else:
                        local_x, local_y = sx - origin_sx, sy - (row - rise)
                    if not bool(iso_geometry.diamond_membership(local_x, local_y, half_w, half_h)):
                        continue
                # See _pick_unit_stepped's matching comment: index.by_tile is
                # Flat's full-rect bucketing, narrowed here to the real
                # occupied set for the 36 sparse diagonal-gate consts.
                if not render_units.unit_occupies_tile(entry.unit, x, y):
                    continue
                hits.offer(entry, x, y, is_draped_farm)
    return hits


def unit_rise_px_for(entry: UnitEntry, corner_rise: np.ndarray, fold: np.ndarray | None = None) -> int:
    """The canvas-pixel rise one unit's whole footprint sits at in Sloped --
    the single place picking and highlighting resolve it, so neither can
    drift from render_sloped._paint_tile_and_units_sloped's own call.

    Reads the unit's OWN tile's corners at its OWN sub-tile fractions, the
    asymmetry-1 rule expressed in pixels (see this module's header): a
    multi-tile building is still a flat slab at one height, so every
    footprint diamond gets this same value rather than its own tile's.
    fold is iso_geometry.tile_folds() beside corner_rise, read at the own
    tile too; None is the fixed NE-SW fold."""
    unit = entry.unit
    return iso_geometry.unit_rise_px(
        corner_rise, entry.own_x, entry.own_y, unit.x - entry.own_x, unit.y - entry.own_y,
        iso_geometry.tile_nwse(fold, entry.own_x, entry.own_y),
    )


def pick_unit(
    index: UnitIndex,
    style: str,
    sx: int,
    sy: int,
    tile_px: int,
    tile_w: int,
    tile_h: int,
    elevations: np.ndarray | None = None,
    proj: iso_geometry.IsoProjection | None = None,
    corner_rise: np.ndarray | None = None,
    terrain_tile: tuple[int, int] | None = UNRESOLVED_TILE,
    farms_draped: bool = False,
    sprites_on: bool = False,
    fold: np.ndarray | None = None,
) -> UnitEntry | None:
    """The topmost VISIBLE unit at canvas pixel (sx, sy), or None. A wrapper
    over pick_unit_cover(), which documents the parameters, so the occlusion
    rule lives in exactly one place."""
    found = pick_unit_cover(
        index, style, sx, sy, tile_px, tile_w, tile_h, elevations, proj, corner_rise, terrain_tile, farms_draped,
        sprites_on, fold,
    )
    return None if found is None else found[0]


def pick_unit_cover(
    index: UnitIndex,
    style: str,
    sx: int,
    sy: int,
    tile_px: int,
    tile_w: int,
    tile_h: int,
    elevations: np.ndarray | None = None,
    proj: iso_geometry.IsoProjection | None = None,
    corner_rise: np.ndarray | None = None,
    terrain_tile: tuple[int, int] | None = UNRESOLVED_TILE,
    farms_draped: bool = False,
    sprites_on: bool = False,
    fold: np.ndarray | None = None,
) -> tuple[UnitEntry, tuple[int, int]] | None:
    """The topmost VISIBLE unit at canvas pixel (sx, sy) AND the footprint
    tile it was covering when it won, or None. That covering tile is what
    stack_groups() keys on; it is not the terrain tile under the pixel,
    which differs for a multi-tile building drawn at its own elevation.

    Sloped needs corner_rise (its height field, in place of `elevations`)
    and terrain_tile, and returns None without them. terrain_tile is the
    already-resolved tile under (sx, sy) -- Sloped's terrain has no analytic
    inverse, so it is looked up through render_cache.SlopedChunkCache.pick_tile()
    by the caller and passed in, rather than handing this module a cache
    reference. That keeps unit_pick Qt-free and cache-free, as it has always
    been.

    Its three states are distinct. An explicit None means "no terrain under
    this pixel", i.e. the unit is unoccluded, exactly as Stepped's own
    screen_to_tile() returning None does. A tuple is that resolved tile, and
    is used verbatim. The UNRESOLVED_TILE default means the caller resolved
    nothing: Stepped then runs screen_to_tile() itself and Sloped, which
    cannot, falls back to the unoccluded answer. A caller that has already
    resolved the tile for its own use (MapView.pick_unit_at) passes it in so
    the same pixel is not unprojected twice per mouse move.

    farms_draped (Track C6, every style; Flat keeps the hit shape and only
    ranks a draped farm under its tile's units): whether a farm is CURRENTLY
    drawn draped over its own footprint tiles rather than as a plain
    diamond, i.e. the live cache's units shown AND sprites on AND View >
    Layers > Farm Overlay on, the three gates the render's drape needs
    (MapView._farms_draped()). Defaults False (the conservative "don't
    know, assume plain diamond" answer) rather than True, so a caller that
    forgets to pass it degrades to the old shape rather than silently
    disagreeing with an off-by-default render. In Stepped a draped farm is
    not pickable on a skirt face, where terrain_tile is None (the residual
    below).

    sprites_on (Stepped and Sloped): whether the render paints terrain first
    and objects second (TASK-133), i.e. the live cache's with_units and
    sprites_enabled. Step 2 below then follows that paint (TASK-319). Defaults
    False, the sprites-off interleaved rule.

    Terrain occlusion, in this order (the ordering is the spec, not an
    implementation detail):

    1. Take the max-key unit among all candidates covering the pixel.
       Unit-vs-unit occlusion needs nothing more -- diamonds are painted
       opaquely, so last-painted wins.
    2. THEN resolve the terrain tile and discard the winner if the terrain's
       own key is strictly greater than the key of the winner's COVERING
       footprint tile -- the tile whose diamond the pixel actually fell in,
       which is where that diamond paints. (Comparing against the unit's own
       tile would be wrong now that a multi-tile building paints one diamond
       per footprint tile, each at its own depth.) Equal means the same
       tile, where the compositor paints terrain first and then that tile's
       units, so the unit wins.
    3. With sprites_on, a later terrain tile no longer covers the winner by
       painting after it: objects paint after all terrain, and a nearer tile
       covers ink only where it stands strictly higher than the ink's base
       (render_iso._occlude_iso/render_sloped._occlude_sloped). So step 2 discards only when the
       terrain tile is also strictly higher than the winner's base rise, both
       measured the way the paint measures them (_occluded_with_sprites).
       Measured against the real render (TASK-319): exact wherever the
       terrain tile is the true topmost one. Stepped keeps the skirt residual
       below. Sloped misses a later tile that stands higher but is itself
       overpainted by a nearer, lower one, which needs corner jumps of
       several levels (measured only on random 0-7 level fields).
    4. A draped farm (farms_draped) takes no part in steps 1-3: it paints
       as terrain, under every unit, so it is the answer only when no
       non-draped unit covers the pixel or step 2/3 discarded the winner,
       as in Flat. A unit mark overhanging a nearer farm tile wins there.

    Residual, documented rather than hidden: screen_to_tile() returns None
    on skirt-face pixels (phase 2's own accepted behavior). There, the unit
    is treated as unoccluded. Sloped paints no skirts (see
    iso_geometry.corner_rise_px), so it has no such hole -- its own
    terrain_tile is None only genuinely off-map.
    """
    if style == "flat":
        return _pick_unit_flat(index, sx, sy, tile_px, tile_w, tile_h, farms_draped)
    if style == "sloped":
        if corner_rise is None or proj is None:
            return None
        terrain = None if terrain_tile is UNRESOLVED_TILE else terrain_tile
        hits = _pick_unit_sloped(index, sx, sy, corner_rise, proj, terrain, farms_draped, fold)
    elif style == "stepped":
        if elevations is None or proj is None:
            return None
        # Only when the caller resolved nothing: MapView.pick_unit_at has
        # already unprojected this pixel and hands the tile straight in.
        terrain = (
            iso_geometry.screen_to_tile(sx, sy, elevations, proj)
            if terrain_tile is UNRESOLVED_TILE
            else terrain_tile
        )
        hits = _pick_unit_stepped(index, sx, sy, elevations, proj, terrain, farms_draped)
    else:
        raise ValueError(f"unknown terrain style {style!r}")

    # A draped farm is the terrain tile's own paint, so it shows exactly
    # where the unit winner is missing or occluded (step 4).
    found = hits.unit
    if found is None:
        return hits.draped
    winner, (cover_x, cover_y) = found

    if terrain is None:
        return found
    tx, ty = terrain
    if (ty - tx, tx) > (cover_y - cover_x, cover_x):
        if sprites_on and not _occluded_with_sprites(winner, terrain, style, elevations, proj, corner_rise, fold):
            return found
        return hits.draped
    return found


def _occluded_with_sprites(
    entry: UnitEntry,
    terrain: tuple[int, int],
    style: str,
    elevations: np.ndarray | None,
    proj: iso_geometry.IsoProjection,
    corner_rise: np.ndarray | None,
    fold: np.ndarray | None = None,
) -> bool:
    """Step 3 of pick_unit_cover(): whether the later terrain tile under a
    winner covers it in the sprites-on paint. A tile's height and an ink base
    are the ones render_iso._occlude_iso/render_sloped._occlude_sloped and the objects pass use:
    Stepped, elevation times elev_step for both (the mark's at its own tile);
    Sloped, the tile's lowest corner, against the mark's own rise (a centred
    1x1 mark's is its tile's lowest corner, but it never reaches here: its
    membership already collapses onto the terrain tile).

    A draped farm drapes as terrain, not ink, yet needs no case here: both
    styles collapse it onto the terrain tile, so it never reaches here."""
    unit = entry.unit
    tx, ty = terrain
    if style == "sloped":
        height = render_sloped._sloped_tile_floor(corner_rise, tx, ty)
        if render_sloped._sloped_mark_conforms(unit):
            base = render_sloped._sloped_tile_floor(corner_rise, entry.own_x, entry.own_y)
        else:
            base = unit_rise_px_for(entry, corner_rise, fold)
    else:
        height = int(elevations[ty, tx]) * proj.elev_step
        base = render_units._unit_mark_rise_iso(unit, proj, elevations)
    return height > base


def _is_multi_tile(unit) -> bool:
    span_x, span_y = tile_span(unit.unit_const, render_units.NON_BUILDING_SPAN)
    return span_x > 1 or span_y > 1


def _mark_tiles(unit) -> list[tuple[int, int]]:
    """The tiles a span-1 unit's one-tile mark paints on: its own, plus the
    neighbour on each axis its render_units.unit_paint_offset() leans into."""
    dx, dy = render_units.unit_paint_offset(unit)
    tx, ty = int(unit.x), int(unit.y)
    xs = (tx,) if dx == 0 else (tx, tx + (1 if dx > 0 else -1))
    ys = (ty,) if dy == 0 else (ty, ty + (1 if dy > 0 else -1))
    return [(x, y) for x in xs for y in ys]


def _slab_covers(unit, tx: int, ty: int) -> bool:
    """Whether multi-tile `unit` occupies (tx, ty): inside its span's rect,
    then render_units.unit_occupies_tile() for a diagonal gate's gaps."""
    span_x, span_y = tile_span(unit.unit_const, render_units.NON_BUILDING_SPAN)
    x0, y0 = render_units._span_start(unit.x, span_x), render_units._span_start(unit.y, span_y)
    return x0 <= tx < x0 + span_x and y0 <= ty < y0 + span_y and render_units.unit_occupies_tile(unit, tx, ty)


def _hides(top: UnitEntry, under: UnitEntry) -> bool:
    """Whether `top` exactly covers `under` on `under`'s own tile: a span-1
    unit under a multi-tile slab that occupies every tile its mark reaches
    (TASK-051: an off-centre mark can lean past the slab's edge), or an
    identical point with an identical span. Callers guarantee top.rank >
    under.rank."""
    if not _is_multi_tile(under.unit) and _is_multi_tile(top.unit):
        return all(_slab_covers(top.unit, x, y) for x, y in _mark_tiles(under.unit))
    if (top.unit.x, top.unit.y) != (under.unit.x, under.unit.y):
        return False
    top_span = tile_span(top.unit.unit_const, render_units.NON_BUILDING_SPAN)
    return top_span == tile_span(under.unit.unit_const, render_units.NON_BUILDING_SPAN)


def stack_scan(index: UnitIndex) -> dict[tuple[int, int], tuple[list[UnitEntry], int]]:
    """stack_groups() plus each group's hidden-unit count, which is not
    len(members) - 1 in general (two slabs over one 1x1 hide one unit
    between three members)."""
    groups: dict[tuple[int, int], tuple[list[UnitEntry], int]] = {}
    eye_candy = unit_kind.passable_eye_candy_consts()
    for tile, orders in index.by_tile.items():
        if len(orders) < 2:
            continue
        # by_tile is the unnarrowed bbox rect; the sparse diagonal gates must
        # not produce a phantom group on a gap tile.
        bucket = [index.entries[o] for o in orders if render_units.unit_occupies_tile(index.entries[o].unit, *tile)]
        if len(bucket) < 2:
            continue
        members: set[int] = set()
        hidden = 0
        for under in bucket:
            if (under.own_x, under.own_y) != tile or under.unit.unit_const in eye_candy:
                continue
            hiders = [top.order for top in bucket if top.rank > under.rank and _hides(top, under)]
            if hiders:
                hidden += 1
                members.add(under.order)
                members.update(hiders)
        if hidden:
            ordered = sorted(members, key=lambda o: index.entries[o].rank, reverse=True)
            groups[tile] = ([index.entries[o] for o in ordered], hidden)
    return groups


def stack_groups(index: UnitIndex) -> dict[tuple[int, int], list[UnitEntry]]:
    """Every tile where a unit is hidden under another, mapped to that
    stack's members ordered top-first (descending `rank`, which is paint
    order within one fixed tile in every style).

    "Stacked" is exact overlap only: a span-1 unit under a multi-tile slab
    that covers its whole mark, or two units at an identical point with an
    identical span. Two 1x1 units at
    different sub-tile positions are deliberately not stacked. Members are
    the hidden units and the units hiding them, never an unrelated occupant
    that merely overlaps the tile.

    Passable eye candy (grass, plants, rubble) is never a hidden member (GH
    #193): it hides nothing worth finding and badged every building on grass.
    It still counts as the top of a stack, since a tuft at a unit's exact point
    that paints later hides that unit. Obstacles stack both ways, since they
    block placement.

    Accepted residuals: a unit standing on a farm counts as stacked even in
    Sloped with sprites on, where the farm is draped and the unit visible;
    and garrisoned units, drawn at their host's exact point, count too."""
    return {tile: members for tile, (members, _hidden) in stack_scan(index).items()}


def stack_cycle_step(members, picked, previous: int | None):
    """(entry, index) for one click on a stack: `picked` itself and its own
    index when `previous` is None (a fresh stack), else the member below
    `previous`, wrapping. index is -1 when `picked` is not a member. Shared by
    Units-mode selection and trigger Pick from map, so both walk a stack alike."""
    if not members:
        return picked, -1
    if previous is not None:
        index = (previous + 1) % len(members)
    else:
        keys = [unit_key(m.player_id, m.unit) for m in members]
        picked_key = unit_key(picked.player_id, picked.unit)
        index = keys.index(picked_key) if picked_key in keys else -1
    return (picked if index == -1 else members[index]), index


# View > Footprint Outlines' scope, an exclusive submenu choice like
# edge_ticks.TICK_INTERVALS.
FOOTPRINT_SCOPE_MULTITILE = "multitile"
FOOTPRINT_SCOPE_BUILDINGS = "buildings"
FOOTPRINT_SCOPE_UNITS = "units"
FOOTPRINT_SCOPE_ALL = "all"
# Menu order.
FOOTPRINT_SCOPES = (
    FOOTPRINT_SCOPE_MULTITILE, FOOTPRINT_SCOPE_BUILDINGS, FOOTPRINT_SCOPE_UNITS, FOOTPRINT_SCOPE_ALL
)
FOOTPRINT_SCOPE_DEFAULT = FOOTPRINT_SCOPE_MULTITILE


def footprint_entries(index: UnitIndex, scope: str) -> list[UnitEntry]:
    """The units one scope draws an outline around.

    "Multi-tile" reuses terrain_palette.tile_span, the same span lookup every render
    path asks, rather than inventing a fourth is-this-a-building rule;
    "buildings" is BUILDING_TILE_SPANS membership, which render_units._unit_color
    already treats as that test. Iterates index.live(), so the overlay
    inherits the unit filter for free and can never disagree with what is
    drawn.

    "Units" (GH #143) excludes the Show Buildings and Show Walls sets
    (unit_kind.building_consts() | wall_consts(), walls and gates both),
    rather than a fifth is-this-a-building rule. "Buildings" deliberately
    stays on BUILDING_TILE_SPANS, so the two overlap on mobile siege (the
    trebuchets and the rest of .dat classes 51/54) plus 1192, which no
    scenario places."""
    in_scope = footprint_scope_predicate(scope)
    if in_scope is None:
        return list(index.live())
    return [e for e in index.live() if in_scope(e)]


def footprint_scope_predicate(scope: str):
    """footprint_entries()' rule as `in_scope(entry) -> bool`, or None for
    "All" (every live entry). Build one per refresh: the Multi-tile memo
    must not outlive tile_span()'s live tables (a data mod, a test's setitem)."""
    if scope not in FOOTPRINT_SCOPES:
        raise ValueError(f"footprint scope must be one of {list(FOOTPRINT_SCOPES)}, got {scope!r}")
    if scope == FOOTPRINT_SCOPE_ALL:
        return None
    if scope == FOOTPRINT_SCOPE_BUILDINGS:
        return lambda e: e.unit.unit_const in BUILDING_TILE_SPANS
    if scope == FOOTPRINT_SCOPE_UNITS:
        excluded = unit_kind.building_consts() | unit_kind.wall_consts()
        return lambda e: e.unit.unit_const not in excluded
    multi: dict[int, bool] = {}

    def is_multi(e) -> bool:
        const = e.unit.unit_const
        known = multi.get(const)
        if known is None:
            span_x, span_y = tile_span(const, render_units.NON_BUILDING_SPAN)
            known = multi[const] = span_x > 1 or span_y > 1
        return known

    return is_multi


def _unit_segments(polygon) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The polygon's edges as undirected segments: an axis-aligned edge between
    integer points is cut into unit steps, any other edge stays whole."""
    segments = []
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if (x0, y0) == (x1, y1):
            continue
        if x0 == x1 and float(y0).is_integer() and float(y1).is_integer():
            step = 1 if y1 > y0 else -1
            cuts = [(x0, y) for y in range(int(y0), int(y1) + step, step)]
        elif y0 == y1 and float(x0).is_integer() and float(x1).is_integer():
            step = 1 if x1 > x0 else -1
            cuts = [(x, y0) for x in range(int(x0), int(x1) + step, step)]
        else:
            cuts = [(x0, y0), (x1, y1)]
        segments.extend(itertools.pairwise(cuts))
    return segments


def merge_footprint_polygons(polygons: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """GH #143's Merge: one unit's per-tile outlines as the one ring around
    their union, or `polygons` unchanged when there is no such single ring.

    Every edge is cut into unit steps where it is an axis-aligned integer edge
    (Sloped's pixel staircases, sloped_tile_outline()) and kept whole
    otherwise (Stepped's and Sloped's plain diamonds, which neighbouring
    tiles share exactly). An edge two tiles share cancels; what is left is
    chained into a ring, keeping only its corners, so no point is drawn that
    some input polygon does not already have.

    Falls back to the input, the per-tile look, when the leftover edges are
    not one simple ring: a pinch vertex where tiles touch only at a corner
    (diagonal gates' sparse BUILDING_TILE_OFFSETS), more than one loop (a
    draped Sloped farm over multi-level steps, whose staircases leave gap
    rows: GH #143 Step 0), or a corner no input polygon has. A single
    polygon (Flat's one rect, every 1x1 unit) is returned as is."""
    if len(polygons) < 2:
        return polygons
    corners = _merged_ring(tuple(tuple(polygon) for polygon in polygons))
    return polygons if corners is None else [list(corners)]


@functools.lru_cache(maxsize=512)
def _merged_ring(polygons: tuple[tuple[tuple[float, float], ...], ...]) -> tuple | None:
    """merge_footprint_polygons' ring, or None to fall back. Cached: a draped
    Sloped farm costs ~1.6 ms here and every unit edit re-merges every farm.
    A draped key is ~250 KB at 64 px, so 512 entries cap it near 128 MB
    while still covering old-allies' 216 farms."""
    parity: dict[frozenset, int] = {}
    for polygon in polygons:
        for a, b in _unit_segments(polygon):
            key = frozenset((a, b))
            parity[key] = parity.get(key, 0) ^ 1
    neighbours: dict[tuple[float, float], list[tuple[float, float]]] = {}
    for key, odd in parity.items():
        if odd:
            a, b = tuple(key)
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)
    if not neighbours or any(len(ends) != 2 for ends in neighbours.values()):
        return None

    start = min(neighbours)
    ring = [start]
    previous, current = start, neighbours[start][0]
    while current != start:
        ring.append(current)
        a, b = neighbours[current]
        previous, current = current, (b if a == previous else a)
    if len(ring) != len(neighbours):
        return None  # more than one loop

    corners = []
    for i, (x, y) in enumerate(ring):
        (px, py), (nx, ny) = ring[i - 1], ring[(i + 1) % len(ring)]
        if (x - px) * (ny - y) - (y - py) * (nx - x) != 0:
            corners.append((x, y))
    if not set(corners) <= {point for polygon in polygons for point in polygon}:
        return None
    return tuple(corners)


def unit_polygons(
    entry: UnitEntry,
    style: str,
    tile_px: int,
    tile_w: int,
    tile_h: int,
    elevations: np.ndarray | None = None,
    proj: iso_geometry.IsoProjection | None = None,
    corner_rise: np.ndarray | None = None,
    farms_draped: bool = False,
    fold: np.ndarray | None = None,
) -> list[list[tuple[float, float]]] | None:
    """The unit's on-screen highlight, as a list of polygons, each a list of
    (x, y) points. Plain tuples rather than QPolygonF so this module stays
    Qt-free; the viewer converts.

    Every style's shape is additionally shifted by
    render_units.unit_paint_offset() (off-grid placement, Stage 1), which is zero for
    every building and for every unit at an exact `.5`.

    - Flat: one axis-aligned rect, matching render_units._draw_unit() exactly.
    - Stepped: one diamond per footprint tile, ALL at the unit's own tile's
      elevation, matching render_units._draw_unit_iso(). This is asymmetry 2 --
      using each footprint tile's own terrain elevation here would look
      right on flat ground and drift apart on a slope.
    - Stepped, farm with farms_draped=True: one diamond per footprint tile at
      that tile's OWN elevation, the shape map_view_highlight._tile_polygon() gives
      it, since the drape paints the farm as each tile's terrain.
    - Sloped, CENTRED 1x1 span: not a diamond at all -- the tile's own
      sloped_tile_outline(), placed exactly where map_view_highlight._tile_polygon()
      places the terrain highlight for that same tile (Track C6). This
      matches render_sloped._draw_unit_sloped()'s `corners` mode, which paints
      this unit's marker through the tile's own warped pixel set rather
      than a diamond; the highlight tracks the marker, so it must trace
      the same shape.
    - Sloped, farm (multi-tile) with farms_draped=True: the same
      tile-outline shape as the 1x1 case above, one sloped_tile_outline()
      per footprint tile at that tile's OWN corners -- not the unit's rise,
      since a drape has no single rise (each footprint tile sits on its own
      surface). Guarded on the same `_terrain_overlay_for(...) is not None`
      test the render and pick paths use, PLUS farms_draped, so the
      highlight cannot disagree with either about which units are farms
      NOR about whether farms are currently drawn draped at all -- pass the
      caller's live drape state, same as pick_unit's own parameter of the
      same name; the default False means a farm keeps its plain-diamond
      highlight (the next bullet) whenever that isn't known.
    - Sloped, other multi-tile spans, an OFF-CENTRE 1x1 span, and a farm
      when farms_draped=False: one diamond per footprint tile, all at the
      unit's own PIXEL rise (unit_rise_px_for()), matching
      render_sloped._draw_unit_sloped()'s plain-diamond mode. Needs corner_rise;
      returns None without it.
    """
    bounds = render_units.unit_tile_bounds(entry.unit, tile_w, tile_h)
    if bounds is None:
        return None
    tile_x0, tile_x1, tile_y0, tile_y1 = bounds

    # Off-grid placement, Stage 1: the mark is shifted off its tile by up to half
    # a tile per span-1 axis, and the outline's whole contract is that it
    # matches the pixels actually painted -- so it takes the same shift, from
    # the same single source, in every style below.
    off_x, off_y = render_units.unit_paint_offset(entry.unit)

    if style == "flat":
        x0 = tile_x0 * tile_px + round(off_x * tile_px)
        y0 = tile_y0 * tile_px + round(off_y * tile_px)
        x1 = tile_x1 * tile_px + round(off_x * tile_px)
        y1 = tile_y1 * tile_px + round(off_y * tile_px)
        return [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]

    if style == "sloped":
        if corner_rise is None or proj is None:
            return None
        is_draped_farm = farms_draped and render_sprites._terrain_overlay_for(entry.unit.unit_const) is not None
        is_conforming = (
            tile_x1 - tile_x0 == 1 and tile_y1 - tile_y0 == 1 and (off_x, off_y) == (0.0, 0.0)
        )
        if is_conforming or is_draped_farm:
            polygons = []
            for tx, ty in render_units.unit_occupied_tiles(entry.unit, tile_w, tile_h):
                d_nw = int(corner_rise[ty, tx])
                d_ne = int(corner_rise[ty, tx + 1])
                d_sw = int(corner_rise[ty + 1, tx])
                d_se = int(corner_rise[ty + 1, tx + 1])
                ox, oy = iso_geometry.tile_screen_origin(tx, ty, 0, proj)
                oy -= min(d_nw, d_ne, d_sw, d_se)
                points = iso_geometry.sloped_tile_outline(tile_px, d_nw, d_ne, d_sw, d_se)
                polygons.append([(ox + px, oy + py) for px, py in points])
            return polygons
        rise = unit_rise_px_for(entry, corner_rise, fold)
        elevation = 0
    elif style == "stepped":
        if elevations is None or proj is None:
            return None
        if farms_draped and render_sprites._terrain_overlay_for(entry.unit.unit_const) is not None:
            # A draped farm paints each footprint tile at that tile's own elevation.
            polygons = []
            for tx, ty in render_units.unit_occupied_tiles(entry.unit, tile_w, tile_h):
                ox, oy = iso_geometry.tile_screen_origin(tx, ty, int(elevations[ty, tx]), proj)
                polygons.append(diamond_points(ox, oy, proj.half_w, proj.half_h))
            return polygons
        rise = 0
        elevation = int(elevations[entry.own_y, entry.own_x])
    else:
        raise ValueError(f"unknown terrain style {style!r}")

    half_w, half_h = proj.half_w, proj.half_h
    polygons = []
    for tx, ty in render_units.unit_occupied_tiles(entry.unit, tile_w, tile_h):
        if off_x or off_y:
            # Shifted the same way both _draw_unit_iso and _draw_unit_sloped
            # shift their diamonds. `rise` is an int, so folding it in here
            # rather than through the subtraction below would give the same
            # pixel either way -- kept outside to match the unshifted branch.
            cx, cy = iso_geometry.map_point_to_screen(
                tx + 0.5 + off_x, ty + 0.5 + off_y, elevation * proj.elev_step, proj
            )
            ox, oy = cx - half_w, cy - half_h
        else:
            ox, oy = iso_geometry.tile_screen_origin(tx, ty, elevation, proj)
        polygons.append(diamond_points(ox, oy - rise, half_w, half_h))
    return polygons


def units_in_rect(index: UnitIndex, tx0: int, ty0: int, tx1: int, ty1: int) -> list[UnitEntry]:
    """Every entry with at least one footprint tile inside the half-open
    tile rectangle [tx0, tx1) x [ty0, ty1) -- phase 3.5b's b2.1, the
    marquee's own query.

    Built on by_tile rather than a scan over index.entries, per this
    module's own "why an index rather than a scan" rationale: cost is
    proportional to the rectangle's tile area, not the file's total unit
    count. Qt-free and style-agnostic on purpose -- turning an arbitrary
    ON-SCREEN marquee rectangle into a TILE rectangle is real per-style
    geometry (see MapView._pick_tile's own docstring on why Stepped/Sloped
    have no closed-form inverse for an arbitrary point, let alone a
    rectangle), and that conversion belongs in the Qt view layer, not here.

    Already filter-respecting for free: by_tile only ever holds entries
    build_index() let through, so a filtered-out unit (a hidden tree, say)
    was never inserted and cannot be returned.

    Dedups by entry.order, since by_tile keys on every FOOTPRINT tile --
    a multi-tile building covering more than one tile inside the rectangle
    must still appear exactly once.
    """
    seen: set[int] = set()
    result: list[UnitEntry] = []
    for ty in range(ty0, ty1):
        for tx in range(tx0, tx1):
            for order in index.by_tile.get((tx, ty), ()):
                if order not in seen:
                    seen.add(order)
                    result.append(index.entries[order])
    return result


def _footprint_centre(unit, tile_w: int, tile_h: int) -> tuple[float, float]:
    """The map point at the centre of the unit's drawn footprint: the
    unit_tile_bounds() midpoint on a span > 1 axis, the stored coordinate
    (tile + 0.5 + unit_paint_offset) on a span-1 axis."""
    span_x, span_y = tile_span(unit.unit_const, render_units.NON_BUILDING_SPAN)
    if span_x <= 1 and span_y <= 1:
        return unit.x, unit.y
    tile_x0, tile_x1, tile_y0, tile_y1 = render_units.unit_tile_bounds(unit, tile_w, tile_h)
    cx = (tile_x0 + tile_x1) / 2 if span_x > 1 else unit.x
    cy = (tile_y0 + tile_y1) / 2 if span_y > 1 else unit.y
    return cx, cy


def units_in_screen_rect(
    index: UnitIndex,
    style: str,
    left: float,
    top: float,
    right: float,
    bottom: float,
    elevations: np.ndarray | None = None,
    proj: iso_geometry.IsoProjection | None = None,
    corner_rise: np.ndarray | None = None,
    fold: np.ndarray | None = None,
) -> list[UnitEntry]:
    """Every entry whose on-screen ANCHOR lies inside the canvas-pixel rect,
    edges inclusive, in `order` -- the Stepped/Sloped marquee's query (GH
    #114). Flat keeps units_in_rect(), since its tile grid is screen-aligned.

    The anchor is the footprint centre (_footprint_centre) raised to the
    unit's own rise: its own tile's elevation in Stepped, unit_rise_px_for()
    in Sloped (asymmetry 1). A marquee tile bbox built from sampled picks is
    a diamond on screen, which is what grabbed units far outside the box.

    No terrain occlusion test, unlike pick_unit_cover(): a unit hidden behind
    a cliff whose anchor falls in the box is selected (RTS convention).
    Filter-respecting for free, since a filtered unit was never indexed.
    Returns [] without the style's own height field or proj.

    The prefilters are pure optimisations. Candidates come from by_tile when
    the rect's ground-plane tile bbox is smaller than the entry list. The
    rise (Sloped's unit_rise_px is the expensive part) is only computed when
    the rise-0 anchor is near the rect's top or bottom edge: every rise lies
    in the height field's own [min, max], so an anchor outside the band
    widened by that range is out, and one deep inside is in at any rise.
    The tile bbox is widened a tile each way, and the band by `slack` px,
    for map_point_to_screen's rounding (the risen and rise-0 y differ by at
    most 1 px)."""
    if style == "stepped":
        if elevations is None or proj is None:
            return []
        tile_h, tile_w = elevations.shape
        rise_min = int(elevations.min()) * proj.elev_step
        rise_max = int(elevations.max()) * proj.elev_step
    elif style == "sloped":
        if corner_rise is None or proj is None:
            return []
        tile_h, tile_w = corner_rise.shape[0] - 1, corner_rise.shape[1] - 1
        rise_min, rise_max = int(corner_rise.min()), int(corner_rise.max())
    else:
        raise ValueError(f"units_in_screen_rect has no rule for terrain style {style!r}")

    slack = 2
    band_top, band_bottom = top + rise_min - slack, bottom + rise_max + slack
    # map_point_to_screen's rise-0 inverse at the band's corners, as tile bounds.
    s_left = (left - proj.origin_x) / proj.half_w
    s_right = (right - proj.origin_x) / proj.half_w
    d_top = (band_top - proj.origin_y - proj.half_h) / proj.half_h
    d_bottom = (band_bottom - proj.origin_y - proj.half_h) / proj.half_h
    tx0 = max(0, int(np.floor((s_left - d_bottom) / 2)) - 1)
    tx1 = min(tile_w, int(np.floor((s_right - d_top) / 2)) + 2)
    ty0 = max(0, int(np.floor((s_left + d_top) / 2)) - 1)
    ty1 = min(tile_h, int(np.floor((s_right + d_bottom) / 2)) + 2)
    if tx0 >= tx1 or ty0 >= ty1:
        return []
    if (tx1 - tx0) * (ty1 - ty0) < index.live_count():
        orders: set[int] = set()
        for ty in range(ty0, ty1):
            for tx in range(tx0, tx1):
                orders.update(index.by_tile.get((tx, ty), ()))
        candidates = [index.entries[order] for order in sorted(orders)]
    else:
        candidates = index.live()

    result: list[UnitEntry] = []
    for entry in candidates:
        # patch_index_for_move keeps an entry moved off-map; it isn't drawn.
        if not (0 <= entry.own_x < tile_w and 0 <= entry.own_y < tile_h):
            continue
        cx, cy = _footprint_centre(entry.unit, tile_w, tile_h)
        ax, ground_y = iso_geometry.map_point_to_screen(cx, cy, 0, proj)
        if not (left <= ax <= right and band_top <= ground_y <= band_bottom):
            continue
        if top + rise_max + slack <= ground_y <= bottom + rise_min - slack:
            # Inside at every rise the height field allows, so skip computing it.
            result.append(entry)
            continue
        if style == "stepped":
            rise = int(elevations[entry.own_y, entry.own_x]) * proj.elev_step
        else:
            rise = unit_rise_px_for(entry, corner_rise, fold)
        _ax, ay = iso_geometry.map_point_to_screen(cx, cy, rise, proj)
        if top <= ay <= bottom:
            result.append(entry)
    return result


def diamond_points(ox: int, oy: int, half_w: int, half_h: int) -> list[tuple[float, float]]:
    """The 4-point diamond for a tile box whose top-left is (ox, oy).

    Factored out (rather than duplicated into MapView._tile_polygon) so tile
    highlights and unit highlights can never disagree about diamond shape.
    """
    return [
        (ox + half_w, oy),
        (ox + 2 * half_w, oy + half_h),
        (ox + half_w, oy + 2 * half_h),
        (ox, oy + half_h),
    ]
