"""The provisional view-scoped layer of a pending level (TASK-031.108): the
units a view's chunk range can show, resolved into a layer the chunk paths read
for chunks inside that range only, so the pending level's load entry composites
before the whole-map walk has made the level resident. A mixin of
_LeveledChunkCache. Byte identity with the full level is the contract,
pinned per tile by tests/provisional_harness.py."""

from __future__ import annotations

from dataclasses import dataclass

from descape import iso_geometry, render_bbox, render_paint, render_sprites, render_units, unit_sprites
from descape.render_cache_common import LevelWarmJob

# Whether a pending level gets a view job; tools/bench_gui_zoom.py's --no-provisional clears it.
PROVISIONAL_VIEW_LAYER = True
# B7: a closure holding more of the level's units than this skips the view job (probe max 0.20).
MAX_UNIT_SHARE = 0.30
# Tiles per closure step (seed takes, need expansions), read at call time so a test can patch it.
CLOSURE_SLICE = 512


@dataclass(eq=False)
class ProvisionalView:
    """A pending level's layer over one chunk range: the fields the chunk
    paths read off an _IsoLevel, equal to the full level's on every tile a
    chunk inside `chunks` reads. `base` is the real level, which Sloped's
    height hooks read through (SlopedChunkCache._level_rise())."""

    base: object
    chunks: tuple[int, int, int, int]
    rect: tuple[int, int, int, int]
    stamp: tuple
    sprites: render_sprites.SpriteLayer
    building_bboxes: dict
    bystander_grid: render_bbox.BystanderGrid
    units: int
    unit_pack: object = None

    @property
    def proj(self):
        return self.base.proj

    @property
    def tile_px(self) -> int:
        return self.base.tile_px


def _overlaps(bbox, rect) -> bool:
    return bbox[0] < rect[2] and bbox[2] > rect[0] and bbox[1] < rect[3] and bbox[3] > rect[1]


def _inside(outer, inner) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


class _ProvisionalMixin:
    """chunks_ready(), _level_for_rect(), view_warm_job() and the drops."""

    def _provisional_stamp(self, lvl) -> tuple:
        return (
            self._source_gen, self._splice_epoch, self._model_unit_gen(), self._level_heights(lvl),
            self._level_extra_top(lvl),
        )

    def _stamp_holds(self, lvl, stamp: tuple) -> bool:
        gen, epoch, unit_gen, heights, extra_top = stamp
        return (
            gen == self._source_gen and epoch == self._splice_epoch and unit_gen == self._model_unit_gen()
            and heights is self._level_heights(lvl) and extra_top == self._level_extra_top(lvl)
        )

    def provisional_view(self, mip: int) -> ProvisionalView | None:
        """The level's provisional state while it is current: the level not
        resident and the stamp unmoved. A stale one reads as absent."""
        lvl = self._levels.get(mip)
        view = None if lvl is None else lvl.provisional
        if view is None or self.is_level_resident(mip) or not self._stamp_holds(lvl, view.stamp):
            return None
        return view

    def chunks_ready(self, mip: int, chunks: tuple[int, int, int, int] | None) -> bool:
        """Whether every chunk of the inclusive range `chunks` composites without
        building the level: it is resident, or a current provisional state's
        range holds them. None asks for the whole level: residency alone."""
        if self.is_level_resident(mip):
            return True
        view = None if chunks is None else self.provisional_view(mip)
        return view is not None and _inside(view.chunks, chunks)

    def _level_for_rect(self, mip: int, rect):
        """The state a composite of `rect` reads: the provisional view when the
        level is not resident and the rect lies inside its range, else _level()."""
        if self._levels[mip].provisional is not None:
            view = self.provisional_view(mip)
            if view is not None and _inside(view.rect, rect):
                return view
        return self._level(mip)

    def _chunk_range_rect(self, mip: int, chunks: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        c0x, c0y, c1x, c1y = chunks
        w, h = self.canvas_dims(mip)
        size = self.chunk_px
        return c0x * size, c0y * size, min((c1x + 1) * size, w), min((c1y + 1) * size, h)

    def view_warm_job(self, mip: int, chunks: tuple[int, int, int, int]) -> LevelWarmJob | None:
        """The view job for a pending level over the inclusive chunk range
        `chunks` (the view plus its ring), kind `view`. None with the switch
        off, sprites or units off (B11), a level needing no walk (resident, or
        current with a flush owed: its level job is a flush), or while a
        mod-art reach walk is pending (B7: the closure would be the whole
        map). Its payload is None, installing nothing, when the closure holds
        more than MAX_UNIT_SHARE of the units."""
        if not PROVISIONAL_VIEW_LAYER or not (self.with_units and self.sprites_enabled):
            return None
        lvl = self._levels[mip]
        if lvl.gen == self._source_gen or unit_sprites.PENDING_REACH in unit_sprites.sprite_reach():
            return None
        stamp = self._provisional_stamp(lvl)
        return LevelWarmJob(
            gen=self._provisional_walk(mip, chunks),
            install=lambda built: self._install_provisional(mip, built, stamp),
            kind="view",
        )

    def build_provisional(self, mip: int, chunks: tuple[int, int, int, int]) -> bool:
        """view_warm_job() drained in one call (tests, the bench probe)."""
        job = self.view_warm_job(mip, chunks)
        if job is None:
            return False
        built = render_paint._drain(job.gen)
        return job.install(built)

    def _install_provisional(self, mip: int, built, stamp: tuple) -> bool:
        lvl = self._levels[mip]
        if built is None or self.is_level_resident(mip) or not self._stamp_holds(lvl, stamp):
            return False
        memo, fields = built
        old = lvl.provisional
        lvl.provisional = ProvisionalView(base=lvl, stamp=stamp, **fields)
        # Merged, not handed over: the full walk then reuses the view's resolves.
        prior = lvl.memo
        entries = dict(prior.entries) if prior is not None and prior.invariants == memo.invariants else {}
        entries.update(memo.entries)
        lvl.memo = render_sprites.SpriteMemo(memo.invariants, entries)
        if old is not None:
            self._evict_mip_chunks(mip, keep=fields["chunks"])
        return True

    def has_provisional(self, mip: int) -> bool:
        """Whether the level holds a provisional state, current or stale."""
        lvl = self._levels.get(mip)
        return lvl is not None and lvl.provisional is not None

    def drop_provisional(self, mip: int | None = None) -> None:
        """Drops the provisional state (every level's, or `mip`'s) and evicts
        the chunks of each such level that is not resident, so no
        non-resident level keeps chunks (B5). Every source mutation calls it
        before anything composites: a stale state's chunk would otherwise
        recomposite through _level() and build the whole level inside the edit."""
        for m, lvl in self._levels.items():
            if (mip is None or m == mip) and lvl.provisional is not None:
                lvl.provisional = None
                if not self.is_level_resident(m):
                    self._evict_mip_chunks(m)

    def install_chunk(self, job, painted: bool) -> bool:
        """The base install, refused for a key at a level that is neither
        resident nor provisionally ready: a pooled entry abandoned by a
        re-anchor must not re-insert chunks after the drop evicted them (B5)."""
        mip, cx, cy = job.key
        if not self.chunks_ready(mip, (cx, cy, cx, cy)):
            return False
        return super().install_chunk(job, painted)

    def _evict_mip_chunks(self, mip: int, keep: tuple[int, int, int, int] | None = None) -> None:
        for key in [k for k in self._cache if k[0] == mip]:
            if keep is not None and keep[0] <= key[1] <= keep[2] and keep[1] <= key[2] <= keep[3]:
                continue
            self._cache_bytes -= self._cache.pop(key).nbytes

    def _closure_pads(self, proj) -> tuple[int, int, int, int]:
        """(left, up, right, down) level px the seed pads the range by: the
        sprite reach plus one tile (a unit's paint point vs its own tile)."""
        left, up, right, down = render_bbox._sprite_reach_px(proj)
        mx, my = 2 * proj.half_w, 2 * proj.half_h
        return left + mx, up + my, right + mx, down + my

    def _provisional_walk(self, mip: int, chunks: tuple[int, int, int, int]):
        """The view job's walk, every closure and assembly loop sliced
        (TASK-838; the rects, the sweep's tuple list and the assembly's sort
        still scale with the range, under 2 ms at a 240x240 view): one yield up
        front, one after the own-tile index, one between the seed and sweep
        rects, a render_sprites.CLOSURE_STEP before each CLOSURE_SLICE closure
        tiles (B7's share checked at each), one per resolved unit, one before
        the assembly, then the assembly's slices: render_paint.ASSEMBLY_SLICE
        units or keys, the freeze ANCHOR_FREEZE_SLICE keys after a FREEZE_STEP.
        Slicing moves only the pauses, never an order. Returns (memo, fields)
        or None (B7's skip)."""
        yield
        lvl = self._levels[mip]
        scenario = self.scenario
        mm = scenario.map_manager
        w, h = mm.map_width, mm.map_height
        proj = lvl.proj
        rect = self._chunk_range_rect(mip, chunks)
        layers = self.layers
        corner_rise, fold = self._level_corner_rise(lvl), self._level_fold()
        sloped = corner_rise is not None
        extra_top = self._level_extra_top(lvl)
        overrides = render_units.wall_variant_rotation_overrides(scenario)
        ctx = render_sprites.walk_context(scenario, render_units.garrison_host_ids(scenario))
        invariants = render_sprites._sprite_memo_invariants(
            proj, mm, corner_rise, layers.farm_overlay, layers.tree_scale, layers.hero_glow, layers.wall_alpha,
        )
        old = lvl.memo.entries if lvl.memo is not None and lvl.memo.invariants == invariants else {}
        heights = (corner_rise if sloped else self.elevations).tolist()
        folds = fold.tolist() if sloped and fold is not None else None
        own = render_units.unit_own_tile_index(scenario)
        # Its own step: the index's cold build is the one helper over a millisecond.
        yield
        by_tile = self.units_by_tile
        unit_filter = self.unit_filter

        # Seed: every own tile whose unit's sprite could reach the range (its hotspot
        # within reach, plus a tile: an odd footprint's paint point can sit half a tile off it).
        # The padding also holds every own bbox, Sloped's extra_top included (pinned in tests).
        left, up, right, down = self._closure_pads(proj)
        x0, y0, x1, y1 = rect
        seed = iso_geometry.tiles_in_screen_rect(x0 - right, y0 - down, x1 + left, y1 + up, w, h, proj)
        yield
        sweep = iso_geometry.tiles_in_screen_rect(x0, y0, x1, y1, w, h, proj)
        total = sum(len(units) for units in scenario.unit_manager.units)
        step = CLOSURE_SLICE

        picked: dict[int, tuple] = {}
        unit_queue: list[tuple] = []
        own_bboxes: dict[int, tuple | None] = {}

        def take(tile) -> None:
            for entry in own.get(tile, ()):
                if id(entry[2]) not in picked:
                    picked[id(entry[2])] = entry
                    unit_queue.append(entry)

        # B7 at every slice: `picked` only grows, so an early skip is the same skip.
        for at in range(0, len(seed), step):
            yield render_sprites.CLOSURE_STEP
            for tx, ty in seed[at:at + step].tolist():
                take((tx, ty))
            if len(picked) > MAX_UNIT_SHARE * total:
                return None
        need: set = set()
        need_queue = [tuple(t) for t in sweep.tolist()]
        resolved: dict[int, object] = {}
        entries: dict[int, tuple] = {}
        # Per key, the union of the picked units' bboxes there: the full level's
        # building_bboxes entry is a union, which can reach the range when no part does.
        key_boxes: dict = {}

        def grow(tile, bbox) -> None:
            prior = key_boxes.get(tile)
            box = key_boxes[tile] = bbox if prior is None else (
                min(prior[0], bbox[0]), min(prior[1], bbox[1]), max(prior[2], bbox[2]), max(prior[3], bbox[3])
            )
            if tile not in need and _overlaps(box, rect):
                need_queue.append(tile)

        # A tile a range chunk reads (swept, or whose bbox reaches the range) needs every unit
        # on it, with the units sharing their own tiles: units_by_tile buckets every footprint tile.
        while need_queue or unit_queue:
            budget = 0
            while need_queue:
                tile = need_queue.pop()
                if tile in need:
                    continue
                if not budget:
                    yield render_sprites.CLOSURE_STEP
                    if len(picked) > MAX_UNIT_SHARE * total:
                        return None
                    budget = step
                budget -= 1
                need.add(tile)
                for unit, _colour in by_tile.get(tile, ()):
                    take((int(unit.x), int(unit.y)))
            if len(picked) > MAX_UNIT_SHARE * total:
                return None
            while unit_queue:
                player_id, i, unit = unit_queue.pop()
                yield unit
                if not unit_filter.matches(player_id, unit):
                    continue
                key = render_sprites._sprite_memo_key(
                    scenario, heights, sloped, overrides, player_id, i, unit, ctx, folds
                )
                contribution = render_sprites.memo_contribution(
                    old.get(id(unit)), key, scenario, proj, self.elevations, unit_filter, corner_rise, overrides,
                    layers.farm_overlay, player_id, i, unit, layers.tree_scale, layers.hero_glow,
                    layers.wall_alpha, fold, ctx,
                )
                entries[id(unit)] = (unit, key, contribution)
                resolved[id(unit)] = contribution
                if contribution is not None:
                    for anchor, bbox, _start, _stop in render_sprites.contribution_runs(contribution):
                        grow(anchor, bbox)
                bbox = render_bbox._building_bbox_for(unit, w, h, proj, self.elevations, extra_top)
                own_bboxes[id(unit)] = bbox
                if bbox is not None:
                    grow((int(unit.x), int(unit.y)), bbox)
        yield
        # The insertion merge is order dependent: accumulate in the full walk's (player, i) order.
        ordered = sorted(picked.values(), key=lambda e: (e[0], e[1]))
        by_anchor: dict = {}
        sprite_bboxes: dict = {}
        skip_ids: set = set()
        farm_by_tile: dict = {}
        bboxes: dict = {}
        per = render_paint.ASSEMBLY_SLICE
        for n, (_player_id, _i, unit) in enumerate(ordered):
            if n and n % per == 0:
                yield
            contribution = resolved.get(id(unit))
            if contribution is not None:
                render_sprites._accumulate_contribution(contribution, by_anchor, sprite_bboxes, skip_ids, farm_by_tile)
            bbox = own_bboxes.get(id(unit))
            if bbox is not None:
                k = (int(unit.x), int(unit.y))
                prior = bboxes.get(k)
                bboxes[k] = bbox if prior is None else (
                    min(prior[0], bbox[0]), min(prior[1], bbox[1]), max(prior[2], bbox[2]), max(prior[3], bbox[3])
                )
        # The full walk's freeze phase: a yield before each slice.
        keys, freeze = list(by_anchor), render_sprites.ANCHOR_FREEZE_SLICE
        for at in range(0, len(keys), freeze):
            yield render_sprites.FREEZE_STEP
            render_sprites.freeze_anchors(by_anchor, keys[at:at + freeze])
        sprites = render_sprites.SpriteLayer(
            by_anchor=by_anchor, bboxes=sprite_bboxes, skip_ids=frozenset(skip_ids), farm_by_tile=farm_by_tile
        )
        bboxes = yield from render_sprites.merge_sprite_bboxes_sliced(bboxes, sprites)
        grid = yield from render_bbox.build_bystander_grid_sliced(bboxes, self.chunk_px)
        fields = {
            "chunks": chunks, "rect": rect, "sprites": sprites, "building_bboxes": bboxes,
            "bystander_grid": grid, "units": len(picked),
        }
        return render_sprites.SpriteMemo(invariants, entries), fields

