"""ViewerWindow's load warm and zoom-out reach queueing (TASK-031.104 cut from viewer_render.py): the
neighbour and pending levels' load entries, their chunk budget, the return entries and the reach."""

from __future__ import annotations

import functools

from descape import margin_warm, perf_trace, settings
from descape.render_cache_provisional import _inside

# Without a native prime, a level that stops being pending keeps its D7 deadline (TASK-031.105;
# bench --no-lapsed-cap clears it), even while another level is pending (bench --hold-lapse-while-pending clears that).
LAPSED_PENDING_CAP = True
LAPSED_CAP_WHILE_PENDING = True

# A load warm dropped at a level below the anchor's coarser neighbour is kept and resumed for the way back out
# (TASK-031.104 R1; bench --no-return-warm clears it).
RETURN_WARM = True
# A return entry also warms the rest of its level's landing view after its stash (TASK-031.111 L1;
# bench --no-return-landing clears it).
RETURN_LANDING = True

# Product counters, as margin_warm.deferrals: chunk lists stashed, return entries started, and the
# landing chunks those starts added beyond their stash.
return_stashes = 0
return_starts = 0
return_landing_chunks = 0


class _ViewerLoadWarmMixin:
    """The load and reach queues on _load_warmer, a base of _ViewerRenderMixin (viewer.py's docstring has the split's rules)."""

    # (mip, inclusive chunk range) the last view job was asked for (TASK-031.108 B8), or None.
    _pending_view_range: tuple[int, tuple[int, int, int, int]] | None = None
    # (mip, view chunks) the pending level's last load entry was queued for, or None (B1's busy-skip).
    _pending_entry_view: tuple[int, tuple[int, int, int, int]] | None = None
    # The pending level's centre chunk list last queued, and its mip while _load_warmer runs it (TASK-674 D2a).
    _pending_centre_chunks: list[tuple[int, int]] | None = None
    _pending_centre_running: int | None = None

    def _pending_centre_mip(self) -> int | None:
        """The pending level whose on-screen centre entry _load_warmer is running, else None."""
        mip = self._pending_centre_running
        if mip is None or not self._load_warmer.is_active or self._load_warmer.mip != mip:
            return None
        return mip

    def _queue_load_warm(self, mip: int) -> None:
        """Queues the load-time chunk warm for one neighbour mip once its
        sprite layer is actually resident (2026-09-07 plan's load-time
        margin warm, Step 2/3) -- _start_level_warm's LevelWarmer.start()
        on_job_done callback, and also called directly from there for a mip
        already resident when the level warm started.

        Re-checks is_level_resident(mip) itself rather than trusting "the
        job finished" (on_job_done fires on a dropped job too, and a job's
        own install() can return False when a real paint got there first --
        in that second case the level IS resident, just not because of
        this warm, and this must still proceed). Silent no-op with no
        cache, the setting off, a still-not-resident mip, or a degenerate/
        off-grid projection at that mip -- viewport_chunk_target_at()
        returns None for the last case, mirroring _on_viewport_changed's
        own guard shape.

        viewport_chunk_target_at()'s raw range is bounded to a real
        viewport's worth (margin_warm.bounded_chunk_range(), sized via
        MapView.viewport_chunk_span()) before it ever reaches
        load_warm_chunks() -- load_scenario() always calls
        _start_level_warm() right after a fit-to-view render, so the raw
        range is the WHOLE neighbour-mip grid, not the ~20-chunk patch this
        feature is sized for. See bounded_chunk_range's own docstring.

        The bound is the view a crossing lands on, not a residual-1.0
        viewport (TASK-031.25 D3b, _neighbour_warm_range()). A notch onto a
        warmed neighbour then lands sharp with nothing composited in its paint.

        The level a placeholder waits on is not bounded at all: its warm is
        the view's own chunk range at it (_queue_pending_load_warm(), D3).
        It skips the residency gate, since its entry may composite from the
        provisional range first (TASK-031.108 B3). A notify from any of its
        chain's jobs but the view job is ignored while its entry for the
        current view runs (B1's busy-skip): the walk's notify would cancel the
        entry, whose drain refines instead. An entry for an older view is
        replaced, else nothing would queue the new view's chunks."""
        if self._cache is None or not settings.get_preload_zoom_levels():
            return
        if mip == self._pending_level():
            notifying = self._level_warmer.notifying
            busy = self._load_warmer.is_active and self._load_warmer.mip == mip
            if notifying not in (None, "view") and busy and self._pending_entry_view == (mip, self._pending_view_chunks(mip)):
                return
            self._queue_pending_load_warm(mip)
            return
        if not self._cache.is_level_resident(mip):
            return
        target = self.map_view.viewport_chunk_target_at(mip)
        if target is None:
            return
        view = self.map_view.viewport_chunk_target()
        cx0, cy0, cx1, cy1 = self._neighbour_warm_range(mip, target, view)
        chunks = margin_warm.load_warm_chunks(self._cache, mip, cx0, cy0, cx1, cy1)
        if not chunks:
            return
        self._load_warm_queue.append((mip, chunks))
        self._preempt_reach()
        self._preempt_return()
        self._pump_load_warm()

    def _neighbour_warm_range(self, mip: int, target, view) -> tuple[int, int, int, int]:
        """The chunk range a neighbour's load warm takes inside its raw
        projection `target` (TASK-031.25 D3b, review fold), `view` being
        viewport_chunk_target() or None.

        Finer than the view: twice the viewport span plus one per axis. Just
        past a zoom-in crossing the residual is 0.5-0.625, so the view covers
        1.6-2 spans, and a view edge late in a chunk touches one more index.
        Placed at the fraction of the range where the next zoom anchors
        (MapView.zoom_anchor_scene(), the cursor while zoom-on-cursor is on):
        zooming in about a point keeps it at the same fraction of the view.
        Only when it fits the chunk LRU beside the settled view and the
        coarser neighbour's patch (_fits_chunk_budget()); else the plain span,
        so the warm never evicts the view's own chunks.

        Coarser than the view: the span plus one (chunk alignment on a
        zoom-out), centred. Anything else: the span, centred."""
        cache = self._cache
        span_w, span_h = self.map_view.viewport_chunk_span(cache, mip)
        if view is None or mip == view[0]:
            return margin_warm.bounded_chunk_range(*target, span_w, span_h)
        if mip < view[0]:
            return margin_warm.bounded_chunk_range(*target, span_w + 1, span_h + 1)
        anchor = self.map_view.zoom_anchor_scene()
        size = cache.chunk_px * cache.mip_scale(mip)
        cx0, cy0, cx1, cy1 = target
        frac = ((anchor.x() / size - cx0) / (cx1 - cx0 + 1), (anchor.y() / size - cy0) / (cy1 - cy0 + 1))
        wide = margin_warm.bounded_chunk_range(*target, 2 * span_w + 1, 2 * span_h + 1, anchor=frac)
        if self._fits_chunk_budget(view, mip, wide):
            return wide
        return margin_warm.bounded_chunk_range(*target, span_w, span_h, anchor=frac)

    def _patch_footprint(self, mip: int, cx0: int, cy0: int, cx1: int, cy1: int) -> int:
        """Chunks a load warm of [cx0, cx1] x [cy0, cy1] can cache at `mip`:
        the range plus its depth-1 ring, clipped to the level's grid."""
        x0, y0, x1, y1 = self._footprint_rect(mip, cx0, cy0, cx1, cy1)
        return max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1)

    def _footprint_rect(self, mip: int, cx0: int, cy0: int, cx1: int, cy1: int) -> tuple[int, int, int, int]:
        """_patch_footprint()'s inclusive chunk rect; empty when x1 < x0 or y1 < y0."""
        cache = self._cache
        canvas_w, canvas_h = cache.canvas_dims(mip)
        max_cx, max_cy = (canvas_w - 1) // cache.chunk_px, (canvas_h - 1) // cache.chunk_px
        return max(cx0 - 1, 0), max(cy0 - 1, 0), min(cx1 + 1, max_cx), min(cy1 + 1, max_cy)

    def _fits_chunk_budget(self, view, mip: int, rng) -> bool:
        """Whether a finer neighbour's warm of `rng` fits the chunk LRU beside
        the settled view (and its ring) and the coarser neighbour's patch,
        both warmed or painted no earlier, so it cannot evict the view's chunks."""
        budget = self._chunk_budget()
        if budget is None:
            return True
        used = self._patch_footprint(view[0], *view[1:]) + self._patch_footprint(mip, *rng)
        return used + self._coarser_patch_footprint(view[0]) <= budget

    def _chunk_budget(self) -> int | None:
        """The chunk LRU's size in whole chunks, or None when unbounded."""
        cache = self._cache
        if cache.max_chunks is not None:
            return cache.max_chunks
        if cache.max_bytes is not None:
            return cache.max_bytes // (cache.chunk_px * cache.chunk_px * 3)
        return None

    def _coarser_patch_footprint(self, mip: int) -> int:
        """_patch_footprint() of the coarser neighbour's crossing patch (the
        span plus one, centred) for a view at `mip`; 0 with none."""
        rng = self._coarser_patch_range(mip)
        return 0 if rng is None else self._patch_footprint(mip - 1, *rng)

    def _coarser_patch_range(self, mip: int) -> tuple[int, int, int, int] | None:
        """The coarser neighbour's crossing patch range for a view at `mip`, or None."""
        cache = self._cache
        coarser = mip - 1
        if coarser < cache.mip_levels()[0]:
            return None
        raw = self.map_view.viewport_chunk_target_at(coarser)
        if raw is None:
            return None
        span_w, span_h = self.map_view.viewport_chunk_span(cache, coarser)
        return margin_warm.bounded_chunk_range(*raw, span_w + 1, span_h + 1)

    def _queue_pending_load_warm(self, mip: int) -> None:
        """The load warm of the level a placeholder waits on (TASK-031.25 D3,
        D6): the view's chunks at it (MapCanvasItem.view_chunks(), the range
        its paint and view_ready() read), then their depth-1 ring, at the head
        of _load_warm_queue in place of any entry already queued for it. A
        load warm in flight is cancelled; if it was another level of the
        current warm set it is queued again behind (load_warm_chunks()
        recomputes what is still uncached); if it was at a return level, the
        chunks it still owed are stashed as a return entry (TASK-031.104 R1),
        as is a running return entry. With nothing in view to warm it refines
        at once.

        A view not yet ready (cache.chunks_ready(), TASK-031.108 B3) queues
        nothing: its level is neither resident nor provisionally ready there,
        and the view job (re-run here for a grown view, B8) or the walk
        notifies once it is."""
        view = self._pending_view_chunks(mip)
        if view is None:
            return
        if not self._cache.chunks_ready(mip, view):
            self._grow_pending_view(mip, view)
            return
        centre, ring = margin_warm.load_warm_parts(self._cache, mip, *view)
        self._pending_entry_view = (mip, view)
        self._pending_centre_chunks = centre
        self._load_warm_queue = [entry for entry in self._load_warm_queue if entry[0] != mip]
        self._load_warm_queue[:0] = [(mip, chunks) for chunks in (centre, ring) if chunks]
        # A busy reach entry goes back to _reach_queue, not through _queue_load_warm() (TASK-031.11 D3).
        self._preempt_reach()
        self._preempt_return()
        busy = self._load_warmer.mip if self._load_warmer.is_active else None
        if busy is not None:
            owed = self._load_warmer.owed_chunks()
            self._load_warmer.cancel()
            if busy != mip and busy in self._warm_set:
                self._queue_load_warm(busy)
            elif self._is_return_level(busy):
                self._stash_return(busy, owed)
        if not centre:
            self._maybe_refine()
        self._pump_load_warm()

    # --- the pending level's provisional view (TASK-031.108) ---------------

    def _pending_view_chunks(self, mip: int) -> tuple[int, int, int, int] | None:
        """MapCanvasItem.view_chunks() of the current view at `mip`, or None."""
        item = self.map_view._canvas_item
        rect = self.map_view._current_scene_rect()
        if item is None or rect is None:
            return None
        return item.view_chunks(mip, rect, self.map_view.view_device_scale())

    def _arm_pending_view(self, mip: int) -> tuple[tuple | None, bool]:
        """B1 for a pending anchor `mip` that is not resident: the (mip, view
        job) pair LevelWarmer.start() chains, over the view plus its ring,
        recorded as the last requested range; and whether that range is
        ready already, so its entry is queued now rather than on a notify."""
        view = self._pending_view_chunks(mip)
        if view is None or self._cache.is_level_resident(mip):
            return None, False
        rng = self._footprint_rect(mip, *view)
        if self._cache.chunks_ready(mip, rng):
            self._pending_view_range = (mip, rng)
            return None, True
        job = self._cache.view_warm_job(mip, rng)
        if job is None:
            return None, False
        self._pending_view_range = (mip, rng)
        return (mip, job), False

    def _grow_pending_view(self, mip: int, view: tuple[int, int, int, int]) -> None:
        """B8: a view that left the last requested range re-runs the view job
        over its own range and ring, once per crossing, through
        LevelWarmer.preempt(), so the walk resumes where it was. A view inside
        that range waits for the job already asked for (or skipped, B7)."""
        record = self._pending_view_range
        if record is not None and record[0] == mip and _inside(record[1], view):
            return
        rng = self._footprint_rect(mip, *view)
        job = self._cache.view_warm_job(mip, rng)
        if job is not None and self._level_warmer.preempt(mip, job):
            self._pending_view_range = (mip, rng)

    def _leave_pending_view(self, anchor: int | None) -> None:
        """B5: a re-anchor away from the level the last view job was for (None:
        any) drops its provisional state, evicting its chunks while it is not
        resident, and cancels its load entry still running, whose pooled
        results would otherwise re-insert chunks after the eviction. Any
        re-arm forgets the last entry's view: the busy-skip then holds only
        for an entry queued since."""
        self._pending_entry_view = None
        self._pending_centre_running = None
        record = self._pending_view_range
        if record is None or record[0] == anchor:
            return
        self._pending_view_range = None
        mip = record[0]
        self._cache.drop_provisional(mip)
        if not self._cache.is_level_resident(mip) and self._load_warmer.is_active and self._load_warmer.mip == mip:
            self._load_warmer.cancel()

    def _pump_load_warm(self) -> None:
        """Starts the next queued (mip, chunks) pair on _load_warmer, if it
        isn't already busy with one -- the sequencing _queue_load_warm needs
        because up to two neighbour mips can each become ready at different
        times, and _load_warmer.start() (MarginWarmer's own contract)
        replaces whatever is in flight rather than queuing alongside it.
        Chained off _load_warmer's own on_drained callback, so the second
        mip's chunks start the moment the first mip's queue empties, with
        no polling. A placeholder's level refines here once its view entry
        has drained (_maybe_refine(), TASK-031.25).

        The zoom-out reach (TASK-031.11 D3) comes last: an entry of
        _reach_queue starts only once no load entry is queued or running, no
        level is pending and the level and margin warmers are idle. A return
        entry (TASK-031.104 R1) goes before it, under the same gate."""
        self._maybe_refine()
        if self._load_warmer.is_active:
            return
        self._pending_centre_running = None
        while self._load_warm_queue:
            mip, chunks = self._load_warm_queue.pop(0)
            centre = chunks is self._pending_centre_chunks
            self._pending_centre_running = mip if centre else None
            # The pending level's entry defers too while input is live (TASK-031.82 D3), capped (D7) while
            # it stays pending, or after it without a native prime: the warmer asks each deferring tick.
            self._load_warmer.start(
                self._cache, mip, chunks, on_drained=self._pump_load_warm,
                defer_deadline=functools.partial(self._pending_defer_until, mip),
            )
            # A refused entry (no chunk of it ready, TASK-031.108 B3) fires no drain: try the next.
            if self._load_warmer.is_active:
                return
        # Every queued level is warm: a zoom frame refused across a level change may render now.
        self.map_view.retry_refused_preframes()
        self._start_return()
        self._start_reach()

    def _pending_defer_until(self, mip: int) -> float | None:
        """The deferral deadline for `mip`'s load entry: PENDING_DEFER_MAX_MS
        after the level became pending, or None for no bound (the cap off). A
        pending level with no matching record is stamped now, so its cap starts
        here rather than never. A level no longer pending gets None, except on
        a cache with no native prime (TASK-031.105): its last stamp's deadline,
        also while another level is pending unless LAPSED_CAP_WHILE_PENDING is off."""
        cap_ms = margin_warm.PENDING_DEFER_MAX_MS
        if cap_ms is None:
            return None
        pending = self._pending_level()
        if mip != pending:
            cache = self._cache
            stamp = self._pending_stamps.get(mip)
            if (
                not LAPSED_PENDING_CAP or cache is None or cache.has_native_prime() or stamp is None
                or (pending is not None and not LAPSED_CAP_WHILE_PENDING)
            ):
                return None
            return stamp + cap_ms / 1000.0
        record = self._pending_since
        if record is None or record[0] != mip:
            record = self._pending_since = (mip, self._stamp_pending(mip))
        return record[1] + cap_ms / 1000.0

    # --- return entries (TASK-031.104 R1) -----------------------------------

    def _is_return_level(self, mip: int, anchor: int | None = None) -> bool:
        """Whether `mip` is below the anchor's coarser neighbour, the anchor
        being viewport_chunk_target()'s level unless given: a level the way
        back out crosses, never in _warm_set."""
        if anchor is None:
            target = self.map_view.viewport_chunk_target()
            if target is None:
                return False
            anchor = target[0]
        return mip < anchor - 1

    def _stash_return(self, mip: int, chunks) -> None:
        """Keeps `chunks` owed at `mip` as a return entry, merged after any
        already stashed for it (union, order kept). Only with RETURN_WARM and
        only at a resident level: a pending level's provisional entries
        (TASK-031.108) die with its state, so their stash could never start.
        Counted, with the chunks it added, only when it added any."""
        global return_stashes
        if not RETURN_WARM or not chunks or not self._cache.is_level_resident(mip):
            return
        owed = self._return_warm.setdefault(mip, [])
        seen, before = set(owed), len(owed)
        for chunk in chunks:
            if chunk not in seen:
                seen.add(chunk)
                owed.append(chunk)
        if len(owed) > before:
            return_stashes += 1
            perf_trace.level_event("return-stash", mip, 0.0, tiles=len(owed) - before)

    def _start_return(self) -> None:
        """Starts the stashed return level nearest the anchor, under the
        reach's gate: no load entry queued or running, no level pending, the
        level and margin warmers idle. Its chunks are cut to the uncached ones
        inside the level's landing view (viewport_reach_target(), grown by the
        ring; the coarsest level keeps all), then, with RETURN_LANDING, the
        landing view's other uncached chunks in reach order (TASK-031.111). It
        starts only while its footprint fits the chunk LRU beside the settled
        view, the coarser neighbour's patch and the return entries run since
        the re-anchor, falling back to the cut stash alone. A
        start re-arms the reach, so its D5 sum counts the new footprint. A level that is empty after that, over budget or
        not resident (the warmer refuses it) is dropped, and the next one tried."""
        global return_starts, return_landing_chunks
        if self._return_running is not None or self._load_warmer.is_active or self._load_warm_queue:
            return
        if self._level_warmer.is_active or self._margin_warmer.is_active or self._pending_level() is not None:
            return
        cache = self._cache
        view = self.map_view.viewport_chunk_target()
        if cache is None or view is None:
            return
        while self._return_warm:
            mip = max(self._return_warm)
            chunks = self._return_warm.pop(mip)
            rng = self.map_view.viewport_reach_target(mip)
            if rng is not None:
                x0, y0, x1, y1 = rng
                chunks = [(cx, cy) for cx, cy in chunks if x0 - 1 <= cx <= x1 + 1 and y0 - 1 <= cy <= y1 + 1]
            chunks = [chunk for chunk in chunks if not cache.has_chunk(mip, *chunk)]
            if not chunks:
                continue
            budget = self._chunk_budget()
            used = self._patch_footprint(view[0], *view[1:]) + self._coarser_patch_footprint(view[0]) + self._return_spent
            added: list[tuple[int, int]] = []
            if RETURN_LANDING and rng is not None:
                stashed = set(chunks)
                added = [chunk for chunk in self._reach_chunks(mip, rng) if chunk not in stashed]
            # The landing extension first, then the stash alone if only that fits (TASK-031.111 L1).
            for extra in ((added, []) if added else ([],)):
                started = chunks + extra
                xs, ys = [cx for cx, _cy in started], [cy for _cx, cy in started]
                footprint = self._patch_footprint(mip, min(xs), min(ys), max(xs), max(ys))
                if budget is None or footprint + used <= budget:
                    break
            else:
                continue
            chunks, added = started, extra
            self._return_running = mip
            self._load_warmer.start(
                cache, mip, chunks, on_drained=self._on_return_drained,
                defer_deadline=functools.partial(self._pending_defer_until, mip),
            )
            if not self._load_warmer.is_active:
                self._return_running = None
                continue
            # The coarsest level's resident chunks are already in the reach's D5 sum.
            if mip != cache.mip_levels()[0]:
                self._return_spent += footprint
            if self._reach_queue:
                entries = self._reach_entries() if self._reach_on() else []
                self._reach_queue, self._reach_keys = list(entries), tuple(entries)
            return_starts += 1
            return_landing_chunks += len(added)
            perf_trace.level_event("return-start", mip, 0.0, tiles=len(chunks))
            return

    def _on_return_drained(self) -> None:
        """A return entry cached its chunks: the next queued warm."""
        self._return_running = None
        self._pump_load_warm()

    def _preempt_return(self) -> None:
        """Cancels a running return entry and stashes what it still owed,
        while its level is still a return level of the view's anchor."""
        mip = self._return_running
        if mip is None:
            return
        owed = self._load_warmer.owed_chunks()
        self._load_warmer.cancel()
        self._return_running = None
        if self._is_return_level(mip):
            self._stash_return(mip, owed)

    # --- the zoom-out reach (TASK-031.11) ----------------------------------

    def _reach_on(self) -> bool:
        """Whether this window warms the reach: allowed (D9), preload on, and
        a cache whose chunks composite on a worker (D1)."""
        cache = self._cache
        return (
            self._reach_warm_allowed and cache is not None and settings.get_preload_zoom_levels()
            and cache.pools_chunks()
        )

    def _queue_reach(self) -> None:
        """Arms the reach (D7): both entries recomputed (D2, D5), replacing
        any queued ones, then a pump, since a re-anchor whose other warms
        queue nothing would otherwise never start them."""
        entries = self._reach_entries() if self._reach_on() else []
        self._reach_queue = list(entries)
        self._reach_keys = tuple(entries)
        if entries:
            self._pump_load_warm()

    def _reach_entries(self) -> list[tuple[int, tuple[int, int, int, int]]]:
        """The settled level's reach, then the coarser neighbour's (D2), each
        taken whole while the total fits the chunk LRU (D5): the settled view
        or its reach, the finer neighbour's chosen D3b range, the coarser
        neighbour's crossing patch or its reach, the coarsest level's
        resident chunks, and a return entry's footprint once one has run since
        the last re-anchor (TASK-031.104). Stops at the first that does not fit."""
        cache = self._cache
        view = self.map_view.viewport_chunk_target()
        if view is None:
            return []
        mip = view[0]
        levels = cache.mip_levels()
        budget = self._chunk_budget()
        finer = 0
        raw = self.map_view.viewport_chunk_target_at(mip + 1) if mip + 1 <= levels[-1] else None
        if raw is not None:
            finer = self._patch_footprint(mip + 1, *self._neighbour_warm_range(mip + 1, raw, view))
        coarser = self._coarser_patch_footprint(mip)
        # A coarser patch at the coarsest level is already counted: its chunks are not counted twice.
        patch = self._coarser_patch_range(mip) if mip - 1 == levels[0] else None
        outside = None if patch is None else self._footprint_rect(mip - 1, *patch)
        coarsest = cache.level_chunk_count(levels[0], outside=outside) + self._return_spent
        settled = self._patch_footprint(mip, *view[1:])
        entries = []
        for level in (mip, mip - 1):
            rng = self.map_view.viewport_reach_target(level) if level >= levels[0] else None
            if rng is None:
                break
            footprint = self._patch_footprint(level, *rng)
            if level == mip:
                total = footprint + finer + coarser + coarsest
            else:
                total = settled + finer + footprint + coarsest
            if budget is not None and total > budget:
                break
            if level == mip:
                settled = footprint
            entries.append((level, rng))
        return entries

    def _reach_chunks(self, mip: int, rng) -> list[tuple[int, int]]:
        """An entry's queue, recomputed whenever it starts (D3): the settled
        level's less the view and its depth-1 ring (the paint's and the margin
        warmer's), ordered about the zoom anchor (D4)."""
        view_map = self.map_view
        target = view_map.viewport_chunk_target()
        exclude = None
        if target is not None and target[0] == mip:
            _mip, cx0, cy0, cx1, cy1 = target
            exclude = {(cx, cy) for cx in range(cx0 - 1, cx1 + 2) for cy in range(cy0 - 1, cy1 + 2)}
        scale = self._cache.mip_scale(mip)
        rect = view_map.mapToScene(view_map.viewport().rect()).boundingRect()
        anchor = view_map.zoom_anchor_scene()
        view = (rect.left() / scale, rect.top() / scale, rect.right() / scale, rect.bottom() / scale)
        return margin_warm.reach_chunks(
            self._cache, mip, rng, view, (anchor.x() / scale, anchor.y() / scale), exclude=exclude,
        )

    def _start_reach(self) -> None:
        """D3's gate, then the first reach entry with anything left to warm; a
        started return entry (TASK-031.104) holds it, its warmer being busy."""
        if self._reach_running is not None or self._load_warmer.is_active or self._load_warm_queue:
            return
        if self._level_warmer.is_active or self._margin_warmer.is_active or self._pending_level() is not None:
            return
        while self._reach_queue:
            entry = self._reach_queue.pop(0)
            chunks = self._reach_chunks(*entry)
            if chunks:
                # D5: the coarsest level's chunks, the LRU's oldest after a roll in, must outlive the reach.
                self._cache.touch_level(self._cache.mip_levels()[0])
                self._reach_running = entry
                self._load_warmer.start(self._cache, entry[0], chunks, on_drained=self._on_reach_drained)
                if self._load_warmer.is_active:
                    return
                self._reach_running = None

    def _on_reach_drained(self) -> None:
        """A reach entry cached its chunks: the one-notch-out frame refused for
        them may render now (D10, the pump's empty branch retries it); then the
        next entry. Not recomputed (D7)."""
        self._reach_running = None
        self._pump_load_warm()

    def _preempt_reach(self) -> None:
        """Cancels a running reach entry and puts it back at the head of
        _reach_queue, to be recomputed when it resumes (D3)."""
        if self._reach_running is None:
            return
        self._load_warmer.cancel()
        self._reach_queue.insert(0, self._reach_running)
        self._reach_running = None

    def _drop_reach(self) -> None:
        """Cancels a running reach entry and clears the reach's state."""
        if self._reach_running is not None:
            self._load_warmer.cancel()
        self._reach_queue = []
        self._reach_running = None
        self._reach_keys = ()

    def _on_level_drained(self) -> None:
        """LevelWarmer's on_drained (D8): the reach or a return entry may start
        now. Only with one queued, so a window without either pumps as before (D9)."""
        if self._reach_queue or self._return_warm:
            self._pump_load_warm()

    def _refresh_reach(self) -> None:
        """D6 on a same-level poll fire: recomputes both entries and re-arms
        only when their (mip, range) keys changed, so a roll about a still
        cursor keeps the warm's progress."""
        entries = self._reach_entries() if self._reach_on() else []
        if tuple(entries) == self._reach_keys:
            return
        self._drop_reach()
        self._reach_queue = list(entries)
        self._reach_keys = tuple(entries)
        if entries:
            self._pump_load_warm()
