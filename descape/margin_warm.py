"""Idle-time warm of a bounded chunk ring just outside the current viewport,
continuously re-targeted as the user pans/zooms (maintainer plan
2026-09-07's Phase A, Step A3). Sibling to level_warm.py -- both share the
0ms-QTimer pacing mechanism (level_warm._IdleTimerDriver) -- rather than an
extension of it: the unit of work differs (an atomic get_chunk() call here,
a sliced generator step there), and so does the budget rule below.

**A budgeted multi-chunk tick, with a predictive stop rather than
LevelWarmer's check-after overrun.** Through v0.8 a tick warmed exactly one
chunk with no budget, because a chunk cost 39.5-117ms (Stepped) and no
budget could honestly bound that. The compiled whole-chunk composite brought
a chunk down to ~2-5ms p90 on the dev machine, so a tick now runs chunks
until BUDGET_MS is spent. get_chunk() is still atomic, so the stop rule is
predictive: the first chunk always runs, and each further one runs only if
the elapsed time plus the slowest chunk seen this tick still fits. With even
chunk costs a tick stays inside max(BUDGET_MS, one chunk): several chunks on
a fast machine, exactly one where a chunk alone fills the budget. That is a
common-case bound, not a guarantee: a chunk slower than every earlier one in
the same tick overruns by the difference (cold Stepped mip 0 on June: tick
max 10.3ms against a 9.3ms chunk max). A single chunk slower than
the budget is the case worker threads (maintainer plan Batch F T2) would
remove; Perf Trace's `warm:` bucket reports it as `max chunk`.

**Cold-first defer (TASK-031.82 D3).** The slow single chunk is the first at a
level, paying its cold builds. While the canvas saw input, a tick at a level
not yet level_warmed() runs nothing and backs off to HELD_INTERVAL_MS, so a
roll click never queues behind it (DEFER_COLD_FIRST). That holds for the
viewer's pending level too (user, 2026-11-10: its load entry running cold put
the click back behind the same chunk), but only until a deadline (D7,
PENDING_DEFER_MAX_MS from when the level became pending): a continuous roll
never pauses, so an unbounded defer kept a placeholder an upscale for its
whole visit. start()'s defer_deadline is asked each deferring tick, so a level
that stops being pending drops its deadline and defers unbounded again, except
on a cache with no native prime (top-down Flat), where it keeps it (TASK-031.105).

**Worker threads (maintainer plan Batch F T2).** Where the cache offers a
ChunkJob (render_cache_base._ChunkCacheBase.prepare_chunk_job: native backend, Stepped or Sloped),
a tick does only the Python half of each chunk on the GUI thread and hands
the nogil kernel to a small pool. The budget above then bounds that Python
half, and "max chunk" in Perf Trace is the GUI-side cost; worker kernel time
is reported separately. Results come back as a queued signal, so they install
on the GUI thread, possibly inside one of viewer.py's nested event loops:
install_chunk() rejects any job a mutation has overtaken, and cancel() drops
in-flight jobs without waiting for them. Everything else (numpy, Flat, a
chunk the kernel can't take, no QApplication, run_to_completion) still runs
get_chunk() synchronously, exactly as before.

**The same pool composites visible chunks (TASK-031.64).** chunk_pool() hands
it to the viewer's cache (set_chunk_executor()), whose render_rect() submits
a paint's missing chunks to it and joins before returning, running unstarted
jobs on the GUI thread too. One pool, so a paint and a margin warm never
oversubscribe the cores; WORKERS sizes both.

**A chunk whose layer mask is still loading parks (TASK-031.94).** A tick
runs each chunk inside mask_queue.live(), so with the viewer's mask queue
installed a cold mask raises MaskPending instead of decoding on the GUI
thread. The chunk parks on that mask, its ready masks still pinned, and the
tick goes on with the ring; only the mask's publication puts it back at the
front and re-arms the timer. Parked chunks keep is_active true and the
queue undrained; cancel() drops them, their pins and their waits. A mask
that failed for good drops the chunk instead.

render_cache_mip._ChunkCacheMipMixin.is_level_resident()/has_chunk() are this
module's other half of the correctness argument -- see MarginWarmer.start()
and ring_chunks() below for how each is used."""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from descape import debug_log, gc_hold, level_warm, mask_queue, perf_trace
from descape.level_warm import _IdleTimerDriver

# Wall-clock budget per tick: the 8ms warm-tick budget Batch F's gates use.
# Separate from level_warm.BUDGET_MS, whose overrun rule differs.
BUDGET_MS = 8

# The tick's clock, a module attribute so tests can drive it deterministically.
_now = time.perf_counter

# TASK-031.82 D3: while the canvas saw input (level_warm.input_live()), a tick
# at a level whose cold builds have not run (cache.level_warmed()) starts
# nothing. The first chunk at a level pays them, 11-28 ms dev, and no budget
# bounds a tick's first chunk. tools/bench_gui_zoom.py's --no-margin-fix clears it.
DEFER_COLD_FIRST = True
# TASK-031.82 D7: the viewer's pending level defers at most this long (wall ms)
# from when it became pending (start()'s defer_deadline): while it stays pending, or
# also after it, on a cache with no native prime (TASK-031.105).
PENDING_DEFER_MAX_MS = 350
# Ticks deferred so far, process-wide; the bench reports it.
deferrals = 0
# Ticks that ran past a defer_deadline, process-wide (TASK-031.105); the bench reports it.
deadline_runs = 0

# Kernel worker threads, shared by every MarginWarmer; 0 keeps every chunk on
# the GUI thread. Also each warmer's cap on jobs in flight, since a prepared
# job is GUI time a retarget throws away.
WORKERS = min(4, max(1, (os.cpu_count() or 2) - 1))

# The pool, created on first use; tests swap in an inline executor.
_executor = None
_bridge = None
_bridge_lock = threading.Lock()


def _pool():
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="margin-warm")
    return _executor


def shutdown_pool() -> None:
    """For app exit (app_shutdown): cancels queued chunks and waits for running ones, so no
    composite runs while the window's objects are torn down. A later chunk_pool() makes a new pool."""
    global _executor
    executor, _executor = _executor, None
    if executor is not None:
        executor.shutdown(wait=True, cancel_futures=True)


def chunk_pool():
    """(executor, workers) for render_cache's set_chunk_executor(): the shared
    pool, or (None, 0) when WORKERS keeps everything on the GUI thread."""
    if WORKERS <= 0:
        return None, 0
    return _pool(), WORKERS


def _result_bridge():
    """One process-wide QObject on the GUI thread whose queued signal carries
    worker results back. Per-process rather than per-warmer, so a closed
    window's warmer can't leave a worker emitting on a deleted QObject.
    The first call may come from a worker (the mask queue's first result):
    the bridge still lives on the application's thread, else nothing it
    carries is ever delivered."""
    global _bridge
    with _bridge_lock:
        if _bridge is None:
            _bridge = _make_bridge()
        return _bridge


def _make_bridge():
    from PyQt5.QtCore import QCoreApplication, QObject, Qt, pyqtSignal, pyqtSlot

    class _Bridge(QObject):
        done = pyqtSignal(object)

        def __init__(self) -> None:
            super().__init__()
            # Queued even for an emit on this thread (the tests' inline executor).
            self.done.connect(self._deliver, Qt.QueuedConnection)

        @pyqtSlot(object)
        def _deliver(self, payload) -> None:
            payload[0](*payload[1:])

    bridge = _Bridge()
    app = QCoreApplication.instance()
    if app is not None and bridge.thread() is not app.thread():
        bridge.moveToThread(app.thread())  # allowed: the creating thread owns it
    return bridge


def post_to_gui(fn: Callable[[], None]) -> None:
    """Runs `fn` on the GUI thread at its next event-loop turn, from any thread (the layer mask queue's delivery)."""
    _result_bridge().done.emit((fn,))


def _run_job(deliver, token: int, job, bridge, submitted: float | None = None) -> None:
    """Worker-thread side: the kernel only, then post the result back with
    (submit, kernel start, kernel end) for perf_trace.warm_worker()."""
    start = time.perf_counter()
    try:
        outcome = job.run()
    except Exception as exc:  # noqa: BLE001
        outcome = exc
    end = time.perf_counter()
    bridge.done.emit((deliver, token, job, outcome, (end - start) * 1000, (submitted, start, end)))


def _grid_max_chunk_index(cache, mip: int) -> tuple[int, int]:
    """(max_cx, max_cy) -- the last valid chunk index in each axis of
    `mip`'s own grid. Shared by ring_chunks() and bounded_chunk_range()
    rather than each computing it separately."""
    grid_w, grid_h = cache.canvas_dims(mip)
    chunk_px = cache.chunk_px
    return -(-grid_w // chunk_px) - 1, -(-grid_h // chunk_px) - 1


def bounded_chunk_range(
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
    span_w: int,
    span_h: int,
    anchor: tuple[float, float] | None = None,
) -> tuple[int, int, int, int]:
    """Centers a `span_w` x `span_h` window inside [cx0, cx1] x [cy0, cy1]
    -- the bound the load-time margin warm applies to viewport_chunk_
    target_at()'s raw projection before it ever reaches load_warm_chunks()
    (2026-09-07 plan's load-time margin warm).

    **Why the raw projection needs bounding at all, when viewport_chunk_
    target() itself never does.** viewport_chunk_target_at() reuses the
    CURRENT on-screen scene rect verbatim (by design -- see its own
    docstring); load_scenario() always calls _start_level_warm() right
    after a fit-to-view render, so that scene rect is the WHOLE map, not a
    normal viewport's worth. Projected onto a neighbour mip finer than the
    opening one, the raw range covers that mip's entire grid -- exactly
    the "frontload a whole finer level's chunk grid" cost the parent
    frontload plan measured and rejected (5.9-97.3s), not the ~20-chunk
    patch the Design section's own sizing arithmetic assumes. `span_w`/
    `span_h` (MapView.viewport_chunk_span()) are sized from the viewport's
    own on-screen dimensions, independent of whatever scale happens to be
    selected right now, which is what keeps this patch viewport-sized
    regardless of whether the caller is at a real zoom or fit-to-view. The
    caller widens the span for the view a crossing lands on (TASK-031.25 D3b:
    twice it plus one for a finer neighbour, anchored where the zoom anchors,
    plus one for a coarser one), never to the whole projection.

    Never wider/taller than the input range itself, and never outside it
    either -- clamped to [cx0, cx1]/[cy0, cy1] directly rather than to the
    level's own grid bounds: the input range is already grid-valid (it
    came from viewport_chunk_target_at(), itself clamped to canvas_dims()),
    so anchoring the clamp there is both sufficient and exact -- a
    midpoint-based centre can otherwise round outside an EVEN-width input
    range (e.g. [5, 6]'s midpoint floors to 5, and a span of 2 centred
    there would reach down to 4, one chunk below cy0) if it weren't
    clamped back against the input range's own edges afterward.

    `anchor` (fx, fy), each in [0, 1], places the window instead at the
    fraction of the range where a zoom anchors (TASK-031.25 review): zooming
    in about a point keeps it at the same fraction of the view, so a view a
    zoom-in shrinks onto starts at cx0 + fx * (range - window)."""
    span_w = min(span_w, cx1 - cx0 + 1)
    span_h = min(span_h, cy1 - cy0 + 1)
    if anchor is not None:
        fx, fy = (min(1.0, max(0.0, f)) for f in anchor)
        nx0 = cx0 + round(fx * (cx1 - cx0 + 1 - span_w))
        ny0 = cy0 + round(fy * (cy1 - cy0 + 1 - span_h))
        return nx0, ny0, nx0 + span_w - 1, ny0 + span_h - 1
    mid_x, mid_y = (cx0 + cx1) // 2, (cy0 + cy1) // 2

    nx0 = max(cx0, min(mid_x - span_w // 2, cx1 - span_w + 1))
    ny0 = max(cy0, min(mid_y - span_h // 2, cy1 - span_h + 1))
    return nx0, ny0, nx0 + span_w - 1, ny0 + span_h - 1


def ring_chunks(
    cache,
    mip: int,
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
    *,
    lead: tuple[int, int] = (0, 0),
    depth: int = 1,
) -> list[tuple[int, int]]:
    """The depth-`depth` ring of chunk indices just outside the inclusive
    viewport chunk range [cx0, cx1] x [cy0, cy1] at `mip`, clipped to that
    level's own grid dimensions and with already-resident chunks dropped
    (cache.has_chunk()).

    **Depth 1 makes "nearest-to-viewport-edge first" (the parent plan's
    Step A5) automatic rather than something this function has to compute
    separately**: every depth-1 ring chunk is edge-adjacent to the viewport
    by construction, so the only ordering question left is DIRECTION, not
    distance -- which is why the ordering below is a sort key, not a
    distance walk. A depth-2+ ring would need that distance walk; this one
    doesn't, and Step A5 fixed depth at 1 for unrelated (ring-cost) reasons
    anyway.

    Ordering: chunks on the LEADING edge(s) -- the side(s) the pan is
    heading toward, from the sign of `lead` -- sort first, then the
    remaining (trailing) edges, then the four corners last (a corner is
    diagonally adjacent to the viewport, reachable only after either
    bordering edge chunk is, so it is the least urgent of the three tiers).
    `lead=(0, 0)` (a zoom, or the very first fire) degenerates to plain
    edge-then-corner order with no side favoured -- correct behaviour for
    that case, not a special case bolted on.

    Empty for a fit-to-view viewport (covers the whole canvas already, so
    every ring index clips off-grid) with no explicit "skip the fit mip"
    branch needed: the parent plan's premise that the opening level has
    nothing left to preload falls out of this geometry rather than being
    asserted separately."""
    max_cx, max_cy = _grid_max_chunk_index(cache, mip)
    lead_x, lead_y = lead

    ranked: list[tuple[int, int, int]] = []
    for cx in range(cx0 - depth, cx1 + depth + 1):
        for cy in range(cy0 - depth, cy1 + depth + 1):
            if cx0 <= cx <= cx1 and cy0 <= cy <= cy1:
                continue  # inside the viewport itself, not a margin chunk
            if not (0 <= cx <= max_cx and 0 <= cy <= max_cy):
                continue  # off this level's grid
            on_x_edge = cx < cx0 or cx > cx1
            on_y_edge = cy < cy0 or cy > cy1
            if on_x_edge and on_y_edge:
                priority = 2  # corner
            else:
                leading = (
                    (cx < cx0 and lead_x < 0)
                    or (cx > cx1 and lead_x > 0)
                    or (cy < cy0 and lead_y < 0)
                    or (cy > cy1 and lead_y > 0)
                )
                priority = 0 if leading else 1
            ranked.append((priority, cx, cy))

    ranked.sort(key=lambda entry: entry[0])
    return [(cx, cy) for _priority, cx, cy in ranked if not cache.has_chunk(mip, cx, cy)]


def load_warm_chunks(
    cache,
    mip: int,
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
) -> list[tuple[int, int]]:
    """The queue for the load-time margin warm (2026-09-07 plan's load-time
    margin warm, Design section): the viewport's own chunk range at `mip`
    -- centre chunks, not just its margin -- unioned with one depth-1
    ring_chunks() ring around it.

    Unlike a real pan, nothing has painted `mip` yet, so its centre chunks
    are exactly as cold as its margin (ring_chunks() itself excludes the
    viewport's own chunks precisely because a real pan's paint already
    built those). `lead=(0, 0)` for the ring half -- no direction to favour
    for a level nobody has navigated to yet, the same case ring_chunks'
    own docstring says that argument already covers correctly.

    Centre chunks first (already-resident ones dropped, same as
    ring_chunks), then the ring -- both cheap wins over "no queue at
    all," ordered by their claim to be the more useful of the two rather
    than by any measured cost difference."""
    centre, ring = load_warm_parts(cache, mip, cx0, cy0, cx1, cy1)
    return centre + ring


def load_warm_parts(
    cache,
    mip: int,
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """load_warm_chunks()'s two halves apart, (centre, ring): the viewer's
    pending-level warm queues them as two entries (TASK-031.25 D6)."""
    centre = [
        (cx, cy)
        for cx in range(cx0, cx1 + 1)
        for cy in range(cy0, cy1 + 1)
        if not cache.has_chunk(mip, cx, cy)
    ]
    return centre, ring_chunks(cache, mip, cx0, cy0, cx1, cy1, lead=(0, 0))


def _entry_factor(lo: float, hi: float, view_lo: float, view_hi: float, anchor: float) -> float:
    """The zoom-out factor at which [lo, hi) enters [view_lo, view_hi] on one
    axis, the view scaling about `anchor`: 1 when it overlaps already."""
    if lo < view_hi and hi > view_lo:
        return 1.0
    if hi <= view_lo:
        reach = anchor - view_lo
        return math.inf if reach <= 0 else (anchor - hi) / reach
    reach = view_hi - anchor
    return math.inf if reach <= 0 else (lo - anchor) / reach


def reach_chunks(
    cache,
    mip: int,
    rng: tuple[int, int, int, int],
    view: tuple[float, float, float, float],
    anchor: tuple[float, float],
    exclude=None,
) -> list[tuple[int, int]]:
    """The zoom-out reach's queue (TASK-031.11 D4): the chunks of the
    inclusive range `rng` at `mip` not has_chunk() and not in `exclude` (a
    set of (cx, cy)), ordered by the zoom-out factor at which each enters the
    view, the larger of its two axes. `view` (x0, y0, x1, y1) and `anchor`
    (x, y) are level-`mip` pixels, unclipped. So the next notch's chunks come
    first, and an off-centre anchor grows its far side first; a view edge on
    the anchor never moves, so a chunk past it sorts last (infinity)."""
    cx0, cy0, cx1, cy1 = rng
    size = cache.chunk_px
    vx0, vy0, vx1, vy1 = view
    ax, ay = anchor
    ranked: list[tuple[float, int, int]] = []
    for cx in range(cx0, cx1 + 1):
        for cy in range(cy0, cy1 + 1):
            if exclude is not None and (cx, cy) in exclude:
                continue
            if cache.has_chunk(mip, cx, cy):
                continue
            factor = max(
                _entry_factor(cx * size, (cx + 1) * size, vx0, vx1, ax),
                _entry_factor(cy * size, (cy + 1) * size, vy0, vy1, ay),
            )
            ranked.append((factor, cx, cy))
    ranked.sort(key=lambda entry: entry[0])
    return [(cx, cy) for _factor, cx, cy in ranked]


class MarginWarmer(_IdleTimerDriver):
    """Drives one cache's margin-ring warm, a BUDGET_MS worth of get_chunk()
    calls per idle tick -- see this module's own docstring for the
    predictive stop rule that keeps a tick inside max(BUDGET_MS, one chunk).

    One instance per window, reused across documents and retargeted on
    every viewport-changed poll fire (ViewerWindow._on_viewport_changed) --
    start() replaces whatever was queued outright, which IS the parent
    plan's A4 retarget mechanism; a second mechanism on top of that would be
    new machinery this doesn't need.

    **Paused while any mouse button is held (item 23, decided 2026-09-10).**
    A mouse pan's move events are discrete, so the 0ms idle timer still
    fires in the gaps between them -- landing a tick mid-drag as a hitch
    (22-40ms per chunk when this was decided, up to BUDGET_MS a tick now). tick() gates on QApplication.mouseButtons() and backs the timer
    off to HELD_INTERVAL_MS while held, restoring 0ms on release; warming
    DURING a drag was considered and rejected (a fast drag already outruns
    a finite margin per the parent plan's own Step A5 analysis, and middle
    drag has no speed cap). Wheel and keyboard pans hold no button and are
    unaffected. Applies equally to both MarginWarmer instances (the
    navigation ring and the load-time _load_warmer) since it lives here
    rather than in each call site. The gate itself is
    level_warm._IdleTimerDriver._held_backoff(), shared with LevelWarmer
    since the 2026-09-29 warm-tick plan."""

    def __init__(self) -> None:
        super().__init__()
        self._cache = None
        self._mip: int | None = None
        self._queue: list[tuple[int, int]] = []
        self._on_drained = None
        # Chunks on the pool; a result carrying an older token is dropped.
        self._in_flight: list[tuple[int, int]] = []
        self._token = 0
        self._sync = False
        # Asked each deferring tick for a _now() deadline ending the cold-first defer (D7).
        self._defer_deadline: Callable[[], float | None] | None = None
        # (chunk, mask key) waiting on an off-thread layer mask (TASK-031.94), in park order; owed, not drained.
        self._parked: list[tuple[tuple[int, int], tuple[str, int]]] = []
        # Whether the last tick deferred, for can_start() (TASK-674 D3).
        self._deferring = False

    @property
    def is_active(self) -> bool:
        return bool(self._queue or self._in_flight or self._parked)

    @property
    def mip(self) -> int | None:
        """The level the queued warm is for, or None after a cancel."""
        return self._mip

    def owed_chunks(self) -> list[tuple[int, int]]:
        """The chunks this warm still owes, in flight first (a cancel drops
        their results), then parked, then queued; empty after a cancel."""
        return [*self._in_flight, *(chunk for chunk, _key in self._parked), *self._queue]

    def run_to_completion(self) -> None:
        """Test-only drain, every chunk synchronous: nothing pumps the event
        loop here, so a pooled result could never arrive. Chunks already on
        the pool are abandoned and queued again."""
        parked = self._unpark()
        self._token += 1
        self._queue[:0] = self._in_flight + parked
        self._in_flight = []
        self._sync = True
        try:
            super().run_to_completion()
        finally:
            self._sync = False

    def start(
        self, cache, mip: int, chunks: list[tuple[int, int]], *, on_drained=None,
        defer_deadline: Callable[[], float | None] | None = None,
    ) -> None:
        """Queues `chunks` (mip-level chunk indices) on `cache`, replacing
        any margin warm already in flight -- LevelWarmer.start()'s shape,
        including "an empty/refused start leaves is_active False and
        schedules no timer at all".

        At a level that isn't resident (cache.is_level_resident(mip) is
        False) it keeps only the chunks cache.chunks_ready() passes, a
        pending level's provisional range (TASK-031.108 B3), and refuses
        outright, queuing nothing, when none is: see is_level_resident()'s
        docstring for the freeze this precondition exists to prevent --
        get_chunk() on a not-yet-visited level would build the WHOLE level
        synchronously inside a tick, with no user action to blame it on.
        Per chunk, not all or nothing: a one-chunk pan's ring keeps its
        ready chunks, and tick() drops a chunk that stopped being ready.

        `on_drained`, if given, is called with no arguments once this
        queue empties (2026-09-07 plan's load-time margin warm, Step 3) --
        NOT on a refused/empty start (there's nothing to wait for then,
        and firing it would let a caller's chain-the-next-mip logic run
        one instance ahead of where it queued anything), and not on
        cancel() either, which drops it unfired for the same reason
        LevelWarmer.cancel() does.

        `defer_deadline`, called each deferring tick, returns a
        margin_warm._now() deadline that ends the cold-first defer (D7) or
        None for no bound; without one the defer is unbounded."""
        self.cancel()
        if chunks and not cache.is_level_resident(mip):
            chunks = [(cx, cy) for cx, cy in chunks if cache.chunks_ready(mip, (cx, cy, cx, cy))]
        if not chunks:
            return
        self._cache = cache
        self._mip = mip
        self._queue = list(chunks)
        self._on_drained = on_drained
        self._defer_deadline = defer_deadline
        # A new entry's first tick runs at 0, not the last entry's deferral backoff.
        self._set_interval(0)
        self._schedule()

    def wake(self) -> None:
        """Drops a deferral backoff so the next tick runs now, as after a
        pending level refines (TASK-031.105); a no-op on an idle warmer."""
        if self.is_active and self._timer is not None and self._timer.isActive():
            self._set_interval(0)

    def cancel(self) -> None:
        """Drops the queued ring -- called alongside LevelWarmer.cancel()
        from ViewerWindow._cancel_warms(), for the same cancel-before-mutate
        race argument level_warm.py's own module docstring makes: a chunk
        warm and a scenario/elevation mutation must never interleave. Jobs
        already on the pool finish into their own scratch and are dropped
        on arrival; nothing waits for them."""
        self._cache = None
        self._mip = None
        self._queue = []
        self._on_drained = None
        self._defer_deadline = None
        self._deferring = False
        self._unpark()
        self._token += 1
        self._in_flight = []
        self._stop_timer()
        gc_hold.idle_soon()

    def tick(self) -> bool:
        """Warms chunks until the next one would not fit BUDGET_MS (at least
        one; see the module docstring), then returns. A pooled chunk counts
        only its GUI-thread half, and a tick also stops at WORKERS jobs in
        flight, with the timer stopped until a result frees a slot. True
        while chunks remain queued, in flight or parked on a layer mask
        afterward (the timer stopped when none is queued); False once THIS
        queue drains -- on_drained,
        if given, runs before returning, and may itself start a fresh queue
        (2026-09-07 plan's load-time margin warm chains the next neighbour
        mip this way), so a False return means "this call's own queue is
        empty", not "the timer is idle" -- check is_active for that. The
        tick ends at the drain even with budget left: that fresh queue has
        replaced self._queue and starts on the next tick, not inside this
        one.

        No StopIteration/install split the way LevelWarmer.tick() has:
        get_chunk() populates the cache itself, so there is nothing built-
        but-not-yet-installed to hand off -- which removes that module's
        single most delicate ordering hazard rather than reproducing it
        here.

        While any mouse button is held, warms nothing and backs the timer
        off instead (see class docstring) -- the queue is left untouched,
        so this always returns True here: the timer only ever reaches this
        branch with a non-empty queue, since a drained queue stops the
        timer before it can fire again. An overdue gc hold's collect is a
        whole tick too (_IdleTimerDriver._overdue_collect).

        While input is live at a level that is not yet level_warmed(), warms
        nothing and backs off the same way (DEFER_COLD_FIRST); queue and
        in-flight jobs are kept. A defer_deadline is asked for its deadline
        then, once per tick; the backoff is at most the time left, so the
        first chunk after it is not late.

        A resident level whose unit pack is cold (cache.pack_cold()) gets the
        pack built as one unit of its own, at most once per tick, before the
        next chunk, so that chunk's atom does not carry the pack build.

        Each return reports its reason to perf_trace.warm_stop() (TASK-674)."""
        result, reason = self._tick()
        perf_trace.warm_stop(reason, len(self._in_flight))
        return result

    def can_start(self) -> bool:
        """Whether a tick now could start a chunk: one queued, a free pool slot
        (or not pooled), and the last tick did not defer. Read-only: it never
        asks the defer deadline, which stamps the pending clock (TASK-674 D3)."""
        if not self._queue or self._deferring:
            return False
        return not (self._pooled() and len(self._in_flight) >= WORKERS)

    def _tick(self) -> tuple[bool, str]:
        if self._held_backoff():
            return True, "held"
        if self._overdue_collect():
            return True, "overdue-collect"

        if not self._queue:
            if self._in_flight or self._parked:
                self._stop_timer()
                return True, "empty-queue"
            return self._drained(), "drained"
        defer, until = self._defers()
        self._deferring = defer
        if defer:
            global deferrals
            deferrals += 1
            self._set_interval(self._deferral_interval_ms(until))
            with perf_trace.where("margin-warm"):
                perf_trace.warm_deferred(self._mip)
            return True, "defer"
        if until is not None:
            global deadline_runs
            deadline_runs += 1
            perf_trace.level_event("deadline-run", self._mip, 0.0)
        pooled = self._pooled()
        start = _now()
        deadline = start + BUDGET_MS / 1000.0
        slowest = 0.0
        chunks = 0
        pack_tried = False
        # Tags level builds a chunk triggers, so a slow tick names its cause.
        with perf_trace.where("margin-warm"):
            while self._queue:
                if pooled and len(self._in_flight) >= WORKERS:
                    break
                before = _now()
                if chunks and before + slowest >= deadline:
                    break
                if not pack_tried and self._cache.pack_cold(self._mip):
                    # A cold unit pack is its own step, not part of the next chunk's atom.
                    pack_tried = True
                    self._build_pack()
                    slowest = max(slowest, _now() - before)
                    chunks += 1
                    continue
                cx, cy = self._queue.pop(0)
                if not self._cache.chunks_ready(self._mip, (cx, cy, cx, cy)):
                    # The level left residency or its provisional range (TASK-031.108 B3): never build it here.
                    self._release(cx, cy)
                    continue
                parked = False
                try:
                    with nullcontext() if self._sync else mask_queue.live(self._holder(cx, cy), self._on_mask):
                        job = self._cache.prepare_chunk_job(self._mip, cx, cy) if pooled else None
                        if job is None:
                            self._cache.get_chunk(self._mip, cx, cy)
                        else:
                            self._in_flight.append((cx, cy))
                            _pool().submit(_run_job, self._on_result, self._token, job, _result_bridge(),
                                           time.perf_counter())
                except mask_queue.MaskPending as pending:
                    parked = self._park((cx, cy), pending.key)
                except Exception as exc:  # noqa: BLE001
                    # Same reasoning as LevelWarmer.tick()'s blanket handler: a
                    # margin warm is an optimization, not worth propagating an
                    # exception into the Qt event loop over.
                    debug_log.log(f"margin warm: dropped a chunk ({exc!r})", level=debug_log.ERROR)
                if not parked:
                    self._release(cx, cy)  # a prepared job owns its mask arrays
                slowest = max(slowest, _now() - before)
                chunks += 1
        if chunks:
            perf_trace.warm_tick((_now() - start) * 1000, chunks, slowest * 1000)
        if self._queue or self._in_flight or self._parked:
            full = pooled and len(self._in_flight) >= WORKERS
            if not self._queue or full:
                self._stop_timer()  # a result or a parked chunk's mask re-arms it
            return True, "empty-queue" if not self._queue else "pool-full" if full else "budget"
        return self._drained(), "drained"

    def _build_pack(self) -> None:
        try:
            self._cache.build_pack(self._mip)
        except Exception as exc:  # noqa: BLE001
            # Left cold, the next chunk builds it as before (once per tick, so no loop).
            debug_log.log(f"margin warm: pack build failed ({exc!r})", level=debug_log.ERROR)

    def _holder(self, cx: int, cy: int) -> tuple:
        # Pins a chunk's ready masks across its parked retries (mask_queue.MaskQueue).
        return (id(self), self._token, cx, cy)

    def _release(self, cx: int, cy: int) -> None:
        queue = mask_queue.installed()
        if queue is not None:
            queue.release(self._holder(cx, cy))

    def _park(self, chunk: tuple[int, int], key: tuple[str, int]) -> bool:
        """Parks `chunk` until `key` publishes; False (dropped) when the mask failed for good."""
        queue = mask_queue.installed()
        if queue is None or queue.failed(key):
            debug_log.log(f"margin warm: dropped a chunk (layer mask {key} failed to load)", level=debug_log.ERROR)
            if queue is not None and all(k != key for _chunk, k in self._parked):
                queue.detach(self._on_mask, key)  # the lookup registered it; nothing of ours waits there now
            return False
        self._parked.append((chunk, key))
        return True

    def _on_mask(self, key: tuple[str, int]) -> None:
        """mask_queue waiter: a parked chunk's mask published, so it goes back to the front of the ring."""
        woken = [chunk for chunk, k in self._parked if k == key]
        if not woken:
            return
        self._parked = [(chunk, k) for chunk, k in self._parked if k != key]
        self._queue[:0] = woken
        self._schedule()

    def _unpark(self) -> list[tuple[int, int]]:
        """Drops the parked chunks, their pins and this warmer's waits; returns the chunks."""
        chunks = [chunk for chunk, _key in self._parked]
        self._parked = []
        queue = mask_queue.installed()
        if queue is not None:
            for chunk in chunks:
                queue.release(self._holder(*chunk))
            queue.detach(self._on_mask)
        return chunks

    def _defers(self) -> tuple[bool, float | None]:
        """(defer this tick, the deadline read for it). The deadline provider
        runs only once every other condition holds, at most once per tick."""
        if not DEFER_COLD_FIRST or self._sync or not level_warm.input_live():
            return False, None
        warmed = getattr(self._cache, "level_warmed", None)
        if warmed is None or warmed(self._mip):
            return False, None
        until = self._defer_deadline() if self._defer_deadline is not None else None
        if until is not None and _now() >= until:
            return False, until
        return True, until

    def _deferral_interval_ms(self, until: float | None) -> int:
        if until is None:
            return self.HELD_INTERVAL_MS
        left_ms = math.ceil((until - _now()) * 1000)
        return max(1, min(self.HELD_INTERVAL_MS, left_ms))

    def _pooled(self) -> bool:
        if WORKERS <= 0 or self._sync or not hasattr(self._cache, "prepare_chunk_job"):
            return False
        from PyQt5.QtWidgets import QApplication

        return QApplication.instance() is not None

    def _on_result(self, token: int, job, outcome, worker_ms: float, times: tuple = (None, None, None)) -> None:
        """GUI-thread side of a pooled chunk, via the bridge's queued signal."""
        if token != self._token:
            return
        self._in_flight.remove(job.key[1:])
        install0 = time.perf_counter()
        try:
            if isinstance(outcome, Exception):
                raise outcome
            with perf_trace.phase("margin_install"):
                self._cache.install_chunk(job, outcome)
        except Exception as exc:  # noqa: BLE001
            debug_log.log(f"margin warm: dropped a chunk ({exc!r})", level=debug_log.ERROR)
        perf_trace.warm_worker(worker_ms, timing=(*times, install0, time.perf_counter()))
        if self._queue:
            self._schedule()
        elif not self._in_flight and not self._parked:
            self._drained()

    def _drained(self) -> bool:
        self._stop_timer()
        # Before the callback: a chained start() it makes re-engages and cancels this.
        gc_hold.idle_soon()
        callback, self._on_drained = self._on_drained, None
        if callback is not None:
            callback()
        return False
