"""TASK-031.98 Step 1: attribution for the first zoom-out after a mip crossing.

In-process wrappers for tools/bench_gui_zoom.py, installed through its
recorder's _wrap() before the window exists (perf_trace.py has no room left):

- a snapshot of the warmers at each wheel handler's entry: the level warm's
  anchor and age, the last viewport fire, the level warmer's job and queue,
  the margin and load warmers' mip, queued and in-flight chunks, the reach's
  entries and its range at the view mip;
- per canvas paint, the chunk keys it composed, and its pack derive
  (UnitPack.ensure()/derive_pending() plus _rect_candidates(), the outermost
  call only) in ms and tiles, with the _rect_candidates() share apart (cand_ms,
  and cand_over_ms for the calls inside _derive_pack_over(); TASK-031.101);
- every UnitPack.ensure() inside a level-warm tick: its ms, the tiles it
  derived and whether input was live (level_warm.input_live(), 1 or 0), for
  sizing an input-time pack slice and for Step 3's V2.

report() prints the class (an accepted same-level zoom-out whose previous
accepted click crossed into its level within CROSSING_WINDOW_S and whose
first frame has `prepare` or `join`) as JSON lines summarize.py reads.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

CROSSING_WINDOW_S = 0.3
CLASS_PHASES = ("prepare", "join")
TAGS = ("ring-queued", "ring-inflight", "reach-running", "load-queued", "ring-unqueued", "no-fire", "reach-range", "other")


@dataclass
class Snapshot:
    t: float
    view: tuple | None = None  # the last viewport fire's target (mip, cx0, cy0, cx1, cy1)
    anchor: tuple | None = None
    anchor_age_ms: float | None = None
    fire_mip: int | None = None
    fire_age_ms: float | None = None
    level_job: str | None = None
    level_queue: list = field(default_factory=list)
    margin_mip: int | None = None
    margin_queue: set = field(default_factory=set)
    margin_inflight: set = field(default_factory=set)
    load_mip: int | None = None
    load_queue: set = field(default_factory=set)
    load_inflight: set = field(default_factory=set)
    reach_queue: list = field(default_factory=list)
    reach_running: tuple | None = None
    reach_range: tuple | None = None  # viewport_reach_target(view mip)


@dataclass
class Paint:
    start: float
    end: float = 0.0
    keys: list = field(default_factory=list)
    derive_ms: float = 0.0
    derive_tiles: int = 0
    cand_ms: float = 0.0  # the _rect_candidates() share of derive_ms
    cand_over_ms: float = 0.0  # of cand_ms, the calls inside _derive_pack_over()
    cand_calls: int = 0


@dataclass
class PackSlice:
    end: float
    ms: float
    tiles: int
    job: str = ""
    live: bool = False


def tag_chunk(key: tuple, snap: Snapshot) -> str:
    """Where a composed chunk stood at click time (TAGS, first match wins)."""
    mip, cx, cy = key
    if snap.margin_mip == mip and (cx, cy) in snap.margin_queue:
        return "ring-queued"
    if snap.margin_mip == mip and (cx, cy) in snap.margin_inflight:
        return "ring-inflight"
    running = snap.reach_running
    in_load = snap.load_mip == mip and (cx, cy) in (snap.load_queue | snap.load_inflight)
    # A running reach entry is on the load warmer: name it before the load queue.
    if in_load and running is not None and running[0] == mip:
        return "reach-running"
    if in_load:
        return "load-queued"
    if snap.view is not None and snap.view[0] == mip:
        _m, cx0, cy0, cx1, cy1 = snap.view
        if cx0 - 1 <= cx <= cx1 + 1 and cy0 - 1 <= cy <= cy1 + 1:
            return "ring-unqueued"
    elif snap.view is not None:
        return "no-fire"  # H4: no viewport fire at this level yet, so no ring existed there
    ranges = [rng for level, rng in snap.reach_queue if level == mip]
    if snap.reach_running is not None and snap.reach_running[0] == mip:
        ranges.append(snap.reach_running[1])
    if snap.reach_range is not None and snap.view is not None and snap.view[0] == mip:
        ranges.append(snap.reach_range)
    if any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in ranges):
        return "reach-range"
    return "other"


def _chunks(warmer) -> tuple[int | None, set, set]:
    if warmer is None:
        return None, set(), set()
    return warmer._mip, set(warmer._queue), set(getattr(warmer, "_in_flight", ()))


class CrossingTrace:
    def __init__(self) -> None:
        self.snapshots: list[Snapshot] = []
        self.paints: list[Paint] = []
        self.slices: list[PackSlice] = []
        self._anchor: tuple[float, tuple | None] | None = None
        self._fire: tuple[float, int | None] | None = None
        self._paint: Paint | None = None
        self._depth = 0
        self._over = 0
        self._window = None

    def bind(self, window) -> None:
        self._window = window

    def snapshot(self, t: float) -> Snapshot:
        snap = Snapshot(t)
        win = self._window
        if win is None:
            return snap
        snap.view = getattr(win, "_last_viewport_chunk_target", None)
        if self._anchor is not None:
            snap.anchor_age_ms = (t - self._anchor[0]) * 1000
            snap.anchor = self._anchor[1]
        if self._fire is not None:
            snap.fire_age_ms = (t - self._fire[0]) * 1000
            snap.fire_mip = self._fire[1]
        lw = getattr(win, "_level_warmer", None)
        if lw is not None:
            if lw._job is not None:
                snap.level_job = f"{lw._job.kind} {lw._job_mip}"
            snap.level_queue = [f"{job.kind} {mip}" for mip, job, _notify in lw._queue]
        snap.margin_mip, snap.margin_queue, snap.margin_inflight = _chunks(getattr(win, "_margin_warmer", None))
        snap.load_mip, snap.load_queue, snap.load_inflight = _chunks(getattr(win, "_load_warmer", None))
        snap.reach_queue = list(getattr(win, "_reach_queue", ()))
        snap.reach_running = getattr(win, "_reach_running", None)
        if snap.view is not None:
            try:
                snap.reach_range = win.map_view.viewport_reach_target(snap.view[0])
            except Exception:  # a diagnostic must not fail the click
                snap.reach_range = None
        return snap

    def install(self, wrap) -> None:
        from descape import (
            level_warm,
            map_view,
            native_composite,
            perf_trace,
            render_cache_base,
            render_cache_leveled,
            viewer,
            viewer_canvas,
        )
        from testkit.render_family import RENDER

        trace = self
        now = time.perf_counter

        def wheel(original):
            def wrapper(view, event):
                trace.snapshots.append(trace.snapshot(now()))
                return original(view, event)
            return wrapper

        def start_level_warm(original):
            def wrapper(win, *a, **k):
                target = win.map_view.viewport_chunk_target() if win.map_view is not None else None
                trace._anchor = (now(), target)
                return original(win, *a, **k)
            return wrapper

        def viewport_changed(original):
            def wrapper(win, *a, **k):
                target = win.map_view.viewport_chunk_target()
                trace._fire = (now(), target[0] if target is not None else None)
                return original(win, *a, **k)
            return wrapper

        def paint(original):
            def wrapper(item, *a, **k):
                outer = trace._paint is None
                if outer:
                    trace._paint = Paint(now())
                try:
                    return original(item, *a, **k)
                finally:
                    if outer:
                        p, trace._paint = trace._paint, None
                        p.end = now()
                        trace.paints.append(p)
            return wrapper

        def insert(original):
            def wrapper(cache, key, chunk):
                if trace._paint is not None:
                    trace._paint.keys.append(tuple(key))
                return original(cache, key, chunk)
            return wrapper

        def derive(tiles_of, candidates=False):
            def factory(original):
                def wrapper(*a, **k):
                    p = trace._paint
                    where = perf_trace._where_stack[-1] if perf_trace._where_stack else ""
                    warm = p is None and where == "level-warm" and tiles_of is not None
                    if trace._depth or (p is None and not warm):
                        return original(*a, **k)
                    tiles = tiles_of(*a) if tiles_of is not None else 0
                    trace._depth += 1
                    t0 = now()
                    try:
                        return original(*a, **k)
                    finally:
                        t1 = now()
                        trace._depth -= 1
                        ms = (t1 - t0) * 1000
                        if p is not None:
                            p.derive_ms += ms
                            p.derive_tiles += tiles
                            if candidates:
                                p.cand_ms += ms
                                p.cand_calls += 1
                                if trace._over:
                                    p.cand_over_ms += ms
                        else:
                            lw = getattr(trace._window, "_level_warmer", None)
                            job = f"{lw._job.kind} {lw._job_mip}" if lw is not None and lw._job is not None else ""
                            trace.slices.append(PackSlice(t1, ms, tiles, job, level_warm.input_live()))
                return wrapper
            return factory

        def pack_over(original):
            def wrapper(*a, **k):
                trace._over += 1
                try:
                    return original(*a, **k)
                finally:
                    trace._over -= 1
            return wrapper

        def ensure_tiles(pack, idx, *_a) -> int:
            import numpy as np

            need = idx[~pack.ready[idx]]
            if not need.size:
                return 0
            need = np.unique(need)
            return int(need[pack.has[need]].size)

        wrap(map_view.MapView, "wheelEvent", wheel)
        wrap(viewer.ViewerWindow, "_start_level_warm", start_level_warm)
        wrap(viewer.ViewerWindow, "_on_viewport_changed", viewport_changed)
        wrap(viewer_canvas.MapCanvasItem, "paint", paint)
        wrap(render_cache_base._ChunkCacheBase, "_insert", insert)
        wrap(native_composite.UnitPack, "ensure", derive(ensure_tiles))
        wrap(native_composite.UnitPack, "derive_pending", derive(lambda pack, *_a: int(pack.pending().size)))
        # Booked with the derive (plan Step 1); every render module that binds it.
        for module in RENDER.binders("_rect_candidates"):
            wrap(module, "_rect_candidates", derive(None, candidates=True))
        wrap(render_cache_leveled._LeveledChunkCache, "_derive_pack_over", pack_over)

    def snapshot_for(self, t_entry: float, t_exit: float) -> Snapshot | None:
        """The snapshot a wheel handler took: the first inside [t_entry, t_exit] (the recorder's
        stamp runs first), else the last before t_entry (runs older than the wrapper order)."""
        inside = [s for s in self.snapshots if t_entry - 1e-4 <= s.t <= t_exit + 1e-4]
        if inside:
            return inside[0]
        found = [s for s in self.snapshots if s.t <= t_entry + 1e-4]
        return found[-1] if found else None

    def paints_in(self, start: float, end: float) -> list[Paint]:
        return [p for p in self.paints if start - 1e-4 <= p.start and p.end <= end + 1e-4]

    def slices_in(self, start: float, end: float) -> list[PackSlice]:
        return [s for s in self.slices if start - 1e-4 <= s.end <= end + 1e-4]


def class_clicks(clicks, stats) -> list:
    """The class (module docstring): [(click, previous accepted click)]."""
    out = []
    prev = None
    for c in clicks:
        if not c.accepted:
            continue
        st = stats[id(c)]
        if (prev is not None and c.mip_before is not None and c.mip_before == c.mip_after
                and c.residual is not None and c.residual < 1 and c.resident_before
                and prev.mip_after == c.mip_before and prev.mip_before != prev.mip_after
                and c.t_click - prev.t_click <= CROSSING_WINDOW_S
                and st.first is not None and any(st.first.bracket.get(k, 0.0) > 0 for k in CLASS_PHASES)):
            out.append((c, prev))
        prev = c
    return out


def _warm_holders(click, st, activities, budget_default: float) -> list[dict]:
    """Every level-warm tick overlapping the click's queue, with its pack share."""
    out = []
    for a in activities:
        if a.kind != "level-warm":
            continue
        ov = (min(click.t_entry, a.end) - max(click.t_click, a.start)) * 1000
        if ov <= 0:
            continue
        key, key_ms = max(a.split.items(), key=lambda kv: kv[1], default=("", 0.0))
        out.append({
            "ms": round(a.ms, 2), "overlap": round(ov, 2),
            "budget": budget_default if a.budget_ms is None else a.budget_ms,
            "key": key, "key_ms": round(key_ms, 2),
            "pack_ms": round(sum(v for k, v in a.split.items() if k.startswith("pack")), 2),
            "step": a.max_step,
        })
    return out


def report(trace: CrossingTrace, clicks, stats, activities, budget_default: float) -> list[str]:
    lines = ["=== crossing (TASK-031.98)"]
    sl = [[s.job, s.tiles, round(s.ms, 3), int(s.live)] for s in trace.slices]
    lines.append("  pack-slices " + json.dumps(sl, separators=(",", ":")))
    for c, prev in class_clicks(clicks, stats):
        st = stats[id(c)]
        f = st.first
        snap = trace.snapshot_for(c.t_entry, c.t_exit)
        paints = trace.paints_in(f.start, f.end)
        keys = [k for p in paints for k in p.keys]
        tags = dict.fromkeys(TAGS, 0)
        for k in keys:
            tags[tag_chunk(k, snap) if snap is not None else "other"] += 1
        row = {
            "index": c.index, "mip": c.mip_after, "resid": round(c.residual, 3),
            "after_crossing_ms": round((c.t_click - prev.t_click) * 1000, 1),
            "crossing": f"{prev.mip_before}->{prev.mip_after}",
            "to_frame": round(st.to_frame_ms, 2), "queue": round(st.queue_ms, 2),
            "frame": round(st.frame_ms, 2),
            "prepare": round(f.bracket.get("prepare", 0.0), 2), "join": round(f.bracket.get("join", 0.0), 2),
            "derive_ms": round(sum(p.derive_ms for p in paints), 2),
            "derive_tiles": sum(p.derive_tiles for p in paints),
            "cand_ms": round(sum(p.cand_ms for p in paints), 2),
            "cand_over_ms": round(sum(p.cand_over_ms for p in paints), 2),
            "cand_calls": sum(p.cand_calls for p in paints),
            "chunks": len(keys), "tags": tags,
            "holders": _warm_holders(c, st, activities, budget_default),
            "queue_slices": [[s.job, s.tiles, round(s.ms, 3)] for s in trace.slices_in(c.t_click, c.t_entry)],
        }
        if snap is not None:
            ctx = asdict(snap)
            for name in ("margin_queue", "margin_inflight", "load_queue", "load_inflight"):
                ctx[name] = len(ctx[name])
            ctx.pop("t")
            row["context"] = ctx
        lines.append("  crossing-class " + json.dumps(row, separators=(",", ":"), default=str))
    return lines
