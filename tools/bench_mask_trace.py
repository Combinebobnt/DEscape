"""bench_gui_zoom.py's layer mask recorder (TASK-031.94), always on.

Bench-only, installed through the recorder's _wrap so restore() undoes it.
It records, on the GUI thread only:

- `gui_loads`: every synchronous mask load (asset_source._sized_terrain_mask
  cache misses), the A arm's holder; the B arm's gate is zero of them.
- `lookups`: each live lookup through the installed queue
  (mask_queue.live_lookup), timed, with its outcome (ready, missing or
  pending, the last a park) and its consumer (warm, paint or edit, from the
  live() holder's shape), keyed to the margin chunk it ran in, if any.
  Every lookup counts in `lookup_by`; only a park or one over ROW_MS keeps a row.
- `owed_spans`: each stretch during which a canvas owed cores a mask (from
  its first owed core to none left), the time-to-sharp of a same-level frame
  that a placeholder visit does not measure.
- `completions`: each whole queued GUI callback the queue delivers
  (publication or a failed attempt, eviction and every waiter it wakes; a
  reset's wakeups), timed around the callback itself.

`--cold-layer-mask` drops every loaded mask and stops speculative seeding just
before the timed passes, so the roll's first visit to each level meets its
masks cold in either arm; `probe_check()` fails the run (the parent exits
non-zero after its table) unless a 1920 px mask was in fact demanded cold
inside a margin chunk: parked with a queue installed, loaded on the GUI without. `--inject-mask-completion-ms`
sleeps inside the first completion: the control that proves an over-budget
completion is flagged (the --profile-warm sampler cannot see one).
"""

from __future__ import annotations

import threading
import time

ATOM_MS = 3.0
ROW_MS = 0.5
PROBE_SIZE = 1920  # terrain_texture_size(192): the finest level's mask side


def _ms(t0: float, t1: float) -> float:
    return (t1 - t0) * 1000


def _consumer(scope) -> str:
    holder = None if scope is None else scope[1]
    if holder is None:
        return "edit"
    if isinstance(holder, tuple) and len(holder) == 4:
        return "warm"  # MarginWarmer._holder(cx, cy)
    return "paint"


def _gui() -> bool:
    return threading.current_thread() is threading.main_thread()


class MaskTrace:
    def __init__(self, rec, inject_ms: float = 0.0) -> None:
        self._rec = rec  # for the active margin chunk
        self.inject_ms = inject_ms
        self.gui_loads: list[dict] = []
        self.lookups: list[dict] = []
        self._lookup_stats: dict[str, list[float]] = {}  # group -> [count, max ms, total ms, over atom]
        self.owed_spans: list[dict] = []
        self._owed_open: dict[int, dict] = {}
        self.completions: list[dict] = []
        self.probe: dict | None = None
        self._kind: list[str] = []

    def install(self, wrap) -> None:
        from descape import asset_source

        wrap(asset_source, "_sized_terrain_mask", self._sized)
        try:  # an older --root has neither: its GUI loads are all there is to see
            from descape import mask_queue
            from descape.canvas_mask_owed import OwedCores
        except ImportError:
            return
        wrap(mask_queue, "live_lookup", self._lookup)
        for name in ("owe", "paid", "paid_within", "prune", "clear"):
            wrap(OwedCores, name, self._owed)

    def _owed(self, original):
        def wrapper(owed, *a, **k):
            result = original(owed, *a, **k)
            n, span = len(owed), self._owed_open.get(id(owed))
            if n and span is None:
                self._owed_open[id(owed)] = {"start": time.perf_counter(), "end": None, "ms": None, "max": n}
            elif n:
                span["max"] = max(span["max"], n)
            elif span is not None:
                span["end"] = time.perf_counter()
                span["ms"] = _ms(span["start"], span["end"])
                self.owed_spans.append(self._owed_open.pop(id(owed)))
            return result
        return wrapper

    def _chunk(self) -> dict | None:
        chunk = self._rec._chunk_active
        return None if chunk is None else {"mip": chunk.mip, "cx": chunk.cx, "cy": chunk.cy, "t": chunk.start}

    def _sized(self, original):
        def wrapper(name, size):
            if not _gui():
                return original(name, size)
            misses = original.cache_info().misses
            t0 = time.perf_counter()
            result = original(name, size)
            t1 = time.perf_counter()
            if original.cache_info().misses != misses:
                self.gui_loads.append({"t": t0, "ms": _ms(t0, t1), "name": name, "size": size, "chunk": self._chunk()})
            return result
        wrapper.cache_info = original.cache_info
        wrapper.cache_clear = original.cache_clear
        return wrapper

    def _lookup(self, original):
        from descape import mask_queue

        def wrapper(key, candidates):
            scope = mask_queue._live.get()
            if scope is None or not _gui():
                return original(key, candidates)
            t0 = time.perf_counter()
            outcome = "pending"
            try:
                live, mask = original(key, candidates)
                outcome = "ready" if mask is not None else "missing"
                return live, mask
            finally:
                t1 = time.perf_counter()
                ms, group = _ms(t0, t1), f"{_consumer(scope)}:{outcome}"
                stats = self._lookup_stats.setdefault(group, [0, 0.0, 0.0, 0])
                stats[0] += 1
                stats[1], stats[2], stats[3] = max(stats[1], ms), stats[2] + ms, stats[3] + (ms > ATOM_MS)
                if outcome == "pending" or ms > ROW_MS:
                    self.lookups.append({"t": t0, "ms": ms, "name": key[0], "size": key[1], "outcome": outcome,
                                         "consumer": _consumer(scope), "chunk": self._chunk()})
        return wrapper

    def attach(self, queue) -> None:
        """Times each whole queued callback of the installed queue (after enable_live_masks())."""
        deliver = queue._deliver
        publish, failed, wake_all = queue._publish, queue._failed_attempt, queue._wake_all

        def tag(kind, fn):
            def tagged(*a, **k):
                self._kind.append(kind)
                return fn(*a, **k)
            return tagged

        queue._publish = tag("publish", publish)
        queue._failed_attempt = tag("failed", failed)
        queue._wake_all = tag("reset-wake", wake_all)

        def timed(fn):
            def callback():
                self._kind.clear()
                t0 = time.perf_counter()
                injected = False
                try:
                    fn()
                    if self.inject_ms and not self.completions:
                        time.sleep(self.inject_ms / 1000)
                        injected = True
                finally:
                    t1 = time.perf_counter()
                    self.completions.append({"t": t0, "ms": _ms(t0, t1), "kind": "+".join(self._kind) or "other",
                                             "injected": injected})
            return callback

        queue._deliver = lambda fn: deliver(timed(fn))

    def force_cold(self, wrap, window) -> None:
        """--cold-layer-mask: every loaded mask dropped, seeding off, before the timed passes."""
        from descape import asset_source

        asset_source._sized_terrain_mask.cache_clear()
        try:
            from descape import mask_queue, viewer_masks
        except ImportError:  # an older --root: the lru was the only mask cache
            queue = None
        else:
            wrap(viewer_masks, "speculate", lambda original: lambda *a, **k: 0)
            queue = mask_queue.installed()
            if queue is not None:
                queue.reset()  # its reset-wake delivery may be the first completion an --inject run times
        self.probe = {"t": time.perf_counter(), "queue": queue is not None}

    def probe_check(self) -> str | None:
        """Why the forced probe failed the run, or None: a 1920 px mask demanded
        cold inside a margin chunk after it, a park with a queue, a GUI load without."""
        if self.probe is None:
            return None
        t = self.probe["t"]
        rows = [r for r in self.lookups if r["outcome"] == "pending"] if self.probe["queue"] else self.gui_loads
        hit = [r for r in rows if r["t"] >= t and r["size"] == PROBE_SIZE and r["chunk"]]
        if not hit:
            return (f"--cold-layer-mask not exercised: no {PROBE_SIZE} px mask demanded cold inside a margin chunk"
                    " (no GUI load in A, no pending lookup in B)")
        return None

    def data(self) -> dict:
        def dist(rows):
            ms = [r["ms"] for r in rows]
            return {"count": len(ms), "max_ms": max(ms, default=None), "total_ms": sum(ms),
                    "over_atom": sum(1 for v in ms if v > ATOM_MS)}

        by = {k: {"count": int(n), "max_ms": mx, "total_ms": tot, "over_atom": int(over)}
              for k, (n, mx, tot, over) in sorted(self._lookup_stats.items())}
        spans = self.owed_spans + list(self._owed_open.values())
        return {
            "gui_loads": self.gui_loads, "lookups": self.lookups, "completions": self.completions,
            "gui_load": dist(self.gui_loads),
            "gui_load_by_size": {str(s): dist([r for r in self.gui_loads if r["size"] == s])
                                 for s in sorted({r["size"] for r in self.gui_loads})},
            "lookup": {"count": sum(d["count"] for d in by.values()),
                       "max_ms": max((d["max_ms"] for d in by.values()), default=None),
                       "total_ms": sum(d["total_ms"] for d in by.values()),
                       "over_atom": sum(d["over_atom"] for d in by.values())},
            "lookup_by": by,
            "owed_spans": spans, "owed_open": len(self._owed_open),
            "owed_max_ms": max((sp["ms"] for sp in spans if sp["ms"] is not None), default=None),
            "completion": dist(self.completions),
            "probe": self.probe, "probe_error": self.probe_check(), "inject_ms": self.inject_ms,
        }

    def lines(self, data: dict) -> list[str]:
        def f(d):
            mx = "-" if d["max_ms"] is None else f"{d['max_ms']:.2f}"
            return f"{d['count']} (max {mx} ms, {d['over_atom']} over {ATOM_MS:g} ms)"

        out = [(f"layer masks: GUI loads {f(data['gui_load'])}, live lookups {f(data['lookup'])},"
                f" GUI completions {f(data['completion'])}")]
        if data["gui_load_by_size"]:
            out.append("  GUI loads by size: " + ", ".join(f"{s} px {f(d)}" for s, d in data["gui_load_by_size"].items()))
        if data["lookup_by"]:
            out.append("  lookups: " + ", ".join(f"{k} {d['count']}" for k, d in data["lookup_by"].items()))
        if data["owed_spans"]:
            worst = "-" if data["owed_max_ms"] is None else f"{data['owed_max_ms']:.0f} ms"
            out.append(f"  owed cores: {len(data['owed_spans'])} spans, worst to none owed {worst},"
                       f" {data['owed_open']} still open")
        if data["completion"]["over_atom"]:
            slow = [c for c in data["completions"] if c["ms"] > ATOM_MS]
            out.append(f"  MASK GUI ATOM over {ATOM_MS:g} ms: " + ", ".join(
                f"{c['kind']} {c['ms']:.1f} ms{' (injected)' if c['injected'] else ''}" for c in slow))
        if data["probe"] is not None:
            out.append(f"  --cold-layer-mask: {data['probe_error'] or 'exercised'}")
        return out
