"""bench_gui_zoom.py's --blit-trace recorder (TASK-031.92).

Bench-only: it swaps zoom_preframe.blit_frame (the canvas looks it up on the
module at each hit) for a copy that times painter setup, the drawImage call and
restore separately, through the recorder's _wrap, so restore() undoes it. Mode
`wall` takes wall clocks only; `counters` also samples the calling thread's
counters (descape/thread_stats.py) just outside the draw's two wall marks, and
its CPU time from thread_time_ns() just inside them, the draw's own CPU.
A hit's `blit_ms` is its whole span less the sampling: what blit_frame itself took.
A finished frame's age is stamped when MapCanvasItem.add_preframe takes it.
Painter and image metadata are read outside the timed span; no pixels are read.
"""

from __future__ import annotations

import statistics
import time

MODES = ("wall", "counters")
SLOW_MS = 1.0


def _ms(a: float, b: float) -> float:
    return (b - a) * 1000


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


class BlitTrace:
    def __init__(self, mode: str, thread_record) -> None:
        if mode not in MODES:
            raise ValueError(f"blit trace mode {mode!r}")
        self.mode = mode
        self._thread_record = thread_record
        self.hits: list[dict] = []
        self._finished: dict[int, float] = {}

    def install(self, wrap) -> None:
        from descape import viewer_canvas, zoom_preframe

        wrap(zoom_preframe, "blit_frame", self._blit)
        wrap(viewer_canvas.MapCanvasItem, "add_preframe", self._add)

    def _add(self, original):
        def wrapper(item, frame):
            self._finished[id(frame)] = time.perf_counter()
            return original(item, frame)
        return wrapper

    def _blit(self, original):
        from PyQt5.QtCore import QPointF

        from descape import thread_stats

        counters = self.mode == "counters"

        def wrapper(painter, frame):
            clip = painter.clipBoundingRect() if painter.hasClipping() else None
            engine = painter.paintEngine()
            pre = {"engine": None if engine is None else int(engine.type()),
                   "composition": int(painter.compositionMode()),
                   "clip": None if clip is None else [clip.x(), clip.y(), clip.width(), clip.height()]}
            t0 = time.perf_counter()
            painter.save()
            painter.resetTransform()
            t1 = time.perf_counter()
            a = thread_stats.sample() if counters else None
            c0 = time.thread_time_ns() if counters else 0
            d0 = time.perf_counter()
            painter.drawImage(QPointF(0, 0), frame.image)
            d1 = time.perf_counter()
            c1 = time.thread_time_ns() if counters else 0
            b = thread_stats.sample() if counters else None
            t2 = time.perf_counter()
            painter.restore()
            t3 = time.perf_counter()
            hit = self._record(frame, pre, (t0, t1, d0, d1, t2, t3), a, b)
            hit["draw_cpu_ms"] = (c1 - c0) / 1e6 if counters else None
            self.hits.append(hit)
        return wrapper

    def _record(self, frame, pre: dict, marks: tuple, a, b) -> dict:
        from descape import thread_stats

        t0, t1, d0, d1, t2, t3 = marks
        image = frame.image
        finished = self._finished.get(id(frame))
        thread = None if a is None or b is None else self._thread_record(thread_stats.delta(a, b))
        return {
            "t": t0, "whole_ms": _ms(t0, t3), "blit_ms": _ms(t0, t3) - _ms(t1, d0) - _ms(d1, t2),
            "setup_ms": _ms(t0, t1), "draw_ms": _ms(d0, d1), "restore_ms": _ms(t2, t3),
            "sample_ms": _ms(t1, d0) + _ms(d1, t2),
            "age_ms": None if finished is None else _ms(finished, t0),
            "format": int(image.format()), "stride": image.bytesPerLine(), "w": image.width(), "h": image.height(),
            "dpr": image.devicePixelRatio(), "mip": frame.mip, "reduction": frame.reduction, **pre,
            "thread": thread,
        }

    def data(self, clicks, frames) -> dict:
        """Each hit keyed to its UpdateRequest (by time) and to at most one click, as
        click_stats() keys frames: the window holding the frame's start, else the click
        whose first frame it is."""
        rows = []
        per_frame: dict[int, int] = {}
        for hit in self.hits:
            t = hit["t"]
            fi = next((i for i, f in enumerate(frames) if f.start <= t <= f.end), None)
            row = dict(hit)
            click = None
            if fi is not None:
                f = frames[fi]
                click = next((c for c in clicks if c.t_entry <= f.start < (c.window_end or float("inf"))), None)
                if click is None:
                    click = next((c for c in clicks if c.accepted and self._first(frames, c) is f), None)
                per_frame[fi] = per_frame.get(fi, 0) + 1
                row.update(frame=fi, paint_in_frame=per_frame[fi], frame_ms=f.ms, canvas_ms=f.canvas_ms,
                           other_ms=f.bracket.get("other", 0.0), blit_bracket_ms=f.bracket.get("blit", 0.0),
                           view_ms=f.view_ms)
            else:
                row.update(frame=None)
            if click is not None:
                row.update(sweep=click.sweep, index=click.index, direction=click.direction,
                           mip_before=click.mip_before, mip_after=click.mip_after)
            rows.append(row)
        draws = [r["draw_ms"] for r in rows]
        blits = [r["blit_ms"] for r in rows]
        return {
            "mode": self.mode, "hits": rows, "count": len(rows),
            "multi_paint_frames": sum(1 for n in per_frame.values() if n > 1),
            "draw": self._dist(draws), "blit": self._dist(blits),
            "slow_draw": sum(1 for v in draws if v >= SLOW_MS), "slow_blit": sum(1 for v in blits if v >= SLOW_MS),
        }

    @staticmethod
    def _first(frames, click):
        return next((f for f in frames if f.start >= click.t_exit), None)

    @staticmethod
    def _dist(values: list[float]) -> dict:
        return {"median": statistics.median(values) if values else None, "p95": _pct(values, 0.95),
                "p99": _pct(values, 0.99), "max": max(values, default=None)}

    def lines(self, summary: dict) -> list[str]:
        def f(v):
            return "-" if v is None else f"{v:.2f}"

        out = [(f"=== blit trace ({summary['mode']}): {summary['count']} hits,"
                f" {summary['multi_paint_frames']} frames with more than one hit")]
        for name in ("draw", "blit"):
            d = summary[name]
            out.append(f"  {name}: median {f(d['median'])} p95 {f(d['p95'])} p99 {f(d['p99'])} max {f(d['max'])} ms,"
                       f" {summary['slow_' + name]} at or over {SLOW_MS:.1f}")
        for r in summary["hits"]:
            if r["blit_ms"] < SLOW_MS:
                continue
            # draw_cpu spans drawImage alone; the thread counters also span their own sampling.
            thread = f"draw cpu {f(r['draw_cpu_ms'])} thread {r['thread']['text']}" if r.get("thread") else ""
            out.append(
                f"  slow: {r.get('sweep', '-')} #{r.get('index', '-')} mip {r.get('mip_before', '-')}->"
                f"{r.get('mip_after', '-')} blit {r['blit_ms']:.2f} whole {r['whole_ms']:.2f} setup {r['setup_ms']:.2f} draw"
                f" {r['draw_ms']:.2f} restore {r['restore_ms']:.2f} age {f(r['age_ms'])} fmt {r['format']}"
                f" {r['w']}x{r['h']} canvas {f(r.get('canvas_ms'))} {thread}".rstrip()
            )
        return out
