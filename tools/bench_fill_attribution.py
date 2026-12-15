"""bench_gui_zoom.py's --fill-attribution recorder (TASK-031.89 M0).

Bench-only: it wraps asset_source.get_blend_mask (every caller looks it up on the
module at call time), _LeveledChunkCache._native_prime_walk and
native_composite.assemble_stepped through the recorder's _wrap, so restore()
undoes it. A blend mask fill is a call that raised get_blend_mask's lru miss
count; it is timed and tagged by where it ran:

- `native`: inside a prime walk's step (a level-warm job of kind native);
- the innermost perf_trace where-tag otherwise (`level-warm`, `margin-warm`,
  `repaint`, ...), `other` when the stack is empty;
- inside margin-warm, the warmer as well: `_margin_warmer`, `_load_warmer`, or
  `reach` (the reach runs on _load_warmer while window._reach_running is set).

Each walk records whether it started, finished, stopped (it left residency or
its level was rebuilt, so it never marked the level primed) or was closed
early, and whether it was closed inside its Stepped assembly, with that
assembly's ms (the work a restarted walk redoes).
"""

from __future__ import annotations

import time

ASSEMBLY = "assemble_stepped"


class FillAttribution:
    def __init__(self, rec) -> None:
        self.rec = rec
        self.window = None
        self.fills: list[dict] = []
        self.walks: list[dict] = []
        self._walk: dict | None = None

    def install(self, wrap) -> None:
        from descape import asset_source, native_composite, render_cache_leveled

        wrap(asset_source, "get_blend_mask", self._mask)
        wrap(render_cache_leveled._LeveledChunkCache, "_native_prime_walk", self._walk_factory)
        wrap(native_composite, ASSEMBLY, self._assembly)

    def tag(self) -> tuple[str, str]:
        from descape import perf_trace

        if self._walk is not None:
            return "native", ""
        where = perf_trace._where_stack[-1] if perf_trace._where_stack else "other"
        if where != "margin-warm":
            return where, ""
        tick = self.rec._margin_tick
        warmer = tick.warmer if tick is not None else ""
        if warmer == "_load_warmer" and getattr(self.window, "_reach_running", None) is not None:
            warmer = "reach"
        return where, warmer

    def _mask(self, original):
        info = original.cache_info

        def wrapper(mode, tile_index, tile_px):
            misses = info().misses
            t0 = time.perf_counter()
            result = original(mode, tile_index, tile_px)
            t1 = time.perf_counter()
            if info().misses != misses:
                tag, warmer = self.tag()
                self.fills.append({"t": t0, "tile_px": tile_px, "tag": tag, "warmer": warmer, "ms": (t1 - t0) * 1000})
            return result

        # asset_source's own cache_clear() and anything reading the lru stats go to the real cache.
        wrapper.cache_info = original.cache_info
        wrapper.cache_clear = original.cache_clear
        wrapper.__wrapped__ = original
        return wrapper

    def _walk_factory(self, original):
        def wrapper(cache, mip, *args):
            rec = {"mip": mip, "tile_px": cache._levels[mip].tile_px, "t": None, "end": "unstarted", "steps": 0,
                   "ms": 0.0, "assembly_ms": 0.0, "in_assembly": False, "assembly_done": False,
                   "closed_in_assembly": False}
            self.walks.append(rec)
            return self._drive(cache, mip, original(cache, mip, *args), rec)
        return wrapper

    def _drive(self, cache, mip, gen, rec):
        """Steps the real walk with this walk marked active, so its fills tag `native`."""
        try:
            while True:
                previous, self._walk = self._walk, rec
                was_assembling, done_before = rec["in_assembly"], rec["assembly_done"]
                t0 = time.perf_counter()
                if rec["t"] is None:
                    rec["t"], rec["end"] = t0, "open"
                try:
                    next(gen)
                except StopIteration:
                    rec["end"] = "finished" if cache.native_primed(mip) else "stopped"
                    return
                finally:
                    ms = (time.perf_counter() - t0) * 1000
                    rec["ms"] += ms
                    rec["steps"] += 1
                    if was_assembling or rec["in_assembly"]:
                        rec["assembly_ms"] += ms
                    # The finished assembly is lost until the next step hands it to stepped_tables().
                    if done_before:
                        rec["in_assembly"] = False
                    self._walk = previous
                yield
        except GeneratorExit:
            if rec["t"] is not None:
                rec["end"] = "closed"
                rec["closed_in_assembly"] = rec["in_assembly"]
            gen.close()
            raise

    def _assembly(self, original):
        def wrapper(*a, **k):
            rec = self._walk
            if rec is not None:
                rec["in_assembly"] = True
            result = yield from original(*a, **k)
            if rec is not None:
                rec["assembly_done"] = True
            return result
        return wrapper

    def data(self, bounds: dict, frames, activities) -> dict:
        """Per pass: fills by tag (and warmer) and tile_px, walk outcomes, and paint
        prepare / preframe fetch ms so moved work has somewhere to show. Raw rows too."""
        spans = sorted(((s, e, name) for name, (s, e, *_r) in bounds.items()), key=lambda r: r[0])

        def pass_of(t: float) -> str:
            for s, e, name in spans:
                if s <= t < e:
                    return name
            return "before" if not spans or t < spans[0][0] else "after"

        passes: dict[str, dict] = {}

        def row(name: str) -> dict:
            return passes.setdefault(name, {"fills": {}, "walks": {}, "paint_prepare_ms": 0.0, "preframe_fetch_ms": 0.0})

        for f in self.fills:
            key = f"{f['tag']}:{f['warmer']}" if f["warmer"] else f["tag"]
            cell = row(pass_of(f["t"]))["fills"].setdefault(key, {}).setdefault(str(f["tile_px"]), [0, 0.0])
            cell[0] += 1
            cell[1] = round(cell[1] + f["ms"], 3)
        for w in self.walks:
            if w["t"] is None:
                continue
            counts = row(pass_of(w["t"]))["walks"].setdefault(str(w["tile_px"]), {
                "started": 0, "finished": 0, "stopped": 0, "closed": 0, "open": 0, "closed_in_assembly": 0,
                "ms": 0.0, "assembly_ms": 0.0, "lost_assembly_ms": 0.0})
            counts["started"] += 1
            counts[w["end"]] += 1
            counts["closed_in_assembly"] += w["closed_in_assembly"]
            counts["ms"] = round(counts["ms"] + w["ms"], 3)
            counts["assembly_ms"] = round(counts["assembly_ms"] + w["assembly_ms"], 3)
            if w["closed_in_assembly"]:
                counts["lost_assembly_ms"] = round(counts["lost_assembly_ms"] + w["assembly_ms"], 3)
        for name, (s, e, *_r) in bounds.items():
            r = row(name)
            r["paint_prepare_ms"] = round(sum(f.bracket.get("prepare", 0.0) for f in frames if s <= f.start < e), 3)
            r["preframe_fetch_ms"] = round(
                sum(a.ms for a in activities if a.kind == "preframe" and a.detail == "fetch" and s <= a.start < e), 3)
        walks = [{k: v for k, v in w.items() if k not in ("in_assembly", "assembly_done")} for w in self.walks]
        return {"passes": passes, "fills": self.fills, "walks": walks}

    def lines(self, summary: dict) -> list[str]:
        out = ["=== fill attribution (TASK-031.89 M0): blend mask fills by tag, count / ms"]
        for name, r in summary["passes"].items():
            tags = ", ".join(
                f"{tag} {sum(c[0] for c in px.values())} / {sum(c[1] for c in px.values()):.1f}"
                for tag, px in sorted(r["fills"].items()))
            walks = list(r["walks"].values())
            started = sum(w["started"] for w in walks)
            closed = sum(w["closed"] + w["stopped"] for w in walks)
            out.append(f"  {name}: {tags or 'no fills'}; walks {started} started, {closed} ended early,"
                       f" paint prepare {r['paint_prepare_ms']:.1f} ms, preframe fetch {r['preframe_fetch_ms']:.1f} ms")
        return out
